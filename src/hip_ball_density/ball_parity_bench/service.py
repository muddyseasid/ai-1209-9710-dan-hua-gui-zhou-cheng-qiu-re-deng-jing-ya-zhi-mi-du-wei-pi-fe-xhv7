"""Five-way parity verifier, O(N) tracemalloc bench, and deterministic fault replay."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from hip_ball_density.densify_step_ctrl.contracts import DensifyModelState
from hip_ball_density.densify_step_ctrl.service import DensifyStepController
from hip_ball_density.hip_checkpoint_wal.contracts import (
    CommitRequest,
    PolicyMismatchError,
    SinterPolicyVersion,
    StaleRevisionError,
)
from hip_ball_density.hip_checkpoint_wal.service import HipWalLedger
from hip_ball_density.powder_mask_scale.service import PowderMaskScaler
from hip_ball_density.sinter_batch_feed.contracts import SinterTelemetryRecord, WindowSpec
from hip_ball_density.sinter_batch_feed.service import HipFeedIngestor
from hip_ball_density.vessel_tree_agg.service import VesselTreeReducer

from .contracts import (
    FaultReplayCase,
    FaultReplayReport,
    FiveWayParityReport,
    LinearBenchReport,
    ParityModeResult,
)


class BallParityVerifier:
    """Verifies five-way equivalence, linear memory scaling, and fault resilience."""

    def __init__(self) -> None:
        self._feed = HipFeedIngestor()
        self._scaler = PowderMaskScaler()
        self._reducer = VesselTreeReducer()
        self._step_ctrl = DensifyStepController()

    @staticmethod
    def default_policy(version: str = "hip-sinter-v1") -> SinterPolicyVersion:
        """Create a standard HIP sintering policy snapshot."""
        return SinterPolicyVersion(
            policy_version=version, revision=1, min_scale_floor=1e-6, l2_reg=0.001,
            clip_norm=5.0, base_lr=0.08, lr_decay=0.02, porosity_drift_limit=0.35,
            quarantine_z_limit=4.5, downweight_z_limit=2.2, status="ACTIVE", created_at_ms=1_700_000_000_000,
        )

    @staticmethod
    def default_state(policy: SinterPolicyVersion) -> DensifyModelState:
        """Create an initial model state aligned to the given policy."""
        return DensifyModelState((0.12, 0.18, 0.25, 0.08), 99.45, 0, policy.policy_version, policy.revision, False)

    @staticmethod
    def build_synthetic_lot(
        count: int,
        base_ts_ms: int = 1_700_000_000_000,
        seed: int = 9710,
        pressure_offset: float = 0.0,
        dead_thermocouple: bool = False,
    ) -> list[SinterTelemetryRecord]:
        """Generate reproducible Si3N4 bearing ball HIP sintering telemetry records."""
        rng = random.Random(seed)
        baskets = ("BASKET-TOP-A", "BASKET-MID-B", "BASKET-BOT-C")
        records: list[SinterTelemetryRecord] = []
        for idx in range(count):
            dp = rng.uniform(-12.0, 12.0)
            dt = 0.0 if dead_thermocouple else rng.uniform(-18.0, 18.0)
            dg = rng.uniform(-2.0, 2.0)
            dd = rng.uniform(-15.0, 15.0)
            density = 99.55 + 0.012 * dp + 0.005 * dt + 0.08 * dg + 0.004 * dd + rng.uniform(-0.04, 0.04)
            records.append(
                SinterTelemetryRecord(
                    sample_id=f"SI3N4-LOT-{idx:05d}", furnace_run_id="HIP-CYCLE-2611",
                    basket_id=baskets[idx % len(baskets)], soak_ts_ms=base_ts_ms + (idx % 500) * 10,
                    pressure_mpa=165.0 + pressure_offset + dp, temp_c=1805.0 + dt,
                    green_density_pct=61.5 + dg, n2_dwell_min=180.0 + dd,
                    target_density_pct=density, is_padding=False, sentinel_tag="OK",
                )
            )
        return records

    def _run_mode(
        self,
        mode_name: str,
        records: Sequence[SinterTelemetryRecord],
        window: WindowSpec,
        policy: SinterPolicyVersion,
        init_state: DensifyModelState,
        sharded: bool = False,
    ) -> ParityModeResult:
        if sharded:
            by_basket = self._feed.partition_by_basket(records, window)
            all_accepted = [rec for diag in by_basket.values() for sl in diag.slices for rec in sl.records]
            stats = self._scaler.fit_stats(all_accepted, policy)
            shard_results = []
            slice_total = 0
            for diag in by_basket.values():
                slice_total += diag.slice_count
                shard_contribs = [
                    c for sl in diag.slices
                    for c in self._step_ctrl.compute_sample_contributions(self._scaler.transform_slice(sl, stats, policy), init_state, policy)
                ]
                shard_results.append(self._reducer.reduce_contributions(shard_contribs, policy, feature_dim=len(init_state.weights)))
            reduced = self._reducer.merge_shard_results(shard_results, policy, feature_dim=len(init_state.weights))
        else:
            diag = self._feed.ingest_and_slice(records, window)
            all_accepted = [rec for sl in diag.slices for rec in sl.records]
            stats = self._scaler.fit_stats(all_accepted, policy)
            contribs = [
                c for sl in diag.slices
                for c in self._step_ctrl.compute_sample_contributions(self._scaler.transform_slice(sl, stats, policy), init_state, policy)
            ]
            reduced = self._reducer.reduce_contributions(contribs, policy, feature_dim=len(init_state.weights))
            slice_total = diag.slice_count

        next_state, step_rep = self._step_ctrl.apply_reduced_step(reduced, init_state, policy)
        return ParityModeResult(mode_name, next_state.weights, next_state.bias, step_rep.mean_loss, reduced.canonical_digest, reduced.tree_depth, slice_total)

    def verify_five_way_parity(
        self,
        records: Sequence[SinterTelemetryRecord],
        base_window: WindowSpec,
        policy: SinterPolicyVersion,
        init_state: DensifyModelState,
        micro_batch_size: int = 16,
    ) -> FiveWayParityReport:
        """Run all 5 topologies and verify strict bit-level parity across updates and digests."""
        n = max(1, len(records))
        shuffled = list(records)
        random.Random(42).shuffle(shuffled)
        ws, we, gl = base_window.window_start_ms, base_window.window_end_ms, base_window.grace_late_ms
        specs = [
            ("single_item", records, WindowSpec(ws, we, gl, 1, False), False),
            ("micro_batch", records, WindowSpec(ws, we, gl, micro_batch_size, True), False),
            ("full_batch", records, WindowSpec(ws, we, gl, n, False), False),
            ("permuted", shuffled, WindowSpec(ws, we, gl, micro_batch_size, True), False),
            ("sharded_vessels", records, WindowSpec(ws, we, gl, max(1, micro_batch_size // 2), True), True),
        ]
        modes = {name: self._run_mode(name, recs, win, policy, init_state, sharded) for name, recs, win, sharded in specs}
        ref = modes["single_item"]
        max_w_diff = max(abs(w1 - w2) for res in modes.values() for w1, w2 in zip(ref.weights, res.weights))
        max_b_diff = max(abs(ref.bias - res.bias) for res in modes.values())
        max_l_diff = max(abs(ref.loss - res.loss) for res in modes.values())
        digest_match = len({res.canonical_digest for res in modes.values()}) == 1
        passed = digest_match and max_w_diff <= 1e-12 and max_b_diff <= 1e-12 and max_l_diff <= 1e-12
        return FiveWayParityReport(passed, max_w_diff, max_b_diff, max_l_diff, digest_match, modes)

    def run_linear_bench(self, items: int = 1500, batch_size: int = 50) -> LinearBenchReport:
        """Benchmark throughput, P95 slice latency, and tracemalloc peak memory."""
        policy = self.default_policy()
        state = self.default_state(policy)
        records = self.build_synthetic_lot(items)
        window = WindowSpec(1_700_000_000_000, 1_700_000_100_000, 5000, max(1, batch_size), True)

        tracemalloc.start()
        t_start = time.perf_counter()
        diag = self._feed.ingest_and_slice(records, window)
        stats = self._scaler.fit_stats([rec for sl in diag.slices for rec in sl.records], policy)
        slice_latencies_ms: list[float] = []
        contribs = []
        for sl in diag.slices:
            s_t0 = time.perf_counter()
            scaled = self._scaler.transform_slice(sl, stats, policy)
            contribs.extend(self._step_ctrl.compute_sample_contributions(scaled, state, policy))
            slice_latencies_ms.append((time.perf_counter() - s_t0) * 1000.0)
        reduced = self._reducer.reduce_contributions(contribs, policy, feature_dim=len(state.weights))
        self._step_ctrl.apply_reduced_step(reduced, state, policy)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        slice_latencies_ms.sort()
        p95_ms = slice_latencies_ms[min(len(slice_latencies_ms) - 1, int(0.95 * len(slice_latencies_ms)))] if slice_latencies_ms else 0.0
        throughput = (items / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        return LinearBenchReport(
            items, batch_size, round(elapsed_ms, 3), round(throughput, 2),
            round(p95_ms, 4), round(peak_bytes / 1024.0, 2), reduced.tree_depth, reduced.canonical_digest,
        )

    def run_fault_replay(self) -> FaultReplayReport:
        """Replay adversarial numeric, masking, window, and WAL concurrency faults."""
        cases: list[FaultReplayCase] = []
        policy = self.default_policy()
        state = self.default_state(policy)
        base_ts = 1_700_000_000_000
        win = WindowSpec(base_ts, base_ts + 20_000, 2_000, 16, True)

        offset_recs = self.build_synthetic_lot(48, base_ts_ms=base_ts, pressure_offset=1e9, dead_thermocouple=True)
        stats = self._scaler.fit_stats(offset_recs, policy)
        finite_ok = all(math.isfinite(m) and math.isfinite(s) for m, s in zip(stats.means, stats.stds))
        cases.append(FaultReplayCase("large_offset_and_dead_thermocouple", finite_ok and stats.dead_channel_mask[1] and not stats.dead_channel_mask[0], f"dead_mask={stats.dead_channel_mask}"))

        parity = self.verify_five_way_parity(offset_recs, win, policy, state, micro_batch_size=11)
        cases.append(FaultReplayCase("five_way_parity_with_offset_and_padding", parity.passed, f"max_w_diff={parity.max_weight_diff:.2e}"))

        pad_only = [SinterTelemetryRecord("PAD:1", "HIP", "PAD-SLOT", base_ts, 0.0, 0.0, 0.0, 0.0, 0.0, True, "PAD") for _ in range(8)]
        pad_diag = self._feed.ingest_and_slice(pad_only, win)
        pad_scaled = self._scaler.transform_slice(pad_diag.slices[0], self._scaler.fit_stats(pad_only, policy), policy)
        pad_red = self._reducer.reduce_contributions(self._step_ctrl.compute_sample_contributions(pad_scaled, state, policy), policy)
        _, pad_step = self._step_ctrl.apply_reduced_step(pad_red, state, policy)
        cases.append(FaultReplayCase("all_padding_zero_gradient_step", pad_step.skipped_zero_batch and pad_step.weights_after == state.weights, f"weight_sum={pad_red.total_weight}"))

        ledger = HipWalLedger(":memory:")
        try:
            p1 = ledger.publish_policy(policy)
            p2 = ledger.publish_policy(self.default_policy("hip-sinter-v2"))
            ledger.commit_checkpoint(CommitRequest("k-v2", "dig-v2", p2.policy_version, p2.revision, state.weights, state.bias, 16, 0.08))
            rb = ledger.rollback_policy(p1.policy_version, ledger.get_active_policy().revision, "replay drift")
            stale_blocked = False
            try:
                ledger.commit_checkpoint(CommitRequest("k-stale", "dig-stale", p2.policy_version, rb.new_revision, state.weights, state.bias, 16, 0.08))
            except (PolicyMismatchError, StaleRevisionError):
                stale_blocked = True
            cases.append(FaultReplayCase("wal_rollback_freezes_superseded", rb.frozen_checkpoints == 1 and stale_blocked, f"frozen={rb.frozen_checkpoints}"))
        finally:
            ledger.close()

        return FaultReplayReport(len(cases), all(c.passed for c in cases), tuple(cases))
