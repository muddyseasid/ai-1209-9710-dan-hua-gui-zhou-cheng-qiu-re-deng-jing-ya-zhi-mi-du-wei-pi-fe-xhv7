"""Unit tests for basket_patch_merge edge-basket borrowing, isolation, and determinism."""

from __future__ import annotations

import random
import unittest

from hip_ball_density.basket_patch_merge import (
    BasketPatchPlanner,
    PatchMergeConfig,
)
from hip_ball_density.porosity_drift_gate import PorosityDriftArbiter
from hip_ball_density.powder_mask_scale import PowderMaskScaler
from hip_ball_density.sinter_batch_feed import (
    HipFeedIngestor,
    SinterTelemetryRecord,
    WindowSpec,
)
from hip_ball_density.ball_parity_bench import BallParityVerifier
from hip_ball_density.densify_step_ctrl import DensifyStepController
from hip_ball_density.vessel_tree_agg import VesselTreeReducer

_WIN = WindowSpec(1_700_000_000_000, 1_700_000_100_000, micro_batch_size=32, pad_to_multiple=False)


def _rec(
    sample_id: str,
    basket_id: str,
    target_density: float = 99.55,
    pressure: float = 165.0,
    temp: float = 1805.0,
    green: float = 61.5,
    dwell: float = 180.0,
    ts: int = 1_700_000_000_000,
) -> SinterTelemetryRecord:
    return SinterTelemetryRecord(
        sample_id=sample_id,
        furnace_run_id="HIP-RUN-PATCH",
        basket_id=basket_id,
        soak_ts_ms=ts,
        pressure_mpa=pressure,
        temp_c=temp,
        green_density_pct=green,
        n2_dwell_min=dwell,
        target_density_pct=target_density,
        is_padding=False,
        sentinel_tag="OK",
    )


def _healthy_basket(prefix: str, basket_id: str, count: int, density: float = 99.55) -> list:
    """Healthy basket with per-sample feature variation so probes are never 'stuck'."""
    return [
        _rec(
            f"{prefix}-{i:02d}", basket_id,
            target_density=density + 0.002 * (i - count / 2),
            pressure=165.0 + 0.3 * i,
            temp=1805.0 + 0.4 * i,
            green=61.5 + 0.05 * i,
            dwell=180.0 + 0.2 * i,
            ts=_WIN.window_start_ms + i * 100,
        )
        for i in range(count)
    ]


def _sparse_edge(prefix: str, basket_id: str, count: int, density: float = 99.52) -> list:
    """Sparse edge basket: few samples but feature distribution inside the healthy envelope."""
    return [
        _rec(
            f"{prefix}-{i:02d}", basket_id,
            target_density=density + 0.002 * i,
            pressure=165.0 + 0.3 * i,
            temp=1805.0 + 0.4 * i,
            green=61.5 + 0.05 * i,
            dwell=180.0 + 0.2 * i,
            ts=_WIN.window_start_ms + 5_000 + i * 100,
        )
        for i in range(count)
    ]


class TestBasketPatchMerge(unittest.TestCase):
    def setUp(self) -> None:
        self.planner = BasketPatchPlanner()
        self.policy = BallParityVerifier.default_policy()
        self.arbiter = PorosityDriftArbiter()
        self.ctrl = DensifyStepController()
        self.reducer = VesselTreeReducer()
        self.scaler = PowderMaskScaler()
        self.ingestor = HipFeedIngestor()
        self.config = PatchMergeConfig(
            min_edge_sample_count=6, max_borrow_ratio=0.5,
            stuck_probe_min_samples=2, furnace_run_id="HIP-RUN-PATCH",
        )

    def _plan(self, records):
        diag = self.ingestor.ingest_and_slice(records, _WIN)
        accepted = [r for sl in diag.slices for r in sl.records]
        stats = self.scaler.fit_stats(accepted, self.policy)
        samples, contribs = [], []
        state = BallParityVerifier.default_state(self.policy)
        for sl in diag.slices:
            scaled = self.scaler.transform_slice(sl, stats, self.policy)
            samples.extend(scaled.samples)
            contribs.extend(self.ctrl.compute_sample_contributions(scaled, state, self.policy))
        reduced = self.reducer.reduce_contributions(contribs, self.policy)
        next_state, step_rep = self.ctrl.apply_reduced_step(reduced, state, self.policy)
        stuck = self.planner.detect_stuck_probe_baskets(accepted, self.config)
        verdict = self.arbiter.evaluate_gate(
            "dig-patch", samples, next_state, step_rep, self.policy, stuck_probe_baskets=stuck
        )
        plan = self.planner.plan_merge(accepted, samples, verdict, self.config)
        return plan, verdict, reduced

    def test_sparse_edge_basket_borrows_and_stabilizes(self) -> None:
        records = (
            _healthy_basket("TOP", "BASKET-TOP", 10, density=99.60)
            + _healthy_basket("MID", "BASKET-MID", 10, density=99.58)
            + _healthy_basket("CORE", "BASKET-CORE", 10, density=99.57)
            + _sparse_edge("EDGE", "BASKET-EDGE", 4, density=99.50)
        )
        plan, verdict, _ = self._plan(records)
        self.assertIn("BASKET-EDGE", plan.edge_baskets)
        edge_decision = next(d for d in plan.decisions if d.edge_basket_id == "BASKET-EDGE")
        self.assertEqual(edge_decision.decision, "PATCHED")
        # cap = floor(4 * 0.5) = 2
        self.assertEqual(edge_decision.cap, 2)
        self.assertEqual(edge_decision.borrowed_count, 2)
        # Stabilized estimate is pulled toward the healthy donor means.
        self.assertGreater(edge_decision.stabilized_mean_density, edge_decision.own_mean_density)
        self.assertTrue(verdict.accepted)

    def test_quarantined_basket_cannot_borrow_or_lend(self) -> None:
        records = (
            _healthy_basket("OK1", "BASKET-OK1", 10)
            + _healthy_basket("OK2", "BASKET-OK2", 10, density=99.54)
            + _healthy_basket("OK3", "BASKET-OK3", 10, density=99.56)
            + _healthy_basket("OK4", "BASKET-OK4", 10, density=99.55)
            # Extreme outlier basket -> quarantined by the drift arbiter.
            + _healthy_basket("BAD", "BASKET-BAD", 8, density=90.00)
            + _sparse_edge("EDGE", "BASKET-EDGE", 3, density=99.52)
        )
        plan, verdict, _ = self._plan(records)
        self.assertIn("BASKET-BAD", verdict.quarantined_baskets)
        self.assertIn("BASKET-BAD", plan.quarantined_baskets)
        self.assertNotIn("BASKET-BAD", plan.eligible_donor_baskets)
        edge_decision = next(d for d in plan.decisions if d.edge_basket_id == "BASKET-EDGE")
        self.assertNotIn("BASKET-BAD", edge_decision.donor_basket_ids)
        # Quarantine is reflected on the plan and the bad basket can never be a donor.
        self.assertNotIn("BASKET-BAD", plan.eligible_donor_baskets)

    def test_stuck_probe_basket_is_isolated(self) -> None:
        records = (
            _healthy_basket("OK1", "BASKET-OK1", 10)
            + _healthy_basket("MID", "BASKET-MID", 10, density=99.54)
            + _healthy_basket("CORE", "BASKET-CORE", 10, density=99.56)
            # Stuck probe: frozen raw channels across all members, normal density otherwise.
            + [
                _rec(f"STUCK-{i:02d}", "BASKET-STUCK", pressure=160.0, temp=1800.0,
                     green=60.0, dwell=175.0, target_density=99.53, ts=_WIN.window_start_ms + i * 100)
                for i in range(4)
            ]
            + _sparse_edge("EDGE", "BASKET-EDGE", 3, density=99.52)
        )
        plan, _, _ = self._plan(records)
        self.assertIn("BASKET-STUCK", plan.stuck_probe_baskets)
        self.assertNotIn("BASKET-STUCK", plan.eligible_donor_baskets)
        stuck_decision = next(d for d in plan.decisions if d.edge_basket_id == "BASKET-STUCK")
        self.assertEqual(stuck_decision.decision, "ISOLATED_STUCK_PROBE")
        edge_decision = next(d for d in plan.decisions if d.edge_basket_id == "BASKET-EDGE")
        self.assertNotIn("BASKET-STUCK", edge_decision.donor_basket_ids)

    def test_plan_is_deterministic_under_shuffle(self) -> None:
        records = (
            _healthy_basket("TOP", "BASKET-TOP", 10, density=99.60)
            + _healthy_basket("MID", "BASKET-MID", 10, density=99.57)
            + _healthy_basket("CORE", "BASKET-CORE", 10, density=99.58)
            + _sparse_edge("EDGE", "BASKET-EDGE", 4, density=99.52)
        )
        plan_a, _, _ = self._plan(records)
        shuffled = list(records)
        random.Random(2026).shuffle(shuffled)
        plan_b, _, _ = self._plan(shuffled)
        self.assertEqual(plan_a.edge_baskets, plan_b.edge_baskets)
        self.assertEqual(plan_a.eligible_donor_baskets, plan_b.eligible_donor_baskets)
        self.assertEqual(
            [d.borrowed_sample_ids for d in plan_a.decisions],
            [d.borrowed_sample_ids for d in plan_b.decisions],
        )
        self.assertEqual(plan_a.merged_mean_density, plan_b.merged_mean_density)

    def test_borrowed_samples_never_double_counted_in_reduction(self) -> None:
        records = (
            _healthy_basket("TOP", "BASKET-TOP", 10)
            + _healthy_basket("MID", "BASKET-MID", 10, density=99.54)
            + _healthy_basket("CORE", "BASKET-CORE", 10, density=99.56)
            + _sparse_edge("EDGE", "BASKET-EDGE", 4, density=99.52)
        )
        plan, _, reduced = self._plan(records)
        borrowed = plan.borrowed_sample_id_set()
        self.assertTrue(borrowed)
        reduced_ids = [leaf.sample_id for leaf in reduced.sorted_leaves]
        # Every physical sample appears exactly once; borrowing does not clone leaves.
        self.assertEqual(len(reduced_ids), len(set(reduced_ids)))
        self.assertEqual(reduced.merged_leaf_count, len(records))
        for sample_id in borrowed:
            self.assertEqual(reduced_ids.count(sample_id), 1)

    def test_borrow_cap_respected_and_zero_cap_handled(self) -> None:
        records = (
            _healthy_basket("TOP", "BASKET-TOP", 10)
            + _healthy_basket("MID", "BASKET-MID", 10, density=99.54)
            + _healthy_basket("CORE", "BASKET-CORE", 10, density=99.56)
            # Single-sample edge basket -> floor(1 * 0.5) = 0 cap.
            + _sparse_edge("EDGE", "BASKET-EDGE", 1, density=99.52)
        )
        plan, _, _ = self._plan(records)
        decision = next(d for d in plan.decisions if d.edge_basket_id == "BASKET-EDGE")
        self.assertEqual(decision.decision, "BORROW_CAP_ZERO")
        self.assertEqual(decision.borrowed_count, 0)

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PatchMergeConfig(min_edge_sample_count=0)
        with self.assertRaises(ValueError):
            PatchMergeConfig(max_borrow_ratio=1.5)
        with self.assertRaises(ValueError):
            PatchMergeConfig(stuck_probe_min_samples=1)


if __name__ == "__main__":
    unittest.main()
