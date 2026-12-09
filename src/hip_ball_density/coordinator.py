"""Top-level coordinator wiring HIP ingestion, scaling, tree reduction, gate, and WAL ledger."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

from hip_ball_density.ball_parity_bench import BallParityVerifier
from hip_ball_density.basket_patch_merge import (
    BasketMergePlan,
    BasketPatchPlanner,
    PatchMergeConfig,
)
from hip_ball_density.densify_step_ctrl import DensifyModelState, DensifyStepController
from hip_ball_density.hip_checkpoint_wal import (
    BasketWarningRecord,
    CommitRequest,
    HipWalLedger,
    PolicyMismatchError,
    SinterPolicyVersion,
)
from hip_ball_density.porosity_drift_gate import PorosityDriftArbiter
from hip_ball_density.powder_mask_scale import PowderMaskScaler
from hip_ball_density.sinter_batch_feed import HipFeedIngestor, SinterTelemetryRecord, WindowSpec
from hip_ball_density.vessel_tree_agg import VesselTreeReducer


def load_defaults_config(config_path: Optional[Path] = None) -> dict[str, Any]:
    """Load default sinter policy and window configuration from config/defaults.json."""
    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if not config_path.is_file():
        return {
            "default_policy": {
                "policy_version": "hip-sinter-v1", "min_scale_floor": 1e-6, "l2_reg": 0.001,
                "clip_norm": 5.0, "base_lr": 0.08, "lr_decay": 0.02,
                "porosity_drift_limit": 0.35, "quarantine_z_limit": 4.5, "downweight_z_limit": 2.2,
            },
            "window_defaults": {"micro_batch_size": 32, "grace_late_ms": 5000, "pad_to_multiple": True},
            "patch_merge": {"min_edge_sample_count": 6, "max_borrow_ratio": 0.5, "stuck_probe_min_samples": 2},
            "missing_sentinels": [-999.0, -9999.0, 999999.0],
        }
    return json.loads(config_path.read_text(encoding="utf-8"))


class HipDensityCoordinator:
    """Coordinates end-to-end HIP sintering batch evaluation and policy version lifecycle."""

    def __init__(self, db_path: Optional[str] = None, config_path: Optional[Path] = None) -> None:
        cfg = load_defaults_config(config_path)
        self._cfg = cfg
        resolved_db = db_path or os.environ.get("HIP_DB_PATH") or ":memory:"
        if resolved_db != ":memory:":
            Path(resolved_db).parent.mkdir(parents=True, exist_ok=True)

        sentinels = tuple(float(v) for v in cfg.get("missing_sentinels", [-999.0, -9999.0, 999999.0]))
        self._feed = HipFeedIngestor(missing_sentinels=sentinels)
        self._scaler = PowderMaskScaler()
        self._reducer = VesselTreeReducer()
        self._step_ctrl = DensifyStepController()
        self._arbiter = PorosityDriftArbiter()
        self._verifier = BallParityVerifier()
        self._patch_planner = BasketPatchPlanner()
        patch_cfg = cfg.get("patch_merge", {})
        self._patch_config_defaults = PatchMergeConfig(
            min_edge_sample_count=int(patch_cfg.get("min_edge_sample_count", 6)),
            max_borrow_ratio=float(patch_cfg.get("max_borrow_ratio", 0.5)),
            stuck_probe_min_samples=int(patch_cfg.get("stuck_probe_min_samples", 2)),
        )
        self._ledger = HipWalLedger(resolved_db)

        pol_cfg = cfg["default_policy"]
        init_policy = SinterPolicyVersion(
            policy_version=str(pol_cfg["policy_version"]), revision=1,
            min_scale_floor=float(pol_cfg["min_scale_floor"]), l2_reg=float(pol_cfg["l2_reg"]),
            clip_norm=float(pol_cfg["clip_norm"]), base_lr=float(pol_cfg["base_lr"]),
            lr_decay=float(pol_cfg["lr_decay"]), porosity_drift_limit=float(pol_cfg["porosity_drift_limit"]),
            quarantine_z_limit=float(pol_cfg["quarantine_z_limit"]), downweight_z_limit=float(pol_cfg["downweight_z_limit"]),
            status="ACTIVE", created_at_ms=1_700_000_000_000,
        )
        try:
            active = self._ledger.get_active_policy()
        except PolicyMismatchError:
            active = self._ledger.publish_policy(init_policy)

        latest_ckpt = self._ledger.latest_committed_checkpoint(active.policy_version)
        if latest_ckpt is not None:
            self._model_state = DensifyModelState(latest_ckpt.weights, latest_ckpt.bias, 1, active.policy_version, active.revision, False)
        else:
            self._model_state = self._verifier.default_state(active)
        self._last_verdicts: list[dict[str, Any]] = []

    def close(self) -> None:
        """Close the WAL ledger database connection."""
        self._ledger.close()

    def get_state_snapshot(self) -> dict[str, Any]:
        """Return current active policy, revision, model parameters, and checkpoints."""
        active = self._ledger.get_active_policy()
        checkpoints = self._ledger.list_checkpoints()
        return {
            "policy_version": active.policy_version,
            "revision": active.revision,
            "policy_status": active.status,
            "weights": list(self._model_state.weights),
            "bias": self._model_state.bias,
            "step_index": self._model_state.step_index,
            "model_frozen": self._model_state.frozen,
            "committed_checkpoints": sum(1 for c in checkpoints if c.state == "COMMITTED"),
            "frozen_checkpoints": sum(1 for c in checkpoints if c.state == "FROZEN"),
        }

    def publish_new_policy(self, policy: SinterPolicyVersion) -> SinterPolicyVersion:
        """Publish a new sinter policy version and realign active model state."""
        active = self._ledger.publish_policy(policy)
        self._model_state = DensifyModelState(
            self._model_state.weights, self._model_state.bias, self._model_state.step_index,
            active.policy_version, active.revision, False,
        )
        return active

    @staticmethod
    def _build_batch_digest(records: list[SinterTelemetryRecord], policy_version: str) -> str:
        hasher = hashlib.sha256()
        hasher.update(policy_version.encode("utf-8"))
        for rec in sorted(records, key=lambda r: (r.sample_id, r.soak_ts_ms, r.basket_id)):
            hasher.update(
                f"{rec.sample_id}|{rec.basket_id}|{rec.soak_ts_ms}|{rec.pressure_mpa:.6f}|"
                f"{rec.temp_c:.6f}|{rec.green_density_pct:.6f}|{rec.n2_dwell_min:.6f}|"
                f"{rec.target_density_pct:.6f}|{int(rec.is_padding)}".encode("utf-8")
            )
        return hasher.hexdigest()[:20]

    def _build_patch_config(self, furnace_run_id: str) -> PatchMergeConfig:
        """Return the system-adjudicated patch-merge rules bound to one furnace run."""
        return replace(self._patch_config_defaults, furnace_run_id=furnace_run_id)

    @staticmethod
    def _build_basket_warnings(
        merge_plan: "BasketMergePlan",
        batch_digest: str,
        revision: int,
        created_at_ms: int,
    ) -> tuple[BasketWarningRecord, ...]:
        """Translate isolation and patch decisions into warning-ledger rows."""
        warnings: list[BasketWarningRecord] = []
        for basket_id in merge_plan.quarantined_baskets:
            warnings.append(
                BasketWarningRecord(
                    warning_id=0, furnace_run_id=merge_plan.furnace_run_id, batch_digest=batch_digest,
                    policy_version=merge_plan.policy_version, revision=revision, basket_id=basket_id,
                    warning_type="BASKET_QUARANTINED", severity="HIGH",
                    detail="abnormal residual-porosity outlier basket isolated; excluded from patch donors",
                    created_at_ms=created_at_ms,
                )
            )
        for basket_id in merge_plan.stuck_probe_baskets:
            warnings.append(
                BasketWarningRecord(
                    warning_id=0, furnace_run_id=merge_plan.furnace_run_id, batch_digest=batch_digest,
                    policy_version=merge_plan.policy_version, revision=revision, basket_id=basket_id,
                    warning_type="PROBE_STUCK", severity="HIGH",
                    detail="frozen probe channel detected; basket isolated and barred from borrowing/lending",
                    created_at_ms=created_at_ms,
                )
            )
        for decision in merge_plan.decisions:
            if decision.decision == "PATCHED":
                warnings.append(
                    BasketWarningRecord(
                        warning_id=0, furnace_run_id=merge_plan.furnace_run_id, batch_digest=batch_digest,
                        policy_version=merge_plan.policy_version, revision=revision,
                        basket_id=decision.edge_basket_id,
                        warning_type="EDGE_PATCH_BORROW", severity="MEDIUM",
                        detail=(
                            f"sparse edge basket borrowed {decision.borrowed_count} samples from "
                            f"{list(decision.donor_basket_ids)}; borrowed samples excluded from gradient reduction"
                        ),
                        created_at_ms=created_at_ms,
                    )
                )
            elif decision.decision in {"NO_ELIGIBLE_DONOR", "BORROW_CAP_ZERO"}:
                warnings.append(
                    BasketWarningRecord(
                        warning_id=0, furnace_run_id=merge_plan.furnace_run_id, batch_digest=batch_digest,
                        policy_version=merge_plan.policy_version, revision=revision,
                        basket_id=decision.edge_basket_id,
                        warning_type="EDGE_PATCH_UNSUPPORTED", severity="MEDIUM",
                        detail=decision.reason,
                        created_at_ms=created_at_ms,
                    )
                )
        return tuple(warnings)

    @staticmethod
    def _summarize_merge_plan(merge_plan: "BasketMergePlan") -> dict[str, Any]:
        return {
            "furnace_run_id": merge_plan.furnace_run_id,
            "total_baskets": merge_plan.total_baskets,
            "edge_baskets": list(merge_plan.edge_baskets),
            "quarantined_baskets": list(merge_plan.quarantined_baskets),
            "stuck_probe_baskets": list(merge_plan.stuck_probe_baskets),
            "eligible_donor_baskets": list(merge_plan.eligible_donor_baskets),
            "merged_mean_density": round(merge_plan.merged_mean_density, 6),
            "unpatched_mean_density": round(merge_plan.unpatched_mean_density, 6),
            "decisions": [
                {
                    "edge_basket_id": d.edge_basket_id,
                    "own_sample_count": d.own_sample_count,
                    "own_mean_density": round(d.own_mean_density, 6),
                    "stabilized_mean_density": round(d.stabilized_mean_density, 6),
                    "donor_basket_ids": list(d.donor_basket_ids),
                    "borrowed_sample_ids": list(d.borrowed_sample_ids),
                    "borrowed_count": d.borrowed_count,
                    "borrow_cap": d.cap,
                    "decision": d.decision,
                    "reason": d.reason,
                }
                for d in merge_plan.decisions
            ],
        }

    def process_batch_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Ingest, scale, tree-reduce, step, gate, and commit a HIP sintering batch."""
        raw_records = payload.get("records")
        if not isinstance(raw_records, list) or not raw_records:
            raise ValueError("records must be a non-empty list")

        records = [SinterTelemetryRecord.from_mapping(item) for item in raw_records]
        win_cfg, win_defaults = payload.get("window") or {}, self._cfg["window_defaults"]
        ts_values = [r.soak_ts_ms for r in records]
        window = WindowSpec(
            window_start_ms=int(win_cfg.get("window_start_ms", min(ts_values))),
            window_end_ms=int(win_cfg.get("window_end_ms", max(ts_values))),
            grace_late_ms=int(win_cfg.get("grace_late_ms", win_defaults["grace_late_ms"])),
            micro_batch_size=int(win_cfg.get("micro_batch_size", win_defaults["micro_batch_size"])),
            pad_to_multiple=bool(win_cfg.get("pad_to_multiple", win_defaults["pad_to_multiple"])),
        )

        active = self._ledger.get_active_policy()
        req_policy = str(payload.get("policy_version", active.policy_version))
        expected_rev = int(payload.get("expected_revision", active.revision))
        idempotency_key = str(payload.get("idempotency_key") or f"auto-{len(records)}-{window.window_end_ms}")
        if req_policy != active.policy_version:
            raise PolicyMismatchError(f"requested policy_version {req_policy!r} != active {active.policy_version!r}")

        feed_diag = self._feed.ingest_and_slice(records, window)
        accepted_recs = [rec for sl in feed_diag.slices for rec in sl.records]
        batch_digest = str(payload.get("batch_digest") or self._build_batch_digest(accepted_recs, active.policy_version))
        stats = self._scaler.fit_stats(accepted_recs, active)
        working_state = DensifyModelState(
            self._model_state.weights, self._model_state.bias, self._model_state.step_index,
            active.policy_version, active.revision, self._model_state.frozen,
        )
        scaled_samples, contribs = [], []
        for sl in feed_diag.slices:
            scaled_slice = self._scaler.transform_slice(sl, stats, active)
            scaled_samples.extend(scaled_slice.samples)
            contribs.extend(self._step_ctrl.compute_sample_contributions(scaled_slice, working_state, active))

        furnace_run_id = next(
            (r.furnace_run_id for r in accepted_recs if not r.is_padding),
            records[0].furnace_run_id,
        )
        patch_config = self._build_patch_config(furnace_run_id)
        stuck_baskets = self._patch_planner.detect_stuck_probe_baskets(accepted_recs, patch_config)

        reduced = self._reducer.reduce_contributions(contribs, active, feature_dim=len(working_state.weights))
        next_state, step_rep = self._step_ctrl.apply_reduced_step(reduced, working_state, active)
        verdict = self._arbiter.evaluate_gate(
            batch_digest, scaled_samples, next_state, step_rep, active,
            parity_delta=0.0, stuck_probe_baskets=stuck_baskets,
        )
        merge_plan = self._patch_planner.plan_merge(
            raw_records=accepted_recs,
            scaled_samples=scaled_samples,
            verdict=verdict,
            config=patch_config,
        )
        self._assert_borrowed_samples_not_double_counted(reduced, merge_plan)

        verdict_summary = {
            "batch_digest": verdict.batch_digest, "accepted": verdict.accepted,
            "quarantined_baskets": list(verdict.quarantined_baskets),
            "downweighted_baskets": list(verdict.downweighted_baskets),
            "residual_porosity_drift": round(verdict.residual_porosity_drift, 6), "reason": verdict.reason,
        }
        patch_summary = self._summarize_merge_plan(merge_plan)
        self._last_verdicts.append(verdict_summary)
        feed_summary = {
            "valid_records": feed_diag.valid_records, "padding_records": feed_diag.padding_records,
            "rejected_future": feed_diag.rejected_future_count, "rejected_expired": feed_diag.rejected_expired_count,
        }
        if not verdict.accepted:
            rejection_warnings = self._build_basket_warnings(
                merge_plan, batch_digest, active.revision, int(time.time() * 1000)
            )
            warnings_written = self._ledger.record_basket_warnings(
                rejection_warnings, batch_digest, active.policy_version, active.revision
            )
            return {
                "status": "QUARANTINED_OR_REJECTED", "policy_version": active.policy_version,
                "revision": active.revision, "feed": feed_summary, "verdict": verdict_summary,
                "patch_merge": patch_summary, "warnings_written": warnings_written,
            }

        basket_warnings = self._build_basket_warnings(
            merge_plan, batch_digest, active.revision, int(time.time() * 1000)
        )
        commit_out = self._ledger.commit_checkpoint(
            CommitRequest(
                idempotency_key, batch_digest, active.policy_version, expected_rev,
                next_state.weights, next_state.bias, feed_diag.valid_records,
                verdict.residual_porosity_drift, verdict.quarantined_baskets,
                basket_warnings=basket_warnings,
            )
        )
        if commit_out.status == "COMMITTED":
            self._model_state = DensifyModelState(
                next_state.weights, next_state.bias, next_state.step_index,
                commit_out.policy_version, commit_out.revision, False,
            )
        return {
            "status": commit_out.status, "checkpoint_id": commit_out.checkpoint_id,
            "policy_version": commit_out.policy_version, "revision": commit_out.revision,
            "batch_digest": commit_out.batch_digest, "canonical_digest": reduced.canonical_digest,
            "dead_channel_mask": list(stats.dead_channel_mask), "feed": feed_summary,
            "patch_merge": patch_summary,
            "warnings_written": len(basket_warnings) if commit_out.status == "COMMITTED" else 0,
            "step": {
                "effective_lr": step_rep.effective_lr, "raw_grad_norm": round(step_rep.raw_grad_norm, 6),
                "clipped_grad_norm": round(step_rep.clipped_grad_norm, 6), "was_clipped": step_rep.was_clipped,
                "mean_loss": round(step_rep.mean_loss, 6),
            },
            "verdict": verdict_summary,
        }

    @staticmethod
    def _assert_borrowed_samples_not_double_counted(
        reduced: "ShardReduceResult",
        merge_plan: BasketMergePlan,
    ) -> None:
        """Defensive guard: borrowed samples must not appear as extra gradient leaves."""
        borrowed_ids = merge_plan.borrowed_sample_id_set()
        if not borrowed_ids:
            return
        # Each borrowed id still maps to its single original leaf (the donor sample); the
        # planner never clones records, so the reduced leaf count must not exceed the
        # distinct active sample count.  A duplicated leaf would inflate this set.
        reduced_ids = [leaf.sample_id for leaf in reduced.sorted_leaves if leaf.sample_id in borrowed_ids]
        if len(reduced_ids) != len(set(reduced_ids)):
            raise RuntimeError(
                "patch-merge double-count guard tripped: borrowed sample duplicated in gradient reduction"
            )

    def rollback_or_retract(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Roll back policy version or retract a late batch, freezing stale checkpoints."""
        reason = str(payload.get("reason", "operator action"))
        retract_digest = payload.get("retract_batch_digest")
        if retract_digest:
            out = self._ledger.retract_late_batch(str(retract_digest), reason=reason)
        else:
            active = self._ledger.get_active_policy()
            out = self._ledger.rollback_policy(
                str(payload["target_policy_version"]), int(payload.get("expected_revision", active.revision)), reason=reason
            )

        latest = self._ledger.latest_committed_checkpoint(out.active_policy_version)
        if latest is not None:
            self._model_state = DensifyModelState(
                latest.weights, latest.bias, self._model_state.step_index,
                out.active_policy_version, out.new_revision, False,
            )
        else:
            frozen = self._step_ctrl.freeze_for_rollback(self._model_state)
            self._model_state = DensifyModelState(
                frozen.weights, frozen.bias, frozen.step_index,
                out.active_policy_version, out.new_revision, False,
            )
        return {
            "status": "ROLLED_BACK", "active_policy_version": out.active_policy_version,
            "new_revision": out.new_revision, "frozen_checkpoints": out.frozen_checkpoints,
            "retracted_batches": out.retracted_batches, "reason": out.reason,
        }

    def get_audit_snapshot(self, limit: int = 50) -> dict[str, Any]:
        """Return WAL checkpoints, recent audit events, gate verdicts, and basket warnings."""
        return {
            "checkpoints": [
                {
                    "checkpoint_id": c.checkpoint_id, "batch_digest": c.batch_digest,
                    "policy_version": c.policy_version, "revision": c.revision,
                    "sample_count": c.sample_count, "residual_porosity": c.residual_porosity,
                    "state": c.state, "idempotency_key": c.idempotency_key,
                }
                for c in self._ledger.list_checkpoints()
            ],
            "audit_events": [
                {
                    "event_id": e.event_id, "event_type": e.event_type, "policy_version": e.policy_version,
                    "revision": e.revision, "batch_digest": e.batch_digest, "detail": e.detail,
                }
                for e in self._ledger.list_audit_events(limit=limit)
            ],
            "basket_warnings": [
                {
                    "warning_id": w.warning_id, "furnace_run_id": w.furnace_run_id,
                    "batch_digest": w.batch_digest, "policy_version": w.policy_version,
                    "revision": w.revision, "basket_id": w.basket_id,
                    "warning_type": w.warning_type, "severity": w.severity,
                    "detail": w.detail, "created_at_ms": w.created_at_ms,
                }
                for w in self._ledger.list_basket_warnings(limit=limit)
            ],
            "recent_verdicts": self._last_verdicts[-limit:],
        }

    def get_warning_ledger(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return persisted basket isolation / stuck-probe / patch-borrow alerts."""
        return [
            {
                "warning_id": w.warning_id, "furnace_run_id": w.furnace_run_id,
                "batch_digest": w.batch_digest, "policy_version": w.policy_version,
                "revision": w.revision, "basket_id": w.basket_id,
                "warning_type": w.warning_type, "severity": w.severity,
                "detail": w.detail, "created_at_ms": w.created_at_ms,
            }
            for w in self._ledger.list_basket_warnings(limit=limit)
        ]

    def run_demo_diagnostic(self) -> dict[str, Any]:
        """Execute end-to-end HIP demo and five-way parity verification."""
        active = self._ledger.get_active_policy()
        base_ts = 1_700_000_000_000
        lot = self._verifier.build_synthetic_lot(64, base_ts_ms=base_ts, seed=9710)
        window = WindowSpec(base_ts, base_ts + 20_000, grace_late_ms=2_000, micro_batch_size=16, pad_to_multiple=True)
        parity = self._verifier.verify_five_way_parity(lot, window, active, self._model_state, micro_batch_size=16)
        batch_resp = self.process_batch_payload(
            {
                "policy_version": active.policy_version, "expected_revision": active.revision,
                "idempotency_key": "demo-hip-lot-001",
                "window": {"window_start_ms": base_ts, "window_end_ms": base_ts + 20_000, "grace_late_ms": 2_000, "micro_batch_size": 16, "pad_to_multiple": True},
                "records": [
                    {
                        "sample_id": r.sample_id, "furnace_run_id": r.furnace_run_id, "basket_id": r.basket_id,
                        "soak_ts_ms": r.soak_ts_ms, "pressure_mpa": r.pressure_mpa, "temp_c": r.temp_c,
                        "green_density_pct": r.green_density_pct, "n2_dwell_min": r.n2_dwell_min,
                        "target_density_pct": r.target_density_pct,
                    }
                    for r in lot
                ],
            }
        )
        return {
            "demo_batch": batch_resp,
            "five_way_parity": {
                "passed": parity.passed, "max_weight_diff": parity.max_weight_diff,
                "max_bias_diff": parity.max_bias_diff, "digest_match": parity.digest_match,
                "modes": list(parity.modes.keys()),
            },
            "state": self.get_state_snapshot(),
        }
