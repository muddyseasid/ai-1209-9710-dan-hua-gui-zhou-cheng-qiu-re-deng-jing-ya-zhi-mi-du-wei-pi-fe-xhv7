"""Unit tests for porosity_drift_gate basket quarantine and version gating."""

from __future__ import annotations

import unittest

from hip_ball_density.densify_step_ctrl import DensifyModelState, StepUpdateReport
from hip_ball_density.hip_checkpoint_wal import SinterPolicyVersion
from hip_ball_density.porosity_drift_gate import PorosityDriftArbiter
from hip_ball_density.powder_mask_scale import ScaledBallSample


def _policy(version: str = "v1", status: str = "ACTIVE") -> SinterPolicyVersion:
    return SinterPolicyVersion(
        policy_version=version,
        revision=1,
        min_scale_floor=1e-6,
        l2_reg=0.001,
        clip_norm=5.0,
        base_lr=0.08,
        lr_decay=0.02,
        porosity_drift_limit=0.35,
        quarantine_z_limit=4.5,
        downweight_z_limit=2.2,
        status=status,
    )


def _scaled(sid: str, basket: str, target_density: float, version: str = "v1") -> ScaledBallSample:
    return ScaledBallSample(
        sample_id=sid,
        basket_id=basket,
        soak_ts_ms=15_000,
        scaled_features=(0.0, 0.0, 0.0, 0.0),
        target_density_pct=target_density,
        active_weight=1.0,
        is_masked=False,
        mask_reason="OK",
        policy_version=version,
    )


def _step_report(version: str = "v1") -> StepUpdateReport:
    return StepUpdateReport(
        policy_version=version,
        prev_step=0,
        next_step=1,
        effective_lr=0.08,
        raw_grad_norm=0.2,
        clipped_grad_norm=0.2,
        was_clipped=False,
        mean_loss=0.01,
        active_weight=10.0,
        weights_after=(0.1, 0.1, 0.1, 0.1),
        bias_after=99.5,
        skipped_zero_batch=False,
    )


class TestPorosityDriftGate(unittest.TestCase):
    def setUp(self) -> None:
        self.arbiter = PorosityDriftArbiter()
        self.policy = _policy()
        self.state = DensifyModelState((0.1, 0.1, 0.1, 0.1), 99.5, 1, "v1", 1, False)

    def test_healthy_baskets_accepted(self) -> None:
        samples = [
            _scaled("A1", "BASKET-1", 99.52),
            _scaled("B1", "BASKET-2", 99.48),
            _scaled("C1", "BASKET-3", 99.55),
        ]
        verdict = self.arbiter.evaluate_gate("dig-ok", samples, self.state, _step_report(), self.policy)
        self.assertTrue(verdict.accepted)
        self.assertEqual(verdict.quarantined_baskets, ())
        self.assertEqual(verdict.downweighted_baskets, ())

    def test_outlier_basket_quarantined_while_long_tail_downweighted(self) -> None:
        samples = [
            _scaled("A1", "BASKET-1", 99.51),
            _scaled("B1", "BASKET-2", 99.50),
            _scaled("C1", "BASKET-3", 99.52),
            _scaled("D1", "BASKET-4", 99.49),
            _scaled("LT", "BASKET-TAIL", 99.32),
            _scaled("OUT", "BASKET-BAD", 93.00),
        ]
        verdict = self.arbiter.evaluate_gate("dig-mixed", samples, self.state, _step_report(), self.policy)
        self.assertTrue(verdict.accepted)
        self.assertIn("BASKET-BAD", verdict.quarantined_baskets)
        self.assertIn("BASKET-TAIL", verdict.downweighted_baskets)
        dispositions = {s.basket_id: s.disposition for s in verdict.basket_scores}
        self.assertEqual(dispositions["BASKET-BAD"], "QUARANTINED_OUTLIER")
        self.assertEqual(dispositions["BASKET-TAIL"], "DOWNWEIGHTED_LONG_TAIL")

    def test_all_baskets_drifted_rejects_batch(self) -> None:
        samples = [
            _scaled("A1", "BASKET-1", 96.0),
            _scaled("B1", "BASKET-2", 96.1),
        ]
        verdict = self.arbiter.evaluate_gate("dig-all-bad", samples, self.state, _step_report(), self.policy)
        self.assertFalse(verdict.accepted)
        self.assertEqual(set(verdict.quarantined_baskets), {"BASKET-1", "BASKET-2"})

    def test_stale_or_frozen_version_blocks_gate_commit(self) -> None:
        frozen_state = DensifyModelState((0.1, 0.1, 0.1, 0.1), 99.5, 1, "v1", 1, True)
        samples = [_scaled("A1", "BASKET-1", 99.5)]
        verdict = self.arbiter.evaluate_gate("dig-frozen", samples, frozen_state, _step_report(), self.policy)
        self.assertFalse(verdict.accepted)
        self.assertTrue(verdict.frozen_by_version_guard)

    def test_mismatched_active_policy_blocks_gate_commit(self) -> None:
        samples = [_scaled("A1", "BASKET-1", 99.5)]
        verdict = self.arbiter.evaluate_gate("dig-ver", samples, self.state, _step_report("v1"), _policy("v2"))
        self.assertFalse(verdict.accepted)
        self.assertTrue(verdict.frozen_by_version_guard)

    def test_parity_delta_breach_blocks_gate_commit(self) -> None:
        samples = [_scaled("A1", "BASKET-1", 99.5)]
        verdict = self.arbiter.evaluate_gate(
            "dig-par", samples, self.state, _step_report(), self.policy, parity_delta=1e-4
        )
        self.assertFalse(verdict.accepted)
        self.assertFalse(verdict.frozen_by_version_guard)

    def test_stuck_probe_basket_isolated_with_zero_weight(self) -> None:
        samples = [
            _scaled("A1", "BASKET-1", 99.51),
            _scaled("B1", "BASKET-2", 99.50),
            _scaled("C1", "BASKET-3", 99.52),
            _scaled("S1", "BASKET-STUCK", 99.53),
            _scaled("S2", "BASKET-STUCK", 99.51),
        ]
        verdict = self.arbiter.evaluate_gate(
            "dig-stuck", samples, self.state, _step_report(), self.policy,
            stuck_probe_baskets=frozenset({"BASKET-STUCK"}),
        )
        self.assertIn("BASKET-STUCK", verdict.quarantined_baskets)
        stuck_score = next(s for s in verdict.basket_scores if s.basket_id == "BASKET-STUCK")
        self.assertEqual(stuck_score.disposition, "STUCK_PROBE_ISOLATED")
        self.assertEqual(stuck_score.assigned_weight, 0.0)
        # Healthy baskets keep their normal accepted disposition.
        healthy = {s.basket_id: s.disposition for s in verdict.basket_scores if s.basket_id != "BASKET-STUCK"}
        self.assertTrue(all(d == "ACCEPTED" for d in healthy.values()))


if __name__ == "__main__":
    unittest.main()
