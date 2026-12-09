"""Unit tests for densify_step_ctrl gradient accumulation, clipping, and version decay."""

from __future__ import annotations

import math
import unittest

from hip_ball_density.densify_step_ctrl import DensifyModelState, DensifyStepController
from hip_ball_density.hip_checkpoint_wal import PolicyMismatchError, SinterPolicyVersion
from hip_ball_density.powder_mask_scale import PowderMaskScaler
from hip_ball_density.sinter_batch_feed import (
    HipFeedIngestor,
    SinterTelemetryRecord,
    WindowSpec,
)
from hip_ball_density.vessel_tree_agg import VesselTreeReducer


def _policy(version: str = "v1", clip_norm: float = 5.0) -> SinterPolicyVersion:
    return SinterPolicyVersion(
        policy_version=version,
        revision=1,
        min_scale_floor=1e-6,
        l2_reg=0.001,
        clip_norm=clip_norm,
        base_lr=0.1,
        lr_decay=0.1,
        porosity_drift_limit=0.35,
        quarantine_z_limit=4.5,
        downweight_z_limit=2.2,
    )


def _records(n: int) -> list[SinterTelemetryRecord]:
    return [
        SinterTelemetryRecord(
            sample_id=f"S-{i:03d}",
            furnace_run_id="HIP-1",
            basket_id="BASKET-A",
            soak_ts_ms=10_000 + i * 10,
            pressure_mpa=160.0 + i * 2.0,
            temp_c=1800.0 + i * 1.5,
            green_density_pct=60.5 + i * 0.2,
            n2_dwell_min=175.0 + i * 1.0,
            target_density_pct=99.3 + 0.05 * i,
        )
        for i in range(n)
    ]


class TestDensifyStepCtrl(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = HipFeedIngestor()
        self.scaler = PowderMaskScaler()
        self.reducer = VesselTreeReducer()
        self.ctrl = DensifyStepController()
        self.policy = _policy()
        self.state = DensifyModelState((0.1, 0.1, 0.1, 0.1), 99.0, 0, "v1", 1, False)

    def test_micro_batch_matches_full_batch_gradient_update(self) -> None:
        recs = _records(10)
        stats = self.scaler.fit_stats(recs, self.policy)

        full_diag = self.feed.ingest_and_slice(recs, WindowSpec(9_000, 12_000, micro_batch_size=10, pad_to_multiple=False))
        full_scaled = self.scaler.transform_slice(full_diag.slices[0], stats, self.policy)
        full_red = self.reducer.reduce_contributions(
            self.ctrl.compute_sample_contributions(full_scaled, self.state, self.policy),
            self.policy,
        )
        s_full, _ = self.ctrl.apply_reduced_step(full_red, self.state, self.policy)

        micro_diag = self.feed.ingest_and_slice(recs, WindowSpec(9_000, 12_000, micro_batch_size=3, pad_to_multiple=True))
        micro_contribs = []
        for sl in micro_diag.slices:
            sc = self.scaler.transform_slice(sl, stats, self.policy)
            micro_contribs.extend(self.ctrl.compute_sample_contributions(sc, self.state, self.policy))
        micro_red = self.reducer.reduce_contributions(micro_contribs, self.policy)
        s_micro, _ = self.ctrl.apply_reduced_step(micro_red, self.state, self.policy)

        self.assertEqual(s_full.weights, s_micro.weights)
        self.assertEqual(s_full.bias, s_micro.bias)

    def test_all_padding_batch_produces_zero_update(self) -> None:
        pads = [
            SinterTelemetryRecord("PAD:0", "HIP-1", "PAD-SLOT", 10_000, 0.0, 0.0, 0.0, 0.0, 0.0, True, "PAD")
            for _ in range(4)
        ]
        diag = self.feed.ingest_and_slice(pads, WindowSpec(9_000, 12_000, micro_batch_size=4, pad_to_multiple=False))
        stats = self.scaler.fit_stats(pads, self.policy)
        sc = self.scaler.transform_slice(diag.slices[0], stats, self.policy)
        red = self.reducer.reduce_contributions(
            self.ctrl.compute_sample_contributions(sc, self.state, self.policy),
            self.policy,
        )
        next_s, rep = self.ctrl.apply_reduced_step(red, self.state, self.policy)
        self.assertTrue(rep.skipped_zero_batch)
        self.assertEqual(next_s.weights, self.state.weights)
        self.assertEqual(next_s.step_index, self.state.step_index)

    def test_l2_norm_clipping_caps_gradient_magnitude(self) -> None:
        tight_policy = _policy(clip_norm=0.25)
        recs = _records(4)
        stats = self.scaler.fit_stats(recs, tight_policy)
        diag = self.feed.ingest_and_slice(recs, WindowSpec(9_000, 12_000, micro_batch_size=4))
        sc = self.scaler.transform_slice(diag.slices[0], stats, tight_policy)
        red = self.reducer.reduce_contributions(
            self.ctrl.compute_sample_contributions(sc, self.state, tight_policy),
            tight_policy,
        )
        _, rep = self.ctrl.apply_reduced_step(red, self.state, tight_policy)
        self.assertTrue(rep.was_clipped)
        self.assertGreater(rep.raw_grad_norm, 0.25)
        self.assertAlmostEqual(rep.clipped_grad_norm, 0.25, places=9)

    def test_versioned_learning_rate_decay_schedule(self) -> None:
        lr0 = self.ctrl.effective_learning_rate(0, self.policy)
        lr10 = self.ctrl.effective_learning_rate(10, self.policy)
        self.assertAlmostEqual(lr0, 0.1, places=9)
        self.assertAlmostEqual(lr10, 0.05, places=9)

    def test_frozen_model_state_blocks_gradient_step(self) -> None:
        frozen = self.ctrl.freeze_for_rollback(self.state)
        self.assertTrue(frozen.frozen)
        empty_red = self.reducer.reduce_contributions([], self.policy)
        with self.assertRaises(PolicyMismatchError):
            self.ctrl.apply_reduced_step(empty_red, frozen, self.policy)

    def test_stale_policy_version_blocks_contribution_compute(self) -> None:
        recs = _records(2)
        stats = self.scaler.fit_stats(recs, self.policy)
        diag = self.feed.ingest_and_slice(recs, WindowSpec(9_000, 12_000, micro_batch_size=2))
        sc = self.scaler.transform_slice(diag.slices[0], stats, self.policy)
        with self.assertRaises(PolicyMismatchError):
            self.ctrl.compute_sample_contributions(sc, self.state, _policy("v2"))


if __name__ == "__main__":
    unittest.main()
