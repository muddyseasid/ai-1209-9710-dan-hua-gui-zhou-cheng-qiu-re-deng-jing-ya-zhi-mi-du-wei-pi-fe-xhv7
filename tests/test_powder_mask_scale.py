"""Unit tests for powder_mask_scale anchor-shifted scaling and sensor guards."""

from __future__ import annotations

import math
import unittest

from hip_ball_density.hip_checkpoint_wal import SinterPolicyVersion
from hip_ball_density.powder_mask_scale import PowderMaskScaler
from hip_ball_density.sinter_batch_feed import (
    HipFeedIngestor,
    SinterTelemetryRecord,
    WindowSpec,
)


def _policy(version: str = "v1") -> SinterPolicyVersion:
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
    )


def _sample(
    sid: str,
    pressure: float,
    temp: float,
    green: float = 61.0,
    dwell: float = 180.0,
    is_padding: bool = False,
    sentinel_tag: str = "OK",
) -> SinterTelemetryRecord:
    return SinterTelemetryRecord(
        sample_id=sid,
        furnace_run_id="HIP-RUN",
        basket_id="BASKET-1",
        soak_ts_ms=15_000,
        pressure_mpa=pressure,
        temp_c=temp,
        green_density_pct=green,
        n2_dwell_min=dwell,
        target_density_pct=99.5,
        is_padding=is_padding,
        sentinel_tag=sentinel_tag,
    )


class TestPowderMaskScale(unittest.TestCase):
    def setUp(self) -> None:
        self.scaler = PowderMaskScaler()
        self.policy = _policy()

    def test_shifted_moments_resist_large_offset_cancellation(self) -> None:
        offset = 1e9
        records = [
            _sample("S1", offset + 1.0, 1800.0, 60.0, 170.0),
            _sample("S2", offset + 2.0, 1802.0, 61.0, 180.0),
            _sample("S3", offset + 3.0, 1804.0, 62.0, 190.0),
        ]
        stats = self.scaler.fit_stats(records, self.policy)
        expected_std = math.sqrt(2.0 / 3.0)
        self.assertAlmostEqual(stats.means[0], offset + 2.0, places=5)
        self.assertAlmostEqual(stats.stds[0], expected_std, places=9)

    def test_dead_thermocouple_zero_variance_uses_scale_floor(self) -> None:
        records = [
            _sample("S1", 160.0, 1805.0, 60.0, 175.0),
            _sample("S2", 170.0, 1805.0, 61.0, 180.0),
            _sample("S3", 180.0, 1805.0, 62.0, 185.0),
        ]
        stats = self.scaler.fit_stats(records, self.policy)
        self.assertTrue(stats.dead_channel_mask[1])
        self.assertFalse(stats.dead_channel_mask[0])
        self.assertEqual(stats.stds[1], self.policy.min_scale_floor)
        scaled = self.scaler.transform_record(records[1], stats, self.policy)
        self.assertEqual(scaled.scaled_features[1], 0.0)
        self.assertTrue(all(math.isfinite(v) for v in scaled.scaled_features))

    def test_padding_slots_excluded_from_stats_and_zeroed(self) -> None:
        valid = [_sample("S1", 160.0, 1800.0), _sample("S2", 180.0, 1820.0)]
        padded = valid + [_sample("PAD:1", 0.0, 0.0, 0.0, 0.0, is_padding=True, sentinel_tag="PAD")]
        stats_clean = self.scaler.fit_stats(valid, self.policy)
        stats_padded = self.scaler.fit_stats(padded, self.policy)
        self.assertEqual(stats_clean.means, stats_padded.means)
        self.assertEqual(stats_clean.stds, stats_padded.stds)
        self.assertEqual(stats_padded.masked_padding_count, 1)
        pad_out = self.scaler.transform_record(padded[-1], stats_padded, self.policy)
        self.assertTrue(pad_out.is_masked)
        self.assertEqual(pad_out.active_weight, 0.0)
        self.assertEqual(pad_out.scaled_features, (0.0, 0.0, 0.0, 0.0))

    def test_missing_sentinel_and_non_finite_isolated(self) -> None:
        ingestor = HipFeedIngestor()
        win = WindowSpec(14_000, 16_000, micro_batch_size=4, pad_to_multiple=False)
        diag = ingestor.ingest_and_slice(
            [
                _sample("S1", 160.0, 1800.0),
                _sample("S2", 180.0, 1820.0),
                _sample("S3", -999.0, 1810.0),
                _sample("S4", 170.0, math.inf),
            ],
            win,
        )
        all_recs = diag.slices[0].records
        stats = self.scaler.fit_stats(all_recs, self.policy)
        self.assertEqual(stats.valid_sample_count, 2)
        self.assertEqual(stats.isolated_sentinel_count, 2)
        batch = self.scaler.transform_slice(diag.slices[0], stats, self.policy)
        self.assertEqual(batch.valid_count, 2)
        self.assertEqual(batch.masked_count, 2)

    def test_all_masked_records_return_safe_zero_stats(self) -> None:
        pads = [_sample("PAD:1", 0.0, 0.0, 0.0, 0.0, is_padding=True, sentinel_tag="PAD")]
        stats = self.scaler.fit_stats(pads, self.policy)
        self.assertEqual(stats.valid_sample_count, 0)
        self.assertTrue(all(stats.dead_channel_mask))

    def test_policy_version_mismatch_rejected(self) -> None:
        stats = self.scaler.fit_stats([_sample("S1", 160.0, 1800.0)], _policy("v1"))
        with self.assertRaises(ValueError):
            self.scaler.transform_record(_sample("S1", 160.0, 1800.0), stats, _policy("v2"))


if __name__ == "__main__":
    unittest.main()
