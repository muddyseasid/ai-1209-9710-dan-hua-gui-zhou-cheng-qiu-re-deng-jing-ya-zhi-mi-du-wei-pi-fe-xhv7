"""Unit tests for sinter_batch_feed ingestion, window gating, and micro-batch slicing."""

from __future__ import annotations

import math
import unittest

from hip_ball_density.sinter_batch_feed import (
    HipFeedIngestor,
    SinterTelemetryRecord,
    WindowSpec,
)


def _rec(
    sample_id: str,
    soak_ts_ms: int,
    basket_id: str = "BASKET-A",
    pressure_mpa: float = 165.0,
    temp_c: float = 1800.0,
    is_padding: bool = False,
) -> SinterTelemetryRecord:
    return SinterTelemetryRecord(
        sample_id=sample_id,
        furnace_run_id="HIP-RUN-01",
        basket_id=basket_id,
        soak_ts_ms=soak_ts_ms,
        pressure_mpa=pressure_mpa,
        temp_c=temp_c,
        green_density_pct=61.0,
        n2_dwell_min=180.0,
        target_density_pct=99.6,
        is_padding=is_padding,
    )


class TestSinterBatchFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = HipFeedIngestor()

    def test_future_window_leakage_is_blocked(self) -> None:
        win = WindowSpec(window_start_ms=10_000, window_end_ms=20_000, grace_late_ms=1_000, micro_batch_size=4, pad_to_multiple=False)
        records = [_rec("S1", 15_000), _rec("S2", 20_000), _rec("FUTURE", 20_001)]
        diag = self.ingestor.ingest_and_slice(records, win)
        self.assertEqual(diag.valid_records, 2)
        self.assertEqual(diag.rejected_future_count, 1)
        self.assertEqual(diag.rejected_expired_count, 0)

    def test_expired_late_sample_rejected(self) -> None:
        win = WindowSpec(window_start_ms=10_000, window_end_ms=20_000, grace_late_ms=2_000, micro_batch_size=4, pad_to_multiple=False)
        records = [_rec("EARLY-OK", 8_000), _rec("EXPIRED", 7_999), _rec("IN-WIN", 12_000)]
        diag = self.ingestor.ingest_and_slice(records, win)
        self.assertEqual(diag.valid_records, 2)
        self.assertEqual(diag.rejected_expired_count, 1)

    def test_micro_batch_padding_fills_partial_tail(self) -> None:
        win = WindowSpec(window_start_ms=10_000, window_end_ms=20_000, micro_batch_size=4, pad_to_multiple=True)
        records = [_rec(f"S{i}", 11_000 + i) for i in range(5)]
        diag = self.ingestor.ingest_and_slice(records, win)
        self.assertEqual(diag.slice_count, 2)
        self.assertEqual(diag.valid_records, 5)
        self.assertEqual(diag.padding_records, 3)
        self.assertTrue(all(r.is_padding and r.sentinel_tag == "PAD" for r in diag.slices[1].records[1:]))

    def test_missing_sentinel_and_non_finite_tagged(self) -> None:
        win = WindowSpec(window_start_ms=10_000, window_end_ms=20_000, micro_batch_size=4, pad_to_multiple=False)
        bad_nan = _rec("S-NAN", 12_000, temp_c=math.nan)
        bad_sent = _rec("S-MISS", 12_100, pressure_mpa=-999.0)
        ok_rec = _rec("S-OK", 12_200)
        diag = self.ingestor.ingest_and_slice([bad_nan, bad_sent, ok_rec], win)
        self.assertEqual(diag.valid_records, 1)
        self.assertEqual(diag.sentinel_records, 2)
        tags = {r.sample_id: r.sentinel_tag for r in diag.slices[0].records}
        self.assertEqual(tags["S-NAN"], "NON_FINITE")
        self.assertEqual(tags["S-MISS"], "MISSING")

    def test_partition_by_basket_isolates_shards(self) -> None:
        win = WindowSpec(window_start_ms=10_000, window_end_ms=20_000, micro_batch_size=2, pad_to_multiple=True)
        records = [
            _rec("A1", 11_000, basket_id="BASKET-TOP"),
            _rec("B1", 11_100, basket_id="BASKET-BOT"),
            _rec("A2", 11_200, basket_id="BASKET-TOP"),
        ]
        shards = self.ingestor.partition_by_basket(records, win)
        self.assertEqual(set(shards.keys()), {"BASKET-BOT", "BASKET-TOP"})
        self.assertEqual(shards["BASKET-TOP"].valid_records, 2)
        self.assertEqual(shards["BASKET-BOT"].padding_records, 1)

    def test_invalid_window_spec_raises(self) -> None:
        with self.assertRaises(ValueError):
            WindowSpec(window_start_ms=200, window_end_ms=100)
        with self.assertRaises(ValueError):
            WindowSpec(window_start_ms=100, window_end_ms=200, micro_batch_size=0)


if __name__ == "__main__":
    unittest.main()
