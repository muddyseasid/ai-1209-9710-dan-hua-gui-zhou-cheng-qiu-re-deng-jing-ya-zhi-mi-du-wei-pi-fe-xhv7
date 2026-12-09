"""Ingestion, strict time-window gating, and micro-batch padding logic."""

from __future__ import annotations

import math
from typing import Iterable

from .contracts import (
    DEFAULT_MISSING_SENTINELS,
    FeedDiagnostic,
    MicroBatchSlice,
    SinterTelemetryRecord,
    WindowSpec,
)


class HipFeedIngestor:
    """Validates HIP furnace ball telemetry and slices it into micro-batches."""

    def __init__(self, missing_sentinels: tuple[float, ...] = DEFAULT_MISSING_SENTINELS) -> None:
        self._sentinels = frozenset(missing_sentinels)

    def classify_record(self, record: SinterTelemetryRecord) -> SinterTelemetryRecord:
        """Normalize quality tags for padding slots, sentinels, and non-finite readings."""
        if record.is_padding or record.sample_id.startswith("PAD:") or record.sentinel_tag == "PAD":
            return SinterTelemetryRecord(
                sample_id=record.sample_id,
                furnace_run_id=record.furnace_run_id,
                basket_id=record.basket_id,
                soak_ts_ms=record.soak_ts_ms,
                pressure_mpa=0.0,
                temp_c=0.0,
                green_density_pct=0.0,
                n2_dwell_min=0.0,
                target_density_pct=0.0,
                is_padding=True,
                sentinel_tag="PAD",
            )
        values = (*record.feature_tuple(), record.target_density_pct)
        if any(not math.isfinite(val) for val in values):
            return SinterTelemetryRecord(
                sample_id=record.sample_id,
                furnace_run_id=record.furnace_run_id,
                basket_id=record.basket_id,
                soak_ts_ms=record.soak_ts_ms,
                pressure_mpa=record.pressure_mpa,
                temp_c=record.temp_c,
                green_density_pct=record.green_density_pct,
                n2_dwell_min=record.n2_dwell_min,
                target_density_pct=record.target_density_pct,
                is_padding=False,
                sentinel_tag="NON_FINITE",
            )
        if any(val in self._sentinels for val in values):
            return SinterTelemetryRecord(
                sample_id=record.sample_id,
                furnace_run_id=record.furnace_run_id,
                basket_id=record.basket_id,
                soak_ts_ms=record.soak_ts_ms,
                pressure_mpa=record.pressure_mpa,
                temp_c=record.temp_c,
                green_density_pct=record.green_density_pct,
                n2_dwell_min=record.n2_dwell_min,
                target_density_pct=record.target_density_pct,
                is_padding=False,
                sentinel_tag="MISSING",
            )
        return SinterTelemetryRecord(
            sample_id=record.sample_id,
            furnace_run_id=record.furnace_run_id,
            basket_id=record.basket_id,
            soak_ts_ms=record.soak_ts_ms,
            pressure_mpa=record.pressure_mpa,
            temp_c=record.temp_c,
            green_density_pct=record.green_density_pct,
            n2_dwell_min=record.n2_dwell_min,
            target_density_pct=record.target_density_pct,
            is_padding=False,
            sentinel_tag="OK",
        )

    def ingest_and_slice(
        self,
        records: Iterable[SinterTelemetryRecord],
        window: WindowSpec,
    ) -> FeedDiagnostic:
        """Gate records against [window_start_ms - grace_late_ms, window_end_ms] and slice."""
        raw_list = list(records)
        lower_bound = window.window_start_ms - window.grace_late_ms
        upper_bound = window.window_end_ms

        accepted: list[SinterTelemetryRecord] = []
        rejected_future = 0
        rejected_expired = 0

        for item in raw_list:
            if item.soak_ts_ms > upper_bound:
                rejected_future += 1
                continue
            if item.soak_ts_ms < lower_bound:
                rejected_expired += 1
                continue
            accepted.append(self.classify_record(item))

        if window.pad_to_multiple and accepted:
            rem = len(accepted) % window.micro_batch_size
            if rem != 0:
                pad_needed = window.micro_batch_size - rem
                for idx in range(pad_needed):
                    accepted.append(
                        SinterTelemetryRecord(
                            sample_id=f"PAD:{window.window_end_ms}:{idx:04d}",
                            furnace_run_id=accepted[-1].furnace_run_id,
                            basket_id="PAD-SLOT",
                            soak_ts_ms=window.window_end_ms,
                            pressure_mpa=0.0,
                            temp_c=0.0,
                            green_density_pct=0.0,
                            n2_dwell_min=0.0,
                            target_density_pct=0.0,
                            is_padding=True,
                            sentinel_tag="PAD",
                        )
                    )

        slices: list[MicroBatchSlice] = []
        step = window.micro_batch_size
        for s_idx, offset in enumerate(range(0, len(accepted), step)):
            chunk = tuple(accepted[offset : offset + step])
            pad_cnt = sum(1 for r in chunk if r.is_padding)
            sent_cnt = sum(1 for r in chunk if not r.is_padding and r.sentinel_tag != "OK")
            val_cnt = len(chunk) - pad_cnt - sent_cnt
            slices.append(
                MicroBatchSlice(
                    slice_idx=s_idx,
                    records=chunk,
                    valid_count=val_cnt,
                    padding_count=pad_cnt,
                    sentinel_count=sent_cnt,
                    window_start_ms=window.window_start_ms,
                    window_end_ms=window.window_end_ms,
                )
            )

        valid_total = sum(s.valid_count for s in slices)
        pad_total = sum(s.padding_count for s in slices)
        sent_total = sum(s.sentinel_count for s in slices)
        baskets = tuple(sorted({r.basket_id for r in accepted if not r.is_padding}))

        return FeedDiagnostic(
            total_received=len(raw_list),
            accepted_records=len(accepted),
            valid_records=valid_total,
            padding_records=pad_total,
            sentinel_records=sent_total,
            rejected_future_count=rejected_future,
            rejected_expired_count=rejected_expired,
            slice_count=len(slices),
            unique_baskets=baskets,
            slices=tuple(slices),
        )

    def partition_by_basket(
        self,
        records: Iterable[SinterTelemetryRecord],
        window: WindowSpec,
    ) -> dict[str, FeedDiagnostic]:
        """Group gated records by vessel sinter basket and slice each shard independently."""
        by_basket: dict[str, list[SinterTelemetryRecord]] = {}
        for item in records:
            by_basket.setdefault(item.basket_id, []).append(item)
        return {
            basket_id: self.ingest_and_slice(items, window)
            for basket_id, items in sorted(by_basket.items())
        }
