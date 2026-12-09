"""Data contracts for silicon nitride HIP furnace telemetry ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


DEFAULT_MISSING_SENTINELS: tuple[float, ...] = (-999.0, -9999.0, 999999.0)


@dataclass(frozen=True, slots=True)
class SinterTelemetryRecord:
    """Single silicon nitride bearing ball HIP telemetry measurement."""

    sample_id: str
    furnace_run_id: str
    basket_id: str
    soak_ts_ms: int
    pressure_mpa: float
    temp_c: float
    green_density_pct: float
    n2_dwell_min: float
    target_density_pct: float
    is_padding: bool = False
    sentinel_tag: str = "OK"

    def feature_tuple(self) -> tuple[float, float, float, float]:
        """Return the four numeric process features in canonical order."""
        return (
            self.pressure_mpa,
            self.temp_c,
            self.green_density_pct,
            self.n2_dwell_min,
        )

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> "SinterTelemetryRecord":
        """Build a telemetry record from a JSON-compatible dictionary."""
        return cls(
            sample_id=str(payload["sample_id"]),
            furnace_run_id=str(payload.get("furnace_run_id", "HIP-RUN-DEFAULT")),
            basket_id=str(payload.get("basket_id", "BASKET-MAIN")),
            soak_ts_ms=int(payload["soak_ts_ms"]),
            pressure_mpa=float(payload["pressure_mpa"]),
            temp_c=float(payload["temp_c"]),
            green_density_pct=float(payload["green_density_pct"]),
            n2_dwell_min=float(payload["n2_dwell_min"]),
            target_density_pct=float(payload["target_density_pct"]),
            is_padding=bool(payload.get("is_padding", False)),
            sentinel_tag=str(payload.get("sentinel_tag", "OK")),
        )


@dataclass(frozen=True, slots=True)
class WindowSpec:
    """Sinter soak time window and micro-batch slicing parameters."""

    window_start_ms: int
    window_end_ms: int
    grace_late_ms: int = 5000
    micro_batch_size: int = 32
    pad_to_multiple: bool = True

    def __post_init__(self) -> None:
        if self.window_end_ms < self.window_start_ms:
            raise ValueError("window_end_ms must be >= window_start_ms")
        if self.grace_late_ms < 0:
            raise ValueError("grace_late_ms must be >= 0")
        if self.micro_batch_size < 1:
            raise ValueError("micro_batch_size must be >= 1")


@dataclass(frozen=True, slots=True)
class MicroBatchSlice:
    """A single micro-batch slice emitted by the feed ingestor."""

    slice_idx: int
    records: tuple[SinterTelemetryRecord, ...]
    valid_count: int
    padding_count: int
    sentinel_count: int
    window_start_ms: int
    window_end_ms: int


@dataclass(frozen=True, slots=True)
class FeedDiagnostic:
    """Summary of ingestion, window boundary rejections, and padding counts."""

    total_received: int
    accepted_records: int
    valid_records: int
    padding_records: int
    sentinel_records: int
    rejected_future_count: int
    rejected_expired_count: int
    slice_count: int
    unique_baskets: tuple[str, ...]
    slices: tuple[MicroBatchSlice, ...]
