"""HIP sinter batch telemetry ingestion, window gating, and micro-batch slicing."""

from .contracts import (
    FeedDiagnostic,
    MicroBatchSlice,
    SinterTelemetryRecord,
    WindowSpec,
)
from .service import HipFeedIngestor

__all__ = [
    "FeedDiagnostic",
    "HipFeedIngestor",
    "MicroBatchSlice",
    "SinterTelemetryRecord",
    "WindowSpec",
]
