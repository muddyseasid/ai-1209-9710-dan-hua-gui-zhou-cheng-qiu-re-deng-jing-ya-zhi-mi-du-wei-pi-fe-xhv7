"""Contracts for 5-way numerical parity checks, O(N) linear benchmark, and fault replay."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParityModeResult:
    """Numerical output captured from one execution topology mode."""

    mode_name: str
    weights: tuple[float, ...]
    bias: float
    loss: float
    canonical_digest: str
    tree_depth: int
    slice_count: int


@dataclass(frozen=True, slots=True)
class FiveWayParityReport:
    """Comparison across single_item, micro_batch, full_batch, permuted, and sharded_vessels."""

    passed: bool
    max_weight_diff: float
    max_bias_diff: float
    max_loss_diff: float
    digest_match: bool
    modes: dict[str, ParityModeResult]


@dataclass(frozen=True, slots=True)
class LinearBenchReport:
    """Throughput, per-slice P95 latency, and tracemalloc peak memory report."""

    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_slice_ms: float
    peak_memory_kb: float
    tree_depth: int
    canonical_digest: str


@dataclass(frozen=True, slots=True)
class FaultReplayCase:
    """Outcome of a single adversarial fault replay scenario."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class FaultReplayReport:
    """Aggregate report over all deterministic fault replay scenarios."""

    scenarios_run: int
    all_passed: bool
    cases: tuple[FaultReplayCase, ...]
