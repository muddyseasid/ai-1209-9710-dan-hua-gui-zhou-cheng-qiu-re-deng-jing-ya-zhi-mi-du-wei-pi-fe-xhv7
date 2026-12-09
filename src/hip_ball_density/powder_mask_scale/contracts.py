"""Contracts for masked powder/HIP feature scaling and dead-thermocouple guards."""

from __future__ import annotations

from dataclasses import dataclass


FEATURE_NAMES: tuple[str, ...] = (
    "pressure_mpa",
    "temp_c",
    "green_density_pct",
    "n2_dwell_min",
)


@dataclass(frozen=True, slots=True)
class FeatureScaleStats:
    """Shift-anchored scaling statistics bound to a specific sinter policy version."""

    policy_version: str
    feature_names: tuple[str, ...]
    anchors: tuple[float, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    dead_channel_mask: tuple[bool, ...]
    valid_sample_count: int
    masked_padding_count: int
    isolated_sentinel_count: int


@dataclass(frozen=True, slots=True)
class ScaledBallSample:
    """Scaled sample with explicit active weight (0.0 for padding or sentinel records)."""

    sample_id: str
    basket_id: str
    soak_ts_ms: int
    scaled_features: tuple[float, ...]
    target_density_pct: float
    active_weight: float
    is_masked: bool
    mask_reason: str
    policy_version: str


@dataclass(frozen=True, slots=True)
class ScaledMicroBatch:
    """Micro-batch of scaled bearing ball telemetry bound to policy version and stats."""

    slice_idx: int
    samples: tuple[ScaledBallSample, ...]
    stats_snapshot: FeatureScaleStats
    policy_version: str
    valid_count: int
    masked_count: int
