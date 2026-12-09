"""Contracts for residual porosity drift gate and sinter basket quarantine."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BasketTelemetryScore:
    """Per-basket residual porosity telemetry and gate disposition."""

    basket_id: str
    sample_count: int
    mean_abs_residual: float
    max_abs_residual: float
    z_score: float
    assigned_weight: float
    disposition: str


@dataclass(frozen=True, slots=True)
class GateVerdict:
    """Final arbitration decision determining checkpoint commit eligibility."""

    batch_digest: str
    policy_version: str
    accepted: bool
    quarantined_baskets: tuple[str, ...]
    downweighted_baskets: tuple[str, ...]
    residual_porosity_drift: float
    parity_delta: float
    reason: str
    basket_scores: tuple[BasketTelemetryScore, ...]
    frozen_by_version_guard: bool = False
