"""Contracts for densification model state, gradient clipping, and step updates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DensifyModelState:
    """Immutable densification regression state bound to a sinter policy version."""

    weights: tuple[float, ...]
    bias: float
    step_index: int
    policy_version: str
    revision: int
    frozen: bool = False

    def predict(self, scaled_features: tuple[float, ...]) -> float:
        """Evaluate predicted sintered relative density percentage."""
        total = self.bias
        for w_val, x_val in zip(self.weights, scaled_features):
            total += w_val * x_val
        return total


@dataclass(frozen=True, slots=True)
class StepUpdateReport:
    """Diagnostic record emitted for a single densification gradient step."""

    policy_version: str
    prev_step: int
    next_step: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    mean_loss: float
    active_weight: float
    weights_after: tuple[float, ...]
    bias_after: float
    skipped_zero_batch: bool
