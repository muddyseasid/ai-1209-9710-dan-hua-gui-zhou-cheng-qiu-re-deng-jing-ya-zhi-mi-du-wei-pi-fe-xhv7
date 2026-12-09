"""Densification gradient accumulation, L2 norm clipping, and versioned step decay."""

from .contracts import DensifyModelState, StepUpdateReport
from .service import DensifyStepController

__all__ = [
    "DensifyModelState",
    "DensifyStepController",
    "StepUpdateReport",
]
