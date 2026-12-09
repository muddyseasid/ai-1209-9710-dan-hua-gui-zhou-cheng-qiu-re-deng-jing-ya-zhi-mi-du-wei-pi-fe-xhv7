"""Deterministic merge-sort binary tree gradient reduction across vessel shards."""

from .contracts import GradientContribution, ShardReduceResult, TreeNodeAggregate
from .service import VesselTreeReducer

__all__ = [
    "GradientContribution",
    "ShardReduceResult",
    "TreeNodeAggregate",
    "VesselTreeReducer",
]
