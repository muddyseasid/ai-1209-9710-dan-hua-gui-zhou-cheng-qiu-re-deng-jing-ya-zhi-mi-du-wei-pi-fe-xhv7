"""Contracts for deterministic merge-sort binary tree aggregation across vessel shards."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GradientContribution:
    """Unnormalized per-sample gradient contribution ready for canonical reduction."""

    sample_id: str
    basket_id: str
    soak_ts_ms: int
    grad_w: tuple[float, ...]
    grad_b: float
    sq_loss: float
    active_weight: float
    policy_version: str

    def canonical_key(self) -> tuple[str, int, str]:
        """Deterministic sort key invariant to batch slicing, permutation, and sharding."""
        return (self.sample_id, self.soak_ts_ms, self.basket_id)


@dataclass(frozen=True, slots=True)
class TreeNodeAggregate:
    """Balanced binary tree reduction node carrying error compensation across levels."""

    min_key: tuple[str, int, str]
    max_key: tuple[str, int, str]
    grad_w_sum: tuple[float, ...]
    grad_w_comp: tuple[float, ...]
    grad_b_sum: float
    grad_b_comp: float
    loss_sum: float
    loss_comp: float
    weight_sum: float
    leaf_count: int
    tree_depth: int


@dataclass(frozen=True, slots=True)
class ShardReduceResult:
    """Deterministic reduction result across one or more sinter vessel basket shards."""

    policy_version: str
    feature_dim: int
    total_weight: float
    grad_w_sum: tuple[float, ...]
    grad_b_sum: float
    loss_sum: float
    canonical_digest: str
    tree_depth: int
    shard_count: int
    merged_leaf_count: int
    sorted_leaves: tuple[GradientContribution, ...]
