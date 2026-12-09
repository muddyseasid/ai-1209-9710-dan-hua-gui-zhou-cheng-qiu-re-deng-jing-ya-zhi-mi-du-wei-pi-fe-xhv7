"""Merge-sort canonical ordering and compensated binary tree reduction."""

from __future__ import annotations

import hashlib
import struct
from typing import Iterable, Sequence

from hip_ball_density.hip_checkpoint_wal.contracts import PolicyMismatchError, SinterPolicyVersion

from .contracts import GradientContribution, ShardReduceResult, TreeNodeAggregate


def _neumaier_combine(s1: float, c1: float, s2: float, c2: float) -> tuple[float, float]:
    """Combine two compensated sums while preserving low-order bits across tree levels."""
    total = s1 + s2
    delta = (s1 - total) + s2 if abs(s1) >= abs(s2) else (s2 - total) + s1
    return total, c1 + c2 + delta


def _merge_two_sorted(
    left: list[GradientContribution],
    right: list[GradientContribution],
) -> list[GradientContribution]:
    """Merge two canonically sorted contribution sequences."""
    merged: list[GradientContribution] = []
    i = j = 0
    len_l, len_r = len(left), len(right)
    while i < len_l and j < len_r:
        if left[i].canonical_key() <= right[j].canonical_key():
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    if i < len_l:
        merged.extend(left[i:])
    if j < len_r:
        merged.extend(right[j:])
    return merged


def _merge_sort_contributions(items: list[GradientContribution]) -> list[GradientContribution]:
    """Iterative bottom-up merge sort avoiding deep recursion limits on large batches."""
    n = len(items)
    if n <= 1:
        return list(items)
    work = list(items)
    width = 1
    while width < n:
        next_work: list[GradientContribution] = []
        for start in range(0, n, 2 * width):
            left = work[start : start + width]
            right = work[start + width : start + 2 * width]
            next_work.extend(_merge_two_sorted(left, right) if right else left)
        work = next_work
        width *= 2
    return work


class VesselTreeReducer:
    """Reduces per-sample gradient contributions identically across batchings and shards."""

    def _build_leaf_node(self, item: GradientContribution) -> TreeNodeAggregate:
        w = item.active_weight
        key = item.canonical_key()
        zeros = (0.0,) * len(item.grad_w)
        return TreeNodeAggregate(
            min_key=key,
            max_key=key,
            grad_w_sum=tuple(g * w for g in item.grad_w),
            grad_w_comp=zeros,
            grad_b_sum=item.grad_b * w,
            grad_b_comp=0.0,
            loss_sum=item.sq_loss * w,
            loss_comp=0.0,
            weight_sum=w,
            leaf_count=1,
            tree_depth=1,
        )

    def _combine_nodes(self, left: TreeNodeAggregate, right: TreeNodeAggregate) -> TreeNodeAggregate:
        gw_sums: list[float] = []
        gw_comps: list[float] = []
        for s1, c1, s2, c2 in zip(left.grad_w_sum, left.grad_w_comp, right.grad_w_sum, right.grad_w_comp):
            s_out, c_out = _neumaier_combine(s1, c1, s2, c2)
            gw_sums.append(s_out)
            gw_comps.append(c_out)
        gb_s, gb_c = _neumaier_combine(left.grad_b_sum, left.grad_b_comp, right.grad_b_sum, right.grad_b_comp)
        ls_s, ls_c = _neumaier_combine(left.loss_sum, left.loss_comp, right.loss_sum, right.loss_comp)
        wt_s, wt_c = _neumaier_combine(left.weight_sum, 0.0, right.weight_sum, 0.0)
        return TreeNodeAggregate(
            min_key=left.min_key,
            max_key=right.max_key,
            grad_w_sum=tuple(gw_sums),
            grad_w_comp=tuple(gw_comps),
            grad_b_sum=gb_s,
            grad_b_comp=gb_c,
            loss_sum=ls_s,
            loss_comp=ls_c,
            weight_sum=wt_s + wt_c,
            leaf_count=left.leaf_count + right.leaf_count,
            tree_depth=max(left.tree_depth, right.tree_depth) + 1,
        )

    def _reduce_binary_tree(self, sorted_items: Sequence[GradientContribution]) -> TreeNodeAggregate:
        """Bottom-up balanced binary tree reduction over canonically sorted leaves."""
        level = [self._build_leaf_node(item) for item in sorted_items]
        while len(level) > 1:
            next_level: list[TreeNodeAggregate] = []
            for idx in range(0, len(level), 2):
                if idx + 1 < len(level):
                    next_level.append(self._combine_nodes(level[idx], level[idx + 1]))
                else:
                    next_level.append(level[idx])
            level = next_level
        return level[0]

    @staticmethod
    def _compute_digest(
        policy_version: str,
        grad_w_sum: tuple[float, ...],
        grad_b_sum: float,
        loss_sum: float,
        total_weight: float,
        leaf_count: int,
    ) -> str:
        hasher = hashlib.sha256()
        hasher.update(policy_version.encode("utf-8"))
        for val in (*grad_w_sum, grad_b_sum, loss_sum, total_weight):
            hasher.update(struct.pack("!d", val))
        hasher.update(struct.pack("!Q", leaf_count))
        return hasher.hexdigest()[:16]

    def _finalize_result(
        self,
        sorted_items: Sequence[GradientContribution],
        policy_version: str,
        feature_dim: int,
        shard_count: int,
    ) -> ShardReduceResult:
        if not sorted_items:
            zeros = (0.0,) * feature_dim
            digest = self._compute_digest(policy_version, zeros, 0.0, 0.0, 0.0, 0)
            return ShardReduceResult(
                policy_version=policy_version,
                feature_dim=feature_dim,
                total_weight=0.0,
                grad_w_sum=zeros,
                grad_b_sum=0.0,
                loss_sum=0.0,
                canonical_digest=digest,
                tree_depth=0,
                shard_count=shard_count,
                merged_leaf_count=0,
                sorted_leaves=(),
            )
        root = self._reduce_binary_tree(sorted_items)
        final_gw = tuple(s + c for s, c in zip(root.grad_w_sum, root.grad_w_comp))
        final_gb = root.grad_b_sum + root.grad_b_comp
        final_loss = root.loss_sum + root.loss_comp
        digest = self._compute_digest(policy_version, final_gw, final_gb, final_loss, root.weight_sum, root.leaf_count)
        return ShardReduceResult(
            policy_version=policy_version,
            feature_dim=feature_dim,
            total_weight=root.weight_sum,
            grad_w_sum=final_gw,
            grad_b_sum=final_gb,
            loss_sum=final_loss,
            canonical_digest=digest,
            tree_depth=root.tree_depth,
            shard_count=shard_count,
            merged_leaf_count=root.leaf_count,
            sorted_leaves=tuple(sorted_items),
        )

    def reduce_contributions(
        self,
        contributions: Iterable[GradientContribution],
        policy: SinterPolicyVersion,
        feature_dim: int = 4,
        shard_count: int = 1,
    ) -> ShardReduceResult:
        """Filter masked slots, merge-sort by canonical key, and reduce via binary tree."""
        active_items: list[GradientContribution] = []
        dim = feature_dim
        for item in contributions:
            if item.policy_version != policy.policy_version:
                raise PolicyMismatchError(
                    f"contribution policy {item.policy_version!r} mismatches active {policy.policy_version!r}"
                )
            if item.active_weight > 0.0:
                dim = len(item.grad_w)
                active_items.append(item)
        sorted_items = _merge_sort_contributions(active_items)
        return self._finalize_result(sorted_items, policy.policy_version, dim, shard_count)

    def merge_shard_results(
        self,
        shard_results: Sequence[ShardReduceResult],
        policy: SinterPolicyVersion,
        feature_dim: int = 4,
    ) -> ShardReduceResult:
        """Merge pre-sorted vessel shard reductions via binary merge tree into global canonical order."""
        non_empty_lists: list[list[GradientContribution]] = []
        dim = feature_dim
        for sr in shard_results:
            if sr.policy_version != policy.policy_version:
                raise PolicyMismatchError(
                    f"shard policy {sr.policy_version!r} mismatches active {policy.policy_version!r}"
                )
            if sr.sorted_leaves:
                dim = sr.feature_dim
                non_empty_lists.append(list(sr.sorted_leaves))

        if not non_empty_lists:
            return self._finalize_result((), policy.policy_version, dim, len(shard_results))

        work = non_empty_lists
        while len(work) > 1:
            next_work: list[list[GradientContribution]] = []
            for idx in range(0, len(work), 2):
                if idx + 1 < len(work):
                    next_work.append(_merge_two_sorted(work[idx], work[idx + 1]))
                else:
                    next_work.append(work[idx])
            work = next_work
        return self._finalize_result(work[0], policy.policy_version, dim, len(shard_results))
