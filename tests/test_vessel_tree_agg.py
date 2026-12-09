"""Unit tests for vessel_tree_agg deterministic merge-sort binary tree reduction."""

from __future__ import annotations

import random
import unittest

from hip_ball_density.hip_checkpoint_wal import PolicyMismatchError, SinterPolicyVersion
from hip_ball_density.vessel_tree_agg import GradientContribution, VesselTreeReducer


def _policy(version: str = "v1") -> SinterPolicyVersion:
    return SinterPolicyVersion(
        policy_version=version,
        revision=1,
        min_scale_floor=1e-6,
        l2_reg=0.001,
        clip_norm=5.0,
        base_lr=0.08,
        lr_decay=0.02,
        porosity_drift_limit=0.35,
        quarantine_z_limit=4.5,
        downweight_z_limit=2.2,
    )


def _contrib(
    idx: int,
    basket_id: str = "BASKET-A",
    gw: tuple[float, ...] = (0.1, -0.2, 0.3, -0.4),
    gb: float = 0.05,
    loss: float = 0.25,
    weight: float = 1.0,
    version: str = "v1",
) -> GradientContribution:
    return GradientContribution(
        sample_id=f"BALL-{idx:04d}",
        basket_id=basket_id,
        soak_ts_ms=10_000 + idx,
        grad_w=gw,
        grad_b=gb,
        sq_loss=loss,
        active_weight=weight,
        policy_version=version,
    )


class TestVesselTreeAgg(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = VesselTreeReducer()
        self.policy = _policy()

    def test_permutation_invariance_yields_identical_digest(self) -> None:
        items = [
            _contrib(i, gw=(0.13 * (i + 1), -0.07 * i, 0.001 * i, 0.42), gb=0.03 * i, loss=0.02 * i)
            for i in range(37)
        ]
        shuffled = list(items)
        random.Random(7).shuffle(shuffled)
        r_orig = self.reducer.reduce_contributions(items, self.policy)
        r_perm = self.reducer.reduce_contributions(shuffled, self.policy)
        self.assertEqual(r_orig.canonical_digest, r_perm.canonical_digest)
        self.assertEqual(r_orig.grad_w_sum, r_perm.grad_w_sum)
        self.assertEqual(r_orig.grad_b_sum, r_perm.grad_b_sum)

    def test_shard_split_and_merge_matches_monolithic_reduction(self) -> None:
        baskets = ("BASKET-TOP", "BASKET-MID", "BASKET-BOT")
        items = [
            _contrib(i, basket_id=baskets[i % 3], gw=(0.25 + i * 1e-3, -0.1, 0.05, 0.3))
            for i in range(45)
        ]
        mono = self.reducer.reduce_contributions(items, self.policy)
        shards = [
            self.reducer.reduce_contributions([c for c in items if c.basket_id == b], self.policy)
            for b in baskets
        ]
        merged = self.reducer.merge_shard_results(shards, self.policy)
        self.assertEqual(mono.canonical_digest, merged.canonical_digest)
        self.assertEqual(mono.grad_w_sum, merged.grad_w_sum)
        self.assertEqual(mono.tree_depth, merged.tree_depth)
        self.assertEqual(merged.shard_count, 3)

    def test_compensated_addition_preserves_small_residuals_with_large_terms(self) -> None:
        items = [
            _contrib(0, gw=(1e16, 0.0, 0.0, 0.0), gb=1e16),
            _contrib(1, gw=(0.5, 0.0, 0.0, 0.0), gb=0.5),
            _contrib(2, gw=(-1e16, 0.0, 0.0, 0.0), gb=-1e16),
            _contrib(3, gw=(0.25, 0.0, 0.0, 0.0), gb=0.25),
        ]
        res = self.reducer.reduce_contributions(items, self.policy)
        self.assertAlmostEqual(res.grad_w_sum[0], 0.75, places=9)
        self.assertAlmostEqual(res.grad_b_sum, 0.75, places=9)

    def test_zero_weight_padding_contributions_filtered_out(self) -> None:
        items = [
            _contrib(1, gw=(1.0, 2.0, 3.0, 4.0), weight=1.0),
            _contrib(2, gw=(999.0, 999.0, 999.0, 999.0), weight=0.0),
        ]
        res = self.reducer.reduce_contributions(items, self.policy)
        self.assertEqual(res.merged_leaf_count, 1)
        self.assertEqual(res.total_weight, 1.0)
        self.assertEqual(res.grad_w_sum, (1.0, 2.0, 3.0, 4.0))

    def test_empty_or_all_masked_returns_zero_depth(self) -> None:
        res = self.reducer.reduce_contributions([], self.policy, feature_dim=4)
        self.assertEqual(res.total_weight, 0.0)
        self.assertEqual(res.tree_depth, 0)
        self.assertEqual(res.grad_w_sum, (0.0, 0.0, 0.0, 0.0))

    def test_mixed_policy_version_raises_mismatch(self) -> None:
        items = [_contrib(1, version="v1"), _contrib(2, version="v2")]
        with self.assertRaises(PolicyMismatchError):
            self.reducer.reduce_contributions(items, self.policy)


if __name__ == "__main__":
    unittest.main()
