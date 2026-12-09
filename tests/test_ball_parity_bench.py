"""Unit tests for ball_parity_bench 5-way parity, linear bench, and fault replay."""

from __future__ import annotations

import unittest

from hip_ball_density.ball_parity_bench import BallParityVerifier
from hip_ball_density.sinter_batch_feed import WindowSpec


class TestBallParityBench(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = BallParityVerifier()
        self.policy = self.verifier.default_policy()
        self.state = self.verifier.default_state(self.policy)

    def test_five_way_parity_all_modes_match(self) -> None:
        base_ts = 1_700_000_000_000
        lot = self.verifier.build_synthetic_lot(75, base_ts_ms=base_ts, seed=101)
        win = WindowSpec(base_ts, base_ts + 20_000, grace_late_ms=2_000, micro_batch_size=12, pad_to_multiple=True)
        report = self.verifier.verify_five_way_parity(lot, win, self.policy, self.state, micro_batch_size=12)
        self.assertTrue(report.passed)
        self.assertTrue(report.digest_match)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        self.assertLessEqual(report.max_bias_diff, 1e-12)
        self.assertEqual(set(report.modes.keys()), {"single_item", "micro_batch", "full_batch", "permuted", "sharded_vessels"})

    def test_five_way_parity_holds_under_large_pressure_offset(self) -> None:
        base_ts = 1_700_000_000_000
        lot = self.verifier.build_synthetic_lot(60, base_ts_ms=base_ts, seed=202, pressure_offset=1e8)
        win = WindowSpec(base_ts, base_ts + 20_000, grace_late_ms=2_000, micro_batch_size=7, pad_to_multiple=True)
        report = self.verifier.verify_five_way_parity(lot, win, self.policy, self.state, micro_batch_size=7)
        self.assertTrue(report.passed)
        self.assertTrue(report.digest_match)

    def test_five_way_parity_holds_with_dead_thermocouple(self) -> None:
        base_ts = 1_700_000_000_000
        lot = self.verifier.build_synthetic_lot(40, base_ts_ms=base_ts, seed=303, dead_thermocouple=True)
        win = WindowSpec(base_ts, base_ts + 20_000, grace_late_ms=2_000, micro_batch_size=9, pad_to_multiple=True)
        report = self.verifier.verify_five_way_parity(lot, win, self.policy, self.state, micro_batch_size=9)
        self.assertTrue(report.passed)

    def test_linear_bench_reports_bounded_memory_and_positive_throughput(self) -> None:
        bench = self.verifier.run_linear_bench(items=400, batch_size=25)
        self.assertEqual(bench.items, 400)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertLess(bench.peak_memory_kb, 8192.0)

    def test_thousand_ball_bench_holds_latency_and_memory_limits(self) -> None:
        bench = self.verifier.run_linear_bench(items=1000, batch_size=50)
        self.assertEqual(bench.items, 1000)
        # Current network ceiling: peak memory under 8 MiB, whole batch under one second.
        self.assertLess(bench.peak_memory_kb, 8192.0)
        self.assertLess(bench.elapsed_ms, 1000.0)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        # Balanced binary tree depth stays logarithmic for a thousand-ball batch.
        self.assertLessEqual(bench.tree_depth, 12)

    def test_fault_replay_passes_all_scenarios(self) -> None:
        replay = self.verifier.run_fault_replay()
        self.assertGreaterEqual(replay.scenarios_run, 4)
        self.assertTrue(replay.all_passed)
        self.assertTrue(all(case.passed for case in replay.cases))

    def test_synthetic_lot_deterministic_for_fixed_seed(self) -> None:
        a = self.verifier.build_synthetic_lot(15, seed=9710)
        b = self.verifier.build_synthetic_lot(15, seed=9710)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
