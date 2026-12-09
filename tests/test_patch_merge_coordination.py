"""Integration tests for patch-merge coordinator wiring, warning ledger, and HTTP routes."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from hip_ball_density.coordinator import HipDensityCoordinator
from hip_ball_density.http_api import HipHttpRouter, create_server
from hip_ball_density.sinter_batch_feed import (
    SinterTelemetryRecord,
    WindowSpec,
)

_WIN = WindowSpec(1_700_000_000_000, 1_700_000_100_000, micro_batch_size=16, pad_to_multiple=True)


def _rec(sid: str, basket: str, p: float, t: float, g: float, d: float, den: float) -> SinterTelemetryRecord:
    return SinterTelemetryRecord(
        sample_id=sid, furnace_run_id="HIP-RUN-INT", basket_id=basket,
        soak_ts_ms=_WIN.window_start_ms + (hash(sid) % 500) * 10,
        pressure_mpa=p, temp_c=t, green_density_pct=g, n2_dwell_min=d,
        target_density_pct=den, is_padding=False, sentinel_tag="OK",
    )


def _healthy(prefix: str, basket: str, n: int, den: float = 99.55) -> list:
    return [
        _rec(f"{prefix}-{i:02d}", basket, 165.0 + 0.3 * i, 1805.0 + 0.4 * i,
             61.5 + 0.05 * i, 180.0 + 0.2 * i, den + 0.002 * (i - n / 2))
        for i in range(n)
    ]


def _edge(prefix: str, basket: str, n: int, den: float = 99.52) -> list:
    return [
        _rec(f"{prefix}-{i:02d}", basket, 165.0 + 0.3 * i, 1805.0 + 0.4 * i,
             61.5 + 0.05 * i, 180.0 + 0.2 * i, den + 0.002 * i)
        for i in range(n)
    ]


def _payload(records, idem_key: str, revision: int) -> dict:
    return {
        "policy_version": "hip-sinter-v1",
        "expected_revision": revision,
        "idempotency_key": idem_key,
        "window": {
            "window_start_ms": _WIN.window_start_ms,
            "window_end_ms": _WIN.window_end_ms,
            "grace_late_ms": 5000,
            "micro_batch_size": 16,
            "pad_to_multiple": True,
        },
        "records": [
            {
                "sample_id": r.sample_id, "furnace_run_id": r.furnace_run_id,
                "basket_id": r.basket_id, "soak_ts_ms": r.soak_ts_ms,
                "pressure_mpa": r.pressure_mpa, "temp_c": r.temp_c,
                "green_density_pct": r.green_density_pct, "n2_dwell_min": r.n2_dwell_min,
                "target_density_pct": r.target_density_pct,
            }
            for r in records
        ],
    }


class TestPatchMergeCoordination(unittest.TestCase):
    def _lot(self) -> list:
        return (
            _healthy("TOP", "BASKET-TOP", 12, 99.60)
            + _healthy("MID", "BASKET-MID", 12, 99.58)
            + _healthy("CORE", "BASKET-CORE", 12, 99.57)
            + _edge("EDGE", "BASKET-EDGE", 4, 99.52)
        )

    def test_batch_response_carries_patch_plan_and_warnings(self) -> None:
        coord = HipDensityCoordinator(":memory:")
        try:
            resp = coord.process_batch_payload(_payload(self._lot(), "patch-k1", 1))
            self.assertEqual(resp["status"], "COMMITTED")
            plan = resp["patch_merge"]
            self.assertIn("BASKET-EDGE", plan["edge_baskets"])
            edge = next(d for d in plan["decisions"] if d["edge_basket_id"] == "BASKET-EDGE")
            self.assertEqual(edge["decision"], "PATCHED")
            self.assertGreaterEqual(resp["warnings_written"], 1)

            warnings = coord.get_warning_ledger()
            types = {w["warning_type"] for w in warnings}
            self.assertIn("EDGE_PATCH_BORROW", types)
            self.assertTrue(all(w["batch_digest"] == resp["batch_digest"] for w in warnings))
        finally:
            coord.close()

    def test_retry_with_same_idempotency_key_does_not_double_book_warnings(self) -> None:
        coord = HipDensityCoordinator(":memory:")
        try:
            router = HipHttpRouter(coord)
            body = json.dumps(_payload(self._lot(), "patch-idem", 1)).encode("utf-8")
            code1, res1 = router.dispatch("POST", "/api/v1/hip/batches", body)
            self.assertEqual(code1, 200)
            self.assertEqual(res1["status"], "COMMITTED")
            first_warning_count = len(coord.get_warning_ledger())
            self.assertGreater(first_warning_count, 0)

            # Concurrent-style retries with the same idempotency key must deduplicate.
            for _ in range(3):
                code, res = router.dispatch("POST", "/api/v1/hip/batches", body)
                self.assertEqual(code, 200)
                self.assertEqual(res["status"], "DEDUPLICATED")
            self.assertEqual(len(coord.get_warning_ledger()), first_warning_count)

            code_aud, aud = router.dispatch("GET", "/api/v1/hip/audit")
            self.assertEqual(code_aud, 200)
            self.assertEqual(len(aud["basket_warnings"]), first_warning_count)
            dedup_events = [e for e in aud["audit_events"] if e["event_type"] == "COMMIT_DEDUPLICATED"]
            self.assertEqual(len(dedup_events), 3)
        finally:
            coord.close()

    def test_warnings_http_route_and_live_server(self) -> None:
        coord = HipDensityCoordinator(":memory:")
        try:
            coord.process_batch_payload(_payload(self._lot(), "patch-route", 1))
            router = HipHttpRouter(coord)
            code, resp = router.dispatch("GET", "/api/v1/hip/warnings?limit=10")
            self.assertEqual(code, 200)
            self.assertGreater(resp["count"], 0)
            self.assertEqual(len(resp["basket_warnings"]), resp["count"])

            server, coord2 = create_server(host="127.0.0.1", port=0, coordinator=coord)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v1/hip/warnings", timeout=2) as http_resp:
                    self.assertEqual(http_resp.status, 200)
                    live = json.loads(http_resp.read().decode("utf-8"))
                    self.assertGreater(live["count"], 0)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)
        finally:
            coord.close()

    def test_rejected_batch_still_records_isolation_warnings_idempotently(self) -> None:
        # A fully anomalous lot: extreme density drives the drift gate to reject.
        lot = (
            _healthy("BAD1", "BASKET-BAD1", 10, den=90.0)
            + _healthy("BAD2", "BASKET-BAD2", 10, den=90.5)
        )
        coord = HipDensityCoordinator(":memory:")
        try:
            router = HipHttpRouter(coord)
            body = json.dumps(_payload(lot, "reject-k1", 1)).encode("utf-8")
            code, resp = router.dispatch("POST", "/api/v1/hip/batches", body)
            self.assertEqual(code, 200)
            self.assertEqual(resp["status"], "QUARANTINED_OR_REJECTED")
            self.assertGreaterEqual(resp["warnings_written"], 1)
            before = len(coord.get_warning_ledger())

            # Replaying the rejected batch must not duplicate warning rows.
            code2, resp2 = router.dispatch("POST", "/api/v1/hip/batches", body)
            self.assertEqual(code2, 200)
            self.assertEqual(resp2["status"], "QUARANTINED_OR_REJECTED")
            self.assertEqual(len(coord.get_warning_ledger()), before)

            warnings = coord.get_warning_ledger()
            self.assertTrue(
                any(w["warning_type"] in {"BASKET_QUARANTINED", "PROBE_STUCK"} for w in warnings)
            )
        finally:
            coord.close()

    def test_concurrent_retries_commit_once_and_book_warnings_once(self) -> None:
        import urllib.request

        server, coord = create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        body = json.dumps(_payload(self._lot(), "concurrent-k1", 1)).encode("utf-8")
        statuses: list[str] = []
        errors: list[Exception] = []

        def fire() -> None:
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/v1/hip/batches", data=body,
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    statuses.append(json.loads(resp.read().decode("utf-8"))["status"])
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        try:
            workers = [threading.Thread(target=fire) for _ in range(8)]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join()
            self.assertEqual(errors, [])
            self.assertEqual(statuses.count("COMMITTED"), 1)
            self.assertEqual(statuses.count("DEDUPLICATED"), 7)
            checkpoints = coord.get_audit_snapshot()["checkpoints"]
            self.assertEqual(len(checkpoints), 1)
            warning_count = len(coord.get_warning_ledger())
            self.assertGreater(warning_count, 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            coord.close()

    def test_borrowed_samples_keep_whole_furnace_update_identical(self) -> None:
        """Enabling patch planning must not change the canonical digest vs. the raw pipeline."""
        from hip_ball_density.ball_parity_bench import BallParityVerifier
        from hip_ball_density.densify_step_ctrl import DensifyStepController
        from hip_ball_density.powder_mask_scale import PowderMaskScaler
        from hip_ball_density.sinter_batch_feed import HipFeedIngestor
        from hip_ball_density.vessel_tree_agg import VesselTreeReducer

        lot = self._lot()
        policy = BallParityVerifier.default_policy()
        state = BallParityVerifier.default_state(policy)
        ingestor = HipFeedIngestor()
        scaler = PowderMaskScaler()
        reducer = VesselTreeReducer()
        ctrl = DensifyStepController()

        diag = ingestor.ingest_and_slice(lot, _WIN)
        accepted = [r for sl in diag.slices for r in sl.records]
        stats = scaler.fit_stats(accepted, policy)
        contribs = []
        for sl in diag.slices:
            scaled = scaler.transform_slice(sl, stats, policy)
            contribs.extend(ctrl.compute_sample_contributions(scaled, state, policy))
        standalone_digest = reducer.reduce_contributions(contribs, policy).canonical_digest

        coord = HipDensityCoordinator(":memory:")
        try:
            resp = coord.process_batch_payload(_payload(lot, "patch-parity", 1))
            self.assertEqual(resp["canonical_digest"], standalone_digest)
            # No duplicate leaves: physical sample count equals reduced leaf count.
            self.assertEqual(resp["feed"]["valid_records"], len(lot))
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
