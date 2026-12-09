"""Unit tests for top-level coordinator, HTTP router dispatch, ephemeral port, and CLI."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from hip_ball_density.ball_parity_bench import BallParityVerifier
from hip_ball_density.cli import main as cli_main
from hip_ball_density.coordinator import HipDensityCoordinator
from hip_ball_density.hip_checkpoint_wal import SinterPolicyVersion
from hip_ball_density.http_api import HipHttpRouter, create_server


def _batch_payload(policy_version: str, revision: int, idempotency_key: str) -> dict:
    lot = BallParityVerifier.build_synthetic_lot(16, base_ts_ms=1_700_000_000_000, seed=55)
    return {
        "policy_version": policy_version,
        "expected_revision": revision,
        "idempotency_key": idempotency_key,
        "window": {
            "window_start_ms": 1_700_000_000_000,
            "window_end_ms": 1_700_000_010_000,
            "grace_late_ms": 1000,
            "micro_batch_size": 8,
            "pad_to_multiple": True,
        },
        "records": [
            {
                "sample_id": r.sample_id,
                "furnace_run_id": r.furnace_run_id,
                "basket_id": r.basket_id,
                "soak_ts_ms": r.soak_ts_ms,
                "pressure_mpa": r.pressure_mpa,
                "temp_c": r.temp_c,
                "green_density_pct": r.green_density_pct,
                "n2_dwell_min": r.n2_dwell_min,
                "target_density_pct": r.target_density_pct,
            }
            for r in lot
        ],
    }


class TestCliAndHttp(unittest.TestCase):
    def test_http_health_routes_state_and_not_found(self) -> None:
        coord = HipDensityCoordinator(":memory:")
        try:
            router = HipHttpRouter(coord)
            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            self.assertGreaterEqual(len(routes["routes"]), 5)

            code_s, state = router.dispatch("GET", "/api/v1/hip/state")
            self.assertEqual(code_s, 200)
            self.assertEqual(state["policy_version"], "hip-sinter-v1")

            code_404, err = router.dispatch("GET", "/api/v1/unknown")
            self.assertEqual(code_404, 404)
            self.assertEqual(err["error"], "not_found")
        finally:
            coord.close()

    def test_http_batch_commit_idempotent_and_conflict(self) -> None:
        coord = HipDensityCoordinator(":memory:")
        try:
            router = HipHttpRouter(coord)
            body = json.dumps(_batch_payload("hip-sinter-v1", 1, "http-k1")).encode("utf-8")
            code1, res1 = router.dispatch("POST", "/api/v1/hip/batches", body)
            self.assertEqual(code1, 200)
            self.assertEqual(res1["status"], "COMMITTED")
            self.assertEqual(res1["revision"], 2)

            # Same idempotency key -> deduplicated
            code2, res2 = router.dispatch("POST", "/api/v1/hip/batches", body)
            self.assertEqual(code2, 200)
            self.assertEqual(res2["status"], "DEDUPLICATED")

            # New key with stale revision=1 -> 409 conflict
            stale_body = json.dumps(_batch_payload("hip-sinter-v1", 1, "http-k2")).encode("utf-8")
            code3, res3 = router.dispatch("POST", "/api/v1/hip/batches", stale_body)
            self.assertEqual(code3, 409)
            self.assertEqual(res3["error"], "version_or_revision_conflict")
        finally:
            coord.close()

    def test_http_policy_rollback_and_audit_endpoint(self) -> None:
        coord = HipDensityCoordinator(":memory:")
        try:
            v2 = SinterPolicyVersion(
                policy_version="hip-sinter-v2",
                revision=1,
                min_scale_floor=1e-6,
                l2_reg=0.002,
                clip_norm=4.0,
                base_lr=0.06,
                lr_decay=0.02,
                porosity_drift_limit=0.35,
                quarantine_z_limit=4.5,
                downweight_z_limit=2.2,
            )
            p2 = coord.publish_new_policy(v2)
            router = HipHttpRouter(coord)
            b2 = json.dumps(_batch_payload("hip-sinter-v2", p2.revision, "http-v2-k1")).encode("utf-8")
            c_ok, out_ok = router.dispatch("POST", "/api/v1/hip/batches", b2)
            self.assertEqual(c_ok, 200)

            rb_body = json.dumps(
                {
                    "target_policy_version": "hip-sinter-v1",
                    "expected_revision": out_ok["revision"],
                    "reason": "thermocouple recalibration",
                }
            ).encode("utf-8")
            c_rb, out_rb = router.dispatch("POST", "/api/v1/hip/policies/rollback", rb_body)
            self.assertEqual(c_rb, 200)
            self.assertEqual(out_rb["active_policy_version"], "hip-sinter-v1")
            self.assertEqual(out_rb["frozen_checkpoints"], 1)

            c_aud, aud = router.dispatch("GET", "/api/v1/hip/audit")
            self.assertEqual(c_aud, 200)
            self.assertTrue(any(e["event_type"] == "POLICY_ROLLBACK" for e in aud["audit_events"]))
        finally:
            coord.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, coord = create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["service"], "hip_ball_density")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            coord.close()

    def test_cli_demo_and_fault_replay_subcommands(self) -> None:
        buf_demo = io.StringIO()
        with contextlib.redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["five_way_parity"]["passed"])

        buf_fuzz = io.StringIO()
        with contextlib.redirect_stdout(buf_fuzz):
            rc_fuzz = cli_main(["fuzz"])
        self.assertEqual(rc_fuzz, 0)
        fuzz_out = json.loads(buf_fuzz.getvalue())
        self.assertTrue(fuzz_out["all_passed"])

    def test_cli_bench_subcommand(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "200", "--batch-size", "25"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["items"], 200)
        self.assertEqual(out["batch_size"], 25)


if __name__ == "__main__":
    unittest.main()
