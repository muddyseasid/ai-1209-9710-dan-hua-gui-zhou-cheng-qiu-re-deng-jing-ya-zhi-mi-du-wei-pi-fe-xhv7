"""Standard-library ThreadingHTTPServer API and direct route dispatcher."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional
from urllib.parse import urlparse

from hip_ball_density.coordinator import HipDensityCoordinator
from hip_ball_density.hip_checkpoint_wal import (
    PolicyMismatchError,
    RetractedBatchError,
    StaleRevisionError,
)


ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active sinter policy status"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP routes"},
    {"method": "GET", "path": "/api/v1/hip/state", "summary": "Active policy, revision, and model state"},
    {"method": "POST", "path": "/api/v1/hip/batches", "summary": "Ingest, reduce, gate, and commit HIP batch"},
    {"method": "POST", "path": "/api/v1/hip/policies/rollback", "summary": "Rollback policy or retract late batch"},
    {"method": "GET", "path": "/api/v1/hip/audit", "summary": "Query WAL audit events and checkpoints"},
    {"method": "GET", "path": "/api/v1/hip/warnings", "summary": "Query basket isolation and patch-merge warning ledger"},
)


class HipHttpRouter:
    """Pure Python HTTP request dispatcher testable with or without live sockets."""

    def __init__(self, coordinator: HipDensityCoordinator) -> None:
        self._coordinator = coordinator

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Route an HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            state = self._coordinator.get_state_snapshot()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "hip_ball_density",
                "policy_version": state["policy_version"],
                "revision": state["revision"],
            }

        if upper_method == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)}

        if upper_method == "GET" and path == "/api/v1/hip/state":
            return HTTPStatus.OK, self._coordinator.get_state_snapshot()

        if upper_method == "GET" and path == "/api/v1/hip/audit":
            return HTTPStatus.OK, self._coordinator.get_audit_snapshot()

        if upper_method == "GET" and path == "/api/v1/hip/warnings":
            limit = 100
            raw_limit = parsed.query
            for token in raw_limit.split("&"):
                if token.startswith("limit="):
                    try:
                        limit = max(1, min(1000, int(token.split("=", 1)[1])))
                    except ValueError:
                        limit = 100
            warnings = self._coordinator.get_warning_ledger(limit=limit)
            return HTTPStatus.OK, {"basket_warnings": warnings, "count": len(warnings)}

        if upper_method == "POST" and path in {"/api/v1/hip/batches", "/api/v1/hip/policies/rollback"}:
            try:
                payload = json.loads(body_bytes.decode("utf-8") or "{}")
                if not isinstance(payload, dict):
                    return HTTPStatus.BAD_REQUEST, {"error": "invalid_payload", "detail": "JSON object required"}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)}

            try:
                if path == "/api/v1/hip/batches":
                    return HTTPStatus.OK, self._coordinator.process_batch_payload(payload)
                return HTTPStatus.OK, self._coordinator.rollback_or_retract(payload)
            except (StaleRevisionError, PolicyMismatchError, RetractedBatchError) as exc:
                return HTTPStatus.CONFLICT, {"error": "version_or_revision_conflict", "detail": str(exc)}
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "validation_error", "detail": str(exc)}

        return HTTPStatus.NOT_FOUND, {"error": "not_found", "method": upper_method, "path": path}


def make_handler(router: HipHttpRouter) -> type[BaseHTTPRequestHandler]:
    """Build a BaseHTTPRequestHandler bound to a HipHttpRouter instance."""

    class HipRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            code, body = router.dispatch("GET", self.path)
            self._send_json(code, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            code, body = router.dispatch("POST", self.path, raw)
            self._send_json(code, body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return HipRequestHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    coordinator: Optional[HipDensityCoordinator] = None,
) -> tuple[ThreadingHTTPServer, HipDensityCoordinator]:
    """Instantiate a ThreadingHTTPServer and return (server, coordinator)."""
    coord = coordinator or HipDensityCoordinator()
    router = HipHttpRouter(coord)
    server = ThreadingHTTPServer((host, port), make_handler(router))
    return server, coord
