"""Command-line interface for HIP sintering demo, benchmark, fault replay, and HTTP server."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from typing import Optional, Sequence

from hip_ball_density.ball_parity_bench import BallParityVerifier
from hip_ball_density.coordinator import HipDensityCoordinator
from hip_ball_density.http_api import create_server


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(
        prog="hip_ball_density",
        description="Silicon nitride bearing ball HIP sintering aggregation and parity service",
    )
    parser.add_argument("--db-path", default=None, help="SQLite WAL ledger path (default env or :memory:)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end HIP sintering demo and 5-way parity check")

    bench_p = sub.add_parser("bench", help="Run linear throughput and tracemalloc peak memory benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Number of ball telemetry items")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch size")

    sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Replay large-offset, dead-thermocouple, padding, and WAL rollback faults",
    )

    serve_p = sub.add_parser("serve", help="Start standard-library HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Execute CLI subcommand and return process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        coord = HipDensityCoordinator(db_path=args.db_path)
        try:
            result = coord.run_demo_diagnostic()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["five_way_parity"]["passed"] else 1
        finally:
            coord.close()

    if args.command == "bench":
        verifier = BallParityVerifier()
        report = verifier.run_linear_bench(items=args.items, batch_size=args.batch_size)
        print(json.dumps(dataclasses.asdict(report), ensure_ascii=False, indent=2))
        return 0

    if args.command in {"fault-replay", "fuzz"}:
        verifier = BallParityVerifier()
        report = verifier.run_fault_replay()
        print(json.dumps(dataclasses.asdict(report), ensure_ascii=False, indent=2))
        return 0 if report.all_passed else 1

    if args.command == "serve":
        coord = HipDensityCoordinator(db_path=args.db_path)
        server, _ = create_server(host=args.host, port=args.port, coordinator=coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
