"""SQLite WAL ledger enforcing idempotent commits, optimistic locks, and rollback freezes."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Iterator, Optional

from .contracts import (
    AuditTrailEntry,
    BasketWarningRecord,
    CheckpointRecord,
    CommitOutcome,
    CommitRequest,
    PolicyMismatchError,
    RetractedBatchError,
    RollbackOutcome,
    SinterPolicyVersion,
    StaleRevisionError,
)


class HipWalLedger:
    """Thread-safe SQLite WAL state ledger for HIP densification checkpoints and policies."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        # A single sqlite connection is shared across worker threads (check_same_thread=False).
        # SQLite connections do not support overlapping transactions on one connection, so all
        # write transactions are serialized by this re-entrant lock to keep concurrent retries
        # safe while relying on the idempotency key / unique constraints for correctness.
        self._write_lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sinter_policies (
                policy_version TEXT PRIMARY KEY, revision INTEGER NOT NULL, min_scale_floor REAL NOT NULL,
                l2_reg REAL NOT NULL, clip_norm REAL NOT NULL, base_lr REAL NOT NULL, lr_decay REAL NOT NULL,
                porosity_drift_limit REAL NOT NULL, quarantine_z_limit REAL NOT NULL, downweight_z_limit REAL NOT NULL,
                status TEXT NOT NULL, created_at_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS hip_checkpoints (
                checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_digest TEXT NOT NULL, policy_version TEXT NOT NULL,
                revision INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, sample_count INTEGER NOT NULL,
                residual_porosity REAL NOT NULL, quarantined_json TEXT NOT NULL, state TEXT NOT NULL, idempotency_key TEXT UNIQUE NOT NULL
            );
            CREATE TABLE IF NOT EXISTS retracted_batches (batch_digest TEXT PRIMARY KEY, reason TEXT NOT NULL, retracted_at_ms INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS basket_warning_ledger (
                warning_id INTEGER PRIMARY KEY AUTOINCREMENT, furnace_run_id TEXT NOT NULL, batch_digest TEXT NOT NULL,
                policy_version TEXT NOT NULL, revision INTEGER NOT NULL, basket_id TEXT NOT NULL, warning_type TEXT NOT NULL,
                severity TEXT NOT NULL, detail TEXT NOT NULL, created_at_ms INTEGER NOT NULL,
                UNIQUE(batch_digest, basket_id, warning_type)
            );
            CREATE TABLE IF NOT EXISTS wal_audit_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, policy_version TEXT NOT NULL,
                revision INTEGER NOT NULL, batch_digest TEXT NOT NULL, detail TEXT NOT NULL
            );
            """
        )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    @contextmanager
    def _immediate_tx(self) -> Iterator[None]:
        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _row_to_policy(r: sqlite3.Row) -> SinterPolicyVersion:
        return SinterPolicyVersion(
            r["policy_version"], int(r["revision"]), float(r["min_scale_floor"]), float(r["l2_reg"]),
            float(r["clip_norm"]), float(r["base_lr"]), float(r["lr_decay"]), float(r["porosity_drift_limit"]),
            float(r["quarantine_z_limit"]), float(r["downweight_z_limit"]), r["status"], int(r["created_at_ms"]),
        )

    @staticmethod
    def _row_to_checkpoint(r: sqlite3.Row) -> CheckpointRecord:
        return CheckpointRecord(
            int(r["checkpoint_id"]), r["batch_digest"], r["policy_version"], int(r["revision"]),
            tuple(float(v) for v in json.loads(r["weights_json"])), float(r["bias"]), int(r["sample_count"]),
            float(r["residual_porosity"]), r["state"], r["idempotency_key"],
        )

    def _log_event(self, event_type: str, policy_version: str, revision: int, batch_digest: str, detail: str) -> None:
        self._conn.execute(
            "INSERT INTO wal_audit_events (event_type, policy_version, revision, batch_digest, detail) VALUES (?, ?, ?, ?, ?)",
            (event_type, policy_version, revision, batch_digest, detail),
        )

    def publish_policy(self, policy: SinterPolicyVersion) -> SinterPolicyVersion:
        """Register and activate a new sinter policy version, superseding prior active ones."""
        now_ms = policy.created_at_ms or int(time.time() * 1000)
        with self._immediate_tx():
            cur_row = self._conn.execute("SELECT revision FROM sinter_policies WHERE status = 'ACTIVE' LIMIT 1").fetchone()
            next_rev = (int(cur_row["revision"]) + 1) if cur_row is not None else max(1, policy.revision)
            self._conn.execute("UPDATE sinter_policies SET status = 'SUPERSEDED' WHERE status = 'ACTIVE'")
            self._conn.execute(
                "INSERT INTO sinter_policies (policy_version, revision, min_scale_floor, l2_reg, clip_norm, base_lr, "
                "lr_decay, porosity_drift_limit, quarantine_z_limit, downweight_z_limit, status, created_at_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?) "
                "ON CONFLICT(policy_version) DO UPDATE SET revision=excluded.revision, min_scale_floor=excluded.min_scale_floor, "
                "l2_reg=excluded.l2_reg, clip_norm=excluded.clip_norm, base_lr=excluded.base_lr, lr_decay=excluded.lr_decay, "
                "porosity_drift_limit=excluded.porosity_drift_limit, quarantine_z_limit=excluded.quarantine_z_limit, "
                "downweight_z_limit=excluded.downweight_z_limit, status='ACTIVE'",
                (
                    policy.policy_version, next_rev, policy.min_scale_floor, policy.l2_reg, policy.clip_norm,
                    policy.base_lr, policy.lr_decay, policy.porosity_drift_limit, policy.quarantine_z_limit,
                    policy.downweight_z_limit, now_ms,
                ),
            )
            self._log_event("POLICY_PUBLISHED", policy.policy_version, next_rev, "", f"activated rev {next_rev}")
        return self.get_active_policy()

    def get_active_policy(self) -> SinterPolicyVersion:
        """Fetch the currently active sinter policy snapshot."""
        row = self._conn.execute("SELECT * FROM sinter_policies WHERE status = 'ACTIVE' ORDER BY revision DESC LIMIT 1").fetchone()
        if row is None:
            raise PolicyMismatchError("no active sinter policy registered in ledger")
        return self._row_to_policy(row)

    def commit_checkpoint(self, request: CommitRequest) -> CommitOutcome:
        """Atomically persist a checkpoint with idempotency check and optimistic revision lock."""
        with self._immediate_tx():
            retracted = self._conn.execute(
                "SELECT reason FROM retracted_batches WHERE batch_digest = ?", (request.batch_digest,)
            ).fetchone()
            if retracted is not None:
                raise RetractedBatchError(f"batch {request.batch_digest} was retracted: {retracted['reason']}")

            existing = self._conn.execute(
                "SELECT * FROM hip_checkpoints WHERE idempotency_key = ?", (request.idempotency_key,)
            ).fetchone()
            if existing is not None:
                if existing["batch_digest"] != request.batch_digest:
                    raise StaleRevisionError(f"idempotency_key {request.idempotency_key} reused with different digest")
                self._log_event("COMMIT_DEDUPLICATED", existing["policy_version"], int(existing["revision"]), request.batch_digest, "replay")
                return CommitOutcome("DEDUPLICATED", int(existing["checkpoint_id"]), existing["policy_version"], int(existing["revision"]), existing["batch_digest"])
            active_row = self._conn.execute("SELECT * FROM sinter_policies WHERE status = 'ACTIVE' LIMIT 1").fetchone()
            if active_row is None:
                raise PolicyMismatchError("no active sinter policy")
            active_ver, active_rev = active_row["policy_version"], int(active_row["revision"])
            if request.policy_version != active_ver:
                raise PolicyMismatchError(f"stale policy_version {request.policy_version!r}; active is {active_ver!r}")
            if request.expected_revision != active_rev:
                raise StaleRevisionError(f"expected revision {request.expected_revision}, active is {active_rev}")

            next_rev = active_rev + 1
            self._conn.execute("UPDATE sinter_policies SET revision = ? WHERE policy_version = ?", (next_rev, active_ver))
            cur = self._conn.execute(
                "INSERT INTO hip_checkpoints (batch_digest, policy_version, revision, weights_json, bias, "
                "sample_count, residual_porosity, quarantined_json, state, idempotency_key) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?)",
                (
                    request.batch_digest, active_ver, next_rev, json.dumps(list(request.weights)),
                    request.bias, request.sample_count, request.residual_porosity,
                    json.dumps(list(request.quarantined_baskets)), request.idempotency_key,
                ),
            )
            ckpt_id = int(cur.lastrowid)
            warning_cnt = self._persist_basket_warnings(
                request.basket_warnings, request.batch_digest, active_ver, next_rev
            )
            self._log_event(
                "CHECKPOINT_COMMITTED", active_ver, next_rev, request.batch_digest,
                f"ckpt={ckpt_id}; warnings={warning_cnt}",
            )
            return CommitOutcome("COMMITTED", ckpt_id, active_ver, next_rev, request.batch_digest)

    def _persist_basket_warnings(
        self,
        warnings: tuple[BasketWarningRecord, ...],
        batch_digest: str,
        policy_version: str,
        revision: int,
    ) -> int:
        """Insert isolation/patch alerts inside the commit transaction; retries never duplicate."""
        written = 0
        for warning in warnings:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO basket_warning_ledger (furnace_run_id, batch_digest, policy_version, "
                "revision, basket_id, warning_type, severity, detail, created_at_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    warning.furnace_run_id, batch_digest, policy_version, revision,
                    warning.basket_id, warning.warning_type, warning.severity,
                    warning.detail, warning.created_at_ms,
                ),
            )
            written += int(cur.rowcount)
        return written

    def record_basket_warnings(
        self,
        warnings: tuple[BasketWarningRecord, ...],
        batch_digest: str,
        policy_version: str,
        revision: int,
    ) -> int:
        """Persist isolation alerts for batches rejected before checkpoint commit.

        Idempotent via the (batch_digest, basket_id, warning_type) unique key, so retries
        of a rejected batch never double-book warnings.
        """
        if not warnings:
            return 0
        with self._immediate_tx():
            written = self._persist_basket_warnings(warnings, batch_digest, policy_version, revision)
            self._log_event(
                "BASKET_WARNING_RECORDED", policy_version, revision, batch_digest,
                f"warnings={written}",
            )
            return written

    def list_basket_warnings(self, limit: int = 100) -> list[BasketWarningRecord]:
        """Return persisted isolation/patch alerts from the warning ledger, newest first."""
        rows = self._conn.execute(
            "SELECT * FROM basket_warning_ledger ORDER BY warning_id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            BasketWarningRecord(
                warning_id=int(r["warning_id"]), furnace_run_id=r["furnace_run_id"],
                batch_digest=r["batch_digest"], policy_version=r["policy_version"],
                revision=int(r["revision"]), basket_id=r["basket_id"],
                warning_type=r["warning_type"], severity=r["severity"],
                detail=r["detail"], created_at_ms=int(r["created_at_ms"]),
            )
            for r in rows
        ]

    def rollback_policy(self, target_policy_version: str, expected_revision: int, reason: str = "operator rollback") -> RollbackOutcome:
        """Roll back to a prior policy version and freeze all superseded checkpoints."""
        with self._immediate_tx():
            active_row = self._conn.execute("SELECT * FROM sinter_policies WHERE status = 'ACTIVE' LIMIT 1").fetchone()
            if active_row is None:
                raise PolicyMismatchError("no active policy to roll back from")
            active_rev = int(active_row["revision"])
            if expected_revision != active_rev:
                raise StaleRevisionError(f"rollback expected revision {expected_revision}, active is {active_rev}")
            if self._conn.execute("SELECT 1 FROM sinter_policies WHERE policy_version = ?", (target_policy_version,)).fetchone() is None:
                raise PolicyMismatchError(f"unknown target policy {target_policy_version!r}")

            new_rev = active_rev + 1
            self._conn.execute("UPDATE sinter_policies SET status = 'ROLLED_BACK' WHERE policy_version != ?", (target_policy_version,))
            self._conn.execute("UPDATE sinter_policies SET status = 'ACTIVE', revision = ? WHERE policy_version = ?", (new_rev, target_policy_version))
            frozen_cnt = int(self._conn.execute(
                "UPDATE hip_checkpoints SET state = 'FROZEN' WHERE policy_version != ? AND state = 'COMMITTED'", (target_policy_version,)
            ).rowcount)
            self._log_event("POLICY_ROLLBACK", target_policy_version, new_rev, "", f"{reason}; froze={frozen_cnt}")
            return RollbackOutcome(target_policy_version, new_rev, frozen_cnt, 0, reason)

    def retract_late_batch(self, batch_digest: str, reason: str = "late retraction") -> RollbackOutcome:
        """Retract a late/corrupted batch and freeze dependent checkpoints from that point onward."""
        with self._immediate_tx():
            active_row = self._conn.execute("SELECT * FROM sinter_policies WHERE status = 'ACTIVE' LIMIT 1").fetchone()
            if active_row is None:
                raise PolicyMismatchError("no active policy")
            active_ver, new_rev = active_row["policy_version"], int(active_row["revision"]) + 1
            target_ckpt = self._conn.execute(
                "SELECT checkpoint_id FROM hip_checkpoints WHERE batch_digest = ? ORDER BY checkpoint_id ASC LIMIT 1", (batch_digest,)
            ).fetchone()
            self._conn.execute(
                "INSERT INTO retracted_batches (batch_digest, reason, retracted_at_ms) VALUES (?, ?, ?) "
                "ON CONFLICT(batch_digest) DO UPDATE SET reason = excluded.reason",
                (batch_digest, reason, int(time.time() * 1000)),
            )
            frozen_cnt = 0
            if target_ckpt is not None:
                pivot_id = int(target_ckpt["checkpoint_id"])
                self._conn.execute("UPDATE hip_checkpoints SET state = 'RETRACTED' WHERE checkpoint_id = ?", (pivot_id,))
                frozen_cnt = int(self._conn.execute(
                    "UPDATE hip_checkpoints SET state = 'FROZEN' WHERE checkpoint_id > ? AND state = 'COMMITTED'", (pivot_id,)
                ).rowcount)
            self._conn.execute("UPDATE sinter_policies SET revision = ? WHERE policy_version = ?", (new_rev, active_ver))
            self._log_event("BATCH_RETRACTED", active_ver, new_rev, batch_digest, f"{reason}; froze={frozen_cnt}")
            return RollbackOutcome(active_ver, new_rev, frozen_cnt, 1, reason)

    def latest_committed_checkpoint(self, policy_version: Optional[str] = None) -> Optional[CheckpointRecord]:
        """Return the latest non-frozen committed checkpoint, optionally scoped to a policy version."""
        sql = (
            "SELECT * FROM hip_checkpoints WHERE state = 'COMMITTED' AND policy_version = ? ORDER BY checkpoint_id DESC LIMIT 1"
            if policy_version is not None
            else "SELECT * FROM hip_checkpoints WHERE state = 'COMMITTED' ORDER BY checkpoint_id DESC LIMIT 1"
        )
        row = self._conn.execute(sql, (policy_version,) if policy_version is not None else ()).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(self) -> list[CheckpointRecord]:
        """Return all persisted checkpoints in chronological order."""
        return [self._row_to_checkpoint(r) for r in self._conn.execute("SELECT * FROM hip_checkpoints ORDER BY checkpoint_id ASC").fetchall()]

    def list_audit_events(self, limit: int = 100) -> list[AuditTrailEntry]:
        """Return recent WAL audit events."""
        rows = self._conn.execute("SELECT * FROM wal_audit_events ORDER BY event_id DESC LIMIT ?", (limit,)).fetchall()
        return [AuditTrailEntry(int(r["event_id"]), r["event_type"], r["policy_version"], int(r["revision"]), r["batch_digest"], r["detail"]) for r in rows]
