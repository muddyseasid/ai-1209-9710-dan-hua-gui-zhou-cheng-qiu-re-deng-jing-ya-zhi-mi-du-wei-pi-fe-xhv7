"""Unit tests for hip_checkpoint_wal SQLite WAL ledger, idempotency, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from hip_ball_density.hip_checkpoint_wal import (
    BasketWarningRecord,
    CommitRequest,
    HipWalLedger,
    PolicyMismatchError,
    RetractedBatchError,
    SinterPolicyVersion,
    StaleRevisionError,
)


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


class TestHipCheckpointWal(unittest.TestCase):
    def test_wal_mode_enabled_for_file_backed_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "hip_wal.sqlite3")
            ledger = HipWalLedger(db_path)
            try:
                p = ledger.publish_policy(_policy("v1"))
                self.assertEqual(p.policy_version, "v1")
                self.assertEqual(p.revision, 1)
                mode = ledger._conn.execute("PRAGMA journal_mode").fetchone()[0]
                self.assertEqual(mode.lower(), "wal")
            finally:
                ledger.close()

    def test_idempotent_replay_deduplicates_without_advancing_revision(self) -> None:
        ledger = HipWalLedger(":memory:")
        try:
            p = ledger.publish_policy(_policy("v1"))
            req = CommitRequest("idem-1", "dig-1", "v1", p.revision, (0.1, 0.2, 0.3, 0.4), 99.5, 32, 0.04)
            out1 = ledger.commit_checkpoint(req)
            self.assertEqual(out1.status, "COMMITTED")
            self.assertEqual(out1.revision, 2)

            out2 = ledger.commit_checkpoint(req)
            self.assertEqual(out2.status, "DEDUPLICATED")
            self.assertEqual(out2.checkpoint_id, out1.checkpoint_id)
            self.assertEqual(ledger.get_active_policy().revision, 2)
        finally:
            ledger.close()

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        ledger = HipWalLedger(":memory:")
        try:
            p = ledger.publish_policy(_policy("v1"))
            ledger.commit_checkpoint(
                CommitRequest("idem-1", "dig-1", "v1", p.revision, (0.1, 0.2, 0.3, 0.4), 99.5, 32, 0.04)
            )
            with self.assertRaises(StaleRevisionError):
                ledger.commit_checkpoint(
                    CommitRequest("idem-2", "dig-2", "v1", p.revision, (0.1, 0.2, 0.3, 0.4), 99.5, 32, 0.04)
                )
        finally:
            ledger.close()

    def test_rollback_freezes_superseded_checkpoints_and_restores_policy(self) -> None:
        ledger = HipWalLedger(":memory:")
        try:
            p1 = ledger.publish_policy(_policy("v1"))
            c1 = ledger.commit_checkpoint(
                CommitRequest("k1", "d1", "v1", p1.revision, (0.1, 0.1, 0.1, 0.1), 99.4, 20, 0.05)
            )
            p2 = ledger.publish_policy(_policy("v2"))
            ledger.commit_checkpoint(
                CommitRequest("k2", "d2", "v2", p2.revision, (0.2, 0.2, 0.2, 0.2), 99.6, 20, 0.09)
            )
            active_now = ledger.get_active_policy()
            rb = ledger.rollback_policy("v1", active_now.revision, "drift spike on v2")
            self.assertEqual(rb.active_policy_version, "v1")
            self.assertEqual(rb.frozen_checkpoints, 1)
            latest = ledger.latest_committed_checkpoint("v1")
            self.assertIsNotNone(latest)
            self.assertEqual(latest.checkpoint_id, c1.checkpoint_id)
            states = {c.batch_digest: c.state for c in ledger.list_checkpoints()}
            self.assertEqual(states["d2"], "FROZEN")
        finally:
            ledger.close()

    def test_late_batch_retraction_freezes_dependent_checkpoints(self) -> None:
        ledger = HipWalLedger(":memory:")
        try:
            p1 = ledger.publish_policy(_policy("v1"))
            o1 = ledger.commit_checkpoint(
                CommitRequest("k1", "d1", "v1", p1.revision, (0.1, 0.1, 0.1, 0.1), 99.4, 20, 0.05)
            )
            ledger.commit_checkpoint(
                CommitRequest("k2", "d2", "v1", o1.revision, (0.12, 0.12, 0.12, 0.12), 99.5, 20, 0.06)
            )
            rb = ledger.retract_late_batch("d1", "corrupted thermocouple lot")
            self.assertEqual(rb.retracted_batches, 1)
            self.assertEqual(rb.frozen_checkpoints, 1)
            states = {c.batch_digest: c.state for c in ledger.list_checkpoints()}
            self.assertEqual(states["d1"], "RETRACTED")
            self.assertEqual(states["d2"], "FROZEN")
            with self.assertRaises(RetractedBatchError):
                ledger.commit_checkpoint(
                    CommitRequest("k1-retry", "d1", "v1", rb.new_revision, (0.1, 0.1, 0.1, 0.1), 99.4, 20, 0.05)
                )
        finally:
            ledger.close()

    def test_commit_rejects_superseded_policy_version(self) -> None:
        ledger = HipWalLedger(":memory:")
        try:
            ledger.publish_policy(_policy("v1"))
            p2 = ledger.publish_policy(_policy("v2"))
            with self.assertRaises(PolicyMismatchError):
                ledger.commit_checkpoint(
                    CommitRequest("k-old", "d-old", "v1", p2.revision, (0.1, 0.1, 0.1, 0.1), 99.4, 10, 0.05)
                )
        finally:
            ledger.close()

    @staticmethod
    def _warning(basket: str, wtype: str, digest: str = "d-warn") -> BasketWarningRecord:
        return BasketWarningRecord(
            warning_id=0, furnace_run_id="HIP-RUN", batch_digest=digest, policy_version="v1",
            revision=1, basket_id=basket, warning_type=wtype, severity="HIGH",
            detail="test warning", created_at_ms=1_700_000_000_000,
        )

    def test_warnings_commit_transactionally_and_deduplicate_on_retry(self) -> None:
        ledger = HipWalLedger(":memory:")
        try:
            p = ledger.publish_policy(_policy("v1"))
            warnings = (self._warning("BASKET-BAD", "BASKET_QUARANTINED"),)
            out = ledger.commit_checkpoint(
                CommitRequest(
                    "k-warn", "d-warn", "v1", p.revision, (0.1, 0.1, 0.1, 0.1),
                    99.5, 32, 0.04, ("BASKET-BAD",), warnings,
                )
            )
            self.assertEqual(out.status, "COMMITTED")
            rows = ledger.list_basket_warnings()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].basket_id, "BASKET-BAD")
            self.assertEqual(rows[0].revision, out.revision)

            # Replayed commit deduplicates and must not insert a second warning row.
            replay = ledger.commit_checkpoint(
                CommitRequest(
                    "k-warn", "d-warn", "v1", p.revision, (0.1, 0.1, 0.1, 0.1),
                    99.5, 32, 0.04, ("BASKET-BAD",), warnings,
                )
            )
            self.assertEqual(replay.status, "DEDUPLICATED")
            self.assertEqual(len(ledger.list_basket_warnings()), 1)
        finally:
            ledger.close()

    def test_rejected_batch_warning_api_is_idempotent(self) -> None:
        ledger = HipWalLedger(":memory:")
        try:
            ledger.publish_policy(_policy("v1"))
            warnings = (
                self._warning("BASKET-STUCK", "PROBE_STUCK", "d-reject"),
                self._warning("BASKET-EDGE", "EDGE_PATCH_UNSUPPORTED", "d-reject"),
            )
            first = ledger.record_basket_warnings(warnings, "d-reject", "v1", 1)
            self.assertEqual(first, 2)
            second = ledger.record_basket_warnings(warnings, "d-reject", "v1", 1)
            self.assertEqual(second, 0)
            self.assertEqual(len(ledger.list_basket_warnings()), 2)
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
