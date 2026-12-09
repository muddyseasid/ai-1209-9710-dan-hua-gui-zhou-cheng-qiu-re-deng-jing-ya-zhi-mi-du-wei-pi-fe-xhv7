"""Contracts and exceptions for the SQLite WAL sinter policy and checkpoint ledger."""

from __future__ import annotations

from dataclasses import dataclass


class StaleRevisionError(RuntimeError):
    """Raised when an optimistic revision lock does not match the active ledger revision."""


class PolicyMismatchError(RuntimeError):
    """Raised when a batch commit or step attempts to use an inactive or superseded policy."""


class RetractedBatchError(RuntimeError):
    """Raised when attempting to commit or reuse a previously retracted batch digest."""


@dataclass(frozen=True, slots=True)
class SinterPolicyVersion:
    """Versioned HIP sintering scaling, reduction, clipping, and drift parameters."""

    policy_version: str
    revision: int
    min_scale_floor: float
    l2_reg: float
    clip_norm: float
    base_lr: float
    lr_decay: float
    porosity_drift_limit: float
    quarantine_z_limit: float
    downweight_z_limit: float
    status: str = "ACTIVE"
    created_at_ms: int = 0


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    """Persisted model checkpoint snapshot bound to a policy version and revision."""

    checkpoint_id: int
    batch_digest: str
    policy_version: str
    revision: int
    weights: tuple[float, ...]
    bias: float
    sample_count: int
    residual_porosity: float
    state: str
    idempotency_key: str


@dataclass(frozen=True, slots=True)
class BasketWarningRecord:
    """Isolation/patch alert row persisted in the warning ledger (预警台账)."""

    warning_id: int
    furnace_run_id: str
    batch_digest: str
    policy_version: str
    revision: int
    basket_id: str
    warning_type: str
    severity: str
    detail: str
    created_at_ms: int


@dataclass(frozen=True, slots=True)
class CommitRequest:
    """Idempotent optimistic-locked checkpoint commit payload."""

    idempotency_key: str
    batch_digest: str
    policy_version: str
    expected_revision: int
    weights: tuple[float, ...]
    bias: float
    sample_count: int
    residual_porosity: float
    quarantined_baskets: tuple[str, ...] = ()
    basket_warnings: tuple["BasketWarningRecord", ...] = ()


@dataclass(frozen=True, slots=True)
class CommitOutcome:
    """Result of committing or deduplicating a checkpoint in SQLite WAL."""

    status: str
    checkpoint_id: int
    policy_version: str
    revision: int
    batch_digest: str
    frozen_count: int = 0


@dataclass(frozen=True, slots=True)
class RollbackOutcome:
    """Result of policy version rollback or late batch retraction."""

    active_policy_version: str
    new_revision: int
    frozen_checkpoints: int
    retracted_batches: int
    reason: str


@dataclass(frozen=True, slots=True)
class AuditTrailEntry:
    """Single immutable WAL audit event entry."""

    event_id: int
    event_type: str
    policy_version: str
    revision: int
    batch_digest: str
    detail: str
