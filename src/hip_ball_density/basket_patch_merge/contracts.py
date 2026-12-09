"""Contracts for edge-basket patch-merge planning, stuck-probe detection, and isolation alerts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PatchMergeConfig:
    """System-controlled rules deciding the legal scope of cross-basket sample borrowing."""

    min_edge_sample_count: int = 6
    max_borrow_ratio: float = 0.5
    stuck_probe_min_samples: int = 2
    furnace_run_id: str = ""

    def __post_init__(self) -> None:
        if self.min_edge_sample_count < 1:
            raise ValueError("min_edge_sample_count must be >= 1")
        if not 0.0 < self.max_borrow_ratio <= 1.0:
            raise ValueError("max_borrow_ratio must be within (0.0, 1.0]")
        if self.stuck_probe_min_samples < 2:
            raise ValueError("stuck_probe_min_samples must be >= 2")


@dataclass(frozen=True, slots=True)
class BasketPatchState:
    """Per-basket telemetry health classification used by the patch-merge planner."""

    basket_id: str
    valid_sample_count: int
    mean_target_density: float
    stuck_probe: bool
    stuck_channels: tuple[str, ...]
    quarantined: bool
    downweighted: bool
    eligible_donor: bool
    edge_basket: bool


@dataclass(frozen=True, slots=True)
class BasketPatchDecision:
    """Deterministic borrowing decision for one edge basket."""

    edge_basket_id: str
    own_sample_count: int
    own_mean_density: float
    stabilized_mean_density: float
    donor_basket_ids: tuple[str, ...]
    borrowed_sample_ids: tuple[str, ...]
    borrowed_count: int
    cap: int
    decision: str
    reason: str


@dataclass(frozen=True, slots=True)
class BasketMergePlan:
    """System-adjudicated patch-merge plan; borrowed samples never enter gradient reduction."""

    furnace_run_id: str
    policy_version: str
    total_baskets: int
    edge_baskets: tuple[str, ...]
    quarantined_baskets: tuple[str, ...]
    stuck_probe_baskets: tuple[str, ...]
    eligible_donor_baskets: tuple[str, ...]
    decisions: tuple[BasketPatchDecision, ...]
    merged_mean_density: float
    unpatched_mean_density: float

    def borrowed_sample_id_set(self) -> frozenset[str]:
        """Return every borrowed sample id across all edge decisions for double-count guards."""
        out: set[str] = set()
        for decision in self.decisions:
            out.update(decision.borrowed_sample_ids)
        return frozenset(out)


@dataclass(frozen=True, slots=True)
class BasketWarningEntry:
    """Isolation/patch alert persisted into the warning ledger (预警台账)."""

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
