"""Edge-basket patch-merge planning with strict isolation and deterministic borrowing.

The planner stabilizes sparse edge-basket density predictions by borrowing samples from
healthy neighbor baskets.  Borrowed samples are used *only* to stabilize per-basket
diagnostic means: they are never appended to the training set, so the global tree
reduction, canonical digest, and whole-furnace model update stay bit-identical.

Abnormal baskets (quarantined outliers) and probe-stuck baskets are excluded from the
donor pool and can never bias another basket.  The borrowing scope is adjudicated
deterministically by :class:`BasketPatchPlanner` rather than by callers.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from hip_ball_density.porosity_drift_gate.contracts import GateVerdict
from hip_ball_density.powder_mask_scale.contracts import ScaledBallSample
from hip_ball_density.sinter_batch_feed.contracts import SinterTelemetryRecord

from .contracts import (
    BasketPatchDecision,
    BasketPatchState,
    BasketMergePlan,
    PatchMergeConfig,
)

_FEATURE_CHANNELS = ("pressure_mpa", "temp_c", "green_density_pct", "n2_dwell_min")


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else 0.0


class BasketPatchPlanner:
    """Adjudicates which edge baskets may borrow which healthy neighbor samples."""

    def detect_stuck_probe_baskets(
        self,
        raw_records: Iterable[SinterTelemetryRecord],
        config: PatchMergeConfig,
    ) -> frozenset[str]:
        """Return the set of baskets with at least one frozen raw process channel."""
        grouped: dict[str, list[SinterTelemetryRecord]] = {}
        for record in raw_records:
            if record.is_padding:
                continue
            grouped.setdefault(record.basket_id, []).append(record)
        stuck: set[str] = set()
        for basket_id, members in grouped.items():
            ordered = sorted(members, key=lambda r: (r.sample_id, r.soak_ts_ms))
            if self._detect_stuck_channels(ordered, config.stuck_probe_min_samples):
                stuck.add(basket_id)
        return frozenset(stuck)

    def plan_merge(
        self,
        raw_records: Iterable[SinterTelemetryRecord],
        scaled_samples: Iterable[ScaledBallSample],
        verdict: GateVerdict,
        config: PatchMergeConfig,
    ) -> BasketMergePlan:
        """Build a deterministic, isolation-safe patch-merge plan for one furnace batch.

        ``raw_records`` supply the original process readings used for stuck-probe
        detection and density means; ``scaled_samples`` are the masking authority so
        padding/sentinel/non-finite slots stay excluded from every decision.
        """
        active_sample_ids = frozenset(
            s.sample_id for s in scaled_samples if not s.is_masked and s.active_weight > 0.0
        )
        quarantined = frozenset(verdict.quarantined_baskets)
        downweighted = frozenset(verdict.downweighted_baskets)

        # Group every non-padding raw record so probe-stuck baskets remain visible even
        # when zero-variance channels cause their scaled samples to be fully masked.
        grouped: dict[str, list[SinterTelemetryRecord]] = {}
        for record in raw_records:
            if record.is_padding:
                continue
            grouped.setdefault(record.basket_id, []).append(record)

        states: list[BasketPatchState] = []
        for basket_id in sorted(grouped):
            members = sorted(grouped[basket_id], key=lambda r: (r.sample_id, r.soak_ts_ms))
            stuck_channels = self._detect_stuck_channels(members, config.stuck_probe_min_samples)
            is_quarantined = basket_id in quarantined
            is_stuck = bool(stuck_channels)
            active_members = [m for m in members if m.sentinel_tag == "OK" and m.sample_id in active_sample_ids]
            valid_count = len(active_members)
            states.append(
                BasketPatchState(
                    basket_id=basket_id,
                    valid_sample_count=valid_count,
                    mean_target_density=_mean([m.target_density_pct for m in active_members]),
                    stuck_probe=is_stuck,
                    stuck_channels=tuple(stuck_channels),
                    quarantined=is_quarantined,
                    downweighted=basket_id in downweighted,
                    eligible_donor=not (is_quarantined or is_stuck) and valid_count > 0,
                    edge_basket=valid_count < config.min_edge_sample_count,
                )
            )

        # Donor pool ordered by descending sample count then basket id so the plan is
        # invariant to input record ordering and micro-batch slicing.
        donor_states = sorted(
            (s for s in states if s.eligible_donor),
            key=lambda s: (-s.valid_sample_count, s.basket_id),
        )
        donor_pool: dict[str, list[SinterTelemetryRecord]] = {
            s.basket_id: sorted(
                (m for m in grouped[s.basket_id] if m.sample_id in active_sample_ids and m.sentinel_tag == "OK"),
                key=lambda r: (r.sample_id, r.soak_ts_ms),
            )
            for s in donor_states
        }
        edge_ids = frozenset(s.basket_id for s in states if s.edge_basket)

        decisions = tuple(
            self._plan_one_edge(
                edge_state,
                [m for m in grouped[edge_state.basket_id] if m.sample_id in active_sample_ids and m.sentinel_tag == "OK"],
                donor_states, donor_pool, config,
            )
            for edge_state in states
            if edge_state.edge_basket
        )
        decision_by_basket = {d.edge_basket_id: d for d in decisions}

        # Whole-furnace aggregates: every healthy basket contributes exactly once.
        unpatched_means = [
            s.mean_target_density for s in states if not (s.quarantined or s.stuck_probe)
        ]
        merged_values: list[float] = []
        for state in states:
            if state.quarantined or state.stuck_probe:
                continue
            decision = decision_by_basket.get(state.basket_id)
            if decision is not None and decision.decision == "PATCHED":
                merged_values.append(decision.stabilized_mean_density)
            else:
                merged_values.append(state.mean_target_density)

        return BasketMergePlan(
            furnace_run_id=config.furnace_run_id,
            policy_version=verdict.policy_version,
            total_baskets=len(states),
            edge_baskets=tuple(sorted(edge_ids)),
            quarantined_baskets=tuple(
                sorted(s.basket_id for s in states if s.quarantined and not s.stuck_probe)
            ),
            stuck_probe_baskets=tuple(s.basket_id for s in states if s.stuck_probe),
            eligible_donor_baskets=tuple(s.basket_id for s in donor_states),
            decisions=decisions,
            merged_mean_density=_mean(merged_values),
            unpatched_mean_density=_mean(unpatched_means),
        )

    def _plan_one_edge(
        self,
        edge_state: BasketPatchState,
        edge_members: Sequence[SinterTelemetryRecord],
        donor_states: Sequence[BasketPatchState],
        donor_pool: dict[str, list[SinterTelemetryRecord]],
        config: PatchMergeConfig,
    ) -> BasketPatchDecision:
        edge_id = edge_state.basket_id
        own_count = edge_state.valid_sample_count
        own_mean = edge_state.mean_target_density

        if edge_state.stuck_probe:
            return BasketPatchDecision(
                edge_id, own_count, own_mean, own_mean, (), (), 0, 0,
                "ISOLATED_STUCK_PROBE",
                f"probe stuck on channels {edge_state.stuck_channels}; basket isolated without borrowing",
            )
        if edge_state.quarantined:
            return BasketPatchDecision(
                edge_id, own_count, own_mean, own_mean, (), (), 0, 0,
                "ISOLATED_QUARANTINED",
                "quarantined outlier basket is isolated and cannot borrow or lend samples",
            )

        cap = max(0, math.floor(own_count * config.max_borrow_ratio)) if own_count > 0 else 0
        if cap == 0:
            return BasketPatchDecision(
                edge_id, own_count, own_mean, own_mean, (), (), 0, cap,
                "BORROW_CAP_ZERO",
                "borrow cap is zero for the current sample count; no sample borrowed",
            )

        borrowed: list[SinterTelemetryRecord] = []
        donor_ids: list[str] = []
        for donor_state in donor_states:
            if len(borrowed) >= cap:
                break
            if donor_state.basket_id == edge_id:
                continue
            take = min(donor_state.valid_sample_count, cap - len(borrowed))
            if take <= 0:
                continue
            borrowed.extend(donor_pool[donor_state.basket_id][:take])
            donor_ids.append(donor_state.basket_id)

        if not borrowed:
            return BasketPatchDecision(
                edge_id, own_count, own_mean, own_mean, (), (), 0, cap,
                "NO_ELIGIBLE_DONOR",
                "no healthy neighbor basket available; edge basket keeps its own sparse estimate",
            )

        stabilized = _mean(
            [m.target_density_pct for m in list(edge_members) + borrowed]
        )
        return BasketPatchDecision(
            edge_basket_id=edge_id,
            own_sample_count=own_count,
            own_mean_density=own_mean,
            stabilized_mean_density=stabilized,
            donor_basket_ids=tuple(donor_ids),
            borrowed_sample_ids=tuple(m.sample_id for m in borrowed),
            borrowed_count=len(borrowed),
            cap=cap,
            decision="PATCHED",
            reason=(
                f"borrowed {len(borrowed)} healthy neighbor samples under cap {cap} "
                "to stabilize the sparse edge-basket estimate"
            ),
        )

    @staticmethod
    def _detect_stuck_channels(
        members: Sequence[SinterTelemetryRecord],
        min_samples: int,
    ) -> list[str]:
        """Return raw process channels frozen to a single value across every member."""
        if len(members) < min_samples:
            return []
        raw_vectors = [m.feature_tuple() for m in members]
        stuck: list[str] = []
        for channel_idx, channel_name in enumerate(_FEATURE_CHANNELS):
            first = raw_vectors[0][channel_idx]
            if all(vector[channel_idx] == first for vector in raw_vectors[1:]):
                stuck.append(channel_name)
        return stuck
