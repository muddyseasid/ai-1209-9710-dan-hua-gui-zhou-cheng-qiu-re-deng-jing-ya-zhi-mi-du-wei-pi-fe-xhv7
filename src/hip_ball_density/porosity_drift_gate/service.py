"""Arbitrates sinter basket residual porosity drift, quarantine, and version parity."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from hip_ball_density.densify_step_ctrl.contracts import (
    DensifyModelState,
    StepUpdateReport,
)
from hip_ball_density.hip_checkpoint_wal.contracts import SinterPolicyVersion
from hip_ball_density.powder_mask_scale.contracts import ScaledBallSample

from .contracts import BasketTelemetryScore, GateVerdict


def _median(sorted_vals: Sequence[float]) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])


class PorosityDriftArbiter:
    """Separates extreme outlier sinter baskets from valid long-tail batches."""

    def score_baskets(
        self,
        scaled_samples: Iterable[ScaledBallSample],
        model_state: DensifyModelState,
        policy: SinterPolicyVersion,
        stuck_probe_baskets: frozenset[str] = frozenset(),
    ) -> tuple[BasketTelemetryScore, ...]:
        """Compute robust MAD-based z-scores per vessel basket."""
        grouped: dict[str, list[float]] = {}
        for sample in scaled_samples:
            if sample.is_masked or sample.active_weight <= 0.0:
                continue
            pred = model_state.predict(sample.scaled_features)
            abs_err = abs(pred - sample.target_density_pct)
            grouped.setdefault(sample.basket_id, []).append(abs_err)

        if not grouped:
            return ()

        basket_means: list[tuple[str, int, float, float]] = []
        for basket_id, errs in sorted(grouped.items()):
            mean_err = math.fsum(errs) / len(errs)
            max_err = max(errs)
            basket_means.append((basket_id, len(errs), mean_err, max_err))

        # Probe-stuck baskets are isolated on sensor grounds and excluded from robust
        # statistics so their residuals cannot shift the MAD baseline for healthy baskets.
        scorable = [item for item in basket_means if item[0] not in stuck_probe_baskets]
        sorted_means = sorted(item[2] for item in scorable)
        med = _median(sorted_means)
        abs_devs = sorted(abs(val - med) for val in sorted_means)
        mad = _median(abs_devs)
        robust_scale = max(1.4826 * mad, 0.05)

        scores: list[BasketTelemetryScore] = []
        for basket_id, cnt, mean_err, max_err in basket_means:
            if basket_id in stuck_probe_baskets:
                scores.append(
                    BasketTelemetryScore(
                        basket_id=basket_id,
                        sample_count=cnt,
                        mean_abs_residual=mean_err,
                        max_abs_residual=max_err,
                        z_score=0.0,
                        assigned_weight=0.0,
                        disposition="STUCK_PROBE_ISOLATED",
                    )
                )
                continue
            z_val = (mean_err - med) / robust_scale
            if z_val > policy.quarantine_z_limit or mean_err > policy.porosity_drift_limit * 4.0:
                disposition = "QUARANTINED_OUTLIER"
                weight = 0.0
            elif z_val > policy.downweight_z_limit:
                disposition = "DOWNWEIGHTED_LONG_TAIL"
                weight = 0.5
            else:
                disposition = "ACCEPTED"
                weight = 1.0
            scores.append(
                BasketTelemetryScore(
                    basket_id=basket_id,
                    sample_count=cnt,
                    mean_abs_residual=mean_err,
                    max_abs_residual=max_err,
                    z_score=z_val,
                    assigned_weight=weight,
                    disposition=disposition,
                )
            )
        return tuple(scores)

    def evaluate_gate(
        self,
        batch_digest: str,
        scaled_samples: Iterable[ScaledBallSample],
        model_state: DensifyModelState,
        step_report: StepUpdateReport,
        active_policy: SinterPolicyVersion,
        parity_delta: float = 0.0,
        stuck_probe_baskets: frozenset[str] = frozenset(),
    ) -> GateVerdict:
        """Evaluate version consistency, parity delta, and basket porosity drift."""
        if (
            model_state.frozen
            or active_policy.status != "ACTIVE"
            or model_state.policy_version != active_policy.policy_version
            or step_report.policy_version != active_policy.policy_version
        ):
            return GateVerdict(
                batch_digest=batch_digest,
                policy_version=step_report.policy_version,
                accepted=False,
                quarantined_baskets=(),
                downweighted_baskets=(),
                residual_porosity_drift=0.0,
                parity_delta=parity_delta,
                reason="version guard blocked commit: stale or frozen model state",
                basket_scores=(),
                frozen_by_version_guard=True,
            )

        if parity_delta > 1e-10:
            return GateVerdict(
                batch_digest=batch_digest,
                policy_version=active_policy.policy_version,
                accepted=False,
                quarantined_baskets=(),
                downweighted_baskets=(),
                residual_porosity_drift=0.0,
                parity_delta=parity_delta,
                reason=f"parity delta {parity_delta:.3e} exceeds 1e-10 tolerance",
                basket_scores=(),
                frozen_by_version_guard=False,
            )

        scores = self.score_baskets(
            scaled_samples, model_state, active_policy, stuck_probe_baskets=stuck_probe_baskets
        )
        quarantined = tuple(
            s.basket_id
            for s in scores
            if s.disposition in ("QUARANTINED_OUTLIER", "STUCK_PROBE_ISOLATED")
        )
        downweighted = tuple(s.basket_id for s in scores if s.disposition == "DOWNWEIGHTED_LONG_TAIL")

        retained = [s for s in scores if s.assigned_weight > 0.0]
        if retained:
            w_total = math.fsum(s.assigned_weight * s.sample_count for s in retained)
            err_total = math.fsum(s.assigned_weight * s.sample_count * s.mean_abs_residual for s in retained)
            drift = err_total / w_total if w_total > 0.0 else 0.0
        else:
            drift = max((s.mean_abs_residual for s in scores), default=0.0)

        if scores and not retained:
            return GateVerdict(
                batch_digest=batch_digest,
                policy_version=active_policy.policy_version,
                accepted=False,
                quarantined_baskets=quarantined,
                downweighted_baskets=downweighted,
                residual_porosity_drift=drift,
                parity_delta=parity_delta,
                reason="all sinter baskets quarantined; manual furnace check required",
                basket_scores=scores,
                frozen_by_version_guard=False,
            )

        accepted = drift <= active_policy.porosity_drift_limit
        if accepted:
            reason = (
                f"drift {drift:.4f} within limit {active_policy.porosity_drift_limit:.4f}; "
                f"quarantined={len(quarantined)}, downweighted={len(downweighted)}"
            )
        else:
            reason = (
                f"residual porosity drift {drift:.4f} exceeds limit {active_policy.porosity_drift_limit:.4f}"
            )

        return GateVerdict(
            batch_digest=batch_digest,
            policy_version=active_policy.policy_version,
            accepted=accepted,
            quarantined_baskets=quarantined,
            downweighted_baskets=downweighted,
            residual_porosity_drift=drift,
            parity_delta=parity_delta,
            reason=reason,
            basket_scores=scores,
            frozen_by_version_guard=False,
        )
