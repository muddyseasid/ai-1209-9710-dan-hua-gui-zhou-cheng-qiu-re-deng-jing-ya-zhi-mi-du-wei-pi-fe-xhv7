"""Gradient computation, L2 norm clipping, and versioned LR schedule controller."""

from __future__ import annotations

import math

from hip_ball_density.hip_checkpoint_wal.contracts import (
    PolicyMismatchError,
    SinterPolicyVersion,
)
from hip_ball_density.powder_mask_scale.contracts import ScaledMicroBatch
from hip_ball_density.vessel_tree_agg.contracts import (
    GradientContribution,
    ShardReduceResult,
)

from .contracts import DensifyModelState, StepUpdateReport


class DensifyStepController:
    """Controls per-sample gradient computation, L2 clipping, and versioned step decay."""

    def _verify_active_state(
        self,
        state: DensifyModelState,
        policy: SinterPolicyVersion,
        payload_policy_version: str,
    ) -> None:
        if state.frozen:
            raise PolicyMismatchError(
                f"model state at rev {state.revision} is frozen; rollback or reset required"
            )
        if state.policy_version != policy.policy_version:
            raise PolicyMismatchError(
                f"state policy {state.policy_version!r} does not match active {policy.policy_version!r}"
            )
        if payload_policy_version != policy.policy_version:
            raise PolicyMismatchError(
                f"payload policy {payload_policy_version!r} does not match active {policy.policy_version!r}"
            )

    def effective_learning_rate(self, step_index: int, policy: SinterPolicyVersion) -> float:
        """Compute versioned inverse-decay learning rate for the given step."""
        return policy.base_lr / (1.0 + policy.lr_decay * max(0, step_index))

    def compute_sample_contributions(
        self,
        scaled_batch: ScaledMicroBatch,
        state: DensifyModelState,
        policy: SinterPolicyVersion,
    ) -> tuple[GradientContribution, ...]:
        """Compute unnormalized sample gradients; masked slots contribute strictly zero."""
        self._verify_active_state(state, policy, scaled_batch.policy_version)
        dim = len(state.weights)
        zeros = (0.0,) * dim
        out: list[GradientContribution] = []
        for sample in scaled_batch.samples:
            if sample.policy_version != policy.policy_version:
                raise PolicyMismatchError(
                    f"sample {sample.sample_id} policy {sample.policy_version!r} != {policy.policy_version!r}"
                )
            if sample.is_masked or sample.active_weight <= 0.0:
                out.append(
                    GradientContribution(
                        sample_id=sample.sample_id,
                        basket_id=sample.basket_id,
                        soak_ts_ms=sample.soak_ts_ms,
                        grad_w=zeros,
                        grad_b=0.0,
                        sq_loss=0.0,
                        active_weight=0.0,
                        policy_version=policy.policy_version,
                    )
                )
                continue
            pred = state.predict(sample.scaled_features)
            residual = pred - sample.target_density_pct
            grad_w = tuple(2.0 * residual * x for x in sample.scaled_features)
            grad_b = 2.0 * residual
            sq_loss = residual * residual
            out.append(
                GradientContribution(
                    sample_id=sample.sample_id,
                    basket_id=sample.basket_id,
                    soak_ts_ms=sample.soak_ts_ms,
                    grad_w=grad_w,
                    grad_b=grad_b,
                    sq_loss=sq_loss,
                    active_weight=sample.active_weight,
                    policy_version=policy.policy_version,
                )
            )
        return tuple(out)

    def apply_reduced_step(
        self,
        reduced: ShardReduceResult,
        state: DensifyModelState,
        policy: SinterPolicyVersion,
    ) -> tuple[DensifyModelState, StepUpdateReport]:
        """Normalize tree-reduced gradients, clip L2 norm, and step model parameters."""
        self._verify_active_state(state, policy, reduced.policy_version)
        lr = self.effective_learning_rate(state.step_index, policy)

        if reduced.total_weight <= 0.0:
            report = StepUpdateReport(
                policy_version=policy.policy_version,
                prev_step=state.step_index,
                next_step=state.step_index,
                effective_lr=lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                mean_loss=0.0,
                active_weight=0.0,
                weights_after=state.weights,
                bias_after=state.bias,
                skipped_zero_batch=True,
            )
            return state, report

        inv_w = 1.0 / reduced.total_weight
        mean_gw = [
            (g_sum * inv_w) + policy.l2_reg * w_cur
            for g_sum, w_cur in zip(reduced.grad_w_sum, state.weights)
        ]
        mean_gb = reduced.grad_b_sum * inv_w
        mean_loss = reduced.loss_sum * inv_w

        raw_norm = math.sqrt(math.fsum(g * g for g in mean_gw) + mean_gb * mean_gb)
        was_clipped = raw_norm > policy.clip_norm and policy.clip_norm > 0.0
        if was_clipped:
            scale = policy.clip_norm / raw_norm
            mean_gw = [g * scale for g in mean_gw]
            mean_gb = mean_gb * scale
            clipped_norm = policy.clip_norm
        else:
            clipped_norm = raw_norm

        new_weights = tuple(w_cur - lr * g for w_cur, g in zip(state.weights, mean_gw))
        new_bias = state.bias - lr * mean_gb

        next_state = DensifyModelState(
            weights=new_weights,
            bias=new_bias,
            step_index=state.step_index + 1,
            policy_version=policy.policy_version,
            revision=state.revision,
            frozen=False,
        )
        report = StepUpdateReport(
            policy_version=policy.policy_version,
            prev_step=state.step_index,
            next_step=next_state.step_index,
            effective_lr=lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            mean_loss=mean_loss,
            active_weight=reduced.total_weight,
            weights_after=new_weights,
            bias_after=new_bias,
            skipped_zero_batch=False,
        )
        return next_state, report

    def freeze_for_rollback(self, state: DensifyModelState) -> DensifyModelState:
        """Mark a densification state frozen after policy rollback or batch retraction."""
        return DensifyModelState(
            weights=state.weights,
            bias=state.bias,
            step_index=state.step_index,
            policy_version=state.policy_version,
            revision=state.revision,
            frozen=True,
        )
