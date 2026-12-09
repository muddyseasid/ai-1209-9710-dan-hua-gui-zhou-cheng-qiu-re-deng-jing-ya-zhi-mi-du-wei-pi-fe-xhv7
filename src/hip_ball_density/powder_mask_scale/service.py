"""Anchor-shifted scaling, dead-thermocouple zero-variance protection, and padding masks."""

from __future__ import annotations

import math
from typing import Iterable

from hip_ball_density.hip_checkpoint_wal.contracts import SinterPolicyVersion
from hip_ball_density.sinter_batch_feed.contracts import (
    MicroBatchSlice,
    SinterTelemetryRecord,
)

from .contracts import (
    FEATURE_NAMES,
    FeatureScaleStats,
    ScaledBallSample,
    ScaledMicroBatch,
)


def _is_valid_record(record: SinterTelemetryRecord) -> bool:
    if record.is_padding or record.sentinel_tag != "OK":
        return False
    values = (*record.feature_tuple(), record.target_density_pct)
    return all(math.isfinite(val) for val in values)


def _canonical_sort_key(record: SinterTelemetryRecord) -> tuple[str, int, str]:
    return (record.sample_id, record.soak_ts_ms, record.basket_id)


class PowderMaskScaler:
    """Computes shift-anchored feature stats and applies zero-contribution masks."""

    def fit_stats(
        self,
        records: Iterable[SinterTelemetryRecord],
        policy: SinterPolicyVersion,
    ) -> FeatureScaleStats:
        """Fit scaling statistics over valid records only, guarding dead thermocouples."""
        all_records = list(records)
        masked_padding = sum(1 for r in all_records if r.is_padding)
        valid_records = sorted(
            (r for r in all_records if _is_valid_record(r)),
            key=_canonical_sort_key,
        )
        isolated_sentinel = len(all_records) - masked_padding - len(valid_records)
        dim = len(FEATURE_NAMES)

        if not valid_records:
            zeros = (0.0,) * dim
            floors = (policy.min_scale_floor,) * dim
            dead = (True,) * dim
            return FeatureScaleStats(
                policy_version=policy.policy_version,
                feature_names=FEATURE_NAMES,
                anchors=zeros,
                means=zeros,
                stds=floors,
                dead_channel_mask=dead,
                valid_sample_count=0,
                masked_padding_count=masked_padding,
                isolated_sentinel_count=isolated_sentinel,
            )

        anchors = valid_records[0].feature_tuple()
        n = len(valid_records)
        means_list: list[float] = []
        stds_list: list[float] = []
        dead_list: list[bool] = []

        for col in range(dim):
            anchor = anchors[col]
            shifted = [r.feature_tuple()[col] - anchor for r in valid_records]
            mean_shift = math.fsum(shifted) / n
            mean_val = anchor + mean_shift
            sq_devs = [(val - mean_shift) * (val - mean_shift) for val in shifted]
            variance = max(0.0, math.fsum(sq_devs) / n)
            std_val = math.sqrt(variance)
            is_dead = std_val < policy.min_scale_floor
            dead_list.append(is_dead)
            means_list.append(mean_val)
            stds_list.append(policy.min_scale_floor if is_dead else std_val)

        return FeatureScaleStats(
            policy_version=policy.policy_version,
            feature_names=FEATURE_NAMES,
            anchors=anchors,
            means=tuple(means_list),
            stds=tuple(stds_list),
            dead_channel_mask=tuple(dead_list),
            valid_sample_count=n,
            masked_padding_count=masked_padding,
            isolated_sentinel_count=isolated_sentinel,
        )

    def transform_record(
        self,
        record: SinterTelemetryRecord,
        stats: FeatureScaleStats,
        policy: SinterPolicyVersion,
    ) -> ScaledBallSample:
        """Transform a single telemetry record; masked slots emit strict zero vectors."""
        if stats.policy_version != policy.policy_version:
            raise ValueError(
                f"stats policy {stats.policy_version!r} does not match active {policy.policy_version!r}"
            )
        dim = len(FEATURE_NAMES)
        if not _is_valid_record(record):
            reason = "PAD" if record.is_padding else record.sentinel_tag
            return ScaledBallSample(
                sample_id=record.sample_id,
                basket_id=record.basket_id,
                soak_ts_ms=record.soak_ts_ms,
                scaled_features=(0.0,) * dim,
                target_density_pct=0.0,
                active_weight=0.0,
                is_masked=True,
                mask_reason=reason,
                policy_version=policy.policy_version,
            )

        raw_feats = record.feature_tuple()
        scaled: list[float] = []
        for col in range(dim):
            if stats.dead_channel_mask[col]:
                # Dead thermocouple channel holds zero variance; clamp residual contribution to 0.0
                scaled.append(0.0)
            else:
                denom = max(stats.stds[col], policy.min_scale_floor)
                # Subtract anchor before mean_shift to avoid large-offset cancellation
                mean_shift = stats.means[col] - stats.anchors[col]
                centered = (raw_feats[col] - stats.anchors[col]) - mean_shift
                scaled.append(centered / denom)

        return ScaledBallSample(
            sample_id=record.sample_id,
            basket_id=record.basket_id,
            soak_ts_ms=record.soak_ts_ms,
            scaled_features=tuple(scaled),
            target_density_pct=record.target_density_pct,
            active_weight=1.0,
            is_masked=False,
            mask_reason="OK",
            policy_version=policy.policy_version,
        )

    def transform_slice(
        self,
        batch_slice: MicroBatchSlice,
        stats: FeatureScaleStats,
        policy: SinterPolicyVersion,
    ) -> ScaledMicroBatch:
        """Transform every record in a micro-batch slice using consistent scale stats."""
        scaled_samples = tuple(
            self.transform_record(rec, stats, policy) for rec in batch_slice.records
        )
        valid_cnt = sum(1 for s in scaled_samples if not s.is_masked)
        masked_cnt = len(scaled_samples) - valid_cnt
        return ScaledMicroBatch(
            slice_idx=batch_slice.slice_idx,
            samples=scaled_samples,
            stats_snapshot=stats,
            policy_version=policy.policy_version,
            valid_count=valid_cnt,
            masked_count=masked_cnt,
        )
