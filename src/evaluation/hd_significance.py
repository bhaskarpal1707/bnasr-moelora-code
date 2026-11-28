"""
H_d (Section 4.9): is the WER reduction of the gated model over static
significantly LARGER on low-NISQA-tertile audio than on high-tertile audio?
This is a claim about a DIFFERENCE between two corpus-level statistics
(WER reduction is itself already a difference of two pooled WERs), so a
plain per-utterance test doesn't directly apply -- resampled here via an
independent-samples bootstrap over utterances within each tier.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_wer


@dataclasses.dataclass
class TierReductionTestResult:
    reduction_low: float
    reduction_high: float
    observed_diff: float          # reduction_low - reduction_high
    p_value: float                 # one-sided: P(bootstrap diff <= 0)
    ci_low: float
    ci_high: float
    n_bootstrap: int


def _wer_reduction(refs: list[str], hyp_static: list[str], hyp_gated: list[str]) -> float:
    return compute_wer(hyp_static, refs) - compute_wer(hyp_gated, refs)


def bootstrap_test_tier_reduction_difference(
    df: pd.DataFrame,
    *,
    tier_col: str = "nisqa_tertile",
    ref_col: str = "gold_transcript",
    static_hyp_col: str = "hyp_static",
    gated_hyp_col: str = "hyp_gated",
    low_tier: str = "low",
    high_tier: str = "high",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> TierReductionTestResult:
    """df: one row per D_test clip, with BOTH models' hypotheses for that
    clip plus its gold reference and NISQA tertile -- i.e. the natural
    shape once real evaluation (Section 4.8) has been run for both the
    static and gated model variants over the same test set.

    Bootstrap: resample utterance indices WITH replacement, independently
    within each tier (low and high are different, non-overlapping subsets
    of D_test, so their resampling is independent), recompute the WER
    reduction for each resample, and record the difference. Repeated
    n_bootstrap times to build an empirical distribution of the difference;
    p-value is the one-sided fraction of bootstrap differences at or below
    zero (i.e., how often the bootstrap does NOT support "low tier benefits
    more").
    """
    low_df = df[df[tier_col] == low_tier].reset_index(drop=True)
    high_df = df[df[tier_col] == high_tier].reset_index(drop=True)
    if len(low_df) == 0 or len(high_df) == 0:
        raise ValueError(f"Need at least one clip in both '{low_tier}' and '{high_tier}' tiers")

    observed_reduction_low = _wer_reduction(low_df[ref_col].tolist(), low_df[static_hyp_col].tolist(), low_df[gated_hyp_col].tolist())
    observed_reduction_high = _wer_reduction(high_df[ref_col].tolist(), high_df[static_hyp_col].tolist(), high_df[gated_hyp_col].tolist())
    observed_diff = observed_reduction_low - observed_reduction_high

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        low_idx = rng.integers(0, len(low_df), size=len(low_df))
        high_idx = rng.integers(0, len(high_df), size=len(high_df))
        low_sample = low_df.iloc[low_idx]
        high_sample = high_df.iloc[high_idx]

        red_low = _wer_reduction(low_sample[ref_col].tolist(), low_sample[static_hyp_col].tolist(), low_sample[gated_hyp_col].tolist())
        red_high = _wer_reduction(high_sample[ref_col].tolist(), high_sample[static_hyp_col].tolist(), high_sample[gated_hyp_col].tolist())
        diffs[i] = red_low - red_high

    p_value = float(np.mean(diffs <= 0))
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])

    return TierReductionTestResult(
        reduction_low=observed_reduction_low, reduction_high=observed_reduction_high,
        observed_diff=observed_diff, p_value=p_value,
        ci_low=float(ci_low), ci_high=float(ci_high), n_bootstrap=n_bootstrap,
    )
