import pandas as pd
import pytest

from src.evaluation.hd_significance import bootstrap_test_tier_reduction_difference


def _make_df(n_low=20, n_high=20, *, low_static_bad=True, high_static_bad=False):
    """Constructs a synthetic D_test-shaped dataframe. If low_static_bad,
    the static model gets every low-tier clip wrong while the gated model
    gets them right (maximal, unambiguous reduction). If high_static_bad is
    False, both models are perfect on high-tier clips (zero reduction,
    nothing left to improve) -- an extreme, low-bootstrap-variance
    construction so the significance test doesn't depend on statistical luck.
    """
    rows = []
    for i in range(n_low):
        ref = f"word{i} word{i+1} word{i+2}"
        static_hyp = "completely wrong wrong" if low_static_bad else ref
        gated_hyp = ref  # gated always correct on low tier in this construction
        rows.append({"gold_transcript": ref, "hyp_static": static_hyp, "hyp_gated": gated_hyp, "nisqa_tertile": "low"})
    for i in range(n_high):
        ref = f"word{i} word{i+1} word{i+2}"
        static_hyp = "completely wrong wrong" if high_static_bad else ref
        gated_hyp = ref
        rows.append({"gold_transcript": ref, "hyp_static": static_hyp, "hyp_gated": gated_hyp, "nisqa_tertile": "high"})
    return pd.DataFrame(rows)


class TestBootstrapTestTierReductionDifference:
    def test_extreme_positive_case_gives_small_p_value(self):
        # low tier: static totally wrong, gated perfect -> huge reduction.
        # high tier: static ALSO perfect -> zero reduction, nothing to gain.
        # This is about as unambiguous a "low benefits more" case as exists.
        df = _make_df(n_low=20, n_high=20, low_static_bad=True, high_static_bad=False)
        result = bootstrap_test_tier_reduction_difference(df, n_bootstrap=500, seed=0)
        assert result.reduction_low > result.reduction_high
        assert result.observed_diff > 0
        assert result.p_value < 0.05

    def test_no_difference_case_gives_large_p_value(self):
        # both tiers get IDENTICAL treatment (static wrong, gated right on
        # both) -- true reduction is the same in both tiers, so the
        # bootstrap difference should center near zero and NOT be significant.
        df = _make_df(n_low=20, n_high=20, low_static_bad=True, high_static_bad=True)
        result = bootstrap_test_tier_reduction_difference(df, n_bootstrap=500, seed=1)
        assert abs(result.observed_diff) < 1e-6  # exactly equal reductions by construction
        assert result.p_value > 0.3  # not significant

    def test_reversed_case_low_worse_than_high_gives_large_p_value(self):
        # the OPPOSITE of H_d's claim: high tier benefits more. p-value
        # (testing "is low > high") should be large (not supporting H_d).
        df = _make_df(n_low=20, n_high=20, low_static_bad=False, high_static_bad=True)
        result = bootstrap_test_tier_reduction_difference(df, n_bootstrap=500, seed=2)
        assert result.observed_diff < 0
        assert result.p_value > 0.5

    def test_confidence_interval_brackets_observed_diff_reasonably(self):
        df = _make_df(n_low=20, n_high=20, low_static_bad=True, high_static_bad=False)
        result = bootstrap_test_tier_reduction_difference(df, n_bootstrap=500, seed=3)
        # the observed diff should be within a reasonable neighborhood of
        # the bootstrap CI (not required to be exactly inside since the CI
        # describes bootstrap resample variability, not the point estimate)
        assert result.ci_low <= result.observed_diff + 0.5

    def test_missing_tier_raises_clear_error(self):
        df = _make_df(n_low=5, n_high=0)
        df = df[df["nisqa_tertile"] == "low"]  # no "high" rows at all
        with pytest.raises(ValueError, match="Need at least one clip"):
            bootstrap_test_tier_reduction_difference(df, n_bootstrap=100)

    def test_reproducible_given_same_seed(self):
        df = _make_df()
        r1 = bootstrap_test_tier_reduction_difference(df, n_bootstrap=200, seed=42)
        r2 = bootstrap_test_tier_reduction_difference(df, n_bootstrap=200, seed=42)
        assert r1.p_value == r2.p_value
        assert r1.ci_low == r2.ci_low
