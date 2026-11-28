import numpy as np
import pytest

from src.evaluation.router_diagnostics import (
    compute_ari,
    compute_nmi,
    permutation_test_nmi,
)


class TestComputeNmi:
    def test_perfect_correspondence_gives_nmi_of_one(self):
        router = [0, 0, 1, 1, 2, 2]
        reference = ["chanA", "chanA", "chanB", "chanB", "chanC", "chanC"]
        assert abs(compute_nmi(router, reference) - 1.0) < 1e-9

    def test_perfect_correspondence_holds_even_with_relabeled_clusters(self):
        # NMI must be invariant to which integer label the router happens
        # to use for a cluster -- cluster "0" vs "chanA" is still perfect
        # correspondence even though the labels don't match textually
        router = [2, 2, 0, 0, 1, 1]  # same partition structure, different integer labels
        reference = ["chanA", "chanA", "chanB", "chanB", "chanC", "chanC"]
        assert abs(compute_nmi(router, reference) - 1.0) < 1e-9

    def test_constant_router_assignment_gives_nmi_of_zero(self):
        # a router that always picks the same expert regardless of input
        # has zero entropy -- mutual information with anything is trivially
        # zero. A clean, deterministic negative control (no randomness).
        router = [0, 0, 0, 0, 0, 0]
        reference = ["chanA", "chanB", "chanA", "chanC", "chanB", "chanC"]
        assert compute_nmi(router, reference) == 0.0

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError, match="same length"):
            compute_nmi([0, 1], [0, 1, 2])


class TestComputeAri:
    def test_perfect_correspondence_gives_ari_of_one(self):
        router = [0, 0, 1, 1]
        reference = ["a", "a", "b", "b"]
        assert abs(compute_ari(router, reference) - 1.0) < 1e-9

    def test_constant_router_gives_ari_at_or_below_zero(self):
        router = [0, 0, 0, 0]
        reference = ["a", "b", "a", "b"]
        assert compute_ari(router, reference) <= 0.0 + 1e-9


class TestPermutationTestNmi:
    def test_perfect_correspondence_gives_very_small_p_value(self):
        # deterministic positive control: router EXACTLY equals reference
        # structure -> NMI = 1.0 exactly, which a random shuffle of a
        # reasonably-sized, multi-class reference essentially never
        # reproduces -> p-value should hit (or nearly hit) the minimum
        # possible value, 1/(n_permutations+1).
        rng = np.random.default_rng(0)
        n = 60
        reference = rng.choice(["chanA", "chanB", "chanC", "chanD"], size=n)
        router = np.array([{"chanA": 0, "chanB": 1, "chanC": 2, "chanD": 3}[c] for c in reference])

        result = permutation_test_nmi(router, reference, n_permutations=500, seed=1)
        assert abs(result.observed_nmi - 1.0) < 1e-9
        assert result.p_value <= 2 / 501  # at or near the minimum achievable p-value

    def test_constant_router_gives_large_p_value(self):
        # deterministic negative control: a constant router has NMI=0
        # against every possible shuffle too (entropy is always 0), so the
        # observed value sits squarely inside its own null distribution --
        # definitely not significant, and this doesn't depend on random luck.
        router = np.zeros(50, dtype=int)
        rng = np.random.default_rng(2)
        reference = rng.choice(["chanA", "chanB", "chanC"], size=50)

        result = permutation_test_nmi(router, reference, n_permutations=200, seed=3)
        assert result.observed_nmi == 0.0
        assert result.p_value > 0.5  # observed sits at/inside the null distribution, not in its tail

    def test_null_distribution_summary_stats_are_sane(self):
        rng = np.random.default_rng(4)
        n = 40
        reference = rng.choice(["low", "med", "high"], size=n)
        router = rng.integers(0, 3, size=n)  # genuinely unrelated to reference

        result = permutation_test_nmi(router, reference, n_permutations=300, seed=5)
        assert result.null_mean >= 0.0
        assert result.null_std >= 0.0
        assert 0.0 <= result.p_value <= 1.0
        assert result.n_permutations == 300

    def test_reproducible_given_same_seed(self):
        rng = np.random.default_rng(6)
        n = 30
        reference = rng.choice(["a", "b"], size=n)
        router = rng.integers(0, 2, size=n)

        r1 = permutation_test_nmi(router, reference, n_permutations=100, seed=99)
        r2 = permutation_test_nmi(router, reference, n_permutations=100, seed=99)
        assert r1.p_value == r2.p_value
        assert r1.null_mean == r2.null_mean

    def test_more_permutations_gives_finer_grained_minimum_p_value(self):
        rng = np.random.default_rng(7)
        n = 40
        reference = rng.choice(["chanA", "chanB", "chanC"], size=n)
        router = np.array([{"chanA": 0, "chanB": 1, "chanC": 2}[c] for c in reference])  # perfect correspondence

        result_few = permutation_test_nmi(router, reference, n_permutations=50, seed=8)
        result_many = permutation_test_nmi(router, reference, n_permutations=2000, seed=8)
        # both should be small (perfect correspondence), but the achievable
        # minimum p-value shrinks as n_permutations grows
        assert result_many.p_value <= result_few.p_value + 1e-9
