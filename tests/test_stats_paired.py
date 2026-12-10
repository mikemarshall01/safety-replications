"""Tests for paired_cluster_diff_ci, auroc and bootstrap_se."""
import time

import numpy as np
import pytest

from common.stats import auroc, bootstrap_ci, bootstrap_se, coverage, paired_cluster_diff_ci


def test_auroc_worked_example():
    """Rank formula gives 0.75 on a worked example."""
    assert auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75


def test_auroc_ties_count_half():
    """Bug caught: ties counted as wins (would give 1.0)."""
    assert auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert auroc([1.0, 1.0, 0.0], [1, 0, 0]) == 0.75


@pytest.mark.parametrize("labels", [[1, 1, 1], [0, 0, 0]])
def test_auroc_one_class_raises(labels):
    """A missing class has no defined AUROC."""
    with pytest.raises(ValueError):
        auroc([0.1, 0.2, 0.3], labels)


def test_paired_diff_shares_one_draw_between_arms():
    """Bug caught: separate draws per arm would give a spread; one shared draw gives exactly 0."""
    out = paired_cluster_diff_ci([0, 10], [10, 10], [0, 10], [10, 10], seed=1)
    assert out == (0.0, 0.0, 0.0)


def test_paired_diff_finds_planted_difference():
    """30 clusters x 5 trials, rates 0.50 and 0.25: interval holds 0.25 and excludes 0."""
    rng = np.random.default_rng(3)
    k_a, k_b = rng.binomial(5, 0.50, 30), rng.binomial(5, 0.25, 30)
    n = np.full(30, 5)
    point, low, high = paired_cluster_diff_ci(k_a, n, k_b, n, seed=3)
    assert low <= 0.25 <= high
    assert low > 0
    assert low <= point <= high


def test_paired_diff_drops_empty_resamples_and_gives_nan_when_many():
    """With one valid cluster in 30, most resamples have no valid count in arm a: bounds are nan."""
    n_a = np.zeros(30)
    n_a[0] = 5
    point, low, high = paired_cluster_diff_ci(np.zeros(30), n_a, np.zeros(30), np.full(30, 5), seed=0)
    assert point == 0.0
    assert np.isnan(low) and np.isnan(high)


def test_paired_diff_is_fast():
    """The coverage checks call it thousands of times: 50 calls on 30 clusters under 5 seconds."""
    n = np.full(30, 5)
    k = np.random.default_rng(0).binomial(5, 0.3, 30)
    start = time.perf_counter()
    for i in range(50):
        paired_cluster_diff_ci(k, n, k, n, seed=i)
    assert time.perf_counter() - start < 5


def test_bootstrap_se_constant_is_zero():
    """All resamples equal: exactly 0.0."""
    assert bootstrap_se([1.0, 1.0, 1.0]) == 0.0
    assert bootstrap_se([0.1, 0.1, 0.1]) == 0.0


def test_bootstrap_se_of_mean_matches_theory():
    """400 standard normal draws: standard error of the mean is about 1/20 = 0.05."""
    values = np.random.default_rng(5).standard_normal(400)
    assert 0.04 < bootstrap_se(values) < 0.06


def test_bootstrap_se_draws_rows_as_bootstrap_ci_does():
    """Bug caught: a different draw scheme. The resamples seen by `stat` are identical in both."""
    values = np.arange(10.0)
    seen_ci, seen_se = [], []
    bootstrap_ci(values, stat=lambda x: seen_ci.append(x.copy()) or x.mean(), resamples=50, seed=7)
    bootstrap_se(values, stat=lambda x: seen_se.append(x.copy()) or x.mean(), resamples=50, seed=7)
    assert all(np.array_equal(a, b) for a, b in zip(seen_ci, seen_se))
    assert len(seen_ci) == len(seen_se) == 50


def test_coverage_of_paired_cluster_diff_on_null_design_a():
    """Null design (a): 30 variants x 5 trials per arm, Beta rates (a+b=9, mean 0.3), same rate in both arms.

    The interval must cover the true difference 0 in at least 93% of 1,000 simulations.
    """
    def simulate(rng):
        p = rng.beta(0.3 * 9, 0.7 * 9, 30)
        return rng.binomial(5, p), rng.binomial(5, p)

    def interval(data):
        k_a, k_b = data
        n = np.full(30, 5)
        _, low, high = paired_cluster_diff_ci(k_a, n, k_b, n, seed=0)
        return low, high

    assert coverage(simulate, interval, 0.0, sims=1000, seed=0) >= 0.93


def test_bootstrap_se_uses_ddof_1():
    """Catches the population standard deviation (ddof=0) in place of the sample one (ddof=1)."""
    values = np.array([0.0, 1.0, 3.0, 7.0])
    draws = np.random.default_rng(4).integers(0, 4, size=(200, 4))
    expected = float(np.std([values[i].mean() for i in draws], ddof=1))
    assert bootstrap_se(values, resamples=200, seed=4) == pytest.approx(expected, rel=1e-12)
