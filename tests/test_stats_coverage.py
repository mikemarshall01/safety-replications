"""coverage: the null-data check of an interval that notebook 04 runs on its Wilson intervals."""
import numpy as np

from common.stats import coverage, wilson_interval


def test_coverage_counts_only_intervals_holding_truth():
    """Truth 5: 2 of 4 intervals hold it."""
    intervals = iter([(4, 6), (6, 7), (0, 5), (1, 2)])
    assert coverage(lambda rng: None, lambda data: next(intervals), 5.0, sims=4) == 0.5


def test_coverage_passes_one_rng_seeded_by_seed():
    """The simulation receives default_rng(seed) and the same stream continues across sims."""
    draws = []
    coverage(lambda rng: draws.append(rng.random()), lambda d: (0, 1), 0.5, sims=3, seed=11)
    rng = np.random.default_rng(11)
    assert draws == [rng.random() for _ in range(3)]


def test_coverage_of_wilson_at_200_and_0_3():
    """Wilson 95% at n=200, true rate 0.3, 1,000 simulations, seed 0: between 0.93 and 0.97."""
    result = coverage(lambda rng: int(rng.binomial(200, 0.3)), lambda k: wilson_interval(k, 200), 0.3, sims=1000, seed=0)
    assert 0.93 <= result <= 0.97
