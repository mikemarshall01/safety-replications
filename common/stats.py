"""Small statistics helpers shared by the notebooks."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def wilson_interval(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a rate."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = norm.ppf(0.5 + level / 2)
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (float(centre - half), float(centre + half))


def bootstrap_ci(values: np.ndarray, stat=np.mean, resamples: int = 10_000, level: float = 0.95,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for a statistic of one sample."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    draws = rng.integers(0, len(values), size=(resamples, len(values)))
    stats = np.array([stat(values[i]) for i in draws])
    lo, hi = np.quantile(stats, [(1 - level) / 2, 0.5 + level / 2])
    return float(lo), float(hi)


def detectable_difference(p0: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest rise over a baseline rate p0 that a two-sided two-proportion test could detect (normal approximation)."""
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    lo, hi = 0.0, 1.0 - p0
    for _ in range(60):
        d = (lo + hi) / 2
        p1 = p0 + d
        se0 = np.sqrt(2 * (p0 + d / 2) * (1 - p0 - d / 2) / n_per_group)
        se1 = np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n_per_group)
        needed = (za * se0 + zb * se1)
        lo, hi = (d, hi) if d < needed else (lo, d)
    return float((lo + hi) / 2)
