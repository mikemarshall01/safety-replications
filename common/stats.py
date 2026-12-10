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


def _needed(p0: float, d: float, n: int, za: float, zb: float) -> float:
    """Gap a two-sided two-proportion test at n per group needs to see p0 against p0 + d (d is signed)."""
    p1 = p0 + d
    se0 = np.sqrt(2 * (p0 + d / 2) * (1 - p0 - d / 2) / n)
    se1 = np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n)
    return za * se0 + zb * se1


def detectable_difference(p0: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8,
                          direction: str | None = None) -> float | None:
    """Smallest change from a base rate p0 that a two-sided two-proportion test could detect (normal approximation).

    direction=None (the default, kept for existing callers): a rise, and if no rise up to 100% can be detected it
    returns the room left (1 - p0), which is a ceiling, not a detectable gap. Prefer direction="rise" or "drop":
    these return None when the change cannot be seen, because even a move all the way to 100% or 0% would be too
    small. detectable_text() turns the result into words.
    """
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    if direction is None:
        lo, hi = 0.0, 1.0 - p0
        for _ in range(60):
            d = (lo + hi) / 2
            lo, hi = (d, hi) if d < _needed(p0, d, n_per_group, za, zb) else (lo, d)
        return float((lo + hi) / 2)
    if direction not in ("rise", "drop"):
        raise ValueError(f"direction must be 'rise' or 'drop', not {direction!r}")
    sign, room = (1.0, 1.0 - p0) if direction == "rise" else (-1.0, p0)
    if room <= 0 or room < _needed(p0, sign * room, n_per_group, za, zb):
        return None
    lo, hi = 0.0, room
    for _ in range(60):
        d = (lo + hi) / 2
        lo, hi = (d, hi) if d < _needed(p0, sign * d, n_per_group, za, zb) else (lo, d)
    return float((lo + hi) / 2)


def detectable_text(p0: float, n_per_group: int, direction: str, alpha: float = 0.05, power: float = 0.8) -> str:
    """The smallest detectable change in words, e.g. "11 points" or "cannot be seen (a rise from 97% is at most 3 points)"."""
    d = detectable_difference(p0, n_per_group, alpha, power, direction)
    if d is None:
        room = (1 - p0) if direction == "rise" else p0
        return f"cannot be seen (a {direction} from {100 * p0:.0f}% is at most {100 * room:.0f} points)"
    return f"{100 * d:.0f} points"


def paired_cluster_diff_ci(k_a, n_a, k_b, n_b, *, resamples: int = 10_000, level: float = 0.95,
                           seed: int = 0) -> tuple[float, float, float]:
    """Percentile interval for sum(k_a)/sum(n_a) - sum(k_b)/sum(n_b), resampling whole clusters.

    One entry per cluster in each array. The same cluster draw is used for both arms, so a
    difference between clusters that is shared by the arms cancels. A resample in which either arm
    has no valid count is dropped; if more than 1% are dropped the bounds are nan.
    """
    k_a, n_a, k_b, n_b = (np.asarray(x, dtype=float) for x in (k_a, n_a, k_b, n_b))
    n_clusters = len(k_a)
    point = float("nan")
    if n_a.sum() > 0 and n_b.sum() > 0:
        point = float(k_a.sum() / n_a.sum() - k_b.sum() / n_b.sum())
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(resamples, n_clusters))
    den_a, den_b = n_a[draws].sum(axis=1), n_b[draws].sum(axis=1)
    valid = (den_a > 0) & (den_b > 0)
    if (resamples - valid.sum()) / resamples > 0.01:
        return point, float("nan"), float("nan")
    diffs = k_a[draws][valid].sum(axis=1) / den_a[valid] - k_b[draws][valid].sum(axis=1) / den_b[valid]
    lo, hi = np.quantile(diffs, [(1 - level) / 2, 0.5 + level / 2])
    return point, float(lo), float(hi)


def coverage(simulate, interval, truth: float, *, sims: int = 1000, seed: int = 0) -> float:
    """Share of simulations whose interval holds the true value (null-data check of an interval).

    `simulate(rng)` returns one data set; `interval(data)` returns (low, high). A nan bound
    does not cover.
    """
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(sims):
        low, high = interval(simulate(rng))
        hits += bool(low <= truth <= high)
    return hits / sims


def auroc(scores, labels) -> float:
    """Probability that a positive scores above a negative, ties counted half (rank formula)."""
    from scipy.stats import rankdata

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("auroc needs at least one positive and one negative label")
    ranks = rankdata(scores)
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_se(values, stat=np.mean, *, resamples: int = 10_000, seed: int = 0) -> float:
    """Standard deviation (ddof=1) of `stat` over bootstrap resamples of the rows of `values`.

    The rows are drawn exactly as `bootstrap_ci` draws them. Returns 0.0 when every resample
    gives the same value (avoids rounding noise from the standard deviation of equal numbers).
    """
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    draws = rng.integers(0, len(values), size=(resamples, len(values)))
    stats = np.array([stat(values[i]) for i in draws])
    if np.all(stats == stats[0]):
        return 0.0
    return float(np.std(stats, ddof=1))
