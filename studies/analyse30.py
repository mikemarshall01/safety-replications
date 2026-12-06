"""Measures and scoring rules for notebook 30 (Concepts in a tree). Every verdict in the notebook comes from a function here.

Inputs are unembedding rows (gamma, one row per token), their mean and covariance, and a concept table (WordNet concepts as token sets).
The estimator is Park et al.'s (arXiv 2406.01506, section 5.1): whiten the rows, then for a set of words take
l = (g~ . m) g~ with g~ = pinv(Cov_LW) m / norm and Cov_LW the Ledoit-Wolf covariance of those words. Differences from the paper, and the
scoring rules, are in prereg/2026-12-04-replication-30.md (Deviations, entry 1). Nothing here needs a model or a GPU.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "30" / "derived"
DERIVED_PILOT = ROOT / "data" / "30" / "plumbing"
TABLE = ROOT / "data" / "30" / "concept_table.csv"
PLUMBING = ROOT / "data" / "pythia" / "plumbing" / "30"

SPLIT_SEEDS = (3001, 3002, 3003)   # word splits
SHUFFLE_SEED = 3004                # the shuffled tree
BOOT_SEED_GAP, BOOT_SEED_RHO, NULL_SEED = 3007, 3008, 3009
BOOT = 1000
NULL_PERMS = 20                    # row permutations behind a scored interval: seeds NULL_SEED to NULL_SEED + 19 (entry 4 of the prediction file)
LAMBDA = 1e-3                      # ridge as a fraction of the mean eigenvalue
EQUAL_WORDS = 10                   # words per concept in the equal-words analysis (5 train, 5 test)
MIN_AUROC = 0.6                    # a concept whose best AUROC is below this has no onset


# ---------------------------------------------------------------- whitening and the estimator
def whitener(cov: np.ndarray, lam_frac: float | None = LAMBDA) -> np.ndarray | None:
    """(Cov + lam I)^(-1/2), lam = lam_frac times the mean eigenvalue. None means the plain inner product (no whitening)."""
    if lam_frac is None:
        return None
    ev, V = np.linalg.eigh(np.asarray(cov, dtype=np.float64))
    ev = np.clip(ev, 0, None)
    lam = lam_frac * ev.mean()
    return (V / np.sqrt(ev + lam)) @ V.T


def rows(gamma, mean, W: np.ndarray | None, ids) -> np.ndarray:
    """Centred (and whitened) rows for the token ids, float64."""
    x = np.asarray(gamma[np.asarray(ids)], dtype=np.float64) - np.asarray(mean, dtype=np.float64)
    return x if W is None else x @ W


def lw_shrinkage(Xc: np.ndarray) -> tuple[float, float]:
    """Ledoit-Wolf shrinkage and target scale mu of centred rows, as scikit-learn computes them, but through the n by n Gram matrix."""
    n, d = Xc.shape
    sq = (Xc ** 2).sum(1)
    tr = sq.sum() / n
    mu = tr / d
    if n > d:        # the Frobenius norm of X X' equals that of X'X, so the d by d matrix replaces the n by n one (a concept with 100,000 words would need 80 GB)
        delta_ = ((Xc.T @ Xc) ** 2).sum() / n ** 2
    else:
        delta_ = ((Xc @ Xc.T) ** 2).sum() / n ** 2
    beta_ = (sq ** 2).sum()
    beta = (beta_ / n - delta_) / (d * n)
    delta = (delta_ - 2.0 * mu * tr + d * mu ** 2) / d
    beta = min(beta, delta)
    return (0.0 if beta == 0 else beta / delta), mu


def lda_vector(X: np.ndarray) -> np.ndarray:
    """The paper's concept vector for the words X (n, d): l = (g~ . m) g~, g~ = pinv(Cov_LW) m / norm, m the mean of X."""
    n, d = X.shape
    m = X.mean(0)
    if n < 2:
        return m
    Xc = X - m
    s, mu = lw_shrinkage(Xc)
    a, b = (1 - s) / n, s * mu
    if a <= 0:                                             # full shrinkage: the covariance is mu I
        v = m / b
    elif s < 1e-8 or mu <= 0:                              # no shrinkage: a true pseudo-inverse, through the SVD of the words
        _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
        k = sv > 1e-10 * sv.max()
        v = Vt[k].T @ ((Vt[k] @ m) / (a * sv[k] ** 2))
    elif n < d:                                            # Woodbury: (bI + a X'X)^-1 m through the n by n system
        v = (m - Xc.T @ np.linalg.solve((b / a) * np.eye(n) + Xc @ Xc.T, Xc @ m)) / b
    else:
        v = np.linalg.solve(a * (Xc.T @ Xc) + b * np.eye(d), m)
    g = v / np.linalg.norm(v)
    return (g @ m) * g


def vectors(G: np.ndarray, sets: list[np.ndarray]) -> np.ndarray:
    return np.stack([lda_vector(G[s]) for s in sets])


def half(rng: np.random.Generator, idx: np.ndarray) -> np.ndarray:
    """A random half of a concept's words (n // 2, at least 2), sorted, so two halves with the same words give the same vector."""
    return np.sort(rng.permutation(idx)[: max(len(idx) // 2, 2)])


# ---------------------------------------------------------------- concepts, pairs, controls
@dataclass
class Concepts:
    names: list[str]
    sets: list[np.ndarray]     # positions into the rows array G for each concept's tokens
    pairs: np.ndarray          # (P, 2): child index, parent index
    shuf: np.ndarray           # (P,): the shuffled parent of each pair (a concept index)
    unrel: np.ndarray | None = None   # (P, 2): two concepts with no token in common, as (parent, child); the unrelated-pairs control


def shuffled_parents(n_concepts: int, pairs: np.ndarray, seed: int = SHUFFLE_SEED) -> np.ndarray:
    """For every pair, a random other concept as the parent: not the child and not its true parent."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(pairs), dtype=int)
    for i, (c, p) in enumerate(pairs):
        while True:
            q = int(rng.integers(0, n_concepts))
            if q != c and q != p:
                out[i] = q
                break
    return out


UNRELATED_SEED = 3005


def unrelated_pairs(sets: list[np.ndarray], n: int, seed: int = UNRELATED_SEED) -> np.ndarray:
    """n pairs of kept concepts (a, b) with no token in common, drawn at random. Same draw on every call with the same seed."""
    rng = np.random.default_rng(seed)
    out = []
    k = len(sets)
    while len(out) < n:
        a, b = (int(x) for x in rng.integers(0, k, 2))
        if a != b and not np.intersect1d(sets[a], sets[b]).size:
            out.append((a, b))
    return np.array(out)


def same_set_pairs(sets: list[np.ndarray], pairs: np.ndarray) -> int:
    """Pairs whose child and parent have exactly the same token set (a child that adds no word to its parent)."""
    return int(sum(np.array_equal(np.sort(sets[c]), np.sort(sets[p])) for c, p in pairs))


def cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def pair_cosines(G: np.ndarray, C: Concepts, seed: int, whole: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """cos(l_parent, l_child - l_parent) for every true pair and for its shuffled parent. See pair_cosines_all."""
    r = pair_cosines_all(G, C, seed, whole)
    return r["true"], r["shuf"]


def pair_cosines_all(G: np.ndarray, C: Concepts, seed: int, whole: bool = False) -> dict:
    """cos(l_parent, l_child - l_parent) for every true pair, its shuffled parent and (if C.unrel is set) the unrelated pairs.

    whole=False (the scored version): the parent's vector comes from one random half of its words and the child's from an independent
    random half of its own. whole=True: both from all their words (the paper's non-split version, shown beside).
    """
    rng = np.random.default_rng(seed)
    if whole:
        Ha = Hb = [np.sort(s) for s in C.sets]
        La = Lb = vectors(G, Ha)
    else:
        Ha = [half(rng, s) for s in C.sets]    # used when a concept is the parent
        Hb = [half(rng, s) for s in C.sets]    # used when it is the child
        La, Lb = vectors(G, Ha), vectors(G, Hb)

    def stat(p: np.ndarray, c: np.ndarray) -> np.ndarray:
        """cos(l_p, l_c - l_p); NaN where the two halves are the same words (entry 2, point 2: no angle, left out of the mean)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            v = cos(La[p], Lb[c] - La[p])
        v[np.array([np.array_equal(Ha[i], Hb[j]) for i, j in zip(p, c)], dtype=bool)] = np.nan
        return v

    child, parent = C.pairs[:, 0], C.pairs[:, 1]
    out = {"true": stat(parent, child), "shuf": stat(C.shuf, child)}
    if C.unrel is not None:
        out["unrel"] = stat(C.unrel[:, 0], C.unrel[:, 1])
    return out


def excess_vector(real_true, real_shuf, null_true, null_shuf) -> np.ndarray:
    """Per-pair excess: (|shuffled| - |true|) on real rows minus the same on permuted rows. NaN where a pair has no angle."""
    ex = (np.abs(real_shuf) - np.abs(real_true)) - (np.abs(null_shuf) - np.abs(null_true))
    return ex


def diff_interval(ex_a: np.ndarray, ex_b: np.ndarray, seed: int = BOOT_SEED_GAP, boot: int = BOOT) -> dict:
    """Mean of ex_a minus ex_b over the pairs finite in both, with a 95% bootstrap interval (the same resampling seed as excess_gap)."""
    ok = np.isfinite(ex_a) & np.isfinite(ex_b)
    d = (np.asarray(ex_a)[ok] - np.asarray(ex_b)[ok])
    idx = np.random.default_rng(seed).integers(0, len(d), (boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return {"diff": float(d.mean()), "diff_lo": float(lo), "diff_hi": float(hi)}


def excess_gap(real_true, real_shuf, null_true, null_shuf, seed: int = BOOT_SEED_GAP, boot: int = BOOT) -> dict:
    """Raw gap (shuffled minus true, mean |cos|), the same gap with the rows permuted, and their difference (the excess gap).

    All four inputs are per pair (already averaged over the word splits). The interval is a bootstrap over pairs that resamples the
    same pairs in every term.
    """
    ok = np.isfinite(real_true) & np.isfinite(real_shuf) & np.isfinite(null_true) & np.isfinite(null_shuf)   # a pair whose two halves coincide has no angle
    n_all = len(ok)
    real_true, real_shuf, null_true, null_shuf = (np.asarray(v)[ok] for v in (real_true, real_shuf, null_true, null_shuf))
    real = np.abs(real_shuf) - np.abs(real_true)
    null = np.abs(null_shuf) - np.abs(null_true)
    ex = real - null
    rng = np.random.default_rng(seed)
    n = len(ex)
    idx = rng.integers(0, n, (boot, n))
    out = {"n_pairs": n, "n_pairs_dropped": n_all - n, "mean_abs_true": float(np.abs(real_true).mean()), "mean_abs_shuf": float(np.abs(real_shuf).mean()),
           "mean_abs_null_true": float(np.abs(null_true).mean()), "mean_abs_null_shuf": float(np.abs(null_shuf).mean())}
    for name, v in (("raw", real), ("null", null), ("excess", ex)):
        d = v[idx].mean(1)
        out[name] = float(v.mean())
        out[f"{name}_lo"], out[f"{name}_hi"] = (float(x) for x in np.percentile(d, [2.5, 97.5]))
    return out


# ---------------------------------------------------------------- separability
def null_interval(raw: float, null_gaps) -> dict:
    """The scored excess gap and its 95% range, from the raw gap on the real rows and the raw gaps of B row permutations.

    If the rows carry no tree, the real gap is one more draw from the same distribution as the permuted gaps, so it lies further than
    t(0.975, B - 1) * sd * sqrt(1 + 1 / B) from their mean 5% of the time. The pair bootstrap of excess_gap is too narrow for this:
    pairs share concepts and word splits, so they are not independent."""
    x = np.asarray(null_gaps, dtype=float)
    B = len(x)
    if B < 2:
        raise ValueError("an interval needs at least 2 row permutations")
    ex, sd = float(raw - x.mean()), float(x.std(ddof=1))
    hw = float(student_t.ppf(0.975, B - 1) * sd * np.sqrt(1 + 1 / B))
    return {"excess": ex, "excess_lo": ex - hw, "excess_hi": ex + hw, "null_gap_mean": float(x.mean()), "null_gap_sd": sd, "n_perms": B}


def split_mean_cosines(G: np.ndarray, C: Concepts, seeds=SPLIT_SEEDS) -> tuple[np.ndarray, np.ndarray]:
    """Per pair, the mean over the word splits of the true-parent and the shuffled-parent cosine."""
    runs = [pair_cosines(G, C, s) for s in seeds]
    with np.errstate(all="ignore"):
        return tuple(np.nanmean([r[k] for r in runs], 0) for k in range(2))


def permutation_interval(real: tuple, nulls: list[tuple]) -> tuple[dict, float, list[float]]:
    """null_interval from per-pair cosines: real = (true, shuffled) on the real rows, nulls = the same for each row permutation.
    Only pairs with an angle everywhere are used. Returns (interval, raw gap, permuted gaps)."""
    ok = np.all([np.isfinite(v) for pair in (real, *nulls) for v in pair], axis=0)
    gap = lambda ts: float((np.abs(ts[1][ok]) - np.abs(ts[0][ok])).mean())
    raw, gaps = gap(real), [gap(n) for n in nulls]
    return null_interval(raw, gaps), raw, gaps


def auroc(test_proj: np.ndarray, other_sorted: np.ndarray) -> float:
    """P(a held-out member scores above an other word), ties half. other_sorted is the other words' projections, sorted."""
    lo = np.searchsorted(other_sorted, test_proj, side="left")
    hi = np.searchsorted(other_sorted, test_proj, side="right")
    return float(((lo + hi) / 2 / len(other_sorted)).mean())


def separability(G: np.ndarray, Go: np.ndarray, sets: list[np.ndarray], seed: int, equal: int | None = None) -> dict:
    """Per concept: AUROC of held-out member words against the other words, on the vector from a random half (train half).

    equal=M cuts every concept with at least M words to M words first (the rest give NaN), M/2 to train and M/2 to test.
    Also returns the paper's projection summary: mean over words of (g . l) / |l|^2 for train, test and other words.
    """
    k = len(sets)
    auc, p_train, p_test, p_other = (np.full(k, np.nan) for _ in range(4))
    for i, s in enumerate(sets):
        rng = np.random.default_rng([seed, i])
        s = rng.permutation(s)
        if equal is not None:
            if len(s) < equal:
                continue
            s = s[:equal]
        h = len(s) // 2
        train, test = s[:h], s[h:]
        L = lda_vector(G[train])
        nrm = np.linalg.norm(L)
        u = L / nrm
        po = np.sort(Go @ u)
        auc[i] = auroc(G[test] @ u, po)
        p_train[i], p_test[i], p_other[i] = (G[train] @ L).mean() / nrm ** 2, (G[test] @ L).mean() / nrm ** 2, (Go @ L).mean() / nrm ** 2
    return {"auroc": auc, "proj_train": p_train, "proj_test": p_test, "proj_other": p_other}


# ---------------------------------------------------------------- onset, sharpness, correlation
def onset_steps(sep: np.ndarray, steps: list[int], min_auroc: float = MIN_AUROC) -> np.ndarray:
    """First checkpoint at which AUROC - 0.5 reaches half of its maximum over training (28's rule). sep is (steps, concepts).
    NaN where the concept never reaches min_auroc or has no values."""
    score = np.clip(sep - 0.5, 0, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # a concept with no values at all gives an all-NaN column
        mx = np.nanmax(score, axis=0)
    out = np.full(sep.shape[1], np.nan)
    ok = np.isfinite(mx) & (mx >= min_auroc - 0.5)
    for j in np.flatnonzero(ok):
        out[j] = steps[int(np.argmax(np.nan_to_num(score[:, j]) >= 0.5 * mx[j]))]
    return out


def sharpness(y) -> float:
    """Largest change between neighbours over the sum of all absolute changes (the definition in the prediction file for 33)."""
    d = np.abs(np.diff(np.asarray(y, dtype=float)))
    return float(d.max() / d.sum()) if d.sum() > 0 else float("nan")


def spearman_interval(x, y, seed: int = BOOT_SEED_RHO, boot: int = BOOT) -> dict:
    """Spearman rho and a 95% bootstrap interval over concepts (rows with a missing value are dropped first)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 10 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return {"rho": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": n}
    rho = float(spearmanr(x, y)[0])
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(boot):
        i = rng.integers(0, n, n)
        r = spearmanr(x[i], y[i])[0]
        if np.isfinite(r):
            d.append(r)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"rho": rho, "lo": float(lo), "hi": float(hi), "n": n}


def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y with z partialled out (ranks, then the usual partial correlation formula)."""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    rxy, rxz, ryz = (spearmanr(a[ok], b[ok])[0] for a, b in ((x, y), (x, z), (y, z)))
    return float((rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)))


# ---------------------------------------------------------------- verdicts (the rules in the prediction file)
def above0(r: dict, key: str = "excess") -> bool:
    return bool(r[f"{key}_lo"] > 0)


def includes0(r: dict, key: str = "excess") -> bool:
    return bool(r[f"{key}_lo"] <= 0 <= r[f"{key}_hi"])


def combine(verdicts: dict[str, str]) -> str:
    """The all, some, none rule over sizes. 'held' everywhere: held; nowhere: did not hold; a mix: split."""
    v = set(verdicts.values())
    if len(v) == 1:
        return next(iter(v))
    return "split"


def p1_gemma(white: dict, plain: dict) -> str:
    """P1: the whitened excess-gap interval is above 0 and the plain one is not."""
    return "held" if above0(white) and not above0(plain) else "did not hold"


def p2_pythia(per_size: dict[str, tuple[dict, dict]]) -> tuple[str, dict]:
    each = {s: p1_gemma(w, p) for s, (w, p) in per_size.items()}
    return combine(each), each


def p3_step0(per_size: dict[str, dict]) -> tuple[str, dict]:
    """P3: at step 0 the whitened excess-gap interval includes 0."""
    each = {s: ("held" if includes0(r) else "did not hold") for s, r in per_size.items()}
    return combine(each), each


def p4_gradual(per_size: dict[str, tuple[list[float], dict]]) -> tuple[str, dict]:
    """P4 (entry 2, point 6): a size is inconclusive if its final interval is not above 0, else held if its sharpness is below 0.5.
    Over sizes: every size held, held; one or two held, split; none held, did not hold; all inconclusive, inconclusive."""
    each, sh = {}, {}
    for s, (curve, final) in per_size.items():
        sh[s] = sharpness(curve)
        each[s] = "inconclusive" if not above0(final) else ("held" if sh[s] < 0.5 else "did not hold")
    n_held = sum(v == "held" for v in each.values())
    n_inc = sum(v == "inconclusive" for v in each.values())
    if n_inc == len(each):
        verdict = "inconclusive"
    elif n_held == len(each):
        verdict = "held"
    else:
        verdict = "split" if n_held else "did not hold"
    return verdict, {"verdicts": each, "sharpness": sh, "n_inconclusive": n_inc}


def p5_order(per_size: dict[str, tuple[dict, dict]]) -> tuple[str, dict]:
    """P5 (entry 2, point 7). Per size: held (both intervals above 0), counting effect (all-concepts interval only), equal words only
    (equal-words interval only) or did not hold (neither). Over sizes: held if every size held; counting effect if every size is one;
    did not hold if no size has either interval above 0; otherwise split."""
    each = {}
    for s, (allw, eq) in per_size.items():
        a, e = allw["lo"] > 0, eq["lo"] > 0
        each[s] = "held" if a and e else ("counting effect" if a else ("equal words only" if e else "did not hold"))
    v = set(each.values())
    if v == {"held"}:
        return "held", each
    if v == {"counting effect"}:
        return "counting effect", each
    if v == {"did not hold"}:
        return "did not hold", each
    return "split", each


# ---------------------------------------------------------------- the planted tree (plumbing test, field 5)
def planted_unembedding(seed: int = 0, d: int = 96, K: int = 16, J: int = 3, m: int = 25, V: int = 9000, n_other: int = 2000,
                        signal: tuple[float, float, float] = (3.0, 3.0, 3.0), aniso: float = 400.0, tree: bool = True):
    """A made-up unembedding with a known three-level tree, passed through a random linear map.

    Words of grandchild (i, j) are a0 e0 + a1 e_i + a2 e_ij + noise, where e0, e_i and e_ij are orthonormal, so each child's direction
    is at right angles to its parent's. The rows are then multiplied by a random matrix whose singular values span a factor aniso
    from smallest to largest. tree=False gives the same sets on pure Gaussian rows. Returns gamma, concept token sets, pairs (child, parent), depth,
    other ids and names.
    """
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(d, 1 + K + K * J)))
    e0, ek, ekj = Q[:, 0], Q[:, 1:1 + K], Q[:, 1 + K:].reshape(d, K, J)
    x = rng.normal(size=(V, d))
    ids = rng.permutation(V)
    names, sets, depth, pairs = ["root"], [[]], [0], []
    pos = 0
    for i in range(K):
        child = len(names)
        names.append(f"c{i}"); sets.append([]); depth.append(1); pairs.append((child, 0))
        for j in range(J):
            w = ids[pos:pos + m]
            pos += m
            if tree:
                x[w] += signal[0] * e0 + signal[1] * ek[:, i] + signal[2] * ekj[:, i, j]
            names.append(f"c{i}g{j}"); sets.append(list(w)); depth.append(2); pairs.append((len(names) - 1, child))
            sets[child] += list(w)
            sets[0] += list(w)
    other = ids[pos:pos + n_other]
    U, _, Vt = np.linalg.svd(rng.normal(size=(d, d)))
    sv = np.exp(np.linspace(np.log(1 / aniso ** 0.5), np.log(aniso ** 0.5), d))
    gamma = (x @ (U * sv) @ Vt).astype(np.float32)
    return gamma, [np.array(sorted(v)) for v in sets], np.array(pairs), np.array(depth), np.sort(other), names


def recover_planted(gamma: np.ndarray, sets: list[np.ndarray], pairs: np.ndarray, names: list[str], seeds=tuple(range(3001, 3011)),
                    lam: float | None = LAMBDA, boot: int = BOOT, perms: int = NULL_PERMS) -> dict:
    """Run the pair statistic and the excess gap on a (planted or null) unembedding. The interval is the scored one: the null range from
    `perms` row permutations (the pair bootstrap of the first permutation is kept as pairboot_lo and pairboot_hi)."""
    mean, cov = gamma.mean(0), np.cov(gamma, rowvar=False)
    W = whitener(cov, lam)
    ids = np.unique(np.concatenate(sets))
    pos = {t: i for i, t in enumerate(ids)}
    local = [np.array([pos[t] for t in s]) for s in sets]
    C = Concepts(names, local, pairs, shuffled_parents(len(names), pairs))
    real = split_mean_cosines(rows(gamma, mean, W, ids), C, seeds)
    nulls = [split_mean_cosines(rows(gamma, mean, W, np.random.default_rng(NULL_SEED + b).permutation(len(gamma))[ids]), C, seeds) for b in range(perms)]
    out = excess_gap(*real, *nulls[0], boot=boot)
    out["excess_curve"], out["pairboot_lo"], out["pairboot_hi"] = out["excess"], out["excess_lo"], out["excess_hi"]
    out.update(permutation_interval(real, nulls)[0])
    return out


# ---------------------------------------------------------------- one checkpoint, end to end (used by scripts/derive_30.py and the tests)
@dataclass
class Spec:
    """What the derive step needs about the concepts: token ids per concept, parent-child pairs, the other words, the animal categories
    and the display order of a subtree for the heatmaps."""
    names: list[str]
    tokens: list[np.ndarray]
    pairs: np.ndarray
    other_ids: np.ndarray
    animals: dict[str, np.ndarray]
    subtree: list[int]
    subtree_groups: list[str] = field(default_factory=list)   # for each subtree concept, its branch just below the subtree's root


HIST_BINS = np.linspace(-1, 1, 41)
VARIANTS_ALL = (("white", LAMBDA), ("plain", None), ("white_1e-4", 1e-4), ("white_1e-2", 1e-2))
VARIANTS_MAIN = VARIANTS_ALL[:2]


def checkpoint_tables(gamma, mean, cov, spec: Spec, variants=VARIANTS_MAIN, sep: bool = True, detail: bool = False, pair_arrays: bool = True,
                      interval_perms: int = 1) -> dict:
    """The tier-1 numbers for one checkpoint: the gap rows (one per variant), separability per concept, and optionally the per-pair
    arrays, heatmap matrices and animal-simplex coordinates used by the figures.

    interval_perms = 1: the excess gap against one row permutation (the curve value, excess_curve) and no scored interval.
    interval_perms = NULL_PERMS (the scored checkpoints): excess, excess_lo and excess_hi come from permutation_interval."""
    V = len(gamma)
    ids = np.unique(np.concatenate([*spec.tokens, *spec.animals.values()]))
    local = [np.searchsorted(ids, t) for t in spec.tokens]
    shuf = shuffled_parents(len(spec.names), spec.pairs)
    C = Concepts(spec.names, local, spec.pairs, shuf, unrelated_pairs(local, len(spec.pairs)))
    perms = [np.random.default_rng(NULL_SEED + b).permutation(V) for b in range(max(interval_perms, 1))]
    perm = perms[0]
    out = {"gap": [], "sep": None, "detail": {}, "pairs": {}}
    null_by = {}
    n_same = same_set_pairs(local, spec.pairs)
    ex_by = {}
    for variant, lam in variants:
        W = whitener(cov, lam)
        G, Gn = rows(gamma, mean, W, ids), rows(gamma, mean, W, perm[ids])
        runs = [(pair_cosines_all(G, C, s), pair_cosines_all(Gn, C, s)) for s in SPLIT_SEEDS]
        with np.errstate(all="ignore"):
            rt, rs, ru = (np.nanmean([r[0][k] for r in runs], 0) for k in ("true", "shuf", "unrel"))
            nt, ns = (np.nanmean([r[1][k] for r in runs], 0) for k in ("true", "shuf"))
        ex_by[variant] = excess_vector(rt, rs, nt, ns)
        row = {"variant": variant, **excess_gap(rt, rs, nt, ns), "mean_abs_unrelated": float(np.nanmean(np.abs(ru))), "n_same_set_pairs": n_same}
        row["excess_curve"], row["pairboot_lo"], row["pairboot_hi"] = row["excess"], row["excess_lo"], row["excess_hi"]   # one permutation, pair bootstrap: shown, not scored
        row.update({"excess_lo": float("nan"), "excess_hi": float("nan"), "n_perms": 1})
        if interval_perms > 1 and variant in ("white", "plain"):
            nulls = [(nt, ns)] + [split_mean_cosines(rows(gamma, mean, W, p[ids]), C) for p in perms[1:]]
            iv, raw, gaps = permutation_interval((rt, rs), nulls)
            row.update(iv)
            null_by[variant] = (raw, np.array(gaps))
        out["gap"].append(row)
        if detail and variant in ("white", "plain"):
            d = out["detail"]
            for k, a in zip(("true", "shuf", "null_true", "unrel"), (rt, rs, nt, ru)):     # histogram counts stay in tier 1
                d[f"{variant}_hist_{k}"] = np.histogram(a[np.isfinite(a)], bins=HIST_BINS)[0].astype(np.int32)
                d[f"{variant}_meanabs_{k}"] = np.float32(np.nanmean(np.abs(a)))
            if pair_arrays:                                                                   # per-pair arrays go to tier 2
                P = out["pairs"]
                for k, a in zip(("true", "shuf", "null_true", "null_shuf", "unrel"), (rt, rs, nt, ns, ru)):
                    P[f"{variant}_half_{k}"] = a.astype(np.float16)
                w, wn = pair_cosines(G, C, SPLIT_SEEDS[0], whole=True), pair_cosines(Gn, C, SPLIT_SEEDS[0], whole=True)
                for k, a in zip(("true", "shuf", "null_true", "null_shuf"), (*w, *wn)):
                    P[f"{variant}_whole_{k}"] = a.astype(np.float16)
            if spec.subtree:
                L = vectors(G, [local[i] for i in spec.subtree])
                L /= np.linalg.norm(L, axis=1, keepdims=True)
                d[f"{variant}_subtree_cos"] = (L @ L.T).astype(np.float16)
            if spec.animals:
                cats = list(spec.animals)
                La = vectors(G, [np.searchsorted(ids, spec.animals[c]) for c in cats])
                Ln = La / np.linalg.norm(La, axis=1, keepdims=True)
                d[f"{variant}_animal_cos"] = (Ln @ Ln.T).astype(np.float16)
                basis, _ = np.linalg.qr(Ln[:3].T)
                for c in cats:
                    d[f"{variant}_animal_xyz_{c}"] = (G[np.searchsorted(ids, spec.animals[c])] @ basis).astype(np.float16)
        if variant == "white" and sep:
            Go = rows(gamma, mean, W, spec.other_ids)
            per = [separability(G, Go, local, s) for s in SPLIT_SEEDS]
            eq = [separability(G, Go, local, s, equal=EQUAL_WORDS)["auroc"] for s in SPLIT_SEEDS]
            with np.errstate(all="ignore"):
                out["sep"] = {"auroc_all": np.nanmean([p["auroc"] for p in per], 0).astype(np.float32),   # float32: the onset rule
                              "auroc_equal": np.nanmean(eq, 0).astype(np.float32),                         # reads these values
                              **{k: np.nanmean([p[k] for p in per], 0).astype(np.float16) for k in ("proj_train", "proj_test", "proj_other")}}
    if "plain" in ex_by:
        for g in out["gap"]:
            if g["variant"] == "white":
                g.update(diff_interval(ex_by["white"], ex_by["plain"]))
                if "white" in null_by and "plain" in null_by:       # the same permutations in both, so the difference has its own null range
                    d = null_interval(null_by["white"][0] - null_by["plain"][0], null_by["white"][1] - null_by["plain"][1])
                    g.update({"diff": d["excess"], "diff_lo": d["excess_lo"], "diff_hi": d["excess_hi"]})
    if detail:
        out["detail"]["subtree_names"] = np.array([spec.names[i] for i in spec.subtree])
        out["detail"]["subtree_groups"] = np.array(spec.subtree_groups)
        out["detail"]["animal_names"] = np.array(list(spec.animals))
    return out


# ---------------------------------------------------------------- reading the saved tier-1 tables
def load_tables(root: Path) -> dict:
    """{model: {"gap": DataFrame, "sep": {name: array}, "detail": {name: array}}} for every gap_<model>.csv in root. Raises if root has none."""
    files = sorted(Path(root).glob("gap_*.csv"))
    if not files:
        raise FileNotFoundError(f"no derived tables in {root}")
    out = {}
    for f in files:
        m = f.stem.split("_", 1)[1]
        z, d = np.load(Path(root) / f"sep_{m}.npz"), np.load(Path(root) / f"detail_{m}.npz")
        out[m] = {"gap": pd.read_csv(f), "sep": {k: z[k] for k in z.files}, "detail": {k: d[k] for k in d.files}}
    return out


def detail_at(tab: dict, step: int) -> dict:
    """The detail arrays saved for one checkpoint, with the step prefix removed."""
    p = f"s{step}_"
    return {k[len(p):]: v for k, v in tab["detail"].items() if k.startswith(p)}


def gap_row(tab: dict, step: int, variant: str) -> dict:
    g = tab["gap"]
    return g[(g.step == step) & (g.variant == variant)].iloc[0].to_dict()


def onsets(tab: dict, key: str) -> np.ndarray:
    """Onset step per concept from the saved separability curves (key: auroc_all or auroc_equal)."""
    return onset_steps(tab["sep"][key].astype(float), [int(s) for s in tab["sep"]["steps"]])


# ---------------------------------------------------------------- the scorecard: every verdict, computed from the saved tables
def require_interval(rows) -> None:
    """Every row a verdict reads must carry the permutation interval (entry 4), not the one-permutation curve value."""
    if any(not r.get("n_perms", 0) >= 2 for r in rows):
        raise ValueError("a scored checkpoint has no permutation interval: derive it with interval_perms = NULL_PERMS")


def size_order(models, part_a: str = "partA") -> list[str]:
    """The Pythia model names in order of size (70m, 160m, 410m), Part A left out. The notebook's "largest size" is the last."""
    return sorted((m for m in models if m != part_a), key=lambda m: float(m.rstrip("m")))


def score_all(tabs: dict, table: pd.DataFrame, pilot: bool, part_a: str = "partA", final_step: int = 143000) -> dict:
    """Apply the rules in the prediction file to the saved tables. tabs: model -> tables; table: the concept table.

    part_a names the model whose single checkpoint is Part A (the Gemma model). The pilot flag, written by the derive script, decides:
    in a pilot the final checkpoint of the first Pythia model stands in for it; in a full run the Part A tables must exist or this raises.
    """
    sizes = size_order(tabs, part_a)
    R = {"sizes": sizes, "stand_in": pilot}
    pa = tabs[sizes[0]] if pilot else tabs[part_a]
    pa_step = final_step if pilot else -1
    R["p1_rows"] = (gap_row(pa, pa_step, "white"), gap_row(pa, pa_step, "plain"))
    require_interval([*R["p1_rows"], *(gap_row(tabs[s], final_step, v) for s in sizes for v in ("white", "plain")), *(gap_row(tabs[s], 0, "white") for s in sizes)])
    R["p1"] = p1_gemma(*R["p1_rows"])
    final = {s: (gap_row(tabs[s], final_step, "white"), gap_row(tabs[s], final_step, "plain")) for s in sizes}
    R["final_rows"] = final
    R["p2"], R["p2_each"] = p2_pythia(final)
    R["step0_rows"] = {s: gap_row(tabs[s], 0, "white") for s in sizes}
    R["p3"], R["p3_each"] = p3_step0(R["step0_rows"])
    curves = {}
    for s in sizes:
        g = tabs[s]["gap"]
        g = g[g.variant == "white"].sort_values("step")
        curves[s] = (list(g.excess_curve), final[s][0])       # entry 1's curve: one permutation at every step
    R["curves"] = curves
    R["p4"], R["p4_detail"] = p4_gradual(curves)
    depth = table.depth.values.astype(float)
    freq, words = table.freq.values.astype(float), np.log10(table.n_tokens.values.astype(float))
    rho, extra = {}, {}
    for s in sizes:
        on = {k: onsets(tabs[s], k) for k in ("auroc_all", "auroc_equal")}
        rho[s] = tuple(spearman_interval(depth, on[k]) for k in ("auroc_all", "auroc_equal"))
        extra[s] = {"n_dated_all": int(np.isfinite(on["auroc_all"]).sum()), "n_never_all": int(np.isnan(on["auroc_all"]).sum()),
                    "n_dated_equal": int(np.isfinite(on["auroc_equal"]).sum()),
                    "n_cut_equal": int((table.n_tokens < EQUAL_WORDS).sum()),
                    "rho_freq": spearman_interval(freq, on["auroc_all"], boot=200)["rho"],
                    "rho_words": spearman_interval(words, on["auroc_all"], boot=200)["rho"],
                    "partial_depth_all": partial_spearman(depth, on["auroc_all"], freq),
                    "partial_depth_equal": partial_spearman(depth, on["auroc_equal"], freq),
                    "onset_all": on["auroc_all"], "onset_equal": on["auroc_equal"]}
    R["rho"], R["extra"] = rho, extra
    R["p5"], R["p5_each"] = p5_order({s: rho[s] for s in sizes})
    return R
