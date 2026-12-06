"""Notebook 29 (Building your own concept extractor): the analysis rules, in numpy and scipy only.

The collect script (scripts/collect_29.py) and the notebook both import this, so every number in the notebook can be
recomputed from the saved tables without torch. Every threshold below was fixed in prereg/2026-12-05-replication-29.md
before any real activation was used. Nothing here reads a file.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

D_MLP = 2048  # width of the one-layer model's MLP: the "1 times" dictionary has this many features
SPLIT_COS = 0.7  # a feature in a bigger dictionary is a "child" when its direction has cosine above this with the parent
MATCH_COS = 0.9  # two features from different seeds match when each is the other's best match and the cosine is above this
DENSE_SHARE = 0.10  # a feature active on more than this share of tokens is "dense"
ULTRALOW_TOKENS = 20  # a feature active on fewer tokens than this (of the evaluation pool) is "ultra-low" (dead when 0)
CONV_REL = 0.02  # convergence: loss and active features per token each change by under this share over the last 10% of tokens
CONV_DEAD = 0.01  # convergence: the dead share changes by at most this (an absolute share, one percentage point)
L0_TARGET = 20.0  # the L1 weight is picked so the 4 times dictionary has about this many active features per token
TOP_N = 20  # top examples kept per feature or neuron (at most one per text)
MIN_EXAMPLES = 10  # a feature with fewer top examples than this has no token-concentration score


# ---------------------------------------------------------------- Part A: quality

def loss_recovered(clean: float, spliced: float, zero: float) -> float:
    """1 minus (loss with the autoencoder spliced in - clean loss) / (loss with the MLP zeroed - clean loss)."""
    return 1.0 - (spliced - clean) / (zero - clean)


def density_classes(n_active: np.ndarray, n_tokens: int) -> dict:
    """Dead (never active), ultra-low (active on fewer than 20 tokens), dense (over 10% of tokens) and live (the rest).

    n_active is the number of pool tokens on which each feature is active. Returns boolean masks and shares.
    """
    n_active = np.asarray(n_active)
    dead = n_active == 0
    ultralow = (n_active > 0) & (n_active < ULTRALOW_TOKENS)
    dense = n_active > DENSE_SHARE * n_tokens
    live = ~dead & ~ultralow & ~dense
    out = {"dead": dead, "ultralow": ultralow, "dense": dense, "live": live}
    return {**out, **{f"{k}_share": float(v.mean()) for k, v in out.items()}}


def convergence(curve: dict) -> dict:
    """The pre-registered rule: from the mark at 90% of the tokens to the end, loss and active features per token each
    change by under 2% (relative to the 90% value) and the dead share by at most one percentage point.

    curve has equal-length lists "tokens", "mse", "l0" and "dead" (dead = share of features not active for a while).
    """
    tokens = np.asarray(curve["tokens"], dtype=float)
    end = tokens[-1]
    before = np.flatnonzero(tokens <= 0.9 * end + 1e-9)
    if len(before) == 0 or before[-1] == len(tokens) - 1:
        return {"ok": False, "reason": "no mark at 90% of the tokens"}
    i = int(before[-1])
    mse, l0, dead = (np.asarray(curve[k], dtype=float) for k in ("mse", "l0", "dead"))
    mse_change = abs(mse[-1] - mse[i]) / mse[i]
    l0_change = abs(l0[-1] - l0[i]) / l0[i]
    dead_change = abs(dead[-1] - dead[i])
    ok = bool(mse_change < CONV_REL and l0_change < CONV_REL and dead_change <= CONV_DEAD + 1e-12)
    return {"ok": ok, "mse_change": float(mse_change), "l0_change": float(l0_change), "dead_change": float(dead_change),
            "from_tokens": float(tokens[i]), "to_tokens": float(end)}


def pick_lambda(l0_by_lambda: dict[float, float], target: float = L0_TARGET) -> float:
    """The L1 weight whose 4 times dictionary has active features per token closest to the target, on a log scale."""
    return min(l0_by_lambda, key=lambda lam: abs(np.log(l0_by_lambda[lam] / target)))


# ---------------------------------------------------------------- planted features (plumbing)

def recovery(planted: np.ndarray, learned: np.ndarray, threshold: float = 0.9) -> dict:
    """Share of planted directions (rows) that some learned direction (rows) matches with cosine above the threshold.

    Directions are compared up to sign: a feature is a direction, and the autoencoder's decoder columns are unit length.
    """
    p = planted / np.linalg.norm(planted, axis=1, keepdims=True)
    q = learned / np.maximum(np.linalg.norm(learned, axis=1, keepdims=True), 1e-12)
    best = np.abs(p @ q.T).max(axis=1)
    return {"share": float((best > threshold).mean()), "n_recovered": int((best > threshold).sum()), "n_planted": len(p),
            "best_cosine": best}


def splitting_size_index(mults: list[float], converged: dict) -> int | None:
    """Index of the largest bigger size that converged, or None when the smallest (the parents) did not converge or no bigger one did."""
    if not converged[mults[0]]:
        return None
    return max((i for i, m in enumerate(mults) if i >= 1 and converged[m]), default=None)


# ---------------------------------------------------------------- Part B and E: readability proxies

def concentration(peak_tokens: np.ndarray) -> float:
    """Share of a feature's top examples that peak on its most common token. 1 means every example is the same word."""
    peak_tokens = np.asarray(peak_tokens)
    peak_tokens = peak_tokens[peak_tokens >= 0]  # -1 marks an empty slot
    if len(peak_tokens) < MIN_EXAMPLES:
        return float("nan")
    return float(np.bincount(peak_tokens).max() / len(peak_tokens))


def concentrations(top_tokens: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
    """Token concentration for each row of an (features, TOP_N) array of peak token ids (-1 for an empty slot)."""
    rows = top_tokens if ids is None else top_tokens[ids]
    return np.array([concentration(r) for r in rows])


def bootstrap_median_diff(a: np.ndarray, b: np.ndarray, resamples: int = 10_000, seed: int = 29, level: float = 0.95):
    """Median of a minus median of b, with a percentile bootstrap interval. NaN entries are dropped first."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:  # a dictionary with no live feature has nothing to compare
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    diffs = np.array([np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(resamples)])
    lo, hi = np.quantile(diffs, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(np.median(a) - np.median(b)), float(lo), float(hi)


def sample_ids(candidates: np.ndarray, n: int, seed: int) -> np.ndarray:
    """n ids drawn at random without replacement, sorted. This is the only way features and neurons are chosen to be read."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(np.asarray(candidates), size=n, replace=False))


# ---------------------------------------------------------------- Part C: splitting

def n_children(cosines: np.ndarray, live: np.ndarray | None = None, threshold: float = SPLIT_COS) -> np.ndarray:
    """Children per parent. cosines is (parents, k): each parent's k best cosines in the bigger dictionary.

    live (same shape, boolean) marks which of those matches are live features; a dead or dense feature is not a child.
    """
    hit = cosines > threshold
    return (hit & live if live is not None else hit).sum(axis=1)


def pick_roots(counts: np.ndarray) -> dict[str, int]:
    """The three family trees to draw, chosen by their number of children and never by what the features mean.

    The root with the most children, the root at the median (the lower median of the sorted counts) and the root with the
    fewest. Ties go to the lowest feature number. counts holds one entry per candidate root, in feature order.
    """
    counts = np.asarray(counts)
    order = np.lexsort((np.arange(len(counts)), counts))  # by count, then by feature number
    return {"most": int(np.flatnonzero(counts == counts.max())[0]),
            "median": int(order[(len(order) - 1) // 2]),
            "fewest": int(order[0])}


# ---------------------------------------------------------------- Part D: matching across seeds

def mutual_best_share(best01: np.ndarray, cos01: np.ndarray, best10: np.ndarray, live0: np.ndarray, live1: np.ndarray,
                      threshold: float = MATCH_COS) -> dict:
    """Pairs that are each other's best match with cosine above the threshold, both features live.

    best01[i] is the best match in dictionary 1 of feature i in dictionary 0, with cosine cos01[i]; best10 is the same the
    other way round. The share is pairs divided by the mean number of live features in the two dictionaries.
    """
    i = np.arange(len(best01))
    mutual = (best10[best01] == i) & (cos01 > threshold) & live0 & live1[best01]
    return {"pairs": int(mutual.sum()), "share": float(mutual.sum() / ((live0.sum() + live1.sum()) / 2)), "mask": mutual}


def pairing_share(cos: np.ndarray, live0: np.ndarray, live1: np.ndarray, threshold: float = MATCH_COS) -> dict:
    """One-to-one pairing of the live features of two dictionaries (scipy's linear_sum_assignment on the cosine table).

    cos is the full (features0, features1) table of cosines. The share is the pairs above the threshold divided by the mean
    number of live features, so it can be set beside mutual_best_share.
    """
    rows, cols = np.flatnonzero(live0), np.flatnonzero(live1)
    sub = cos[np.ix_(rows, cols)]
    r, c = linear_sum_assignment(-sub)
    above = sub[r, c] > threshold
    return {"pairs": int(above.sum()), "share": float(above.sum() / ((len(rows) + len(cols)) / 2)),
            "cosines": sub[r, c]}


# ---------------------------------------------------------------- the pre-registered predictions

def clear_shares(feature_ratings: list[str], neuron_ratings: list[str]) -> dict:
    """Counts of "clear" among the blind ratings of features and neurons."""
    return {"feature_clear": sum(r == "clear" for r in feature_ratings), "feature_n": len(feature_ratings),
            "neuron_clear": sum(r == "clear" for r in neuron_ratings), "neuron_n": len(neuron_ratings)}


def score_predictions(res: dict) -> list[dict]:
    """The five pre-registered predictions as rows (id, what was measured, held), each decided by its written rule.

    res holds: "quality" {seed: {"var": ..., "loss_recovered": ...}} for the middle size (4 times); "ratings" (from
    clear_shares) or None; "split" {"share": ..., "n_roots": ..., "size": ...}; "match" {size: share} for the sizes that met
    the convergence rule; "random" and "shuffled": {"diff", "lo", "hi"} for real minus the control. A prediction whose input
    is missing gets no row.
    """
    rows = []
    q4 = res["quality"]
    var = [q4[s]["var"] for s in sorted(q4)]
    rec = [q4[s]["loss_recovered"] for s in sorted(q4)]
    rows.append({"id": 1, "text": "Quality at 4 times: variance explained above 70% and loss recovered above 80%, in both seeds",
                 "measured": f"variance explained {', '.join(f'{v:.1%}' for v in var)}; loss recovered {', '.join(f'{v:.1%}' for v in rec)}",
                 "held": bool(all(v > 0.70 for v in var) and all(v > 0.80 for v in rec))})
    if res.get("ratings"):
        r = res["ratings"]
        f, n = r["feature_clear"] / r["feature_n"], r["neuron_clear"] / r["neuron_n"]
        rows.append({"id": 2, "text": "At least 60% of sampled features rated clear, against at most 30% of sampled neurons",
                     "measured": f"{r['feature_clear']} of {r['feature_n']} features ({f:.0%}) against {r['neuron_clear']} of {r['neuron_n']} neurons ({n:.0%})",
                     "held": bool(f >= 0.60 and n <= 0.30)})
    if res.get("split"):
        s = res["split"]
        rows.append({"id": 3, "text": f"Most live 1-times features have two or more close children at {s['size']} times",
                     "measured": f"{s['share']:.0%} of {s['n_roots']} live 1-times features", "held": bool(s["share"] > 0.5)})
    if res.get("match"):
        m = res["match"]
        sizes = sorted(m)
        inside = all(0.5 <= m[k] <= 0.8 for k in sizes)
        falling = all(m[a] >= m[b] for a, b in zip(sizes, sizes[1:]))
        rows.append({"id": 4, "text": "Between half and four fifths of features match across seeds, fewer at larger sizes",
                     "measured": ", ".join(f"{k} times {m[k]:.0%}" for k in sizes) + f"; every share in 50% to 80%: {inside}; never rising with size: {falling}",
                     "held": bool(inside and falling)})
    if res.get("random") and res.get("shuffled"):
        a, b = res["random"], res["shuffled"]
        check = b["lo"] > 0  # the proxy must tell real activations from shuffled ones, or the comparison says nothing
        held = bool(a["lo"] > 0) if check and not np.isnan(a["lo"]) else None  # a control with nothing to score: void
        rows.append({"id": 5, "text": "Features trained on a model with random weights are less clear (token concentration, real minus random above 0)",
                     "measured": f"real minus random {a['diff']:+.2f} (95% interval {a['lo']:+.2f} to {a['hi']:+.2f}); manipulation check, real minus shuffled {b['diff']:+.2f} ({b['lo']:+.2f} to {b['hi']:+.2f}) {'passed' if check else 'failed'}",
                     "held": held})
    return rows
