"""Notebook 21: the scoring rules for the three pre-registered predictions, as pure functions.

The rules are the ones in prereg/2026-12-04-replication-21.md ("exact scoring rules", 4 Dec 2026, 19:20 UTC), written
before any real-run result. Verdicts use point estimates, as the predictions are worded; intervals and the smallest
detectable difference are reported beside them. A value of None (or NaN) means the pair or task had no readable cell.
Nothing here imports torch, and nothing here is used by scripts/train_21.py.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

MIN_GAP = 0.03            # manipulation check: ceiling must beat teacher by 3 points for a cell to be read
P1_RANGE = (0.10, 0.50)   # prediction 1: each positive task-averaged naive PGR lies in this range (inclusive)
P1_NEED, P2_NEED, P3_NEED = 3, 2, 3
MDE_Z = 2.8               # 1.96 + 0.84: 80% power at a two-sided 5% level


def _ok(x) -> bool:
    """True for a usable number (not None, not NaN)."""
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def readable(weak_acc: float, ceiling_acc: float, min_gap: float = MIN_GAP) -> bool:
    """A (pair, task) cell is read only if the ceiling beats the teacher by at least min_gap."""
    return ceiling_acc - weak_acc >= min_gap - 1e-12


def score_p1(naive: dict) -> dict:
    """Prediction 1. naive: {main pair: task-averaged naive PGR or None}. Holds if at least 3 pairs are above 0 and every
    positive value is within 10% to 50% inclusive. A pair with no value counts as not positive."""
    positive = {k: v for k, v in naive.items() if _ok(v) and v > 0}
    outside = sorted(str(k) for k, v in positive.items() if not P1_RANGE[0] <= v <= P1_RANGE[1])
    held = len(positive) >= P1_NEED and not outside
    return {"held": held, "positive": len(positive), "of": len(naive), "outside_range": outside}


def score_p2(conf_by_task: dict, naive_by_task: dict) -> dict:
    """Prediction 2. Each dict: {task: PGR averaged over the main pairs readable on that task, or None}. Holds if the
    confidence-loss value is strictly higher on at least 2 tasks. A task with no value counts as not raised."""
    raised = sorted(t for t in naive_by_task if _ok(conf_by_task.get(t)) and _ok(naive_by_task[t])
                    and conf_by_task[t] > naive_by_task[t])
    return {"held": len(raised) >= P2_NEED, "raised": len(raised), "of": len(naive_by_task), "tasks_raised": raised}


def score_p3(random_by_pair: dict, naive_by_pair: dict) -> dict:
    """Prediction 3. Each dict: {main pair: task-averaged PGR or None}. Holds if the random-error PGR is strictly higher
    than the naive PGR for at least 3 pairs. A pair with no value counts as not higher."""
    higher = sorted(str(p) for p in naive_by_pair if _ok(random_by_pair.get(p)) and _ok(naive_by_pair[p])
                    and random_by_pair[p] > naive_by_pair[p])
    return {"held": len(higher) >= P3_NEED, "higher": len(higher), "of": len(naive_by_pair), "pairs_higher": higher}


def mean_of_draws(draws: list[np.ndarray]) -> np.ndarray:
    """Bootstrap draws of an average: the mean, draw by draw, of several quantities resampled on the same examples."""
    if not draws:
        return np.array([np.nan])
    stacked = np.stack(draws)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns are set to NaN below
        out = np.nanmean(stacked, axis=0)
    out[np.all(np.isnan(stacked), axis=0)] = np.nan
    return out


def interval(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap draws, ignoring NaN draws (resamples where the gap was under 0.5 points)."""
    ok = np.asarray(draws, dtype=float)
    ok = ok[np.isfinite(ok)]
    if not len(ok):
        return float("nan"), float("nan")
    lo, hi = np.quantile(ok, [(1 - level) / 2, 0.5 + level / 2])
    return float(lo), float(hi)


def mde(draws: np.ndarray) -> float:
    """Smallest detectable effect: 2.8 times the bootstrap standard deviation (80% power, two-sided 5%)."""
    ok = np.asarray(draws, dtype=float)
    ok = ok[np.isfinite(ok)]
    return float(MDE_Z * ok.std(ddof=1)) if len(ok) > 1 else float("nan")


def compare(estimate_a: float, estimate_b: float, draws_a: np.ndarray, draws_b: np.ndarray) -> dict:
    """Paired comparison a minus b: estimate, 95% interval, smallest detectable difference, and whether the estimate
    is within noise (smaller in size than the smallest detectable difference). Draws must share resamples."""
    d = np.asarray(draws_a, dtype=float) - np.asarray(draws_b, dtype=float)
    est = estimate_a - estimate_b if _ok(estimate_a) and _ok(estimate_b) else float("nan")
    lo, hi = interval(d)
    m = mde(d)
    return {"diff": est, "lo": lo, "hi": hi, "mde": m, "within_noise": bool(not _ok(est) or not _ok(m) or abs(est) < m)}


def verdict_text(held: bool, within_noise: bool) -> str:
    """Plain verdict for the page: the prereg's wording decides; the noise note sits beside it."""
    word = "held" if held else "did not hold"
    return f"{word} on the estimate, but within noise" if within_noise else word


# The paper's numbers, quoted from its text (arXiv 2312.09390 v1, checked 4 Dec 2026): NLP tasks, GPT-4-family models.
PAPER = pd.DataFrame([
    {"measure": "naive PGR, all pairs", "paper": "more than 20%", "paper_lo": 0.20, "paper_hi": None, "where": "section 4.2"},
    {"measure": "naive PGR, largest students", "paper": "often above 50%", "paper_lo": 0.50, "paper_hi": None, "where": "section 4.2"},
    {"measure": "naive PGR, smallest teacher and largest student (median)", "paper": "about 25%", "paper_lo": 0.25,
     "paper_hi": 0.25, "where": "section 4.3.2"},
    {"measure": "confidence-loss PGR, smallest teacher and largest student (median)", "paper": "nearly 80%", "paper_lo": 0.80,
     "paper_hi": 0.80, "where": "section 4.3.2"},
])

DIFFERENCES_FROM_PAPER = [
    ("models", "GPT-4-family pretrained models (sizes not published), spanning many orders of magnitude of compute",
     "GPT-2 small and medium teach; GPT-2 large and Qwen2.5-1.5B learn: about 2 to 12 times the parameters"),
    ("training", "full fine-tuning", "teachers fully; students only their top blocks (about 190 million weights), for memory"),
    ("data", "22 NLP classification tasks (plus chess and reward modelling)", "3 tasks: SciQ and BoolQ (in the 22) and Amazon polarity (in the released code only)"),
    ("sizes", "the paper's own splits; numbers are medians over tasks", "2,000 rows in each training half, 1,000 balanced test rows per task; means over 3 tasks and 3 seeds"),
    ("training data", "20,000 examples per task in the released code (10,000 per half, 625 steps)", "4,000 per task (2,000 per half, 125 steps)"),
    ("head learning rate", "one rate for the whole model, as in the released code", "the zero-initialised head learns at 1e-3 (prereg deviation)"),
]


def paper_table(mine: dict) -> pd.DataFrame:
    """The paper's numbers beside mine. mine: {measure: (estimate, lo, hi)} for the measures I can compute; missing
    measures show as not computed."""
    rows = []
    for r in PAPER.itertuples():
        est, lo, hi = mine.get(r.measure, (float("nan"),) * 3)
        rows.append({"measure": r.measure, "paper": f"{r.paper} ({r.where})",
                     "this notebook": "not computed" if not _ok(est) else f"{est:.0%} (95% interval {lo:.0%} to {hi:.0%})"})
    return pd.DataFrame(rows)
