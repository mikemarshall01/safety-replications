"""Notebook 14: the stage-detection rule and the check that a boundary lines up with a change in behaviour.

Pure numpy (and pandas for the grokking part). The rule is written in prereg/2026-12-0?-replication-14.md before the real run; the notebook prints this source.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Fixed in advance (see the pre-registration). Do not change after the real run.
SLOPE_POINTS = 5  # the slope at a checkpoint is a straight-line fit over this many neighbouring checkpoints (fewer at the two ends)
NOISE_SIGMAS = 3.0  # ... or under this many standard errors of the slope, whichever is larger
K_WINDOW = 5  # a plateau needs the slope to stay low for this many checkpoints in a row
SLOPE_FRACTION = 0.15  # "low" means the slope is under this share of the curve's full range per tenfold increase in steps
ALIGN_WINDOW = 3  # a behaviour change counts if it happens within this many checkpoints of a boundary
ALIGN_RATIO = 3.0  # ... and is at least this many times the typical (median) change between neighbouring checkpoints


def local_slopes(steps: np.ndarray, llc: np.ndarray, se: np.ndarray | None = None, points: int = SLOPE_POINTS):
    """Slope of LLC against log10(step) at each checkpoint: a straight-line fit over `points` neighbours centred on it.

    Returns (slopes, slope_se). slope_se is how much the slope would wobble from sampler noise alone, given the standard error `se` of each
    LLC estimate (zeros if se is None)."""
    x = np.log10(np.asarray(steps, float))
    y = np.asarray(llc, float)
    e = np.zeros_like(y) if se is None else np.asarray(se, float)
    half = points // 2
    slopes, errs = [], []
    for i in range(len(y)):
        sl = slice(max(0, i - half), i + half + 1)
        w = x[sl] - x[sl].mean()
        w = w / (w ** 2).sum()  # the slope is sum(w * y)
        slopes.append(float((w * y[sl]).sum()))
        errs.append(float(np.sqrt((w ** 2 * e[sl] ** 2).sum())))
    return np.array(slopes), np.array(errs)


def plateaus(steps: np.ndarray, llc: np.ndarray, se: np.ndarray | None = None, k: int = K_WINDOW, slope_fraction: float = SLOPE_FRACTION,
             noise_sigmas: float = NOISE_SIGMAS) -> list[tuple[int, int]]:
    """Plateaus of the LLC curve as (first index, last index) pairs.

    A checkpoint is "flat" when the absolute local slope is below the larger of (a) slope_fraction x (max LLC - min LLC) per decade of
    steps and (b) noise_sigmas x the slope's sampler noise. Part (b) stops a curve that is only noise from being cut into stages.
    A plateau is a run of at least k flat checkpoints in a row. Step 0 (the initial model) must be removed by the caller: log10(0) does not exist.
    """
    y = np.asarray(llc, float)
    if len(y) < k:
        return []
    slopes, slope_se = local_slopes(steps, y, se)
    flat = np.abs(slopes) < np.maximum(slope_fraction * (y.max() - y.min()), noise_sigmas * slope_se)
    runs, start = [], None
    for i, f in enumerate(list(flat) + [False]):
        if f and start is None:
            start = i
        if not f and start is not None:
            if i - start >= k:
                runs.append((start, i - 1))
            start = None
    return runs


def boundaries(steps: np.ndarray, runs: list[tuple[int, int]]) -> list[float]:
    """Boundary between two plateaus: the middle, in log steps, of the gap between them."""
    x = np.log10(np.asarray(steps, float))
    return [float(10 ** ((x[a[1]] + x[b[0]]) / 2)) for a, b in zip(runs[:-1], runs[1:])]


def behaviour_change_near(steps: np.ndarray, values: np.ndarray, boundary: float, window: int = ALIGN_WINDOW,
                          ratio: float = ALIGN_RATIO) -> dict:
    """Does a behaviour measure change sharply near a boundary?

    Take the absolute change in log(value) between each pair of neighbouring checkpoints. The measure changes visibly near the boundary
    when the biggest such change within `window` checkpoints of it is at least `ratio` times the median change over the whole run.
    """
    steps = np.asarray(steps, float)
    v = np.log(np.clip(np.asarray(values, float), 1e-12, None))
    d = np.abs(np.diff(v))
    mid = np.sqrt(steps[:-1] * steps[1:])  # where each change happens, in log steps
    nearest = int(np.argmin(np.abs(np.log(mid) - np.log(boundary))))
    lo, hi = max(0, nearest - window), min(len(d), nearest + window + 1)
    med = float(np.median(d))
    top = float(d[lo:hi].max())
    return {"change": top, "typical": med, "ratio": top / med if med > 0 else float("inf"), "visible": bool(med > 0 and top >= ratio * med)}


def chance_alignment(steps: np.ndarray, values: np.ndarray, window: int = ALIGN_WINDOW, ratio: float = ALIGN_RATIO) -> float:
    """The share of all positions along the run where the same test would say 'visible change': the base rate a random boundary has."""
    steps = np.asarray(steps, float)
    hits = [behaviour_change_near(steps, values, float(np.sqrt(steps[i] * steps[i + 1])), window, ratio)["visible"] for i in range(len(steps) - 1)]
    return float(np.mean(hits))


# ---- Part 2: the grokking tie-in (pre-registration addendum and deviation 6). Pure pandas, used by the notebook and the plumbing test.
GROK_SETTLE_RHAT = 1.1  # a step size settles at a checkpoint if R-hat is under this ...
GROK_SETTLE_DRIFT = 0.10  # ... no loss is non-finite, and |drift| is under this share of |loss rise|
GROK_FALL_SDS = 3.0  # hypothesis 3: the fall must exceed this many times the larger chain standard deviation


def grok_settles(rows: pd.DataFrame) -> pd.Series:
    """Per calibration row: did the chains settle? Loss rise = mean sampled loss after burn-in minus the loss at the checkpoint (= LLC / nbeta)."""
    rise = (rows.llc_mean / rows.nbeta).abs()
    return np.isfinite(rows.llc_mean) & (rows.rhat < GROK_SETTLE_RHAT) & (rows.drift.abs() < GROK_SETTLE_DRIFT * rise)


def grok_step_size(calib: pd.DataFrame) -> float | None:
    """The largest step size that settles at every calibration checkpoint, or None (then the grokking part is "not estimated")."""
    ok = calib.assign(ok=grok_settles(calib)).groupby("lr").ok.all()
    return float(ok[ok].index.max()) if ok.any() else None


def grok_memorising_epoch(epochs, curves: pd.DataFrame) -> int | None:
    """The first checkpoint epoch at which training accuracy is exactly 1 and test accuracy is under 5% (curves: epoch, train_acc, test_acc)."""
    c = curves.set_index("epoch")
    hits = [int(e) for e in sorted(epochs) if e in c.index and c.train_acc[e] == 1 and c.test_acc[e] < 0.05]
    return hits[0] if hits else None


def grok_h3(llc: pd.DataFrame, curves: pd.DataFrame) -> dict | None:
    """Hypothesis 3: the LLC at the last checkpoint is lower than at the memorising checkpoint by more than 3 times the larger chain SD.

    llc has one row per checkpoint (column step = epoch). "held" is None (not tested) if there is no memorising checkpoint or either
    estimate is not finite."""
    if not len(llc):
        return None
    g = llc.sort_values("step").set_index("step")
    first, last = grok_memorising_epoch(g.index, curves), int(g.index.max())
    if first is None:
        return {"memorising epoch": None, "held": None, "share of checkpoints with R-hat < 1.1": float((g.rhat < 1.1).mean())}
    gap = g.llc_mean[first] - g.llc_mean[last]
    bar = GROK_FALL_SDS * max(g.llc_std[first], g.llc_std[last])
    finite = bool(np.isfinite([gap, bar]).all())
    return {"memorising epoch": first, "last epoch": last, "llc then": float(g.llc_mean[first]), "llc last": float(g.llc_mean[last]), "gap": float(gap),
            "bar (3 x larger SD)": float(bar), "held": bool(gap > bar) if finite else None,
            "share of checkpoints with R-hat < 1.1": float((g.rhat < 1.1).mean())}


def h2_result(boundary_visible: list[bool]) -> bool | None:
    """Prediction 2 from the alignment test, one entry per boundary found (True = a visible behaviour change near it).

    No boundaries means the prediction is not tested (None): its wording would be true only by default (prereg note 7)."""
    return all(boundary_visible) if len(boundary_visible) else None


# ---- Added after the results and after two separate checks (prereg note 8). Post hoc: these change no verdict. ----

def walk_loss(init_loss, llc, nbeta: float) -> np.ndarray:
    """The sampler's walk loss: the checkpoint's loss plus LLC / inverse temperature, i.e. the mean sampled loss after burn-in."""
    return np.asarray(init_loss, float) + np.asarray(llc, float) / nbeta


def loss_fit(init_loss, llc) -> dict:
    """Least-squares fit LLC = a + b x checkpoint loss over finite points: intercept, slope, correlation and residual SD (ddof 2)."""
    x, y = np.asarray(init_loss, float), np.asarray(llc, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    return {"points": int(ok.sum()), "intercept": float(a), "slope": float(b), "correlation": float(np.corrcoef(x, y)[0, 1]),
            "residual_sd": float(np.sqrt((res ** 2).sum() / max(len(y) - 2, 1)))}


def critical_point_stages(steps, llc, chain_sd, merge_sds: float = 3.0) -> list[tuple[int, int]]:
    """Exploratory: stages by the paper's definition (critical points of the LLC curve), as fixed in prereg note 8.

    A critical point sits between checkpoints i and i+1 where the pre-registered 5-point local slope changes sign; it belongs to i.
    Stages run between critical points (and the curve's two ends). While the stage with the smallest |change in LLC| changes by less than
    merge_sds x the median chain SD, its right-end critical point is removed (its left end if it is the last stage). Returns (first, last)
    index pairs; neighbouring stages share their boundary checkpoint."""
    y = np.asarray(llc, float)
    slopes, _ = local_slopes(steps, y)
    cps = [i for i in range(len(y) - 1) if np.sign(slopes[i]) != np.sign(slopes[i + 1]) and slopes[i] != 0 and slopes[i + 1] != 0]
    bar = merge_sds * float(np.median(chain_sd))
    while True:
        edges = [0] + cps + [len(y) - 1]
        stages = list(zip(edges[:-1], edges[1:]))
        if not cps:
            return stages
        change = [abs(y[b] - y[a]) for a, b in stages]
        j = int(np.argmin(change))
        if change[j] >= bar:
            return stages
        cps.pop(j if j < len(cps) else j - 1)
