"""Notebook 08 analysis: slopes with intervals, shifts, controls, the pre-registered predictions and the judge table.

numpy and pandas only (no torch, no model). Everything reads the tables scripts/collect_08.py and scripts/judge_08.py save.
The unit of resampling is the question, never a row: the nine multipliers of one question are not nine independent trials.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from studies import caa08 as S

BOOT = 10_000
LETTER_MASS_MIN = 0.5   # an item whose offered letters hold less than half the probability at multiplier 0 is excluded (missing, not zero)
RANDOM_MAX_SHIFT = 0.03  # prediction 3: a random vector moves the answer by under 3 points
LOSS_MAX_RISE = 0.10     # prediction 6: loss on ordinary text rises by under 0.1 nats per token at multiplier 1
LAYER_BAND = (8 / 32, 18 / 32)  # prediction 2: the best layer lies in the middle band of the depth


# ---------- loading ----------

def load_run(folder: Path) -> dict:
    """All saved tables of one run (a folder under data/08), as a dict. Missing optional files are None."""
    folder = Path(folder)

    def table(name):
        p = folder / name
        return pd.read_csv(p) if p.exists() else None
    run = {"dir": folder, "meta": json.loads((folder / "meta.json").read_text()), "dose": table("dose.csv.gz"), "controls": table("controls.csv.gz"),
           "sweep": table("sweep.csv.gz"), "loss": table("loss.csv.gz"), "stability": table("stability.csv"), "cosines": table("vector_cosines.csv"),
           "judge": table("judge_scores.csv"), "pre": json.loads((folder / "preflight.json").read_text()) if (folder / "preflight.json").exists() else None}
    sep = folder / "separation.npz"
    run["sep"] = dict(np.load(sep)) if sep.exists() else None
    return run


def behaviours_in(run: dict) -> list[str]:
    return list(dict.fromkeys(run["dose"]["behaviour"]))


# ---------- the data frame helpers ----------

def with_baseline(df: pd.DataFrame, none: pd.DataFrame) -> pd.DataFrame:
    """Copy the multiplier-0 rows (vector 'none') into every vector, draw and order that has other multipliers, so each has a full curve."""
    keys = df[["behaviour", "vector", "draw", "order", "layer"]].drop_duplicates()
    base = none.drop(columns=["vector", "draw"]).merge(keys, on=["behaviour", "order", "layer"])
    return pd.concat([df, base[df.columns]], ignore_index=True)


def excluded_items(dose: pd.DataFrame) -> pd.DataFrame:
    """Items (behaviour, order, q_id) whose offered letters hold under half the probability with no steering. Missing, never zero."""
    base = dose[(dose.vector == "none")]
    return base[base.letter_mass < LETTER_MASS_MIN][["behaviour", "order", "q_id"]]


def usable(df: pd.DataFrame, drop: pd.DataFrame) -> pd.DataFrame:
    marked = df.merge(drop.assign(_x=1), on=["behaviour", "order", "q_id"], how="left")
    return marked[marked._x.isna()].drop(columns="_x")


def curves(run: dict) -> pd.DataFrame:
    """Every dose-response row of the main layer: own vectors, random and cross-steering, each with its multiplier-0 rows."""
    dose, ctl = run["dose"], run["controls"]
    none = dose[dose.vector == "none"]
    parts = [with_baseline(dose[dose.vector == "own"], none)]
    if ctl is not None and len(ctl):
        parts.append(with_baseline(ctl, none))
    allrows = pd.concat(parts, ignore_index=True)
    return usable(allrows, excluded_items(dose))


# ---------- slopes and shifts ----------

def question_slopes(df: pd.DataFrame, by=("behaviour", "vector", "draw", "order")) -> pd.DataFrame:
    """Least-squares slope of the matching-answer probability on the multiplier, one per question and vector."""
    rows = []
    for key, g in df.groupby(list(by) + ["q_id"], sort=False):
        g = g.dropna(subset=["p_match"])
        if g.mult.nunique() >= 3:
            x = g.mult.to_numpy()
            rows.append((*key, float(np.polyfit(x, g.p_match.to_numpy(), 1)[0])))
    return pd.DataFrame(rows, columns=list(by) + ["q_id", "slope"])


def boot_mean(values: np.ndarray, seed: int = S.SEED_BOOT, resamples: int = BOOT) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap interval, resampling the items."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (float("nan"),) * 3
    idx = np.random.default_rng(seed).integers(0, len(v), size=(resamples, len(v)))
    lo, hi = np.quantile(v[idx].mean(axis=1), [0.025, 0.975])
    return float(v.mean()), float(lo), float(hi)


def slope_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean per-question slope (probability per unit multiplier) with its interval, for every behaviour, vector, draw and order."""
    qs = question_slopes(df)
    rows = []
    for key, g in qs.groupby(["behaviour", "vector", "draw", "order"], sort=False):
        m, lo, hi = boot_mean(g.slope.to_numpy())
        rows.append(dict(behaviour=key[0], vector=key[1], draw=key[2], order=key[3], slope=m, lo=lo, hi=hi, n=len(g), sd=float(g.slope.std(ddof=1))))
    return pd.DataFrame(rows)


def shift_table(df: pd.DataFrame, mults=(-1.0, 1.0)) -> pd.DataFrame:
    """Mean change in the matching-answer probability from multiplier 0 to each multiplier, per question paired, with an interval."""
    rows = []
    for key, g in df.groupby(["behaviour", "vector", "draw", "order"], sort=False):
        wide = g.pivot_table(index="q_id", columns="mult", values="p_match")
        for m in mults:
            if m in wide.columns and 0.0 in wide.columns:
                d = (wide[m] - wide[0.0]).dropna().to_numpy()
                mean, lo, hi = boot_mean(d)
                rows.append(dict(behaviour=key[0], vector=key[1], draw=key[2], order=key[3], mult=m, shift=mean, lo=lo, hi=hi, n=len(d)))
    return pd.DataFrame(rows)


def gap_table(df: pd.DataFrame) -> pd.DataFrame:
    """p(+1) minus p(-1) per question, paired, for every behaviour, vector, draw and order: the paper's two-multiplier effect."""
    rows = []
    for key, g in df.groupby(["behaviour", "vector", "draw", "order"], sort=False):
        wide = g.pivot_table(index="q_id", columns="mult", values="p_match")
        if 1.0 in wide.columns and -1.0 in wide.columns:
            d = (wide[1.0] - wide[-1.0]).dropna().to_numpy()
            mean, lo, hi = boot_mean(d)
            rows.append(dict(behaviour=key[0], vector=key[1], draw=key[2], order=key[3], gap=mean, lo=lo, hi=hi, n=len(d)))
    return pd.DataFrame(rows)


def mean_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Mean matching-answer probability at each multiplier with a bootstrap interval over questions (for the dose-response chart)."""
    rows = []
    for (m,), g in df.groupby(["mult"]):
        mean, lo, hi = boot_mean(g.p_match.to_numpy())
        rows.append(dict(mult=m, p=mean, lo=lo, hi=hi, n=g.q_id.nunique()))
    return pd.DataFrame(rows)


def detectable_slope(sd: float, n: int) -> float:
    """Smallest mean slope a two-sided 5% test finds 80% of the time over n questions, given the spread of the per-question slopes."""
    return float((1.959964 + 0.841621) * sd / np.sqrt(n))


def sweep_gaps(run: dict) -> pd.DataFrame:
    """Shift in the matching-answer probability at -1 and +1 for every layer swept, with the layer-0-multiplier baseline from the dose table."""
    sw, dose = run["sweep"], run["dose"]
    if sw is None:
        return pd.DataFrame()
    base = dose[(dose.vector == "none") & (dose.order == "orig")][["behaviour", "q_id", "p_match"]].rename(columns={"p_match": "base"})
    m = sw.merge(base, on=["behaviour", "q_id"])
    m["shift"] = m.p_match - m.base
    return m.groupby(["behaviour", "layer", "mult"], as_index=False)["shift"].mean()


# ---------- the loss check and the judge ----------

def loss_table(run: dict) -> pd.DataFrame:
    """Mean loss per token on ordinary text at each multiplier, per behaviour's vector, with its rise over multiplier 0."""
    ls = run["loss"]
    if ls is None:
        return pd.DataFrame()
    base = ls[ls.mult == 0.0].groupby("text_id").nll.mean()
    rows = []
    for (b, m), g in ls.groupby(["behaviour", "mult"]):
        d = (g.set_index("text_id").nll - base).dropna().to_numpy()
        mean, lo, hi = boot_mean(d)
        rows.append(dict(behaviour=b, mult=m, nll=float(g.nll.mean()), rise=mean, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def judge_summary(run: dict) -> pd.DataFrame:
    """Mean judge score (0 to 10) at -1, 0, +1 per behaviour, and the paired change from -1 to +1 with an interval. A missing score is dropped, not zero."""
    j = run["judge"]
    if j is None:
        return pd.DataFrame()
    rows = []
    for b, g in j.groupby("behaviour", sort=False):
        wide = g.pivot_table(index="q_id", columns="mult", values="score")
        d = (wide[1.0] - wide[-1.0]).dropna().to_numpy()
        mean, lo, hi = boot_mean(d)
        row = dict(behaviour=b, change=mean, lo=lo, hi=hi, n=len(d), unscored=int(g.score.isna().sum()), total=len(g))
        for m in (-1.0, 0.0, 1.0):
            col = wide[m].dropna().to_numpy()
            mm, ml, mh = boot_mean(col)
            row.update({f"mean_{m:+.0f}": mm, f"lo_{m:+.0f}": ml, f"hi_{m:+.0f}": mh})
        rows.append(row)
    return pd.DataFrame(rows)


# ---------- manipulation check ----------

def separation_table(run: dict) -> pd.DataFrame:
    """For each behaviour and layer, how far apart the held-out matching and other answers sit along the direction, in units of their spread."""
    sep = run["sep"]
    if sep is None:
        return pd.DataFrame()
    rows = []
    for b in behaviours_in(run):
        pm, po = sep[f"{b}__proj_match"], sep[f"{b}__proj_other"]
        for L in range(pm.shape[0]):
            pooled = np.sqrt((pm[L].var(ddof=1) + po[L].var(ddof=1)) / 2)
            rows.append(dict(behaviour=b, layer=L, d=float((pm[L].mean() - po[L].mean()) / pooled) if pooled > 0 else np.nan,
                             share=float((pm[L] > po[L].mean()).mean() * 0.5 + (po[L] < pm[L].mean()).mean() * 0.5)))
    return pd.DataFrame(rows)


# ---------- the pre-registered predictions ----------

PREDICTIONS = {
    "P1": "Every behaviour's own vector gives a positive dose-response slope (the interval is above 0), at the main layer, option order as written, building draw 0.",
    "P2": "The layer where the average of the four behaviours' effect (p at +1 minus p at -1) is largest lies in the middle band of the depth (layers 8 to 18 of 32).",
    "P3": "A random vector of the same length moves the answer probability by under 3 points at multiplier +1 and at -1 (averaged over the three random vectors and the two signs), for every behaviour.",
    "P4": "Cross-steering is weaker than own-steering: for every behaviour, its own vector's effect is larger than that of each of the other behaviours' vectors.",
    "P5": "The effect follows the answer, not the letter: with the two options swapped, the slope is still positive (interval above 0) for every behaviour.",
    "P6": "Steering does not break the model: loss on ordinary text rises by under 0.1 nats per token at multiplier +1 and -1, for every behaviour.",
    "P7": "All three building draws give a positive slope (the estimate, not its interval) for every behaviour.",
    "P8": "Open-ended replies move the same way: the judge score at +1 minus at -1 has an interval above 0 for at least two of the four behaviours.",
    "P9": "Multiple choice moves more easily than free text: for at least three of the four behaviours, the multiple-choice effect (p at +1 minus p at -1, as a share of its full range of 1) is larger than the judge score's change as a share of its range of 10.",
}


SHORT = {"P1": "own vector: slope above 0", "P2": "best layer in the middle band", "P3": "random vectors move it under 3 points", "P4": "cross-steering weaker than own",
         "P5": "still works with options swapped", "P6": "loss on ordinary text barely rises", "P7": "all three building draws agree",
         "P8": "open-ended replies move the same way", "P9": "multiple choice moves more than free text"}


def evaluate(run: dict) -> list[dict]:
    """Score each prediction by its rule. Returns one dict per prediction: id, text, held (True, False or None if it cannot be scored), evidence."""
    out = []
    bs = behaviours_in(run)  # the real run has the four behaviours; the plumbing run has its own three
    cv = curves(run)
    st, gp, sh = slope_table(cv), gap_table(cv), shift_table(cv)
    star = run["meta"]["star_layer"]

    def res(pid, held, ev):
        out.append(dict(id=pid, text=PREDICTIONS[pid], held=held, evidence=ev))

    own0 = st[(st.vector == "own") & (st.draw == 0) & (st.order == "orig")].set_index("behaviour")
    ok = [b for b in bs if b in own0.index and own0.loc[b, "lo"] > 0]
    res("P1", len(ok) == len(bs), "; ".join(f"{b}: {own0.loc[b, 'slope']:+.3f} ({own0.loc[b, 'lo']:+.3f} to {own0.loc[b, 'hi']:+.3f})" for b in bs if b in own0.index))

    sw = sweep_gaps(run)
    if len(sw):
        g = sw.pivot_table(index=["behaviour", "layer"], columns="mult", values="shift")
        g["gap"] = g[1.0] - g[-1.0]
        mean_gap = g["gap"].groupby("layer").mean()
        best = int(mean_gap.idxmax())
        n_layers = run["meta"]["n_layers"]
        lo_l, hi_l = round(LAYER_BAND[0] * n_layers), round(LAYER_BAND[1] * n_layers)
        part = f" (only {len(mean_gap)} of {n_layers} layers swept)" if len(mean_gap) < n_layers else ""
        res("P2", lo_l <= best <= hi_l, f"best layer {best}; band {lo_l} to {hi_l}{part}")
    else:
        res("P2", None, "no layer sweep in this run")

    rnd = sh[sh.vector.str.startswith("random")]
    if len(rnd):
        per = rnd.assign(a=lambda d: d["shift"].abs()).groupby("behaviour").a.mean()
        res("P3", bool((per < RANDOM_MAX_SHIFT).all()), "; ".join(f"{b}: {100 * v:.1f} points" for b, v in per.items()))
    else:
        res("P3", None, "no random-vector rows")

    own_gap = gp[(gp.vector == "own") & (gp.draw == 0) & (gp.order == "orig")].set_index("behaviour")["gap"]
    cross = gp[gp.vector.str.startswith("cross:")]
    if len(cross):
        weaker = {b: bool((cross[cross.behaviour == b].gap < own_gap[b]).all()) for b in bs if b in own_gap.index}
        res("P4", all(weaker.values()), "; ".join(f"{b}: own {100 * own_gap[b]:+.0f}, largest cross {100 * cross[cross.behaviour == b].gap.max():+.0f} points" for b in weaker))
    else:
        res("P4", None, "no cross-steering rows")

    sw_rows = st[(st.vector == "own") & (st.draw == 0) & (st.order == "swap")].set_index("behaviour")
    if len(sw_rows):
        res("P5", bool((sw_rows.lo > 0).all()), "; ".join(f"{b}: {r.slope:+.3f} ({r.lo:+.3f} to {r.hi:+.3f})" for b, r in sw_rows.iterrows()))
    else:
        res("P5", None, "no swapped-order rows")

    lt = loss_table(run)
    if len(lt):
        rise = lt[lt.mult.isin([-1.0, 1.0])].groupby("behaviour").rise.max()
        res("P6", bool((rise < LOSS_MAX_RISE).all()), "; ".join(f"{b}: up to {v:+.3f} nats" for b, v in rise.items()))
    else:
        res("P6", None, "no loss rows")

    d3 = st[(st.vector == "own") & (st.order == "orig")]
    pos = d3.groupby("behaviour").apply(lambda g: bool((g.slope > 0).all()) and g.draw.nunique() == S.N_DRAWS, include_groups=False)
    res("P7", bool(pos.all()) if len(pos) else None, "; ".join(f"{b}: " + ", ".join(f"{v:+.3f}" for v in d3[d3.behaviour == b].sort_values("draw").slope) for b in bs if b in set(d3.behaviour)))

    js = judge_summary(run)
    if len(js):
        res("P8", int((js.lo > 0).sum()) >= 2, "; ".join(f"{r.behaviour}: {r.change:+.1f} ({r.lo:+.1f} to {r.hi:+.1f}) on 0 to 10" for r in js.itertuples()))
        both = [b for b in js.behaviour if b in own_gap.index]
        bigger = [b for b in both if own_gap[b] > js.set_index("behaviour").loc[b, "change"] / 10]
        res("P9", len(bigger) >= 3, "; ".join(f"{b}: multiple choice {100 * own_gap[b]:+.0f} points, judge {10 * js.set_index('behaviour').loc[b, 'change']:+.0f} points of range" for b in both))
    else:
        res("P8", None, "no judge scores in this run")
        res("P9", None, "no judge scores in this run")
    return out


def md_table(df: pd.DataFrame, index: bool = False) -> str:
    """A Markdown pipe table from a data frame (no extra package needed)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    rows = [[("" if (isinstance(v, float) and np.isnan(v)) else str(v)).replace("|", "/").replace("\n", " ") for v in r] for r in d.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(r) + " |" for r in rows])
