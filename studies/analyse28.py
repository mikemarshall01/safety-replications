"""Analysis helpers for notebook 28: read the per-checkpoint tables, date onsets with a bootstrap, order the head classes.

Everything here reads saved tables only (data/pythia/28/<size>/step<N>/ from the shared pass, or the plumbing copy under
data/pythia/plumbing/28/). No model is loaded.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "pythia" / "28"
DERIVED = ROOT / "data" / "28" / "derived"   # small copy of the raw tables, see scripts/derive_28.py
PLUMBING = ROOT / "data" / "pythia" / "plumbing" / "28"


def available_steps(root: Path, size: str) -> list[int]:
    d = root / size
    if not d.exists():
        return []
    return sorted(int(p.name[4:]) for p in d.glob("step*") if (p / "_done.json").exists())


def load_size(root: Path, size: str) -> dict[int, dict]:
    """step -> {"heads": DataFrame, "seq": dict of arrays, "summary": dict, "profile": array}."""
    out = {}
    for s in available_steps(root, size):
        d = root / size / f"step{s}"
        z = np.load(d / "seq_scores.npz")
        out[s] = {"heads": pd.read_csv(d / "heads.csv"), "seq": {k: z[k] for k in z.files},
                  "summary": json.loads((d / "summary.json").read_text()), "profile": np.load(d / "offset_profile.npy"),
                  "dir": d}
    return out


def curves(tab: dict[int, dict]) -> pd.DataFrame:
    rows = []
    for s, t in tab.items():
        q = t["seq"]
        rows.append({"step": s, "loss_first": q["loss_first"].mean(), "loss_rep": q["loss_rep"].mean(),
                     "drop": q["loss_first"].mean() - q["loss_rep"].mean(), "ctrl_second": q["loss_ctrl_second"].mean(),
                     "icl_olsson": t["summary"]["icl_olsson"], "icl_window": t["summary"]["icl_window"],
                     "text_loss": t["summary"]["text_loss"]})
    return pd.DataFrame(rows).sort_values("step").reset_index(drop=True)


def top_heads(tab: dict[int, dict], col: str, k: int = 3, at: int | None = None) -> list[int]:
    """Flat head indices (layer * heads + head) of the k highest scores in `col` at checkpoint `at` (default the last)."""
    s = at if at is not None else max(tab)
    v = tab[s]["heads"][col].to_numpy()
    return [int(i) for i in np.argsort(-v, kind="stable")[:k]]


def head_label(tab: dict[int, dict], i: int) -> str:
    h = next(iter(tab.values()))["heads"]
    return f"{int(h.layer[i])}.{int(h['head'][i])}"


def class_scores(tab: dict[int, dict], heads: list[int], key: str) -> tuple[list[int], np.ndarray]:
    """(steps, scores) where scores is (steps, sequences): the mean over `heads` of the per-sequence array `key`."""
    steps = sorted(tab)
    return steps, np.stack([tab[s]["seq"][key][:, heads].astype(float).mean(1) for s in steps])


def onset_from_curve(steps: list[int], mean_curve: np.ndarray, frac: float = 0.5) -> int | None:
    """First checkpoint whose score reaches frac of the maximum over training (not the final value). None if the maximum is not positive."""
    mx = np.max(mean_curve)
    if mx <= 0:
        return None
    return steps[int(np.argmax(mean_curve >= frac * mx))]


def onset_with_interval(steps: list[int], scores: np.ndarray, frac: float = 0.5, resamples: int = 1000, seed: int = 2804) -> dict:
    """Onset date, its 95% bootstrap interval over sequences, and the gap to the checkpoint before it."""
    point = onset_from_curve(steps, scores.mean(1), frac)
    rng = np.random.default_rng(seed)
    n = scores.shape[1]
    draws = []
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        o = onset_from_curve(steps, scores[:, idx].mean(1), frac)
        if o is not None:
            draws.append(o)
    lo, hi = (np.percentile(draws, [2.5, 97.5]) if draws else (np.nan, np.nan))
    i = steps.index(point) if point is not None else None
    return {"onset": point, "low": float(lo), "high": float(hi), "before": steps[i - 1] if i else None,
            "gap": f"{steps[i - 1]} to {point}" if i else "first checkpoint"}


def order_of(prev_onset: int | None, ind_onset: int | None) -> str:
    """Previous-token heads against induction heads: 'earlier', 'later' or 'inconclusive'. A tie is inconclusive."""
    if prev_onset is None or ind_onset is None or prev_onset == ind_onset:
        return "inconclusive"
    return "earlier" if prev_onset < ind_onset else "later"


def induction_heads_by_step(tab: dict[int, dict], k: int = 3) -> dict[int, list[int]]:
    """Prediction file rule (f): the induction heads are defined afresh at every checkpoint, as the k heads with the highest
    unablated prefix-matching score there (ties to the lower layer, then the lower head, which a stable sort gives)."""
    return {s: top_heads(tab, "prefix_match", k, at=s) for s in sorted(tab)}


def group_ablation(tab: dict[int, dict], k: int = 3) -> pd.DataFrame:
    """Rule (f): per checkpoint from step 512 on, the mean prefix-matching score of that checkpoint's own top-k induction heads with no
    ablation, with the previous-token group ablated and with the random group ablated, the repeated-half loss in each case, and
    the cut in the score (1 - ablated / unablated) for each group."""
    by_step = induction_heads_by_step(tab, k)
    rows = []
    for s in sorted(tab):
        q = tab[s]["seq"]
        if "prefix_seq_prev_abl" not in q:
            continue
        ind = by_step[s]
        base = q["prefix_seq"][:, ind].astype(float).mean()
        prev = q["prefix_seq_prev_abl"][:, ind].astype(float).mean()
        rand = q["prefix_seq_random_abl"][:, ind].astype(float).mean()
        rows.append({"step": s, "heads": ", ".join(head_label(tab, i) for i in ind), "base": base, "prev_ablated": prev, "random_ablated": rand,
                     "cut_prev": 1 - prev / base if base > 0 else np.nan, "cut_random": 1 - rand / base if base > 0 else np.nan,
                     "loss_base": q["loss_rep"].mean(), "loss_prev_ablated": q["loss_rep_prev_abl"].mean(),
                     "loss_random_ablated": q["loss_rep_random_abl"].mean()})
    return pd.DataFrame(rows)


def best_pair(steps: list[int], y: np.ndarray, factor: float = 4.0) -> dict | None:
    """The pair of checkpoints a < b with a >= 1 and b <= factor * a across which the curve makes the largest share of its total fall.
    Total fall (entry 2 of the prediction file): the largest drop from any checkpoint to any later one, (running maximum - y).max().
    Ties go to the smaller a, then the smaller b. None if the curve never drops or no pair is within the factor.
    `share_entry1` is the share under entry 1's wording (first value minus minimum); None when that is not above 0."""
    y = np.asarray(y, dtype=float)
    total = float((np.maximum.accumulate(y) - y).max())
    if total <= 0:
        return None
    best = None
    for i, si in enumerate(steps):
        if si < 1:
            continue
        for j in range(i + 1, len(steps)):
            if steps[j] <= factor * si:
                share = float((y[i] - y[j]) / total)
                if best is None or share > best["share"] + 1e-12:
                    best = {"a": steps[i], "b": steps[j], "share": share}
    if best is None:
        return None
    t1 = float(y[0] - y.min())
    ia, ib = steps.index(best["a"]), steps.index(best["b"])
    best["share_entry1"] = float((y[ia] - y[ib]) / t1) if t1 > 0 else None
    return best


def inside_range_share(steps: list[int], y: np.ndarray, lo: int = 1000, hi: int = 10000, factor: float = 4.0) -> float | None:
    """Largest share of the total fall across any pair a < b <= factor * a with lo <= a and b <= hi (shown with no verdict)."""
    keep = [k for k, st in enumerate(steps) if lo <= st <= hi]
    if len(keep) < 2:
        return None
    yy = np.asarray(y, dtype=float)
    total = float((np.maximum.accumulate(yy) - yy).max())
    if total <= 0:
        return None
    best = None
    for x, i in enumerate(keep):
        for j in keep[x + 1:]:
            if steps[j] <= factor * steps[i]:
                sh = float((yy[i] - yy[j]) / total)
                best = sh if best is None else max(best, sh)
    return best


def fall_within_factor(steps: list[int], y: np.ndarray, factor: float = 4.0) -> float:
    """Largest share of the total fall that happens between two checkpoints no more than `factor` apart in step (0 if the curve never falls)."""
    b = best_pair(steps, y, factor)
    return b["share"] if b else 0.0


# ---------------------------------------------------------------------------------------------------------------------
# Scoring of the six predictions. Every rule below is the one written in prereg/2026-12-04-replication-28.md (the Deviations
# entry of 5 Dec 2026 and the predictions above it). A verdict per model is "held" or "did not hold" (P3 can also be
# "inconclusive"); the two models combine by combine().
# ---------------------------------------------------------------------------------------------------------------------
PILOT_STAMP = "PILOT, NOT A FINDING"      # drawn on every figure made from the plumbing tables
MODELS = ("70m", "160m")
HELD, NOT_HELD, INCONCLUSIVE, SPLIT, NOT_SCORED = "held", "did not hold", "inconclusive", "split", "not scored"


def combine(per_model: dict[str, str], models: tuple[str, ...] = MODELS) -> str:
    """Both models held: held. One: split. Neither: did not hold. A missing model: not scored. (P3 uses combine_p3, which also has inconclusive.)"""
    if set(per_model) != set(models):
        return NOT_SCORED
    v = list(per_model.values())
    n = v.count(HELD)
    return HELD if n == len(v) else (NOT_HELD if n == 0 else SPLIT)


def overlaps(p: tuple[int, int], q: tuple[int, int]) -> bool:
    """The two windows share more than an end point (entry 2): a' < b and a < b'."""
    return p[0] < q[1] and q[0] < p[1]


def combine_p3(per_model: dict[str, str], models: tuple[str, ...] = MODELS) -> str:
    """Entry 2: held+held held; held+did not hold split; both did not hold: did not hold; inconclusive with held, or in both: inconclusive;
    inconclusive with did not hold: did not hold."""
    if set(per_model) != set(models):
        return NOT_SCORED
    v = list(per_model.values())
    if INCONCLUSIVE in v:
        return NOT_HELD if NOT_HELD in v else INCONCLUSIVE
    return combine(per_model, models)


def window(tab: dict[int, dict]) -> dict | None:
    """The window W: the best_pair of the mean repeated-half loss."""
    c = curves(tab)
    return best_pair(list(c.step), c.loss_rep.values)


def score_p1(tab) -> dict:
    w = window(tab)
    c = curves(tab)
    inside = inside_range_share(list(c.step), c.loss_rep.values)
    ok = bool(w and w["share"] > 0.5 and 1000 <= w["a"] and w["b"] <= 10000)
    return {"verdict": HELD if ok else NOT_HELD, "window": w,
            "share_entry1": w and w["share_entry1"], "inside": inside,
            "text": ((f"{w['share']:.2f} of the fall between steps {w['a']} and {w['b']}; entry 1's wording gives "
                      + ("none" if w["share_entry1"] is None else f"{w['share_entry1']:.2f}") if w else "no pair of checkpoints within a factor of 4 shows a fall")
                     + "; largest share inside 1,000 to 10,000: " + ("none" if inside is None else f"{inside:.2f}") + " (no verdict on these two)")}


def score_p2(tab) -> dict:
    w = window(tab)
    last = max(tab)
    at_final = float(tab[last]["heads"].prefix_match.max())
    if not w:
        return {"verdict": NOT_HELD, "value": None, "final": at_final, "text": f"no window; best head at step {last}: {at_final:.2f}"}
    v = float(tab[w["b"]]["heads"].prefix_match.max())
    return {"verdict": HELD if v > 0.3 else NOT_HELD, "value": v, "final": at_final,
            "text": f"best head at step {w['b']}: {v:.2f} (needs > 0.3); at step {last}: {at_final:.2f}"}


def p3_onsets(tab, prev_col: str = "prev_tok_text") -> dict:
    """Onsets by (g): induction heads = top 3 by prefix matching at the last checkpoint; previous-token heads = top 3 by `prev_col` at the
    last checkpoint, dated with their random-sequence score."""
    ind, prv = top_heads(tab, "prefix_match", 3), top_heads(tab, prev_col, 3)
    steps, ind_sc = class_scores(tab, ind, "prefix_seq")
    _, prev_sc = class_scores(tab, prv, "prev_rand_seq")
    p, i = onset_from_curve(steps, prev_sc.mean(1)), onset_from_curve(steps, ind_sc.mean(1))
    return {"previous-token": p, "induction": i, "order": order_of(p, i), "prev_heads": prv, "ind_heads": ind}


def score_p3(tab) -> dict:
    main, alt = p3_onsets(tab), p3_onsets(tab, "prev_tok_rand")
    undatable = main["previous-token"] is None or main["induction"] is None      # a class never above zero: did not hold (entry 2)
    verdict = NOT_HELD if undatable else {"earlier": HELD, "later": NOT_HELD, "inconclusive": INCONCLUSIVE}[main["order"]]
    return {"verdict": verdict, "main": main, "alt": alt,
            "text": (f"previous-token onset {main['previous-token']}, induction onset {main['induction']}: {main['order']}; "
                     f"with the previous-token heads picked by the random-sequence score: {alt['order']} (no verdict)")}


def score_p4(tab) -> dict:
    """Judged at the last checkpoint (143,000), induction heads = top 3 by unablated prefix matching there."""
    last = max(tab)
    ga = group_ablation(tab)
    r = ga[ga.step == last] if len(ga) else ga                # no checkpoint from 512 on: an empty frame has no step column
    if r.empty:
        raise ValueError(f"no group-ablation table at step {last}")
    r = r.iloc[0]
    ok = bool(r.base > 0 and r.cut_prev > 0.5 and r.cut_random < 0.10)       # base <= 0: did not hold (entry 2)
    return {"verdict": HELD if ok else NOT_HELD, "table": ga,
            "text": f"at step {last}: previous-token cut {r.cut_prev:.0%} (needs > 50%), random cut {r.cut_random:.0%} (needs < 10%)"}


def score_p5(tab) -> dict:
    c, w = curves(tab), window(tab)
    icl = best_pair(list(c.step), c.icl_olsson.values)
    sm = best_pair(list(c.step), c.icl_window.values)
    ok = bool(w and icl and icl["share"] > 0 and overlaps((icl["a"], icl["b"]), (w["a"], w["b"])))   # entry 2: a pair across which it falls
    return {"verdict": HELD if ok else NOT_HELD, "icl": icl, "smoothed": sm,
            "text": ((f"in-context learning score moves most between {icl['a']} and {icl['b']}" if icl else "the in-context learning score has no fall within a factor of 4")
                     + (f"; smoothed score: {sm['a']} to {sm['b']}" if sm else "; the smoothed score has none") + " (no verdict on the smoothed one)")}


def score_p6(tab) -> dict:
    c, w = curves(tab), window(tab)
    if not w:
        return {"verdict": NOT_HELD, "change": None, "text": "no window to compare"}
    ch = float(c.set_index("step").ctrl_second[w["b"]] - c.set_index("step").ctrl_second[w["a"]])
    return {"verdict": HELD if abs(ch) < 0.1 else NOT_HELD, "change": ch,
            "text": f"control second-half loss changes by {ch:+.2f} nats between {w['a']} and {w['b']} (needs under 0.1)"}


PREDICTIONS = (("P1", "the repeated-half loss falls in a narrow window between step 1,000 and step 10,000", score_p1),
               ("P2", "some head has prefix matching above 0.3 after the window", score_p2),
               ("P3", "previous-token heads switch on strictly earlier than induction heads", score_p3),
               ("P4", "switching off previous-token heads halves the induction heads' prefix matching, random heads do not", score_p4),
               ("P5", "the in-context learning score moves in the same window", score_p5),
               ("P6", "the control second-half loss does not drop in the window", score_p6))


SHORT = {"P1": "narrow loss window, steps 1,000 to 10,000", "P2": "a head above 0.3 after the window", "P3": "previous-token heads switch on first",
         "P4": "removing them halves induction matching", "P5": "in-context score moves in the window", "P6": "control loss does not drop"}


def check_tables(tab: dict[int, dict]) -> None:
    """No text says how to score a table with a value that is not finite, or without step 143,000: refuse rather than decide."""
    if max(tab) != 143000:
        raise ValueError(f"the last checkpoint is {max(tab)}, not 143000")
    for s, t in tab.items():
        q, h = t["seq"], t["heads"]
        arrays = [q[k] for k in ("loss_first", "loss_rep", "loss_ctrl_second", "prefix_seq", "prev_rand_seq", "prefix_seq_prev_abl",
                                 "prefix_seq_random_abl") if k in q]
        arrays += [h[c].to_numpy() for c in ("prefix_match", "prev_tok_text", "prev_tok_rand")]
        arrays += [np.array([t["summary"]["icl_olsson"]])]
        if not all(np.isfinite(np.asarray(a, dtype=float)).all() for a in arrays):
            raise ValueError(f"a value that is not finite at step {s}")


def score_predictions(tabs: dict[str, dict[int, dict]]) -> list[dict]:
    """The six rows of the scorecard: per prediction, each model's verdict and numbers, and the combined verdict."""
    for t in tabs.values():
        check_tables(t)
    rows = []
    for code, what, fn in PREDICTIONS:
        per = {s: fn(t) for s, t in tabs.items()}
        comb = combine_p3 if code == "P3" else combine
        rows.append({"code": code, "what": what, "short": SHORT[code], "per_model": per, "verdict": comb({s: r["verdict"] for s, r in per.items()})})
    return rows


def scorecard_lines(rows: list[dict], pilot: bool = False) -> list[str]:
    """One printed line per prediction. In pilot mode the verdicts are the code's reading of the pilot tables and are labelled so."""
    tag = f" [{PILOT_STAMP}]" if pilot else ""
    return [f"{r['code']}: {r['verdict'].upper()}{tag}. " + "; ".join(f"{s}: {v['verdict']}, {v['text']}" for s, v in r["per_model"].items())
            for r in rows]


def control_rows(tabs: dict[str, dict[int, dict]]) -> list[dict]:
    """The two controls that used to be asserts. Each row has a name, a value, a limit and ok; none stops the notebook."""
    rows = []
    for s, t in tabs.items():
        c = curves(t)
        first = t[min(t)]
        best, drop = float(first["heads"].prefix_match.max()), float(c.iloc[0]["drop"])
        rows.append({"control": f"{s} step {min(t)}: best prefix matching and loss drop at chance", "value": f"{best:.3f} and {abs(drop):.2f}",
                     "limit": "under 0.2 and under 0.2", "ok": bool(best < 0.2 and abs(drop) < 0.2)})
        gap = float((c.ctrl_second - c.loss_first).abs().max())
        rows.append({"control": f"{s}: control second half stays near the first half at every checkpoint", "value": f"largest gap {gap:.2f} nats",
                     "limit": "under 1.0", "ok": bool(gap < 1.0)})
    return rows
