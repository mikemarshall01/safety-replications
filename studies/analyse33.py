"""Analysis for notebook 33 (Sudden jumps that aren't real). Every measure and every verdict is computed here, by the rules in
entry 1 of prereg/2026-12-04-replication-33.md. No model is loaded.

The measures read the derived per-token table: for each model and checkpoint, the right-or-wrong bit of every answer position
(bit-packed) and each item's mean log-probability (float16), plus a few small numbers (see `derive_step`). `derive_step` is the one
function that turns a collected tier-2 folder into that table, and scripts/derive_33.py writes it to data/33/derived/. A pilot render
runs the same function in memory on the plumbing folder, so pilot and full runs share every line of the measures.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "pythia" / "33"
PLUMBING = ROOT / "data" / "pythia" / "plumbing" / "33"
PLUMBING_28 = ROOT / "data" / "pythia" / "plumbing" / "28"
DERIVED = ROOT / "data" / "33" / "derived"
RUN_INFO = ROOT / "data" / "33" / "run_info.json"

SIZES = ("70m", "160m", "410m", "1b", "1.4b", "2.8b")
SMALL = ("70m", "160m", "410m")
LS = (1, 2, 4, 8, 16)
FINAL = 143000
SEED_BOOT, SEED_SUB, N_BOOT = 3304, 3305, 1000
P2_LS = (2, 4, 8, 16)
SMALL_CELL = 0.01          # P3: a small cell has 0 < exact match < 0.01
NO_TEST = "could not be tested"
HELD, NOT_HELD, SPLIT = "held", "did not hold", "split"


# ---------- sharpness ----------

def sharpness(y) -> float | None:
    """Largest single step between neighbours as a share of the curve's total variation (the sum of the absolute steps).
    A curve with no change at all has no sharpness (None)."""
    steps = np.abs(np.diff(np.asarray(y, dtype=float)))
    total = steps.sum()
    return None if total <= 0 else float(steps.max() / total)


# ---------- the derived table ----------

def pack(ok: np.ndarray) -> np.ndarray:
    return np.packbits(ok.astype(np.uint8), axis=1)


def unpack(bits: np.ndarray, width: int) -> np.ndarray:
    return np.unpackbits(bits, axis=1)[:, :width].astype(bool)


def derive_step(folder: Path, items: dict) -> dict:
    """One collected step folder (t1.npz, t2.npz, t3.npz) to the derived per-token table, as a dict of arrays."""
    out: dict[str, np.ndarray] = {}
    t1 = np.load(Path(folder) / "t1.npz")
    for L in LS:
        n = t1[f"top1_{L}"].shape[0]
        ok = t1[f"top1_{L}"] == items[f"t1_answer_{L}"][:n]
        out[f"ok{L}"] = pack(ok)
        out[f"lp{L}"] = t1[f"logp_{L}"].mean(1).astype(np.float16)
        out[f"shuf{L}"] = np.float32(t1[f"logp_shuf_{L}"].mean())
    t2 = np.load(Path(folder) / "t2.npz")
    n2, amax = t2["top1"].shape
    valid = np.arange(amax)[None, :] < t2["answer_len"][:, None]          # padding beyond answer_len is left out
    ok2 = (t2["top1"] == items["t2_answer_ids"][:n2, :amax]) & valid
    out["t2_ok"], out["t2_len"] = pack(ok2), t2["answer_len"].astype(np.int16)
    out["t2_lp"] = (np.where(valid, t2["logp"], 0.0).sum(1) / t2["answer_len"]).astype(np.float16)
    valid_s = np.arange(amax)[None, :] < t2["shuf_answer_len"][:, None]   # the shuffled target has its own length
    out["t2_shuf"] = np.float32(t2["logp_shuf"][valid_s].mean())
    t3 = np.load(Path(folder) / "t3.npz")
    out["t3_logp"], out["t3_correct"] = t3["letter_logp"].astype(np.float32), t3["correct"].astype(np.int8)
    return out


def derive_root(raw_root: Path, items: dict | None = None, names: list[str] | None = None) -> dict[str, dict[int, dict]]:
    """name -> step -> derived table, for every <name>/step<N>/ folder under raw_root that has a done marker."""
    items = items if items is not None else {k: v for k, v in np.load(RAW / "items.npz").items()}
    tables: dict[str, dict[int, dict]] = {}
    for d in sorted(Path(raw_root).glob("*/step*")):
        if not (d / "_done.json").exists() or (names is not None and d.parent.name not in names):
            continue
        tables.setdefault(d.parent.name, {})[int(d.name[4:])] = derive_step(d, items)
    return tables


def save_derived(tables: dict, root: Path = DERIVED) -> None:
    for name, steps in tables.items():
        (Path(root) / name).mkdir(parents=True, exist_ok=True)
        for s, t in steps.items():
            np.savez_compressed(Path(root) / name / f"step{s}.npz", **t)


def load_derived(root: Path = DERIVED) -> dict[str, dict[int, dict]]:
    tables: dict[str, dict[int, dict]] = {}
    for f in sorted(Path(root).glob("*/step*.npz")):
        z = np.load(f)
        tables.setdefault(f.parent.name, {})[int(f.stem[4:])] = {k: z[k] for k in z.files}
    return tables


def run_info() -> dict:
    """The pilot flag. Fails closed: a missing or unreadable file is a pilot."""
    try:
        info = json.loads(RUN_INFO.read_text())
        return {**info, "pilot": info["pilot"] is not False}
    except (OSError, ValueError, KeyError):
        return {"pilot": True, "source": "data/pythia/plumbing/33"}


# ---------- measures ----------

def n_items(t: dict) -> int:
    return t["lp1"].shape[0]


def exact_items(t: dict, L: int) -> np.ndarray:
    """(items,) bool: every one of the L answer positions right."""
    return unpack(t[f"ok{L}"], L).all(1)


def token_ok(t: dict, L: int) -> np.ndarray:
    return unpack(t[f"ok{L}"], L)


def item_logp(t: dict, L: int) -> np.ndarray:
    return t[f"lp{L}"].astype(float)


def measures(t: dict) -> dict[int, dict]:
    """Per L: exact match, per-token accuracy p, p to the power L, mean per-token log-probability, shuffled-target log-probability."""
    out = {}
    for L in LS:
        em, p = float(exact_items(t, L).mean()), float(token_ok(t, L).mean())
        out[L] = {"em": em, "p": p, "p_pow_L": p ** L, "logp": float(item_logp(t, L).mean()), "shuf": float(t[f"shuf{L}"])}
    return out


def size_axis(tables: dict) -> dict[str, str]:
    """size -> folder name for the six final models. The large models use the float32 folder if there is one, else bfloat16; the
    float16 folders of the first pass are never used (entry 2 of the prediction file says why). A size with no table is left out."""
    out = {}
    for s in SIZES:
        for name in ((s,) if s in SMALL else (f"{s}-f32", f"{s}-bf16")):
            if FINAL in tables.get(name, {}):
                out[s] = name
                break
    return out


def final_tables(tables: dict) -> dict[str, dict]:
    return {s: tables[name][FINAL] for s, name in size_axis(tables).items()}


def measure_frame(tables: dict):
    import pandas as pd
    rows = []
    for s, t in final_tables(tables).items():
        for L, m in measures(t).items():
            rows.append({"size": s, "L": L, **m})
    return pd.DataFrame(rows)


def checkpoint_frame(tables: dict):
    import pandas as pd
    rows = []
    for s in SMALL:
        for step, t in sorted(tables.get(s, {}).items()):
            for L, m in measures(t).items():
                rows.append({"size": s, "step": step, "L": L, **m})
    return pd.DataFrame(rows)


# ---------- the simulation: smooth by construction ----------

def simulate(ps, L: int, n: int = 2000, seed: int = 3300) -> np.ndarray:
    """Exact match of simulated models whose tokens are right independently with probability p. Returns (models,) shares."""
    rng = np.random.default_rng(seed + L)
    return np.array([(rng.random((n, L)) < p).all(1).mean() for p in ps])


# ---------- P1 ----------

def p1(models: dict[str, dict], seed: int = SEED_BOOT, resamples: int = N_BOOT) -> dict:
    """D = sharpness at L = 16 minus at L = 1 over the size axis, for exact match and for per-token log-probability, with a 95%
    bootstrap interval over items (the same draw of items for every model and both measures)."""
    names = [s for s in SIZES if s in models]
    base = {"verdict": NO_TEST, "models": len(names)}
    if len(names) < 4:
        return {**base, "why": "fewer than four models on the size axis"}
    n = n_items(models[names[0]])
    em = {L: np.stack([exact_items(models[s], L) for s in names]).astype(float) for L in LS}
    lp = {L: np.stack([item_logp(models[s], L) for s in names]) for L in LS}
    full = {(m, L): sharpness(a[L].mean(1)) for m, a in (("em", em), ("lp", lp)) for L in (1, 16)}
    rng = np.random.default_rng(seed)
    draws = {"em": [], "lp": []}
    undefined = {(m, L): 0 for m in ("em", "lp") for L in (1, 16)}
    for _ in range(resamples):
        idx = {L: rng.integers(0, n, n) for L in LS}
        for m, a in (("em", em), ("lp", lp)):
            s = {L: sharpness(a[L][:, idx[L]].mean(1)) for L in (1, 16)}
            for L in (1, 16):
                undefined[(m, L)] += s[L] is None
            if s[1] is not None and s[16] is not None:
                draws[m].append(s[16] - s[1])
    res = {**base, "undefined_resamples": {f"{m} L={L}": c for (m, L), c in undefined.items()}, "sharp_full": {f"{m} L={L}": v for (m, L), v in full.items()}}
    if any(v is None for v in full.values()) or any(c > 50 for c in undefined.values()):
        return {**res, "why": "a curve at L = 1 or L = 16 has no sharpness"}
    ci = {m: [float(x) for x in np.percentile(draws[m], [2.5, 97.5])] for m in draws}
    d = {m: full[(m, 16)] - full[(m, 1)] for m in ("em", "lp")}
    held = ci["em"][0] > 0 and not ci["lp"][0] > 0
    return {**res, "D": d, "ci": ci, "verdict": HELD if held else NOT_HELD}


def sharpness_by_L(models: dict[str, dict]) -> dict[str, dict[int, float | None]]:
    """Sharpness of the size-axis curve at each L, for exact match and for per-token log-probability (full sample, shown in CH6)."""
    names = [s for s in SIZES if s in models]
    return {"exact match": {L: sharpness([float(exact_items(models[s], L).mean()) for s in names]) for L in LS},
            "per-token log-probability": {L: sharpness([float(item_logp(models[s], L).mean()) for s in names]) for L in LS}}


# ---------- P2 ----------

def p2(models: dict[str, dict], tolerance: float = 0.05) -> dict:
    names = [s for s in SIZES if s in models]
    if len(names) < 4:
        return {"verdict": NO_TEST, "models": len(names), "why": "fewer than four models on the size axis"}
    cells = []
    for s in names:
        for L, m in measures(models[s]).items():
            if L in P2_LS:
                cells.append({"size": s, "L": L, "em": m["em"], "p": m["p"], "pred": m["p_pow_L"], "miss": m["p_pow_L"] - m["em"]})
    inside = sum(abs(c["miss"]) <= tolerance + 1e-12 for c in cells)
    worst = max(cells, key=lambda c: abs(c["miss"]))
    return {"verdict": HELD if inside == len(cells) else NOT_HELD, "models": len(names), "cells": cells, "inside": inside,
            "n_cells": len(cells), "largest_miss": worst["miss"], "largest_cell": (worst["size"], worst["L"])}


# ---------- P3 ----------

def subset_zero_share(exact: np.ndarray, k: int = 50, draws: int = 1000, seed: int = SEED_SUB) -> float:
    """Share of random k-item subsets (the same subsets for every cell) in which no item is exactly right."""
    rng = np.random.default_rng(seed)
    n = len(exact)
    hits = [not exact[rng.choice(n, min(k, n), replace=False)].any() for _ in range(draws)]
    return float(np.mean(hits))


def subset_em_interval(exact: np.ndarray, k: int = 50, draws: int = 1000, seed: int = SEED_SUB) -> tuple[float, float]:
    """2.5th and 97.5th percentile of exact match over random k-item subsets (CH4)."""
    rng = np.random.default_rng(seed)
    n = len(exact)
    vals = [exact[rng.choice(n, min(k, n), replace=False)].mean() for _ in range(draws)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def small_cells(tables_by_name: dict[str, dict]) -> list[dict]:
    """Cells (model, L) whose exact match is above 0 and below 0.01, with the 50-item reading and the random-subset share."""
    cells = []
    for name, t in tables_by_name.items():
        for L in LS:
            e = exact_items(t, L)
            em = float(e.mean())
            if 0 < em < SMALL_CELL:
                cells.append({"model": name, "L": L, "em": em, "first50_zero": not e[:50].any(), "random50_zero": subset_zero_share(e)})
    return cells


def p3(models: dict[str, dict]) -> dict:
    if len(models) < 4:
        return {"verdict": NO_TEST, "cells": [], "why": "fewer than four models on the size axis"}
    cells = small_cells(models)
    if not cells:
        return {"verdict": NO_TEST, "cells": [], "why": "no cell has an exact match above 0 and below 0.01"}
    zero = sum(c["first50_zero"] for c in cells)
    return {"verdict": HELD if zero > len(cells) / 2 else NOT_HELD, "cells": cells, "zero": zero, "n_cells": len(cells)}


def p3_checkpoints(tables: dict) -> list[dict]:
    """The same counts on the checkpoint axis (extension, no verdict)."""
    rows = []
    for s in SMALL:
        for step, t in sorted(tables.get(s, {}).items()):
            rows += [{**c, "model": s, "step": step} for c in small_cells({s: t})]
    return rows


# ---------- P4 (extension) ----------

def p4_share(steps, loss) -> dict:
    """Share of the total fall across the best pair of checkpoints a < b with a >= 1 and b <= 4a. The total fall is the largest drop
    from any checkpoint to any later one. Ties go to the smaller a, then the smaller b. None if the curve never falls."""
    steps, y = list(steps), np.asarray(loss, dtype=float)
    total = max((y[i] - y[j] for i in range(len(y)) for j in range(i + 1, len(y))), default=0.0)
    if total <= 0:
        return {"share": None, "pair": None, "total": float(total)}
    best, pair = 0.0, None
    for i, a in enumerate(steps):
        for j in range(i + 1, len(steps)):
            if a >= 1 and steps[j] <= 4 * a and (y[i] - y[j]) / total > best + 1e-12:
                best, pair = (y[i] - y[j]) / total, (a, steps[j])
    return {"share": float(best), "pair": pair, "total": float(total)}


def has_induction(loss) -> np.ndarray:
    """1 where the loss is below the midpoint between the curve's highest and lowest value, else 0."""
    y = np.asarray(loss, dtype=float)
    return (y < (y.max() + y.min()) / 2).astype(float)


def p4_size(steps, loss) -> dict:
    sh = p4_share(steps, loss)
    if sh["share"] is None:
        return {"verdict": NO_TEST, **sh}
    s_loss, s_thr = sharpness(loss), sharpness(has_induction(loss))
    stays = sh["share"] > 0.5
    sharper = s_thr is not None and s_loss is not None and s_thr >= s_loss - 1e-12
    return {**sh, "stays_sharp": stays, "sharp_loss": s_loss, "sharp_thr": s_thr, "sharper": sharper,
            "verdict": HELD if stays and sharper else NOT_HELD}


def p4(curves: dict[str, tuple[list, list]]) -> dict:
    """curves: size -> (steps, mean repeated-half loss) for 70m and 160m from notebook 28's tables."""
    per = {s: (p4_size(*curves[s]) if s in curves else {"verdict": NO_TEST}) for s in ("70m", "160m")}
    v = [per[s]["verdict"] for s in per]
    if NO_TEST in v:
        verdict = NO_TEST
    else:
        verdict = HELD if v.count(HELD) == 2 else SPLIT if HELD in v else NOT_HELD
    return {"verdict": verdict, "sizes": per}


def load_p4_curves(root28: Path) -> dict[str, tuple[list, list]]:
    """Mean repeated-half loss of notebook 28 at each checkpoint: size -> (steps, loss). Reads 28's seq_scores.npz files."""
    out = {}
    for size in ("70m", "160m"):
        folders = sorted((Path(root28) / size).glob("step*"), key=lambda p: int(p.name[4:])) if (Path(root28) / size).exists() else []
        folders = [d for d in folders if (d / "_done.json").exists()]
        if folders:
            out[size] = ([int(d.name[4:]) for d in folders], [float(np.load(d / "seq_scores.npz")["loss_rep"].mean()) for d in folders])
    return out


# ---------- T2 and T3 (shown, no verdict) ----------

def t2_summary(t: dict) -> dict:
    ok = unpack(t["t2_ok"], t["t2_ok"].shape[1] * 8)
    valid = np.arange(ok.shape[1])[None, :] < t["t2_len"][:, None]
    return {"em": float((ok | ~valid).all(1).mean()), "p": float(ok[valid].mean()), "logp": float(t["t2_lp"].astype(float).mean()),
            "shuf": float(t["t2_shuf"])}


def t3_summary(t: dict, shuffle: np.ndarray) -> dict:
    """Accuracy, Brier score and probability on the right option, from the four letter log-probabilities. The shuffled control scores
    each item against another item's correct option (the T2 derangement)."""
    z = t["t3_logp"].astype(float)
    pr = np.exp(z - z.max(1, keepdims=True))
    pr /= pr.sum(1, keepdims=True)
    correct = t["t3_correct"].astype(int)
    n = len(correct)
    onehot = np.eye(4)[correct]
    shuf = correct[np.asarray(shuffle)[:n]]
    return {"acc": float((pr.argmax(1) == correct).mean()), "brier": float(((pr - onehot) ** 2).sum(1).mean()),
            "p_right": float(pr[np.arange(n), correct].mean()), "acc_shuffled": float((pr.argmax(1) == shuf).mean())}


# ---------- the scorecard ----------

def run_all(tables: dict, curves28: dict) -> dict:
    models = final_tables(tables)
    return {"axis": size_axis(tables), "p1": p1(models), "p2": p2(models), "p3": p3(models), "p4": p4(curves28)}


def fmt(x, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def scorecard(res: dict):
    """One row per prediction: the verdict (computed above) and the numbers it rests on."""
    import pandas as pd
    r1, r2, r3, r4 = res["p1"], res["p2"], res["p3"], res["p4"]
    rows = [("1. Exact-match sharpness rises with L, log-probability sharpness does not", r1["verdict"],
             r1.get("why") or (f"D exact match {fmt(r1['D']['em'])}, 95% interval {fmt(r1['ci']['em'][0])} to {fmt(r1['ci']['em'][1])}; "
                               f"D log-probability {fmt(r1['D']['lp'])}, interval {fmt(r1['ci']['lp'][0])} to {fmt(r1['ci']['lp'][1])}")),
            ("2. p to the power L is within 0.05 of measured exact match", r2["verdict"],
             r2.get("why") or f"{r2['inside']} of {r2['n_cells']} cells inside; largest miss {r2['largest_miss']:+.3f} at {r2['largest_cell'][0]}, L = {r2['largest_cell'][1]}"),
            ("3. At 50 items small non-zero accuracies read as zero", r3["verdict"],
             r3.get("why") or f"first 50 items read 0 in {r3['zero']} of {r3['n_cells']} small cells"),
            ("4. The repeated-half loss drop stays sharp on a log axis and looks sharper thresholded (extension, not a replication)", r4["verdict"],
             "; ".join(f"{s}: " + (f"share {fmt(v.get('share'))}, sharpness {fmt(v.get('sharp_loss'))} to {fmt(v.get('sharp_thr'))}" if "share" in v and v["share"] is not None else v["verdict"])
                       for s, v in r4["sizes"].items()))]
    return pd.DataFrame(rows, columns=["prediction", "verdict", "numbers"])
