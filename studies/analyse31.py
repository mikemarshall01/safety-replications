"""Measures and verdicts for notebook 31. Every verdict is computed here, by the rules in prereg/2026-12-04-replication-31.md (entry 1).

Reads only the saved small tables: the lens summaries (data/31/summaries/<tag>/<unit>/, or the plumbing run's data/pythia/plumbing/31/lens/)
and the collector's logit-lens tables at the 8 checkpoints. No model is loaded.

Arrays are per passage and per reading: shape (n_passages, L + 1). Reading l = 0 is the embedding output, l = L is the model's own output.
"Below the last" means l = 0 .. L - 1, which is `[:, :-1]`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
FULL_LENS = ROOT / "data" / "31" / "summaries"
PLUMB_LENS = ROOT / "data" / "pythia" / "plumbing" / "31" / "lens"
EXT_FULL = ROOT / "data" / "pythia" / "31" / "160m"
EXT_PLUMB = ROOT / "data" / "pythia" / "plumbing" / "31" / "70m"
EXT_STEPS = (0, 256, 1000, 2000, 5000, 20000, 60000, 143000)
P5_STEPS = EXT_STEPS[1:]                    # the 7 checkpoints from 256
SEEDS = (0, 1, 2)
# (tag, label) of the two models, and of the tuned-lens checkpoints (tag, step), in the full run and in the plumbing run
FULL_MODELS = (("gpt2", "GPT-2 small"), ("pythia160m_s143000", "pythia-160m"))
FULL_CKPTS = (("pythia160m_s0", 0), ("pythia160m_s1000", 1000), ("pythia160m_s20000", 20000), ("pythia160m_s143000", 143000))
PLUMB_MODELS = (("tiny_gpt2", "tiny GPT-2 style"), ("tiny_neox", "tiny GPT-NeoX style"))
PLUMB_CKPTS = (("tiny_neox_s0", 0), ("tiny_neox_s30", 30), ("tiny_neox", 150))


# ---------------------------------------------------------------- loading

def load_unit(root: Path, tag: str, unit: str) -> dict | None:
    d = Path(root) / tag / unit
    if not (d / "_done.json").exists():
        return None
    z = np.load(d / "per_passage.npz")
    out = {"loss": z["loss"].astype(float), "kl": z["kl_to_final"].astype(float), "acc": z["top1_acc"].astype(float),
           "depth": np.load(d / "depth.npy"), "meta": json.loads((d / "meta.json").read_text()),
           "bias": np.array(json.loads((d / "bias.json").read_text())["kl_mean_final_to_mean_lens"]),
           "examples": json.loads((d / "examples.json").read_text())}
    if (d / "train_loss.npy").exists():
        out["train_loss"] = np.load(d / "train_loss.npy")
    return out


def load_model(root: Path, tag: str) -> dict:
    """All units of one model: logit, tuned (list by seed), shuffled, library (None if absent)."""
    tuned = [load_unit(root, tag, f"tuned_seed{s}") for s in SEEDS]
    return {"logit": load_unit(root, tag, "logit"), "tuned": [t for t in tuned if t is not None], "shuffled": load_unit(root, tag, "shuffled_seed0"),
            "library": load_unit(root, tag, "library")}


def lens_is_full(root: Path = FULL_LENS) -> bool:
    """True once the real lens run has written every unit the scoring rules need."""
    need = [("gpt2", u) for u in ("logit", "tuned_seed0", "tuned_seed1", "tuned_seed2", "shuffled_seed0")]
    need += [("pythia160m_s143000", u) for u in ("logit", "tuned_seed0", "tuned_seed1", "tuned_seed2", "shuffled_seed0")]
    need += [(f"pythia160m_s{s}", u) for s in (0, 1000, 20000) for u in ("logit", "tuned_seed0")]
    ok = all((Path(root) / t / u / "_done.json").exists() for t, u in need)
    lib = Path(root) / "gpt2" / "library"
    return ok and ((lib / "_done.json").exists() or (lib / "_not_tested.json").exists())   # a library lens that failed its checks is "not tested"


def ext_steps_available(root: Path) -> list[int]:
    return sorted(int(p.parent.name.removeprefix("step")) for p in Path(root).glob("step*/_done.json"))


def ext_is_full(root: Path = EXT_FULL) -> bool:
    return all(s in ext_steps_available(root) for s in EXT_STEPS)


def load_ext(root: Path, steps=None) -> dict[int, dict]:
    """The collector's tables per checkpoint: loss, kl, acc (500, L+1), depth (500, 127), bias."""
    out = {}
    for s in steps or ext_steps_available(root):
        d = Path(root) / f"step{s}"
        z = np.load(d / "per_passage.npz")
        out[s] = {"loss": z["loss"].astype(float), "kl": z["kl_to_final"].astype(float), "acc": z["top1_acc"].astype(float),
                  "depth": np.load(d / "depth.npy"),
                  "bias": np.array(json.loads((d / "bias.json").read_text())["kl_mean_final_to_mean_lens"])}
    return out


# ---------------------------------------------------------------- measures

def layer_mean(a: np.ndarray) -> np.ndarray:
    """Mean over passages at each reading."""
    return np.asarray(a).mean(0)


def below_last(a: np.ndarray) -> np.ndarray:
    """Per-passage mean over the readings below the last, shape (n,)."""
    return np.asarray(a)[:, :-1].mean(1)


def boot_ci(x: np.ndarray, n: int = 1000, seed: int = 3101, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean over passages."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    a = (1 - level) / 2
    return float(np.quantile(m, a)), float(np.quantile(m, 1 - a))


def seed_band(units: list[dict], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean over seeds of the layer means, with the lowest and highest seed at each reading."""
    m = np.stack([layer_mean(u[key]) for u in units])
    return m.mean(0), m.min(0), m.max(0)


def mean_depth(depth: np.ndarray) -> float:
    return float(np.asarray(depth, float).mean())


def depth_counts(depth: np.ndarray, n_readings: int) -> np.ndarray:
    return np.bincount(np.asarray(depth).ravel().astype(int), minlength=n_readings)


def first_settled(top_ids_by_reading: list[list[str]]) -> list[int]:
    """For one example grid (readings x positions of top guesses, last row = the model's own): the first reading from which each
    position's top guess equals the final one and stays equal."""
    final = top_ids_by_reading[-1]
    out = []
    for j in range(len(final)):
        l = len(top_ids_by_reading) - 1
        while l > 0 and top_ids_by_reading[l - 1][j] == final[j]:
            l -= 1
        out.append(l)
    return out


# ---------------------------------------------------------------- verdicts

def combine(per_model: list[bool]) -> str:
    """Held in every model: held. In some: split. In none: did not hold."""
    if all(per_model):
        return "held"
    return "split" if any(per_model) else "did not hold"


def p1_model(logit: dict, tuned: list[dict]) -> dict:
    """Tuned KL below logit KL at every reading below the last for every seed, and the largest drop in the first third of the readings."""
    if not tuned:
        return {"every_layer_all_seeds": False, "smallest_drop_per_seed": [], "largest_drop_reading": -1, "largest_drop": float("nan"),
                "early_third": False, "first_third_readings": 0, "held": False, "n_seeds": 0}
    lg = layer_mean(logit["kl"])[:-1]
    per_seed = [layer_mean(t["kl"])[:-1] for t in tuned]
    worst = [float((lg - s).min()) for s in per_seed]                    # smallest drop over readings, per seed (must be > 0)
    every = bool(len(tuned) > 0 and all(w > 0 for w in worst))
    drop = lg - np.mean(per_seed, 0)
    n = len(lg)
    best = int(np.argmax(drop))
    early = best < math.ceil(n / 3)
    return {"every_layer_all_seeds": every, "smallest_drop_per_seed": worst, "largest_drop_reading": best, "largest_drop": float(drop[best]),
            "early_third": bool(early), "first_third_readings": math.ceil(n / 3), "held": bool(every and early), "n_seeds": len(tuned)}


def p2_model(logit: dict, tuned: list[dict]) -> dict:
    """Bias (KL of mean distributions) averaged over the readings below the last: logit lens above the tuned lens for every seed."""
    lg = float(np.mean(logit["bias"][:-1]))
    ts = [float(np.mean(t["bias"][:-1])) for t in tuned]
    return {"logit_bias": lg, "tuned_bias_per_seed": ts, "held": bool(len(ts) > 0 and all(lg > t for t in ts)),
            "logit_above_tuned_at_every_reading": bool(all(np.all(logit["bias"][:-1] > t["bias"][:-1]) for t in tuned))}


def p3_model(tuned: list[dict], max_rise: float = 0.1) -> dict:
    """Mean loss against the true next token never rises by more than 0.1 nats between neighbouring readings (0..L), and ends below where it began."""
    rises, ends = [], []
    for t in tuned:
        m = layer_mean(t["loss"])
        rises.append(float(np.max(np.diff(m))))
        ends.append(bool(m[-1] < m[0]))
    return {"largest_rise_per_seed": rises, "ends_below_start": ends, "held": bool(len(tuned) > 0 and all(r <= max_rise for r in rises) and all(ends))}


def p4(mine: list[dict], library: dict | None, tol: float = 0.10) -> dict:
    """GPT-2 small: |mine - library| / library on the mean KL over the readings below the last. Not tested if there is no library lens."""
    if library is None or not mine:
        return {"verdict": "not tested"}
    m = [float(layer_mean(t["kl"])[:-1].mean()) for t in mine]
    lib = float(layer_mean(library["kl"])[:-1].mean())
    mean = float(np.mean(m))
    ratio = abs(mean - lib) / lib
    return {"mine": mean, "mine_by_seed": m, "library": lib, "signed_difference": mean - lib, "relative_gap": ratio,
            "verdict": "held" if ratio <= tol else "did not hold"}


def identity_ok(model: dict, tol: float = 1e-4) -> bool:
    """Entry 1: zero weights through my code must equal the logit lens on the real model (entry 2: on the first 20 test passages,
    largest difference in loss and KL within 1e-4). If not, prediction 4 is "not tested"."""
    meta = (model.get("logit") or {}).get("meta", {})
    return all(meta.get(k, 0.0) <= tol for k in ("identity_max_abs_diff_loss", "identity_max_abs_diff_kl"))


def p5(ext: dict[int, dict]) -> dict:
    """Extension: over the 7 checkpoints from 256, Spearman rho(step, mean prediction depth) < 0 and depth at 143,000 below depth at 1,000."""
    if not all(s in ext for s in P5_STEPS):
        return {"verdict": "cannot be judged", "reason": f"needs the checkpoints {list(P5_STEPS)}; have {sorted(ext)}"}
    d = {s: mean_depth(ext[s]["depth"]) for s in ext}
    ys = [d[s] for s in P5_STEPS]
    rho, p = spearmanr(list(P5_STEPS), ys) if len(set(ys)) > 1 else (0.0, 1.0)      # a flat series has no trend
    ok = bool(rho < 0 and d[143000] < d[1000])
    return {"rho": float(rho), "p_value": float(p), "depth_by_step": {int(s): v for s, v in sorted(d.items())},
            "depth_143000_below_1000": bool(d[143000] < d[1000]), "verdict": "held" if ok else "did not hold"}


def controls(model: dict) -> dict:
    """The shuffled-target control: it behaves as it should if its mean KL is above the trained lens's at every reading below the last."""
    out = {}
    if model.get("shuffled") is not None and model["tuned"]:
        sh = layer_mean(model["shuffled"]["kl"])[:-1]
        tu = layer_mean(model["tuned"][0]["kl"])[:-1]
        out["shuffled_above_trained_everywhere"] = bool(np.all(sh > tu))
        out["shuffled_mean_kl"], out["trained_seed0_mean_kl"] = float(sh.mean()), float(tu.mean())
    last = [float(np.abs(u["kl"][:, -1]).max()) for u in [model["logit"], *model["tuned"]] if u is not None]
    out["largest_kl_at_last_reading"] = max(last) if last else None
    return out


def scorecard(models: dict[str, dict], ext: dict[int, dict], gpt2_key: str) -> list[dict]:
    """The five predictions, one row each with its numbers and verdict. models maps a label to load_model()'s dict."""
    rows = []
    p1s = {k: p1_model(m["logit"], m["tuned"]) for k, m in models.items()}
    rows.append({"n": 1, "verdict": combine([v["held"] for v in p1s.values()]), "detail": p1s})
    p2s = {k: p2_model(m["logit"], m["tuned"]) for k, m in models.items()}
    rows.append({"n": 2, "verdict": combine([v["held"] for v in p2s.values()]), "detail": p2s})
    p3s = {k: p3_model(m["tuned"]) for k, m in models.items()}
    rows.append({"n": 3, "verdict": combine([v["held"] for v in p3s.values()]), "detail": p3s})
    r4 = p4(models[gpt2_key]["tuned"], models[gpt2_key]["library"]) if identity_ok(models[gpt2_key]) else \
        {"verdict": "not tested", "reason": "a lens with zero weights did not equal the logit lens on GPT-2 small (tolerance 1e-4)"}
    rows.append({"n": 4, "verdict": r4["verdict"], "detail": r4})
    r5 = p5(ext)
    rows.append({"n": 5, "verdict": r5["verdict"], "detail": r5})
    return rows


def score_line(row: dict, pilot: bool) -> str:
    """One printed line per prediction, with its numbers. In a pilot the verdict is replaced by a note."""
    n, d, v = row["n"], row["detail"], ("PILOT, no verdict" if pilot else row["verdict"])
    if n == 1:
        parts = [f"{k}: every reading below the last lower in {'all' if x['every_layer_all_seeds'] else 'not all'} {x['n_seeds']} seeds "
                 f"(smallest drop {min(x['smallest_drop_per_seed'], default=float('nan')):.3f} nats), largest drop at reading {x['largest_drop_reading']} "
                 f"({x['largest_drop']:.2f} nats; first third is 0 to {x['first_third_readings'] - 1})" for k, x in d.items()]
    elif n == 2:
        parts = [f"{k}: logit-lens bias {x['logit_bias']:.3f}, tuned-lens bias by seed {', '.join(f'{t:.3f}' for t in x['tuned_bias_per_seed'])}" for k, x in d.items()]
    elif n == 3:
        parts = [f"{k}: largest rise between neighbouring readings by seed {', '.join(f'{r:.3f}' for r in x['largest_rise_per_seed'])} nats "
                 f"(limit 0.1), ends below start: {x['ends_below_start']}" for k, x in d.items()]
    elif n == 4:
        parts = [f"not tested: {d.get('reason', 'no library lens could be loaded faithfully')}"] if d["verdict"] == "not tested" else \
                [f"mine {d['mine']:.4f} (seeds {', '.join(f'{m:.4f}' for m in d['mine_by_seed'])}), library {d['library']:.4f}, "
                 f"mine minus library {d['signed_difference']:+.4f}, gap {d['relative_gap']:.1%} (limit 10%)"]
    else:
        parts = [d["reason"]] if "reason" in d else \
                [f"Spearman rho {d['rho']:.2f} (p {d['p_value']:.3f}); mean depth at 1,000 {d['depth_by_step'][1000]:.2f}, at 143,000 {d['depth_by_step'][143000]:.2f}"]
    return f"Prediction {n}{' (extension)' if n == 5 else ''}: {v}. " + "; ".join(parts)
