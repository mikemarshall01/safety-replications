"""Collect step for notebook 27 (The order things are learned): train every setting and save the tables. Local CPU, no paid calls.

  uv run python -m scripts.train_27 --plumbing        # the planted 4 x 4 problem, saved to data/27/plumbing/ (seconds)
  uv run python -m scripts.train_27                   # every real setting, saved to data/27/ (about 30 to 40 seconds)
  uv run python -m scripts.train_27 --only main_dec   # one setting

Saved: data/27/modes.csv.gz   one row per setting, seed and checkpoint: step, t = eta * step, strength of each of the 8 modes
       data/27/settings.json  per setting: data set, start, depth, activation, eta, t_max, final strengths s, final loss
       data/27/plumbing/*     the plumbing test's tables
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from studies.modes_27 import (equal_strength_matrix, init_decoupled, init_random, modes_of, remove_mode, run_plumbing,
                              train_modes, tree_matrix)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/27"
SEEDS = list(range(10))
ETA = 1e-3
U0 = 1e-3  # the main starting strength
T_MAX = {1: 8.0, 2: 30.0, 4: 40.0, 6: 60.0}  # weight matrices -> time to run, long enough for the slowest mode to finish
T_MAX_RANDOM_DEEP = {4: 150.0, 6: 300.0}  # the deep random starts are slower (raised after the first run did not converge by 40 and 60)


def settings() -> dict[str, dict]:
    """Every real setting. data: tree | equal | removed. start: dec (balanced, every mode begins at u0) | rand (Gaussian)."""
    s = {}
    for start in ("dec", "rand"):
        s[f"main_{start}"] = dict(data="tree", start=start, layers=2, u0=U0)
        s[f"shallow_{start}"] = dict(data="tree", start=start, layers=1, u0=U0)
        s[f"L4_{start}"] = dict(data="tree", start=start, layers=4, u0=U0)
        s[f"L6_{start}"] = dict(data="tree", start=start, layers=6, u0=U0)
        s[f"equal_{start}"] = dict(data="equal", start=start, layers=2, u0=U0)
        s[f"removed_{start}"] = dict(data="removed", start=start, layers=2, u0=U0)
        for u0 in (1e-6, 0.1, 0.5):
            s[f"scale_{start}_{u0:g}"] = dict(data="tree", start=start, layers=2, u0=u0)
    for act in ("tanh", "relu"):
        s[f"{act}_rand"] = dict(data="tree", start="rand", layers=2, u0=U0, act=act, hidden=32)
    return s


def build_setting(name: str, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Train one setting for every seed. Returns the table and the settings entry."""
    y = tree_matrix()
    u, s_tree, v = modes_of(y)
    y_used = {"tree": y, "equal": equal_strength_matrix(y), "removed": remove_mode(y, 0)}[cfg["data"]]
    s_final = modes_of(y_used)[1]
    layers, hidden, act = cfg["layers"], cfg.get("hidden", 8), cfg.get("act")
    if cfg["start"] == "dec":
        u0 = np.where(s_final > 0, cfg["u0"], 0.0)
        ws = init_decoupled(y_used, u0, layers, SEEDS)
    else:
        ws = init_random(layers, SEEDS, hidden=hidden, typical=cfg["u0"])
    t_max = 30.0 if act else (T_MAX_RANDOM_DEEP.get(layers, T_MAX[layers]) if cfg["start"] == "rand" else T_MAX[layers])
    res = train_modes(y_used, ws, t_max, ETA, act=act, u=u, v=v)
    rows = []
    for i, seed in enumerate(SEEDS):
        df = pd.DataFrame(res["strength"][i], columns=[f"m{k}" for k in range(8)])
        df.insert(0, "t", res["t"])
        df.insert(0, "step", res["steps"])
        df.insert(0, "seed", seed)
        df.insert(0, "setting", name)
        rows.append(df)
    entry = {**cfg, "eta": ETA, "t_max": t_max, "s": [round(float(x), 6) for x in s_final],
             "final_loss_mean": float(res["final_loss"].mean()), "final_loss_max": float(res["final_loss"].max())}
    return pd.concat(rows), entry


def write_modes(tables: list[pd.DataFrame], path: Path) -> None:
    df = pd.concat(tables)
    df.to_csv(path, index=False, float_format="%.5g", compression="gzip")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plumbing", action="store_true")
    ap.add_argument("--only")
    args = ap.parse_args()
    if args.plumbing:
        out = DATA / "plumbing"
        out.mkdir(parents=True, exist_ok=True)
        info = {}
        for label, strengths in (("planted", (4.0, 1.0)), ("equal", (4.0, 4.0)), ("nothing", ())):
            r = run_plumbing(strengths)
            df = pd.DataFrame(r["strength"][0, :, :4], columns=[f"m{k}" for k in range(4)])
            df.insert(0, "t", r["t"])
            df.to_csv(out / f"plumbing_{label}.csv.gz", index=False, float_format="%.6g", compression="gzip")
            info[label] = {"s": r["s"].tolist(), "final": r["final"][0].round(6).tolist(),
                           "half_time": [None if np.isnan(x) else round(float(x), 5) for x in r["half_time"][0]]}
        (out / "plumbing.json").write_text(json.dumps(info, indent=2) + "\n")
        print(json.dumps(info, indent=2))
        return
    DATA.mkdir(parents=True, exist_ok=True)
    todo = {k: v for k, v in settings().items() if args.only in (None, k)}
    path, meta_path = DATA / "modes.csv.gz", DATA / "settings.json"
    old = pd.read_csv(path) if args.only and path.exists() else None
    meta = json.loads(meta_path.read_text()) if args.only and meta_path.exists() else {}
    tables = [] if old is None else [old[old.setting != args.only]]
    for name, cfg in todo.items():
        t0 = time.time()
        table, entry = build_setting(name, cfg)
        tables.append(table)
        meta[name] = entry
        print(f"{name:>16}: {time.time() - t0:5.1f} s, final loss {entry['final_loss_max']:.2e}", flush=True)
    write_modes(tables, path)
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    print(f"saved {path.name} ({path.stat().st_size / 1e6:.2f} MB, sha256 {hashlib.sha256(path.read_bytes()).hexdigest()[:12]}) and settings.json")


if __name__ == "__main__":
    main()
