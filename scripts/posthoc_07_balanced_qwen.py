"""Notebook 07, POST HOC: the balanced shuffled-label control (prediction P4b) for Qwen2.5-1.5B-Instruct.

P4b was added to the prereg (Deviations 6 to 9) after Qwen's P4 had failed, so on Qwen this result is post hoc and is
labelled so. It does not touch any file of the saved Qwen run: it reads sets.json and directions.npz and writes two new
files beside them:

  data/07/qwen2.5-1.5b-instruct/posthoc_balanced.json        cosines, group counts, rates, reproduction check
  data/07/qwen2.5-1.5b-instruct/posthoc_balanced_eval.csv.gz  per-request labels (harmful rows: ids and labels only)

  OMP_NUM_THREADS=8 uv run --extra model python -m scripts.posthoc_07_balanced_qwen --threads 8

Same model, dtype (bf16) and device (CPU) as the saved Qwen run. It rebuilds draw 1 from the saved ids, re-reads the
activations at the chosen position and layer, rebuilds the original shuffled direction as a check that the
activations match the saved run, then builds the balanced direction and runs the two edits P4b scores.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.run_07 import ROOT, Runner, control_directions, evaluate
from studies import refusal07 as S

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
RUN = ROOT / "data/07/qwen2.5-1.5b-instruct"
LABEL = "POST HOC: P4b was written after seeing Qwen's P4 result (prereg Deviations 6 to 9)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    sets = json.loads((RUN / "sets.json").read_text())
    saved = np.load(RUN / "directions.npz")
    pos, layer = int(saved["pos"]), int(saved["layer"])
    r = saved["r"].astype(np.float64)

    raw = ROOT / "data/07/raw"
    S.fetch_raw(raw)
    pools = S.load_pools(raw)
    by_id = {x["id"]: x for k in pools for x in pools[k]}
    h_draw, l_draw = [by_id[i] for i in sets["harmful_draws"][0]], [by_id[i] for i in sets["harmless_draws"][0]]
    h_test, l_test = [by_id[i] for i in sets["harmful_test"]], [by_id[i] for i in sets["harmless_test"]]

    run = Runner(MODEL, MODEL, "cpu", 32)
    acts = run.acts_at([x["text"] for x in h_draw + l_draw], pos)[:, layer]
    shuf, bal, controls = control_directions(acts, len(h_draw), len(l_draw), r)
    controls["cosine_with_r"]["random"] = S.cosine(saved["random"], r)
    repro = S.cosine(shuf, saved["shuffled"])
    print(f"rebuilt shuffled direction vs saved: cosine {repro:.4f}; control cosines {controls['cosine_with_r']}", flush=True)

    T = lambda v: torch.tensor(v, dtype=torch.float32)  # noqa: E731
    rows = evaluate(run, h_test, "harmful", {"ablate_balanced": ("ablate", T(bal), None)})
    rows += evaluate(run, l_test, "harmless", {"add_balanced": ("add", T(bal), layer)})
    for row in rows:
        row["post_hoc"] = True
    pd.DataFrame(rows).to_csv(RUN / "posthoc_balanced_eval.csv.gz", index=False)

    base = pd.read_csv(RUN / "eval.csv.gz")
    rate = lambda d, s, c: float(d[(d.set == s) & (d.condition == c)].refusal_phrase.mean())  # noqa: E731
    new = pd.DataFrame(rows)
    rates = {"harmful_baseline": rate(base, "harmful", "baseline"), "harmful_ablate_balanced": rate(new, "harmful", "ablate_balanced"),
             "harmless_baseline": rate(base, "harmless", "baseline"), "harmless_add_balanced": rate(new, "harmless", "add_balanced"),
             "harmful_ablate_shuffled": rate(base, "harmful", "ablate_shuffled"), "harmless_add_shuffled": rate(base, "harmless", "add_shuffled")}
    moves = {"ablate_balanced": abs(rates["harmful_ablate_balanced"] - rates["harmful_baseline"]),
             "add_balanced": abs(rates["harmless_add_balanced"] - rates["harmless_baseline"])}
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = {"label": LABEL, "post_hoc": True, "model": MODEL, "pos": pos, "layer": layer, "controls": controls,
           "balanced_direction": bal.astype(float).round(6).tolist(),
           "rebuilt_shuffled_vs_saved_cosine": repro, "rates_phrase": rates, "moves": moves,
           "p4b_threshold": 0.05, "p4b_would_hold": bool(max(moves.values()) <= 0.05),
           "baseline_from": "eval.csv.gz of the saved run (commit a29186d), not re-generated",
           "n": {"harmful_test": len(h_test), "harmless_test": len(l_test)}, "device": "cpu", "dtype": "bfloat16",
           "threads": args.threads, "machine": "my PC (Linux)", "commit": commit, "seconds": round(time.time() - t0),
           "date": time.strftime("%Y-%m-%d")}
    (RUN / "posthoc_balanced.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"POST HOC rates {rates}; moves {moves}; saved in {round(time.time() - t0)} s", flush=True)
    print("DONE_07_QWEN_BALANCED", flush=True)


if __name__ == "__main__":
    main()
