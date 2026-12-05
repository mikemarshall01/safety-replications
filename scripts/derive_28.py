"""Make the small copy of 28's per-checkpoint tables (data/28/derived/) from the raw tables (data/pythia/28/).

The raw tables stay on my PC, outside the repository. The copy keeps summary.json, offset_profile.npy and _done.json whole, and heads.csv whole plus two
columns: the mean prefix-matching score of each head with the previous-token group ablated and with the random group ablated
(empty before step 512, where there is no group test).

In seq_scores.npz it keeps the per-sequence columns of the heads the notebook reads, and zeroes the rest so the arrays keep their shape
and compress to almost nothing. The heads kept are those of the prediction file's rules:
- rule (f): the induction heads are defined afresh at every checkpoint (the 3 with the highest prefix matching there), so the union of
  those over all checkpoints is kept;
- rule (g): the 3 highest prefix matching, the 3 highest text previous-token score, and the 3 highest random-sequence previous-token
  score at the last checkpoint (the last gives the order shown beside the verdict).
attn_example.npz keeps the attention of the (g) heads only.

  uv run python -m scripts.derive_28 [--raw data/pythia/28] [--out data/28/derived]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from studies import analyse28 as A

PER_SEQ_KEYS = ("prefix_seq", "prev_rand_seq", "prefix_seq_prev_abl", "prefix_seq_random_abl")


def _top(values, k: int = 3) -> list[int]:
    return [int(i) for i in np.argsort(-np.asarray(values), kind="stable")[:k]]   # ties to the lower layer, then the lower head


def derive(raw: Path, out: Path, sizes=("70m", "160m")) -> dict:
    selected = {}
    for size in sizes:
        steps = A.available_steps(raw, size)
        if not steps:
            continue
        heads = {s: pd.read_csv(raw / size / f"step{s}" / "heads.csv") for s in steps}
        last = heads[steps[-1]]
        final = {"prefix": _top(last.prefix_match), "prev_text": _top(last.prev_tok_text), "prev_rand": _top(last.prev_tok_rand)}
        per_step = sorted({i for s in steps for i in _top(heads[s].prefix_match)})
        keep = sorted(set(per_step) | set().union(*map(set, final.values())))
        selected[size] = {"final": final, "per_step_union": per_step, "kept": keep}
        n_heads = int(last["head"].max()) + 1
        attn_keep = sorted(set().union(*map(set, final.values())))
        for s in steps:
            src, dst = raw / size / f"step{s}", out / size / f"step{s}"
            dst.mkdir(parents=True, exist_ok=True)
            for f in ("summary.json", "offset_profile.npy", "_done.json"):
                shutil.copy(src / f, dst / f)
            z = dict(np.load(src / "seq_scores.npz"))
            h = heads[s].copy()
            for col, key in (("prefix_prev_abl", "prefix_seq_prev_abl"), ("prefix_random_abl", "prefix_seq_random_abl")):
                h[col] = z[key].astype(float).mean(0) if key in z else np.nan
            h.to_csv(dst / "heads.csv", index=False)
            for k in PER_SEQ_KEYS:
                if k in z:
                    kept = np.zeros_like(z[k]); kept[:, keep] = z[k][:, keep]; z[k] = kept
            np.savez_compressed(dst / "seq_scores.npz", **z)
            if (src / "attn_example.npz").exists():
                a = dict(np.load(src / "attn_example.npz"))
                kept = np.zeros_like(a["attn"])
                for i in attn_keep:
                    kept[i // n_heads, i % n_heads] = a["attn"][i // n_heads, i % n_heads]
                a["attn"] = kept
                np.savez_compressed(dst / "attn_example.npz", **a)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selected_heads.json").write_text(json.dumps(selected) + "\n")
    return selected


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(A.REAL))
    ap.add_argument("--out", default=str(A.DERIVED))
    a = ap.parse_args()
    print(derive(Path(a.raw), Path(a.out)))
