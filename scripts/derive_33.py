"""Make notebook 33's small tier-1 tables from the collected tier-2 tables, and write the pilot flag.

  uv run python -m scripts.derive_33 --pilot          # data/33/run_info.json says pilot; the notebook reads the plumbing tables
  uv run python -m scripts.derive_33                  # data/33/derived/ and data/33/run_info.json (pilot false) from data/pythia/33

Per model and step (data/33/derived/<folder>/step<N>.npz): for T1 and each L the right-or-wrong bit of every answer position
(bit-packed) and each item's mean log-probability (float16); the mean shuffled-target log-probability per L (one number); the same for
T2 with its answer lengths; T3's letter log-probabilities and the correct option. Per-position log-probabilities stay on my PC, outside the repository.
Also: p4_curves.json (notebook 28's mean repeated-half loss per checkpoint) and, if a float16 and a re-collected table of pythia-1b
both exist, compare_1b.json (what the number type changes). The float16 folders of 1.4b and 2.8b are never read.
Prints counts and sizes, no result value.
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
from pathlib import Path

import numpy as np

from studies import analyse33 as A
from studies.analyse28 import DERIVED as DERIVED_28, REAL as RAW_28

ROOT = Path(__file__).resolve().parents[1]
NEVER = ("1.4b", "2.8b")          # the float16 folders of the first pass: not usable, never read
KEEP = ("70m", "160m", "410m", "1b", "1b-f32", "1b-bf16", "1.4b-f32", "1.4b-bf16", "2.8b-f32", "2.8b-bf16")


def machine(markers: list[dict]) -> str:
    return "RTX 3080 PC (WSL Ubuntu), CUDA" if any(m.get("device") == "cuda" for m in markers) else "CPU"


def commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def compare_1b(raw: Path, items: dict) -> dict | None:
    """Float16 against the re-collected table of pythia-1b at the final step: the share of answer positions whose top guess differs
    and the mean absolute difference in per-position log-probability, for T1 at each L."""
    a = raw / "1b" / f"step{A.FINAL}"
    b = next((raw / f"1b-{k}" / f"step{A.FINAL}" for k in ("f32", "bf16") if (raw / f"1b-{k}" / f"step{A.FINAL}" / "_done.json").exists()), None)
    if b is None or not (a / "_done.json").exists():
        return None
    return {"float16": "1b", "other": b.parent.name, **compare_t1(a, b)}


def compare_t1(a: Path, b: Path) -> dict:
    out = {}
    for L in A.LS:
        za, zb = np.load(a / "t1.npz"), np.load(b / "t1.npz")
        out[f"L{L}"] = {"top_differs": float((za[f"top1_{L}"] != zb[f"top1_{L}"]).mean()),
                        "mean_abs_logp": float(np.abs(za[f"logp_{L}"].astype(float) - zb[f"logp_{L}"].astype(float)).mean())}
    return out


def compare_1b_bf16(raw: Path) -> dict | None:
    """What bfloat16 changes against float32 for pythia-1b (as for 2.8b, which runs in bfloat16), if both were collected."""
    a, b = (raw / f"1b-{k}" / f"step{A.FINAL}" for k in ("bf16", "f32"))
    if not ((a / "_done.json").exists() and (b / "_done.json").exists()):
        return None
    return {"bfloat16": "1b-bf16", "float32": "1b-f32", **compare_t1(a, b)}


def derive(raw: Path, out: Path, raw28: Path) -> dict:
    items = {k: v for k, v in np.load(raw / "items.npz").items()}
    names = [p.name for p in sorted(raw.glob("*")) if p.name in KEEP and p.name not in NEVER]
    tables = A.derive_root(raw, items, names)
    if not A.size_axis(tables):
        raise SystemExit("STOPPED: no model on the size axis has a table at step 143000")
    A.save_derived(tables, out)
    cmp = compare_1b(raw, items)
    if cmp:
        (out / "compare_1b.json").write_text(json.dumps(cmp, indent=1) + "\n")
    cmp_bf = compare_1b_bf16(raw)
    if cmp_bf:
        (out / "compare_1b_bf16.json").write_text(json.dumps(cmp_bf, indent=1) + "\n")
    curves = A.load_p4_curves(raw28)
    (out / "p4_curves.json").write_text(json.dumps(curves) + "\n")
    markers = [json.loads(p.read_text()) for n in names for p in sorted((raw / n).glob("step*/_done.json"))]
    by_folder = {n: sorted({json.loads(p.read_text()).get("dtype", "") for p in (raw / n).glob("step*/_done.json")}) for n in names}
    info = {"pilot": False, "date": datetime.date.today().strftime("%-d %b %Y"), "dtype_by_folder": by_folder, "source": str(raw.relative_to(ROOT)) if raw.is_relative_to(ROOT) else str(raw),
            "axis": A.size_axis(tables), "steps": {n: sorted(t) for n, t in tables.items()},
            "dtypes": sorted({m.get("dtype", "") for m in markers}), "machine": machine(markers),
            "torch": sorted({m.get("torch", "") for m in markers}), "commit": commit(), "p4_source": str(raw28.name)}
    (out.parent / "run_info.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def write_pilot_info(root: Path = A.ROOT / "data" / "33") -> dict:
    markers = [json.loads(p.read_text()) for p in sorted(A.PLUMBING.glob("*/step*/_done.json"))]
    info = {"pilot": True, "source": "data/pythia/plumbing/33", "machine": machine(markers),
            "torch": sorted({m.get("torch", "") for m in markers}), "commit": commit()}
    root.mkdir(parents=True, exist_ok=True)
    (root / "run_info.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--raw", default=str(A.RAW))
    ap.add_argument("--out", default=str(A.DERIVED))
    ap.add_argument("--raw28", default=None, help="notebook 28's tables (default: data/28/derived if it exists, else data/pythia/28)")
    a = ap.parse_args()
    if a.pilot:
        write_pilot_info()
        print("wrote data/33/run_info.json (pilot)")
    else:
        raw28 = Path(a.raw28) if a.raw28 else (DERIVED_28 if DERIVED_28.exists() else RAW_28)
        info = derive(Path(a.raw), Path(a.out), raw28)
        size = sum(f.stat().st_size for f in Path(a.out).rglob("*") if f.is_file())
        print(f"derived {sum(len(v) for v in info['steps'].values())} tables from {len(info['steps'])} folders; size axis {sorted(info['axis'])}; {size / 1e6:.2f} MB")
