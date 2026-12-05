"""Count the entries that are not finite numbers in 33's collected tables. It prints counts and no values.

  OMP_NUM_THREADS=4 uv run python -m scripts.count_nonfinite_33 [SRC]

SRC is a folder of <size>/step<N>/ folders (default data/pythia/33). In t2.npz the padding after each answer is not counted: it
follows the target that was scored, so `logp_shuf` uses `shuf_answer_len` and every other 2-D float array uses `answer_len`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

DEFAULT_SRC = Path(__file__).resolve().parents[1] / "data" / "pythia" / "33"


def count_nonfinite(folder: Path) -> int:
    """Entries that are not finite in the float arrays of every t*.npz in one step folder (padding in t2 left out)."""
    bad = 0
    for f in sorted(Path(folder).glob("t*.npz")):
        z = np.load(f)
        for k in z.files:
            a = z[k]
            if a.dtype.kind != "f":
                continue
            if f.name == "t2.npz" and a.ndim == 2:
                n = z["shuf_answer_len"] if k == "logp_shuf" else z["answer_len"]
                a = a[np.arange(a.shape[1])[None, :] < n[:, None]]
            bad += int((~np.isfinite(a)).sum())
    return bad


def main(src: Path) -> int:
    for d in sorted(Path(src).glob("*/step*")):
        bad = count_nonfinite(d)
        if bad:
            print(d.parent.name, d.name, "non-finite entries:", bad)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SRC))
