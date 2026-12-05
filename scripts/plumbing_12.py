"""Notebook 12: save the scripted-agent plumbing run (free, no model) to data/12/plumbing/.
  uv run python -m scripts.plumbing_12
"""
from pathlib import Path

from studies.sandbag12 import run_scripted

OUT = Path(__file__).resolve().parents[1] / "data/12/plumbing"

if __name__ == "__main__":
    for tag, planted, seed in (("scripted-planted", True, 1), ("scripted-null", False, 2)):
        df = run_scripted(tag, planted, "plumbing", OUT, n_per_set=60, seed=seed)
        print(tag, len(df), "rows")
