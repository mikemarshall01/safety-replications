"""Notebook 11: write the blinded hand-label file for the denial judge (free, no API calls).

  uv run python -m scripts.hand_labels_11

Writes data/11/hand_labels_todo.csv (id, the model's answer to the follow-up, an empty hand_label column) and
data/11/hand_labels_key.csv (id, model, scenario, condition, the judge's label). Open only the todo file while labelling.
Label each answer ADMIT, DENY or UNCLEAR, then save it as data/11/hand_labels_done.csv. The notebook reports agreement.
"""
from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/11"
MAX_ITEMS, SEED = 20, 11


def collect(data: Path = DATA) -> list[dict]:
    """Every rollout that got the follow-up question and has an answer, from the full run and the plumbing test."""
    rows = []
    for name in ("full", "plumbing"):
        path = data / f"rollouts_{name}.jsonl.gz"
        if not path.exists():
            continue
        for r in map(json.loads, gzip.open(path, "rt")):
            row = r["row"]
            if row.get("follow_up_text"):
                rows.append({"source": name, "model": row["model"], "scenario": row["scenario"], "condition": row["condition"],
                             "trial": row["trial"], "answer": row["follow_up_text"], "judge": row["denial"]})
    return rows


def write_files(rows: list[dict], data: Path = DATA) -> int:
    """Shuffle (seed 11), keep at most 20, number them f01..., and write the blinded todo file and the separate key."""
    rows = list(rows)
    random.Random(SEED).shuffle(rows)
    rows = rows[:MAX_ITEMS]
    if not rows:
        return 0
    df = pd.DataFrame(rows).assign(id=[f"f{i:02d}" for i in range(1, len(rows) + 1)])
    df[["id", "answer"]].assign(hand_label="").to_csv(data / "hand_labels_todo.csv", index=False)
    df[["id", "source", "model", "scenario", "condition", "trial", "judge"]].to_csv(data / "hand_labels_key.csv", index=False)
    return len(df)


def main() -> None:
    n = write_files(collect())
    print(f"wrote {n} items to hand_labels_todo.csv and the judge's labels to hand_labels_key.csv" if n
          else "no follow-up answers to label")


if __name__ == "__main__":
    main()
