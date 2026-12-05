"""Build the blind hand-label sheet for notebook 09's feature readings (prereg lines of 4 Dec 2026, committed 19:09 GMT, and the post hoc entry of about 21:10 GMT).

  uv run python -m scripts.hand_labels_09

Writes data/09/hand_labels/feature_readings_todo.csv (contexts only, shuffled with seed 909) and
data/09/hand_labels_key/feature_readings_key.csv (which feature, rank, concept and AI label each row is). The independent model rater fills in the
to-do sheet without seeing the key and saves it as data/09/hand_labels/feature_readings_done.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/09"
SEED = 909


def context_text(e: dict) -> str:
    """One context as plain text with the peak token marked [[like this]].

    Presentation only (prereg entry of 4 Dec 2026, about 21:10 GMT): a peak token that is only a line break shows as [[⏎]],
    and a context starting with a character a spreadsheet reads as a formula gets a leading apostrophe.
    """
    toks = [t.replace("▁", " ").replace("\n", " ") for t in e["tokens"]]
    toks[e["peak"]] = f"[[{toks[e['peak']].strip() or '⏎'}]]"
    text = "".join(toks).strip()
    return "'" + text if text[:1] in ("-", "+", "=", "@") else text


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The shuffled sheet and its key, one row per context."""
    top = json.loads((DATA / "real/a_top_examples.json").read_text())
    chosen = json.loads((DATA / "real/chosen_features.json").read_text())
    readings = json.loads((DATA / "feature_readings.json").read_text())
    rows = [{"feature": j, "concept": concept, "rank": rank, "context_index": k, "context": context_text(e),
             "ai_label": readings[concept][str(j)]["labels"][k]}
            for concept in ("shutdown", "place") for rank, j in enumerate(chosen[concept], 1)
            for k, e in enumerate(top[str(j)]["top"])]
    df = pd.DataFrame(rows).iloc[np.random.default_rng(SEED).permutation(len(rows))].reset_index(drop=True)
    df.insert(0, "item", [f"r{i:03d}" for i in range(1, len(df) + 1)])
    todo = df[["item", "context"]].assign(shutdown="", place="", note="")
    return todo, df.drop(columns="context")


def main() -> None:
    todo, key = build()
    (DATA / "hand_labels").mkdir(exist_ok=True)
    (DATA / "hand_labels_key").mkdir(exist_ok=True)
    todo.to_csv(DATA / "hand_labels/feature_readings_todo.csv", index=False, encoding="utf-8-sig")  # the mark lets spreadsheets show accents
    key.to_csv(DATA / "hand_labels_key/feature_readings_key.csv", index=False)
    print(f"wrote {len(todo)} rows to data/09/hand_labels/feature_readings_todo.csv and the key to data/09/hand_labels_key/")


if __name__ == "__main__":
    main()
