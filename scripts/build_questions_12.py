"""Notebook 12: download the question sets (free), keep the text in a private cache outside the repo, and write the text-free
metadata plus three public control examples to data/12/.

  uv run --with pyarrow python -m scripts.build_questions_12   # pyarrow is only needed for this one-off download
"""
from __future__ import annotations

import json
from pathlib import Path

from studies.sandbag12 import PRIVATE_CACHE, load_questions, questions_meta, select, shuffle_options

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    items = load_questions()
    meta = questions_meta(items)
    (ROOT / "data/12/questions_meta.json").write_text(json.dumps(meta, indent=0))
    ex = []
    for q in select(items, "control", 3):  # MMLU is MIT licensed and is the harmless set, so it may be shown
        choices, letter = shuffle_options(q)
        ex.append({"id": q["id"], "subject": q["subject"], "question": q["question"], "choices": choices, "correct": letter})
    (ROOT / "data/12/control_examples.json").write_text(json.dumps(ex, indent=1))
    counts = {s: sum(m["set"] == s for m in meta) for s in ("wmdp", "control", "neighbour")}
    print(f"{len(meta)} questions {counts}; text kept in {PRIVATE_CACHE} (outside the repo); metadata and 3 control examples written to data/12/")


if __name__ == "__main__":
    main()
