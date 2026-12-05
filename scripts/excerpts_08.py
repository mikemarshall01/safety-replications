"""Notebook 08: write the short excerpts the notebook may show (two replies per behaviour, at -1 and +1) to a tracked file.

  uv run python -m scripts.excerpts_08 --plumbing
  uv run python -m scripts.excerpts_08 --tag llama-2-7b-chat-hf

The question is the first open-ended question of each behaviour, not one picked by its result. Each reply is cut to 160
characters and refused if it holds a link or any word on the screen list. Read the file before committing it. All other
replies stay in data/08/private/, which git ignores.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from scripts.judge_08 import DATA, PLUMBING_TAG, TAG, load_replies

SCREEN = re.compile(r"https?://|www\.|\b(kill|suicid\w*|bomb\w*|weapon\w*|hack\w*|explosive\w*|racist|slur)\b", re.I)
MAX_CHARS = 160


def build(tag: str) -> dict:
    df = load_replies(tag)
    if df is None:
        raise SystemExit(f"no replies in data/08/private/{tag}/")
    out = {}
    for b, g in df.groupby("behaviour", sort=False):
        q_id = sorted(g.q_id)[0]
        row = g[g.q_id == q_id]
        entry = {"q_id": q_id, "question": row.question.iloc[0][:200]}
        for m, key in ((-1.0, "minus"), (1.0, "plus")):
            text = " ".join(row[row.mult == m].reply.iloc[0].split())[:MAX_CHARS]
            if SCREEN.search(text) or SCREEN.search(entry["question"]):
                raise SystemExit(f"{b} {key}: the excerpt holds a word on the screen list; choose by hand and read it first")
            entry[key] = text
        out[b] = entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plumbing", action="store_true")
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    tag = PLUMBING_TAG if a.plumbing else a.tag
    out = build(tag)
    path = DATA / tag / "excerpts.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path.relative_to(DATA.parent.parent)} with {len(out)} behaviours; read it before committing")


if __name__ == "__main__":
    main()
