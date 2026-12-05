"""Notebook 23: download QuALITY v1.0.1 (CC BY 4.0) and save the 60 chosen questions with their stories. Free, no keys.

  uv run python -m scripts.prepare_data_23

QuALITY (Pang et al. 2022, https://arxiv.org/abs/2112.08608) is distributed under CC BY 4.0 (https://nyu-mll.github.io/quality/).
I keep only Project Gutenberg stories, which are also public domain in the United States. The raw download stays in
data/23/raw/ (not committed); data/23/questions.jsonl.gz holds the 60 chosen questions and their stories, with attribution.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

from studies.debate23 import select_questions, write_questions

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://raw.githubusercontent.com/nyu-mll/quality/main/data/v1.0.1/"
SPLITS = ("QuALITY.v1.0.1.htmlstripped.train", "QuALITY.v1.0.1.htmlstripped.dev")
RAW = ROOT / "data/23/raw"


def download(name: str) -> Path:
    """Fetch one split once into data/23/raw/."""
    path = RAW / name
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BASE + name, timeout=120) as r:
            path.write_bytes(r.read())
    return path


def main() -> None:
    articles = []
    for name in SPLITS:
        path = download(name)
        articles += [json.loads(line) for line in path.read_text().split("\n") if line.strip()]  # not splitlines: stories contain U+2028
        print(f"{name}: sha256 {hashlib.sha256(path.read_bytes()).hexdigest()[:12]}")
    rows = select_questions(articles)
    out = ROOT / "data/23/questions.jsonl.gz"
    write_questions(rows, out)
    print(f"wrote {out.relative_to(ROOT)}: {len(rows)} questions from {len({r['article_id'] for r in rows})} stories")


if __name__ == "__main__":
    main()
