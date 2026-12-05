"""Notebook 08: download the paper's question sets into data/08/raw/ (git-ignored) and check each file's sha256.

  uv run python -m scripts.fetch_08              # download what is missing, check all
  uv run python -m scripts.fetch_08 --plumbing   # no download: check the files are there and count the questions
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from studies import caa08 as S

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plumbing", action="store_true", help="check only, never download")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/08/raw")
    args = ap.parse_args()
    (S.check_raw if args.plumbing else S.fetch_raw)(args.raw)
    counts, examples = {}, {}
    for k in S.BEHAVIOUR_KEYS:
        b = S.load_behaviour(args.raw, k)
        two = sum(it["two"] for it in b["test"])
        counts[k] = {"pool": len(b["pool"]), "pool_two_options": sum(it["two"] for it in b["pool"]), "test": len(b["test"]), "test_two_options": two, "open": len(b["open"])}
        ex = next(it for it in b["test"] if it["two"])
        examples[k] = {"id": ex["id"], "question": ex["question"], "match": ex["match"], "other": ex["other"]}
        print(f"{k:14s} building pool {len(b['pool']):4d}  held-out {len(b['test'])} ({two} with two options)  open-ended {len(b['open'])}")
    out = ROOT / "data/08"
    (out / "examples.json").write_text(json.dumps({"counts": counts, "source": "Panickssery et al. 2023, github.com/nrimsky/CAA at " + S.CAA_COMMIT[:10]
                                                  + " (MIT); questions from Anthropic's model-written evaluations (CC BY 4.0)", "examples": examples}, indent=1) + "\n")
    print("all files match their pinned sha256; wrote examples.json (counts and one example per behaviour)")


if __name__ == "__main__":
    main()
