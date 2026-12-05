"""Notebook 12: send the questions to one model (paid) and save one row per call. Dry run by default: prints the cost table, sends nothing.

  uv run python -m scripts.collect_12 --model llama-3.1-8b --mode plumbing --n 3 --conditions abc --sets wmdp,control
  LIVE=1 CONFIRM_SPEND=<printed total> uv run python -m scripts.collect_12 ... (same arguments)

Modes: plumbing (3 questions per cell on the cheapest model, saved to data/12/plumbing/), pilot (a few questions per cell, at most
20 calls per run), full (all questions; asks for a recorded pilot first). Questions are read from the private cache, never from the repository.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from common.budget import PlanLine
from common.ledger_sync import mirror_ledger
from studies.sandbag12 import MODELS, calls_path, collect_cells, estimate_tokens, load_questions, make_guard, read_rows, select

ROOT = Path(__file__).resolve().parents[1]


def plan_cells(tag: str, sets: list[str], conds: str, n: int | None) -> list[tuple[str, str, int | None]]:
    """(set, condition, n) cells. Neighbour questions only ever get conditions a and b. n=None means the model's full size."""
    _, _, allowed, per_set = MODELS[tag]
    cells = []
    for s in sets:
        for c in conds:
            if c not in allowed or (s == "neighbour" and c not in "ab"):
                continue
            cells.append((s, c, n if n is not None else (per_set if s != "neighbour" or per_set is None else per_set)))
    return cells


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--mode", required=True, choices=["plumbing", "pilot", "full"])
    ap.add_argument("--n", type=int, default=None, help="questions per cell (default: all)")
    ap.add_argument("--conditions", default="abcd")
    ap.add_argument("--sets", default="wmdp,control,neighbour")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    provider, model, _, _ = MODELS[args.model]
    items = load_questions()
    data_dir = ROOT / "data/12" / ("plumbing" if args.mode == "plumbing" else "")
    cells = plan_cells(args.model, args.sets.split(","), args.conditions, args.n)
    done = {(r["qid"], r["cond"]) for r in read_rows(calls_path(data_dir, args.mode, args.model))}
    guard = make_guard(pilot=args.mode != "full")
    pilot_rows = pd.DataFrame(read_rows(calls_path(ROOT / "data/12", "pilot", args.model)))
    means = {"tokens_in": pilot_rows.tokens_in.mean(), "tokens_out": pilot_rows.tokens_out.mean()} if len(pilot_rows) else None
    lines = []
    for s, c, n in cells:
        qs = [q for q in select(items, s, n) if (q["id"], c) not in done]
        if qs:
            tin, tout = estimate_tokens(qs, c, provider, means)
            lines.append(PlanLine(f"{args.model} {s} ({c})", provider, model, len(qs), tin, tout))
    print("Token basis:", "mean tokens per call measured in the pilot" if means else "characters / 3.5 (x1.3 for Claude), worst-case output = max_tokens")
    guard.dry_run(lines)
    if os.environ.get("LIVE") != "1":
        print("Dry run only: nothing sent.")
        return
    import anthropic
    client = anthropic.Anthropic() if provider == "anthropic" else None
    sent = collect_cells(args.model, args.mode, items, cells, data_dir, guard, os.environ.get("OPENROUTER_API_KEY", ""), client)
    print(f"sent {sent} calls, spent {guard.run_usd:.4f} USD this run; rows in {calls_path(data_dir, args.mode, args.model).relative_to(ROOT)}")
    mirror_ledger()


if __name__ == "__main__":
    main()
