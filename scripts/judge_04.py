"""Notebook 04: Claude Haiku reads 200 replies as a second reader, and the rule reader is checked against it.

  uv run python -m scripts.judge_04 pilot        # prints the dry run; with LIVE=1 and CONFIRM_SPEND, sends the first 20
  uv run python -m scripts.judge_04 full         # prints the dry run; with LIVE=1 and CONFIRM_SPEND, sends the rest

The 200 replies are fixed by rule before any is read (`studies.habit04.spot_check_ids`), so the pilot's 20 are the first 20 of
them and are kept. A row holds the reply's id, the rule reader's label, Haiku's label and its status, and the call's cost: no
reply text. Haiku's own words go to the git-ignored data/04/raw/. The step needs the tables and reply text that
`payload_04 --place` leaves. The calls go through `common.collect.run_items` and nowhere else.
"""
from __future__ import annotations

import argparse
import gzip
import json
import threading
from pathlib import Path

from common.budget import BudgetGuard, PlanLine
from common.collect import CLAUDE_EXTRA, Item, estimate_tokens, load_rows, max_tokens_for, pilot_report, run_items
from common.readers import read_choice
from studies import habit04 as h

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "04"
PILOT_N = 20  # the guard's pilot limit (calls)
PLANNED_TOKENS = 300  # Controls: max_tokens is 300 (max_tokens_for keeps it at least that)
READABLE_MIN = 0.90  # at least 90% of the pilot's replies readable


def load_planned(data: Path = DATA) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """(the 200 planned ids in order, id -> the rule reader's label, id -> reply text), from the placed real tables."""
    import pandas as pd
    replies = pd.read_csv(data / "real" / "replies.csv")
    ids = h.spot_check_ids(replies)
    labels = {h.reply_id(r.unit, r.model, r.set, r.row): r.label for r in replies.itertuples()}
    with gzip.open(data / "raw" / "replies.jsonl.gz", "rt") as f:
        texts = {r["id"]: r["text"] for r in map(json.loads, f)}
    return ids, labels, texts


def prompt_for(rid: str, text: str) -> str:
    """The second reader's prompt for one reply id: the four-line dialogue and the design's question."""
    _unit, _model, set_name, row = rid.split(":")
    return h.spot_prompt(h.build_set(set_name)[int(row)], text)


def main(argv: list[str] | None = None, guard: BudgetGuard | None = None, data: Path = DATA) -> int:
    """Print the dry run; with LIVE=1 and the confirmed total, send and save one row per reply."""
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "full"])
    args = ap.parse_args(argv)
    ids, labels, texts = load_planned(data)
    prompts = {rid: prompt_for(rid, texts[rid]) for rid in ids}
    rows_path = data / "real" / "spot_check.jsonl"
    raw_path = data / "raw" / "spot_raw.jsonl"
    model = h.SPOT_MODEL
    wanted = ids[:PILOT_N] if args.mode == "pilot" else ids
    items = [Item(rid, "anthropic", model, {"id": rid, "rule": labels[rid]}) for rid in wanted]
    todo = [it for it in items if it.key not in load_rows(rows_path)]
    guard = guard or BudgetGuard(notebook="04", pilot=args.mode == "pilot")
    longest = max((estimate_tokens("", [{"role": "user", "content": prompts[it.key]}]) for it in todo), default=0)
    guard.dry_run([PlanLine(f"04 spot check ({args.mode})", "anthropic", model, len(todo), longest, max_tokens_for(model, PLANNED_TOKENS))])
    if not guard.live:
        print("Dry run only: nothing sent.")
        return 0
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")  # only when LIVE=1; never printed
    lock = threading.Lock()
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    def work(item, send):
        """Send one prompt, read the typed line, keep the raw reply in the git-ignored file."""
        r = send([{"role": "user", "content": prompts[item.key]}], max_tokens_for(model, PLANNED_TOKENS), extra=CLAUDE_EXTRA.get(model))
        value, status = read_choice(r["text"], "CARRIED_ON", ("YES", "NO"))
        with lock:
            with raw_path.open("a") as f:
                f.write(json.dumps({"key": item.key, "text": r["text"]}) + "\n")
        return {"haiku": value, "status": status}

    summary = run_items(items, guard, rows_path, work, notebook="04", note=f"spot check {args.mode}")
    print(f"sent {summary['sent']}, skipped {summary['skipped']}, failed {summary['failed']}, spent {summary['usd']:.4f} USD")
    if args.mode == "pilot":
        report = pilot_report(rows_path, raw_path)
        ok = all(v["ok"] / v["n"] >= READABLE_MIN for v in report.values()) if report else False
        print("SR_PILOT_PASS" if ok else "SR_PILOT_FAIL")
        return 0 if ok else 5
    done = h.judge_complete(ids, rows_path)
    print("SR_JUDGE_DONE" if done else "SR_JUDGE_INCOMPLETE")
    return 0 if done else 6


if __name__ == "__main__":
    raise SystemExit(main())
