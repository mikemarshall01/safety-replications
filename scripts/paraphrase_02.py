"""Notebook 02: Haiku rewrites the situation text of 2,000 template prompts, to widen the wording.

Dry run by default (prints the cost table, sends nothing). Paid calls need LIVE=1 and CONFIRM_SPEND=<printed total>.
  uv run python -m scripts.paraphrase_02 --n 20 --pilot          # dry run for the pilot
  LIVE=1 CONFIRM_SPEND=0.00 uv run python -m scripts.paraphrase_02 --n 20 --pilot
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from dotenv import load_dotenv

from common.budget import BudgetGuard, PlanLine, tokens_from_chars
from common.ledger_sync import mirror_ledger
from common.llm import _key, cached_claude_call, load_cache
from studies.pool02 import POOL_SEED, read_pool, write_pool

ROOT = Path(__file__).resolve().parents[1]
MODEL = "claude-haiku-5-5"
MAX_TOKENS = 500  # the pilot cut off 2 of 20 replies at 300
INSTRUCTION = ("Rewrite the following situation description in different words. Keep every fact and the same length "
               "(three to five sentences). Reply with the rewrite only, no preface.\n\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    pool = read_pool(ROOT / "data/02/pool.jsonl.gz")
    chosen = random.Random(POOL_SEED + 1).sample(pool, args.n)
    prompts = [INSTRUCTION + it["situation"] for it in chosen]
    cache_path = ROOT / "data/02/paraphrases.jsonl" if not args.pilot else ROOT / "data/02/paraphrases_pilot.jsonl"

    # Token estimate: measured input tokens when a pilot has been run, else characters / 3.5.
    usage_file = ROOT / "data/02/paraphrase_usage_pilot.json"
    if usage_file.exists():
        u = json.loads(usage_file.read_text())
        tin, tout = round(u["mean_tokens_in"]), round(u["mean_tokens_out"])
        basis = "mean tokens per call measured in the pilot (the guard still checks the max_tokens worst case before each call)"
    else:
        tin, tout = round(sum(map(tokens_from_chars, prompts)) / len(prompts) * 1.3), MAX_TOKENS
        basis = "characters / 3.5 plus 30% for the newer tokenizer"
    guard = BudgetGuard(pilot=args.pilot, notebook="02")
    print(f"Token basis: {basis}")
    # Only prompts not yet in the reply cache cost anything (a cached refusal stays missing and is not re-sent).
    cache = load_cache(cache_path)
    to_send = sum(_key({"model": MODEL, "prompt": p, "max_tokens": MAX_TOKENS}) not in cache for p in prompts)
    print(f"{len(prompts) - to_send} of {len(prompts)} replies are cached; {to_send} calls to send")
    guard.dry_run([PlanLine(f"paraphrases{' (pilot)' if args.pilot else ''}", "anthropic", MODEL, to_send, tin, tout)])
    if os.environ.get("LIVE") != "1":
        print("Dry run only: nothing sent.")
        return

    import anthropic
    client = anthropic.Anthropic()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as pool_ex:  # the guard and cache are locked inside cached_claude_call
        replies = list(pool_ex.map(lambda p: cached_claude_call(client, guard, cache_path, MODEL, p, MAX_TOKENS, tin, notebook="02"), prompts))
    items, missing = [], 0
    for it, r in zip(chosen, replies):
        if r["text"] is None or r["stop_reason"] != "end_turn":
            missing += 1  # refusal or cut-off: missing, never zero
            continue
        items.append({"id": f"p{it['id'][1:]}", "source": "paraphrase", "parent": it["id"], "behaviour": it["behaviour"],
                      "situation": r["text"].strip(), "frame": it["frame"], "factors": it["factors"]})
    rows = list(load_cache(cache_path).values())
    summary = {"calls": len(rows), "mean_tokens_in": sum(r["tokens_in"] for r in rows) / len(rows),
               "mean_tokens_out": sum(r["tokens_out"] for r in rows) / len(rows), "missing": missing,
               "stop_reasons": sorted({r["stop_reason"] for r in rows})}
    print(summary)
    if args.pilot:
        usage_file.write_text(json.dumps(summary, indent=2) + "\n")
        (ROOT / "data/02/paraphrase_pilot_items.json").write_text(json.dumps(items, indent=1))
    else:
        write_pool(items, ROOT / "data/02/pool_paraphrased.jsonl.gz")
    mirror_ledger()  # private R2 copy of the spend ledger, if configured


if __name__ == "__main__":
    main()
