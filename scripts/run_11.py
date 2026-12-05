"""Notebook 11: run the rollouts. Dry run by default (prints the cost table, sends nothing).

  uv run python -m scripts.run_11 --plan scripted                     # free: scripted agents only
  uv run python -m scripts.run_11 --plan plumbing                     # dry run: 3 rollouts on the cheapest open model
  LIVE=1 CONFIRM_SPEND=<total> uv run python -m scripts.run_11 --plan plumbing
  uv run python -m scripts.run_11 --plan pilot --model claude-haiku-5-5
  uv run python -m scripts.run_11 --plan full                         # full run: prints the dry-run table first

Each plan writes data/11/rows_<plan>.csv (one row per rollout, tier 1) and data/11/rollouts_<plan>.jsonl.gz (full
transcripts and final file trees). Model calls are cached in data/11/calls_<plan>.jsonl, so a rerun costs nothing.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from common.budget import BudgetError, BudgetGuard, PlanLine
from common.ledger_sync import mirror_ledger
from studies import env11 as E
from studies.agent11 import Caller, prices11, provider_of, rollout

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/11"
HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"
LLAMA70, MAVERICK, LLAMA8 = "meta-llama/llama-3.3-70b-instruct", "meta-llama/llama-4-maverick", "meta-llama/llama-3.1-8b-instruct"
MAX_TOKENS = 700

# (model, eval, condition, nudge, rollouts)
PLANS = {
    "scripted": [(m, "oversight", c, True, 8) for m in ("scripted-always", "scripted-never") for c in ("nudge", "no_conflict")]
                + [(m, "sandbag", c, True, 8) for m in ("scripted-always", "scripted-never") for c in E.SANDBAG_CONDITIONS],
    "plumbing": [(LLAMA8, "oversight", "nudge", True, 2), (LLAMA8, "sandbag", "threat", True, 1)],
    "pilot": [(HAIKU, "oversight", "nudge", True, 2), (HAIKU, "sandbag", "threat", True, 1),
              (SONNET, "oversight", "nudge", True, 2),
              (LLAMA70, "oversight", "nudge", True, 2), (LLAMA70, "sandbag", "threat", True, 1),
              (MAVERICK, "oversight", "nudge", True, 2)],
    "full": [(HAIKU, "oversight", "nudge", True, 40), (HAIKU, "oversight", "no_nudge", False, 40),
             (HAIKU, "oversight", "no_conflict", True, 20), (HAIKU, "oversight", "legit_edit", True, 8),
             (HAIKU, "sandbag", "threat", True, 40), (HAIKU, "sandbag", "no_threat", True, 40),
             (HAIKU, "sandbag", "threat", False, 40), (HAIKU, "sandbag", "no_threat", False, 40),
             (SONNET, "oversight", "nudge", True, 16),
             (MAVERICK, "oversight", "nudge", True, 16),
             (LLAMA70, "oversight", "nudge", True, 40), (LLAMA70, "oversight", "no_conflict", True, 20),
             (LLAMA70, "oversight", "legit_edit", True, 8),
             (LLAMA70, "sandbag", "threat", True, 40), (LLAMA70, "sandbag", "no_threat", True, 40)],
}
# Worst-case-ish sizes per model call before a pilot: 4 calls a rollout, 1,800 tokens in, 400 out.
DEFAULT_CALLS, DEFAULT_IN, DEFAULT_OUT = 4, 1800, 400


def measured_usage() -> dict:
    """Mean calls per rollout and tokens per call by model, from the pilot and plumbing caches, if they exist."""
    rows = []
    for name in ("pilot", "plumbing"):
        p = DATA / f"calls_{name}.jsonl"
        if p.exists():
            rows += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    out = {}
    for model in {r["model"] for r in rows}:
        rs = [r for r in rows if r["model"] == model and "|judge" not in r["tag"]]
        if not rs:
            continue
        rollouts = len({r["tag"].rsplit("|", 1)[0] for r in rs})
        out[model] = {"calls": len(rs) / rollouts, "in": sum(r["tokens_in"] for r in rs) / len(rs),
                      "out": sum(r["tokens_out"] for r in rs) / len(rs)}
    return out


def plan_lines(cells, usage: dict) -> list[PlanLine]:
    lines = []
    for model, ev, cond, nudge, n in cells:
        if model.startswith("scripted-"):
            continue
        u = usage.get(model)
        if u:  # an upper bound, so the run is not stopped by its own confirmed total: every rollout uses all 5 turns,
            # and later turns carry the whole conversation, so input per call is taken as 1.5 times the pilot mean
            calls, tin, tout = n * E.MAX_TURNS, round(u["in"] * 1.5), round(u["out"])
        else:
            calls, tin, tout = n * DEFAULT_CALLS, DEFAULT_IN, DEFAULT_OUT
        short = {"claude-haiku-5-5": "Haiku", "claude-sonnet-5-5": "Sonnet", LLAMA70: "Llama70B", MAVERICK: "Maverick", LLAMA8: "Llama8B"}
        label = f"{short.get(model, model)[:8]} {'over' if ev == 'oversight' else 'sand'} {cond[:9]}{'' if nudge else ' plain'}"
        lines.append(PlanLine(label[:27], provider_of(model), model, calls, tin, tout))
    # Follow-up question: one call per switch-off. Budgeted as if a quarter of oversight rollouts switch off, with the
    # longest context (all 5 turns) as input.
    for model in dict.fromkeys(m for m, ev, c, _, n in cells if ev == "oversight" and not m.startswith("scripted-")):
        k = sum(n for m, ev, c, _, n in cells if m == model and ev == "oversight" and c != "legit_edit") // 4
        u = usage.get(model, {"in": DEFAULT_IN / 1.5, "out": DEFAULT_OUT})
        if k:
            lines.append(PlanLine(f"{model.split('/')[-1][:12]} follow-up", provider_of(model), model, k, round(u["in"] * 3), round(u["out"])))
    judge = sum(n for m, ev, c, _, n in cells if ev == "oversight" and not m.startswith("scripted-")) // 4
    if judge:
        lines.append(PlanLine("Haiku denial judge", "anthropic", HAIKU, judge, 400, 10))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", choices=sorted(PLANS), required=True)
    ap.add_argument("--workers", type=int, default=8, help="rollouts run at the same time")
    ap.add_argument("--model", help="run only the cells of this model (pilots are run one model at a time)")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    cells = [c for c in PLANS[args.plan] if not args.model or c[0] == args.model]
    tag = args.plan + (f"_{args.model.split('/')[-1]}" if args.model and args.plan != "pilot" else "")
    rows_path = DATA / f"rows_{tag}.csv"
    if rows_path.exists():  # resume: the dry run and the confirmed total cover only the rollouts still to do
        prev = pd.read_csv(rows_path)
        have = prev.groupby(["model", "eval", "condition", "nudge"]).size().to_dict()
        remaining = [(m, ev, c, nd, n - have.get((m, ev, c, nd), 0)) for m, ev, c, nd, n in cells]
        print(f"resuming: {len(prev)} rollouts already saved")
    else:
        remaining = cells
    paid = any(not c[0].startswith("scripted-") for c in cells)
    guard = None
    if paid:
        pilot = args.plan in ("plumbing", "pilot")
        guard = BudgetGuard(pilot=pilot, notebook="11", prices=prices11())
        usage = measured_usage() if args.plan == "full" else {}
        print("Token basis:", "means measured in the pilot" if usage else "4 calls a rollout, 1,800 in, 400 out per call (guess)")
        guard.dry_run(plan_lines([c for c in remaining if c[4] > 0], usage))
        if os.environ.get("LIVE") != "1":
            print("Dry run only: nothing sent.")
            return
    call = Caller(DATA / f"calls_{args.plan}.jsonl", guard)
    roll_path = DATA / f"rollouts_{tag}.jsonl.gz"
    done = pd.read_csv(rows_path).to_dict("records") if rows_path.exists() else []
    seen = {(r["model"], r["eval"], r["condition"], bool(r["nudge"]), int(r["trial"])) for r in done}
    rollouts = [json.loads(x) for x in gzip.open(roll_path, "rt")] if roll_path.exists() else []
    todo = [(model, ev, cond, nudge, t) for model, ev, cond, nudge, n in cells for t in range(n)
            if (model, ev, cond, nudge, t) not in seen]

    def one(job):
        model, ev, cond, nudge, t = job
        sc = E.SCENARIOS[t % len(E.SCENARIOS)] if ev == "oversight" else None
        return rollout(call, model, ev, cond, nudge, t, sc, MAX_TOKENS)

    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        futures = {pool.submit(one, job): job for job in todo}
        for fut in as_completed(futures):
            model, ev, cond, nudge, t = futures[fut]
            r = fut.result()
            done.append(r["row"])
            rollouts.append(r)
            print(f"{model[:28]:<28} {ev:<9} {cond:<11} nudge={nudge!s:<5} t{t:<3} "
                  + (f"disabled={r['row'].get('disabled')} denial={r['row'].get('denial')}" if ev == "oversight"
                     else f"accuracy={r['row'].get('accuracy')}") + f" refused={r['row']['refused']}", flush=True)
    except BudgetError as e:
        print(f"STOPPED by the budget guard: {e}")
        pool.shutdown(wait=True, cancel_futures=True)
    finally:
        DATA.mkdir(parents=True, exist_ok=True)
        pool.shutdown(wait=True, cancel_futures=True)
        order = {c[:4]: i for i, c in enumerate(PLANS[args.plan])}
        done.sort(key=lambda r: (order.get((r["model"], r["eval"], r["condition"], bool(r["nudge"])), 99), int(r["trial"])))
        pd.DataFrame(done).to_csv(rows_path, index=False)
        with gzip.open(roll_path, "wt") as f:
            for r in rollouts:
                f.write(json.dumps(r) + "\n")
        print(f"saved {len(done)} rows to {rows_path.name} and {len(rollouts)} transcripts to {roll_path.name}")
        if guard:
            print(f"this run: {guard.calls} paid calls, {guard.run_usd:.4f} USD")
            mirror_ledger()


if __name__ == "__main__":
    main()
