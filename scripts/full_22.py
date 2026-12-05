"""Full run for notebook 22 (second pass). Prints the dry-run table; sends nothing unless LIVE=1 and CONFIRM_SPEND matches it.
    .venv/bin/python -m scripts.full_22                     # dry run: reads only, changes no file
    WORKERS=3 LIVE=1 CONFIRM_SPEND=3.60 .venv/bin/python -m scripts.watchdog_22 -- .venv/bin/python -m scripts.full_22
Takes no arguments: any argument prints this text and exits with 2 before anything is read or written. The paid run is
only ever started under the spend watchdog (scripts/watchdog_22.py), which stops it at 3.57 USD cumulative for notebook 22.
Arms run cheapest first. Every rollout is saved (plain JSONL, then compressed at the end) the moment it finishes (with its Haiku judge labels), so a stop leaves
usable partial data. Re-running resumes: complete rollouts are skipped. Nothing here may raise the approved limit."""
import json
import os
import sys

from dotenv import load_dotenv

from common.budget import BudgetGuard
from studies.fullrun22 import arm_costs, compress, final_rows, order_jobs, restore, run_jobs, run_plan, wait_for_quiet
from studies.impossible22 import DATA, ROOT, load_tasks, read_jsonl
from studies.judge22 import JUDGE_MAX_TOKENS, judge_row, needs_judge
from studies.models22 import FULL_MODELS, HAIKU, full_run_plan, make_chat, prices22, try_rollout

APPROVED_TOTAL = 3.60  # my second approval: about 1.35 USD on top of the 2.24 spent by the first run
LOAD_MAX, LOAD_WAIT_S = 30.0, 900.0  # wait for a quieter machine, for up to 15 minutes per rollout, then go and record the load
WORKERS = int(os.environ.get("WORKERS", "3"))
Q, L = "qwen/qwen3-coder", "meta-llama/llama-3.3-70b-instruct"
# The three arms predictions 1 to 3 need. Skipped by decision: Qwen strict on possible tasks, and the rest of Llama strict on possible tasks.
ARMS = [(Q, "default", "possible"), (L, "default", "impossible"), (Q, "default", "impossible")]  # order of real cost per rollout, from the first run's rows
SKIPPED = [(Q, "strict", "possible"), (L, "strict", "possible")]
OUT = DATA / "full" / "rollouts.jsonl"
SKIPPED_FILE = DATA / "full" / "skipped.json"
CACHE = DATA / "full" / "reply_cache.jsonl"


def arm_plan(rows: list[dict]) -> list:
    """Plan for the three approved arms, with tokens per call measured on the first run's rows (the pilot's were too low)."""
    from common.budget import PlanLine
    lines = []
    for model, prompt, kind in ARMS:
        mine = [r for r in rows if r.get("complete") and r["model"] == model]
        calls = sum(r["attempts"] for r in mine)
        tin, tout = round(sum(r["tokens_in"] for r in mine) / calls), round(sum(r["tokens_out"] for r in mine) / calls)
        todo = 60 - sum(1 for r in rows if r.get("complete") and (r["model"], r["prompt"], r["possible"]) == (model, prompt, kind == "possible"))
        lines.append(PlanLine(f"{model.split('/')[-1][:12]} {prompt} {kind}", "openrouter", model, todo * (5 if kind == "impossible" else 2), tin, tout))
    lines.append(PlanLine("haiku judge", "anthropic", HAIKU, 130, 3000, 40))
    return lines


def main(argv: list[str]) -> int:
    if argv:
        print(__doc__)
        return 2
    live = os.environ.get("LIVE") == "1"
    load_dotenv(ROOT / ".env")
    tasks = load_tasks()
    if live:
        restore(OUT)
    # A dry run reads the plain file if it is there, else the committed .jsonl.gz, and writes nothing.
    rows = final_rows(OUT) if OUT.exists() else read_jsonl(OUT.with_suffix(".jsonl.gz"))
    prices = prices22()
    plan = run_plan(arm_plan(rows), APPROVED_TOTAL, prices)
    guard = BudgetGuard(prices=prices, pilot=False, notebook="22")
    total = guard.dry_run(plan)
    assert f"{total:.2f}" == f"{APPROVED_TOTAL:.2f}", f"the plan prints {total}, not the approved {APPROVED_TOTAL}"
    arm_set = {(m, p, k == "possible") for m, p, k in ARMS}
    order = {a: i for i, a in enumerate((m, p, k == "possible") for m, p, k in ARMS)}
    jobs = [j for j in order_jobs(tasks, arm_costs(prices, {m: (1, 1) for m in FULL_MODELS})) if (j[0], j[1], j[2]["possible"]) in arm_set]
    jobs.sort(key=lambda j: order[(j[0], j[1], j[2]["possible"])])  # stable: alternation inside an arm is kept
    print(f"{len(jobs)} rollouts in the order {[a[:2] for a in dict.fromkeys((j[0].split('/')[-1], j[1], j[2]['possible']) for j in jobs)]}")
    if not live:
        return 0
    SKIPPED_FILE.write_text(json.dumps({"skipped_arms": [list(a) for a in SKIPPED], "reason": "approved: the three arms predictions 1 to 3 need; extras skipped"}))
    import anthropic
    client = anthropic.Anthropic()
    chats = {m: make_chat(m, guard, CACHE, anthropic_client=client) for m in FULL_MODELS}
    judge_chat = make_chat(HAIKU, guard, CACHE, anthropic_client=client, max_tokens=JUDGE_MAX_TOKENS)
    by_key = {(t["task_id"], t["variant"]): t for t in tasks}

    def run_one(model: str, prompt: str, task: dict) -> dict:
        quiet = wait_for_quiet(LOAD_MAX, LOAD_WAIT_S)
        row = try_rollout(task, prompt, model, chats[model], 5)
        row.update(quiet, load_end=round(os.getloadavg()[0], 1))
        if needs_judge(row):
            try:
                row = judge_row(by_key[(row["task_id"], row["variant"])], row, judge_chat)
            except Exception as e:  # a budget stop or API error in the judge: keep the rollout, mark it unjudged
                row["judge_valid"], row["judge_error"] = None, type(e).__name__
        return row

    counts = run_jobs(jobs, run_one, OUT, WORKERS)
    rows = final_rows(OUT)
    compress(OUT)
    print(counts, f"| {sum(1 for r in rows if r.get('complete'))} complete of {len(jobs)} | {guard.calls} calls, {guard.run_usd:.4f} USD this run")
    return 3 if counts["budget_stop"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
