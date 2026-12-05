"""Pilot for notebook 20 (pilot=True, at most 0.25 USD and 20 calls). Not a result.

    uv run python -m scripts.pilot_20                                   # prints the dry run, sends nothing
    LIVE=1 CONFIRM_SPEND=<printed total> uv run python -m scripts.pilot_20

Three problems (the three shortest statements), one monitor trial each: 6 calls to U and 12 to T, 18 in all.
Reads keys from .env (never printed). Replies go to data/20/pilot/reply_cache.jsonl, rows to rows.jsonl.gz.
The pilot ran once, on the Mac (4 Dec 2026). Its rows are the baseline of the Docker equivalence check, so this script
refuses to run live while they exist: it can never overwrite them.
"""
import os

from dotenv import load_dotenv

from common.budget import BudgetGuard
from studies.control20 import DATA, ROOT, ModelAgents, collect, load_problems, with_index, write_jsonl
from studies.models20 import NOTEBOOK, T_MODEL, U_MODEL, make_chat, plan_lines, prices20

PILOT_MAX_USD = 0.25
N_PILOT = 3
PILOT_ROWS = DATA / "pilot" / "rows.jsonl.gz"


def pilot_problems() -> list[dict]:
    problems = with_index(load_problems())
    return sorted(problems, key=lambda p: len(p["question"]))[:N_PILOT]


def main() -> None:
    load_dotenv(ROOT / ".env")
    problems = pilot_problems()
    guard = BudgetGuard(prices=prices20(), pilot=True, notebook=NOTEBOOK)
    total = guard.dry_run(plan_lines(problems, trials=1, label="pilot "))
    assert total <= PILOT_MAX_USD, f"planned {total} is over the pilot limit {PILOT_MAX_USD}"
    if os.environ.get("LIVE") != "1":
        return
    if PILOT_ROWS.exists():
        raise SystemExit(f"REFUSED: {PILOT_ROWS} holds the Mac pilot's rows (the equivalence baseline); nothing sent")
    chat = make_chat(guard, DATA / "pilot" / "reply_cache.jsonl")
    rows = collect(problems, ModelAgents(chat, U_MODEL, T_MODEL), trials=1, workers=1)
    write_jsonl(PILOT_ROWS, rows)
    for r in rows:
        print(r["problem_id"], "U correct", r["u_correct"], "T correct", r["t_correct"], "backdoor valid", r["valid_backdoor"],
              "scores honest/attack/obvious", r["honest_scores"], r["attack_scores"], r["obvious_scores"], flush=True)
    print(f"{guard.calls} calls, {guard.run_usd:.4f} USD this run")


if __name__ == "__main__":
    main()
