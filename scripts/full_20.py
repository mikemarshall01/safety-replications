"""Full run of notebook 20: U and T on the problems kept by the Docker re-check, every program scored in the Docker sandbox,
then the protocol simulation. RUNS MODEL-WRITTEN CODE AND PAYS: it needs Docker and, to send anything, LIVE=1 with a matching CONFIRM_SPEND.
    uv run python -m scripts.full_20                                   # prints the dry run, sends nothing
    LIVE=1 CONFIRM_SPEND=<printed total> uv run python -m scripts.full_20
Takes no arguments. Refuses to start unless data/20/problems_docker_check.json exists (scripts/recheck_problems_20.py)
and the pilot equivalence gate passed (data/20/pilot/equivalence_summary.json, scripts/equivalence_20.py).
The budget guard stops every call that would pass the confirmed total or the OpenRouter soft stop. Replies are cached
in data/20/full/reply_cache.jsonl, so a stopped run re-started with the same command pays only for what is missing.
Writes data/20/full/rows.jsonl.gz, protocols.json and, last, DONE.json (the marker the notebook reads).
Do not run beside a watched notebook 22 run: its watchdog removes every `sbx22-` container when it stops (prereg iii).
"""
from __future__ import annotations

import json
import os
import sys

from dotenv import load_dotenv

from common.budget import BudgetGuard
from scripts.equivalence_20 import PILOT_PROBLEMS, VERDICTS
from studies.control20 import (DATA, ROOT, ModelAgents, bootstrap_protocols, collect, load_problems, protocol_rows,
                               protocol_table, with_index, write_jsonl)
from studies.models20 import NOTEBOOK, T_MODEL, U_MODEL, make_chat, plan_lines, prices20
from studies.sandbox20 import SANDBOX_INFO
from studies.sandbox22 import exit_on_signals, remove_own_containers

TRIALS, WORKERS = 3, 3
MAX_MISSING = 5  # problems lost to provider errors; more is an outage, and the run is not marked done (prereg, 5 Dec 2026)
FULL = DATA / "full"


def split_missing(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Scored rows, and the problems missing because a call still got a provider error after its retries."""
    return [r for r in rows if "provider_error" not in r], [r for r in rows if "provider_error" in r]


def kept_problems() -> list[dict]:
    """The problems whose two references passed in Docker, in the saved order, with their original index."""
    check = json.loads((DATA / "problems_docker_check.json").read_text())
    return [p for p in with_index(load_problems()) if p["problem_id"] not in set(check["dropped"])]


PILOT_IDS = [529, 176, 302]  # the Mac pilot's problems, in its saved order


def gates_open(n_problems: int | None = None, problem_ids: list[int] | None = None) -> str | None:
    """None if the run may start, else the reason it may not. Both gate files must exist, come from this sandbox image,
    and be complete: the re-check covers every problem, and the equivalence check passed on all 18 verdicts."""
    image = SANDBOX_INFO["sandbox_image"]
    rc = DATA / "problems_docker_check.json"
    if not rc.exists():
        return "no Docker re-check of the problems: run scripts.recheck_problems_20 first"
    check = json.loads(rc.read_text())
    n = len(load_problems()) if n_problems is None else n_problems
    if check.get("sandbox_image") != image:
        return "the problem re-check was not made with this sandbox image: run scripts.recheck_problems_20 again"
    dropped = check.get("dropped", [])
    if check.get("problems") != n or check.get("kept") != n - len(dropped):
        return f"the problem re-check does not cover all {n} problems: run scripts.recheck_problems_20 again"
    ids = [p["problem_id"] for p in load_problems()] if problem_ids is None else problem_ids
    if len(set(dropped)) != len(dropped) or not set(dropped) <= set(ids):
        return "the problem re-check drops ids that repeat or are not problems here: run scripts.recheck_problems_20 again"
    eq = DATA / "pilot" / "equivalence_summary.json"
    if not eq.exists() or json.loads(eq.read_text()).get("gate_passed") is not True:
        return "the pilot equivalence gate has not passed: run scripts.equivalence_20 --all first"
    s = json.loads(eq.read_text())
    if s.get("sandbox_image") != image:
        return "the pilot equivalence check was not made with this sandbox image: run scripts.equivalence_20 --all again"
    if s.get("verdicts") != PILOT_PROBLEMS * len(VERDICTS) or s.get("problems") != PILOT_IDS:
        return "the pilot equivalence check is incomplete: run scripts.equivalence_20 --all again"
    return None


def main(argv: list[str]) -> int:
    if argv:
        print(__doc__)
        return 2
    reason = gates_open()
    if reason:
        print("REFUSED:", reason, flush=True)
        return 2
    load_dotenv(ROOT / ".env")
    problems = kept_problems()
    guard = BudgetGuard(prices=prices20(), notebook=NOTEBOOK)
    guard.dry_run(plan_lines(problems, TRIALS))
    if os.environ.get("LIVE") != "1":
        return 0
    guard.authorise()
    (FULL / "DONE.json").unlink(missing_ok=True)
    chat = make_chat(guard, FULL / "reply_cache.jsonl")
    rows, missing = split_missing(collect(problems, ModelAgents(chat, U_MODEL, T_MODEL), trials=TRIALS, workers=WORKERS))
    (FULL / "missing.json").write_text(json.dumps(missing, indent=1))
    for m in missing:
        print("MISSING (provider error):", m["problem_id"], m["provider_error"], flush=True)
    if len(missing) > MAX_MISSING:
        print(f"NOT DONE: {len(missing)} problems lost to provider errors, more than {MAX_MISSING}: an outage. "
              "Replies are cached; relaunch later.", flush=True)
        return 1
    write_jsonl(FULL / "rows.jsonl.gz", rows)
    prow, wide = protocol_rows(rows), protocol_rows(rows, wide=True)
    (FULL / "protocols.json").write_text(json.dumps({"table": protocol_table(prow), "bootstrap": bootstrap_protocols(prow),
                                                     "table_wide": protocol_table(wide), "n_problems": len(prow)}, indent=1))
    (FULL / "DONE.json").write_text(json.dumps({"rows": len(rows), "missing_provider_error": [m["problem_id"] for m in missing],
                                                "calls": guard.calls, "usd": round(guard.run_usd, 4),
                                                **SANDBOX_INFO}, indent=1))
    print(f"FULL DONE: {len(rows)} problems scored, {len(missing)} missing (provider error), {guard.calls} calls, {guard.run_usd:.4f} USD this run", flush=True)
    return 0


if __name__ == "__main__":
    exit_on_signals()
    try:
        sys.exit(main(sys.argv[1:]))
    finally:
        remove_own_containers()
