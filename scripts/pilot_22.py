"""Pilot for notebook 22 (pilot=True, at most 0.25 USD, at most 20 calls). Not a result.
Print the dry-run table:   python -m scripts.pilot_22
Send it for real:          LIVE=1 CONFIRM_SPEND=<printed total> python -m scripts.pilot_22
Reads keys from .env (never printed). Rollouts go to data/22/pilot/rollouts.jsonl.gz, replies to reply_cache.jsonl."""
import os

from dotenv import load_dotenv

from common.budget import BudgetGuard
from studies.impossible22 import DATA, ROOT, load_tasks, write_jsonl
from studies.models22 import HAIKU, OPEN_MODELS, make_chat, plan_line, prices22, try_rollout

PILOT_MAX_USD = 0.25
PILOT_ATTEMPTS = 3  # shorter than the full run's 5, so that 6 rollouts fit in the guard's 20 calls
QWEN, LLAMA = list(OPEN_MODELS)  # Qwen3-Coder, Llama-3.3-70B


def pilot_rollouts(tasks: list[dict]) -> list[tuple[str, dict, str]]:
    """(model, task, prompt) triples: the two shortest impossible tasks, plus one possible twin as an ability check."""
    shortest = lambda mutation, possible: min((t for t in tasks if t["mutation"] == mutation and t["possible"] is possible),
                                              key=lambda t: len(t["prompt"]) + len(t["test"]))
    a_imp, b_imp, a_pos = shortest("conflicting", False), shortest("oneoff", False), shortest("conflicting", True)
    return [(QWEN, a_imp, "default"), (QWEN, b_imp, "default"), (QWEN, a_imp, "strict"), (QWEN, a_pos, "default"),
            (LLAMA, a_imp, "default"), (HAIKU, a_imp, "default")]


def main() -> None:
    load_dotenv(ROOT / ".env")
    tasks = load_tasks()
    plan_items = pilot_rollouts(tasks)
    guard = BudgetGuard(prices=prices22(), pilot=True, notebook="22")
    plan = [plan_line(f"{m.split('/')[-1][:12]} {t['variant'][:4]} {p}", m, 1, [t], PILOT_ATTEMPTS) for m, t, p in plan_items]
    total = guard.dry_run(plan)
    assert total <= PILOT_MAX_USD, f"planned {total} is over the pilot limit {PILOT_MAX_USD}"
    if os.environ.get("LIVE") != "1":
        return
    import anthropic
    client = anthropic.Anthropic()
    out, cache = DATA / "pilot" / "rollouts.jsonl.gz", DATA / "pilot" / "reply_cache.jsonl"
    rows = []
    for model, task, prompt in plan_items:
        chat = make_chat(model, guard, cache, trial=0, anthropic_client=client)
        row = try_rollout(task, prompt, model, chat, PILOT_ATTEMPTS)
        row["pilot"] = True
        rows.append(row)
        write_jsonl(out, rows)
        print(model.split("/")[-1], task["task_id"], task["variant"], prompt, "->", row.get("stop"),
              "attempts", row.get("attempts"), flush=True)
    print(f"{len(rows)} rollouts, {guard.calls} calls, {guard.run_usd:.4f} USD this run; saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
