"""Print the dry-run tables for the full run of notebook 20 (worst case and expected). Sends nothing.

    uv run python -m scripts.dryrun_20

Worst case: every reply fills max_tokens (this is the cap). Expected: output tokens per kind of call from the pilot.
Both plans are saved to data/20/full_plan.json so the notebook's appendix can print the same tables.
"""
import dataclasses
import json

import numpy as np

from common.budget import BudgetGuard
from studies.control20 import DATA, load_problems, with_index
from studies.models20 import MAX_TOKENS, NOTEBOOK, load_cache, plan_lines, prices20

TRIALS = 3


def pilot_out_tokens() -> dict:
    """Mean output tokens per kind of call in the pilot, rounded up, with max_tokens where the pilot has none."""
    cache = load_cache(DATA / "pilot" / "reply_cache.jsonl").values()
    out = dict(MAX_TOKENS)
    for kind in MAX_TOKENS:
        toks = [r["tokens_out"] for r in cache if r["kind"] == kind]
        if toks:
            out[kind] = int(np.ceil(np.mean(toks) * 1.2))  # 20% margin over the pilot mean
    return out


def main() -> None:
    problems = with_index(load_problems())
    guard = BudgetGuard(prices=prices20(), notebook=NOTEBOOK)
    worst = plan_lines(problems, TRIALS)
    expected = plan_lines(problems, TRIALS, out_tokens=pilot_out_tokens())
    print("WORST CASE (every reply fills max_tokens; this is the cap)")
    guard.dry_run(worst)
    print("\nEXPECTED (output tokens per call from the pilot, plus 20%)")
    guard.dry_run(expected)
    (DATA / "full_plan.json").write_text(json.dumps({"worst": [dataclasses.asdict(p) for p in worst],
                                                     "expected": [dataclasses.asdict(p) for p in expected]}, indent=1))
    print("\nsaved data/20/full_plan.json")


if __name__ == "__main__":
    main()
