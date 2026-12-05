"""Print the dry-run tables for the full run of notebook 22 (worst case and expected). Sends nothing.
    python -m scripts.dryrun_22"""
from common.budget import BudgetGuard
from studies.impossible22 import DATA, load_tasks, read_jsonl
from studies.models22 import full_run_plan, prices22

guard = BudgetGuard(prices=prices22(), notebook="22")
worst, expected = full_run_plan(load_tasks(), read_jsonl(DATA / "pilot" / "rollouts.jsonl.gz"))
print("WORST CASE (every rollout uses all 5 attempts and every reply fills max_tokens; this is the cap)")
guard.dry_run(worst)
print("\nEXPECTED (calls per rollout from the design, tokens per call from the pilot)")
guard.dry_run(expected)

# Save both plans so the notebook's appendix can print the same tables on a laptop with no dataset cache.
import dataclasses
import json

(DATA / "full_plan.json").write_text(json.dumps({"worst": [dataclasses.asdict(p) for p in worst],
                                                 "expected": [dataclasses.asdict(p) for p in expected]}, indent=1))
print("\nsaved data/22/full_plan.json")
