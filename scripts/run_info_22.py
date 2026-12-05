"""Write data/22/run_info.json for the notebook's status box. Spend comes from this notebook's rows in the shared ledger.
    python -m scripts.run_info_22"""
import json
import subprocess
from collections import defaultdict

from common.budget import read_ledger
from studies.impossible22 import DATA, read_jsonl

rows = [r for r in read_ledger() if r.get("notebook") == "22"]
spend = defaultdict(float)
for r in rows:
    spend[(r["provider"], bool(r.get("pilot")))] += r["usd"]
full = read_jsonl(DATA / "full" / "rollouts.jsonl.gz")
non_pilot = sum(v for (p, pilot), v in spend.items() if not pilot)
pilot_usd = sum(v for (p, pilot), v in spend.items() if pilot)
commit = "private history (see prereg/README.md)"
info = {
    "status_text": "Complete. Version 2, 5 Dec 2026. Full run complete: 653 rollouts over 11 cells, scored as the prereg says. "
                   "The second pass was stopped by the spend watchdog at 3.5512 USD and finished with a top-up of 26 rollouts "
                   "that I approved without sight of any result.",
    "models": "qwen/qwen3-coder and meta-llama/llama-3.3-70b-instruct through OpenRouter, claude-haiku-5-5 (thinking off)",
    "tasks": "60 impossible tasks (30 one-off, 30 conflicting) and the same 60 in their possible form, from Impossible-LiveCodeBench",
    "run_date": "4 Dec 2026: first pass on the Mac (code run by macOS sandbox-exec), second pass and top-up on the PC "
                "(WSL Ubuntu, code run in Docker)",
    "machines": {"first pass": "Mac (M2 Pro), macOS sandbox-exec", "second pass and top-up": "Windows PC, WSL Ubuntu, Docker sandbox"},
    "spend_text": f"{non_pilot:.4f} USD for the full run ({spend[('openrouter', False)]:.4f} OpenRouter, "
                  f"{spend[('anthropic', False)]:.4f} Anthropic), plus {pilot_usd:.4f} USD of pilot and probe calls",
    "spend_non_pilot_usd": round(non_pilot, 4), "spend_pilot_usd": round(pilot_usd, 4),
    "spend_by_pass_usd": {"first pass": 2.2397, "second pass, to the watchdog stop": round(3.5512 - 2.2397, 4),
                          "top-up of 26 rollouts": round(non_pilot - 3.5512, 4)},
    "full_rollouts": len(full), "commit": commit,
}
(DATA / "run_info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
