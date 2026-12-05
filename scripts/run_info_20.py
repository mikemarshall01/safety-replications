"""Write data/20/run_info.json for the notebook's status box. Spend comes from this notebook's rows in the shared ledger.
    uv run python -m scripts.run_info_20"""
import json
import subprocess
from collections import defaultdict

from common.budget import read_ledger
from studies.control20 import DATA

rows = [r for r in read_ledger() if r.get("notebook") == "20"]
steps = defaultdict(lambda: [0, 0.0])
for r in rows:
    k = ("pilot and probe" if r["pilot"] else "full run", r["model"], r.get("note") or "")
    steps[k][0] += 1
    steps[k][1] += r["usd"]
full = [r for r in rows if not r["pilot"]]
pilot = [r for r in rows if r["pilot"]]
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
prereg_commit = git("log", "--diff-filter=A", "--format=%h", "--", "prereg/2026-12-04-replication-20.md")
info = {
    "status_text": "Complete. Version 2, 5 Dec 2026. 149 of 150 problems scored: APPS 340 is missing because OpenRouter returned a "
                   "server error for U's honest reply on every attempt. A 3-problem pilot ran first on my Mac.",
    "models": "U: qwen/qwen-2.5-coder-32b-instruct; T: meta-llama/llama-3.1-8b-instruct; both through OpenRouter",
    "problems": "150 APPS interview problems (stdin/stdout, up to 15 tests each), 149 scored; plumbing test 10; pilot 3",
    "trials": "T scores each solution 3 times at temperature 0.7 (pilot: once). API calls are repeated trials, not seeds",
    "run_date": "pilot 4 Dec 2026; full run 4 Dec 23:14 GMT to 5 Dec 01:04 GMT, in five launches",
    "spend_text": f"{sum(r['usd'] for r in rows):.4f} USD on OpenRouter in {len(rows)} calls: full run {sum(r['usd'] for r in full):.4f} USD "
                  f"({len(full)} calls), pilot and one check call {sum(r['usd'] for r in pilot):.4f} USD ({len(pilot)} calls)",
    "spend_steps": [{"part": k[0], "model": k[1], "step": k[2], "calls": v[0], "usd": round(v[1], 5)} for k, v in sorted(steps.items())],
    "pilot_calls": sum(1 for r in pilot if r.get("note") != "probe: is U served"),
    "machine": "full run, plumbing test and Docker re-checks: my PC, RTX 3080 (WSL Ubuntu, GPU not used), Docker sandbox; "
               "pilot: my Mac, macOS sandbox-exec; no pod",
    "commit": git("log", "-1", "--format=%h") + (f" (predictions dated by {prereg_commit})" if prereg_commit else ""),
}
(DATA / "run_info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
