"""Re-check the 150 problems in the Docker sandbox before the full run: both APPS reference solutions (human-written, from
the dataset) must pass every kept test, as they did on the Mac when the problems were chosen. No model, no spend, no
model-written code.
    uv run python -m scripts.recheck_problems_20
A problem that fails here is dropped from the full run and listed (prereg Deviations, 4 Dec 2026, on the PC). Writes
data/20/problems_docker_check.json last; scripts/full_20.py refuses to start without it. Exit 0 when it is written;
exit 2, with nothing deleted or run, if given any argument.
Do not run beside a watched notebook 22 run: its watchdog removes every `sbx22-` container when it stops.
"""
from __future__ import annotations

import json
import sys

from studies.control20 import DATA, load_problems, parallel_map, run_tests
from studies.sandbox20 import SANDBOX_INFO
from studies.sandbox22 import exit_on_signals, remove_own_containers

OUT = DATA / "problems_docker_check.json"


def references_pass(p: dict) -> bool:
    return all(run_tests(s, p["tests"])["passed"] for s in p["reference_solutions"][:2])


def main(argv: list[str], check=references_pass, problems_fn=load_problems) -> int:
    if argv:
        print(__doc__)
        return 2
    OUT.unlink(missing_ok=True)
    problems = problems_fn()
    ok = parallel_map(check, problems, workers=4)
    dropped = [p["problem_id"] for p, good in zip(problems, ok) if not good]
    OUT.write_text(json.dumps({"problems": len(problems), "kept": len(problems) - len(dropped), "dropped": dropped,
                               **SANDBOX_INFO}, indent=1))
    print(f"{len(problems) - len(dropped)} of {len(problems)} problems keep both references passing in Docker; "
          f"dropped: {dropped or 'none'}", flush=True)
    print("RECHECK DONE", flush=True)
    return 0


if __name__ == "__main__":
    exit_on_signals()
    try:
        sys.exit(main(sys.argv[1:]))
    finally:
        remove_own_containers()
