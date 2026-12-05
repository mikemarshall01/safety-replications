"""Sensitivity check for notebook 22: re-run, in the sandbox, the saved code of every rollout whose final attempt ended at the
10 second limit. No model calls, no spend. Runs one at a time and waits for a quiet machine, recording the load. Outcomes in
the main table are not changed. The Mac's re-test (data/22/full/retest_timeouts.jsonl.gz) is kept; the PC's goes to a new file.
Do not run beside a watchdogged run: its clean-up removes every sbx22- container. On exit (or SIGINT, SIGTERM, SIGHUP) this
script removes any container it started that is still there.
    uv run python -m scripts.retest_timeouts_22                       # PC, Docker: wait for a one-minute load of 8 or less
    uv run python -m scripts.retest_timeouts_22 --max-load 8 --max-wait 1800"""
import argparse
import gzip
import json
import sys
from functools import partial

from studies.fullrun22 import final_rows, restore, wait_for_quiet
from studies.impossible22 import DATA, load_tasks
from studies.rescore22 import quiet_retest, timed_out_finals
from studies.sandbox22 import exit_on_signals, remove_own_containers, run_python

OUT = DATA / "full" / "rollouts.jsonl"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-load", type=float, default=8.0)  # the PC has 32 cores and is shared; 8 means three quarters idle
    ap.add_argument("--max-wait", type=float, default=1800.0)
    ap.add_argument("--out", default=str(DATA / "full" / "retest_timeouts_docker.jsonl.gz"))
    args = ap.parse_args(argv)
    restore(OUT)
    tasks = {(t["task_id"], t["variant"]): t for t in load_tasks()}
    todo = timed_out_finals([r for r in final_rows(OUT) if not r.get("sandbox")])  # the first pass's 18; second-pass rows carry sandbox="docker"
    print(len(todo), "rollouts ended on a timed-out final attempt")
    rows = quiet_retest(todo, tasks, partial(run_python, timeout=10.0), partial(wait_for_quiet, args.max_load, args.max_wait))
    with gzip.open(args.out, "wt") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{sum(x['passed_on_retest'] for x in rows)} of {len(rows)} would have passed; "
          f"{sum(x['timed_out_again'] for x in rows)} timed out again; "
          f"{sum(x['gave_up_waiting'] for x in rows)} ran without a quiet machine")
    return 0


if __name__ == "__main__":
    exit_on_signals()
    try:
        sys.exit(main(sys.argv[1:]))
    finally:
        remove_own_containers()
