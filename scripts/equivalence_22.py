"""Equivalence check for notebook 22 (the gate before any new scoring): re-score every saved attempt of the first pass in
the hardened Docker sandbox and compare each verdict with the one the Mac's sandbox-exec recorded. No model calls, no spend.
    uv run python -m scripts.equivalence_22 --all --workers 4
`--all` is required: the gate covers all 1,283 saved attempts (prereg Deviations, 4 Dec 2026 evening, entry b).
The rule: among attempts the Mac did not time out, zero mismatches in either direction (a Docker timeout there is a
mismatch). The Mac's 180 timeouts are reported in their own table (still timed out, now fail, now pass); the earlier
entry's seed-22 sample of 20 timeouts still counts a Docker pass as a mismatch (earlier rule, left standing).
Needs data/22/hf_cache (scripts/fetch_tasks_22.py). Writes data/22/full/equivalence.jsonl.gz (one row per attempt) and,
last, data/22/full/equivalence_summary.json (the done marker the notebook reads).
Exit codes: 0 gate passed; 1 a gate mismatch; 3 only an earlier-rule mismatch; 2 nothing to score, a count that is not
the expected one, or bad arguments. Do not run beside a watchdogged run: its clean-up removes every sbx22- container."""
import argparse
import gzip
import json
import sys
from functools import partial

from studies.impossible22 import DATA, load_tasks, read_jsonl
from studies.rescore22 import attempt_key, equivalence_summary, mismatches, rescore, sample_attempts, saved_attempts
from studies.sandbox22 import exit_on_signals, remove_own_containers, run_python

FIRST_PASS_ATTEMPTS = 1283


def main(argv: list[str], runner=partial(run_python, timeout=10.0), tasks_fn=load_tasks) -> int:
    ap = argparse.ArgumentParser(prog="scripts.equivalence_22", description="see the module text")
    ap.add_argument("--all", action="store_true", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--expect", type=int, default=FIRST_PASS_ATTEMPTS)
    ap.add_argument("--rows", default=str(DATA / "full" / "rollouts.jsonl.gz"))
    ap.add_argument("--out", default=str(DATA / "full" / "equivalence.jsonl.gz"))
    ap.add_argument("--summary", default=str(DATA / "full" / "equivalence_summary.json"))
    args = ap.parse_args(argv)
    attempts = saved_attempts([r for r in read_jsonl(args.rows) if not r.get("sandbox")])  # first pass only; second-pass rows carry sandbox="docker"
    if not attempts or len(attempts) != args.expect:
        print(f"ERROR: {len(attempts)} saved attempts, expected {args.expect}; nothing scored", flush=True)
        return 2
    earlier = {attempt_key(a) for a in sample_attempts(attempts) if a["recorded_timeout"]}  # the earlier entry's 20
    tasks = {(t["task_id"], t["variant"]): t for t in tasks_fn()}
    print(f"re-scoring all {len(attempts)} saved attempts, {args.workers} at a time", flush=True)
    results = rescore(attempts, tasks, runner, args.workers)
    with gzip.open(args.out, "wt") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    summary = equivalence_summary(results, earlier)
    for r in mismatches(results):
        print("MISMATCH", r["model"], r["prompt"], r["task_id"], r["variant"], f"attempt {r['attempt']}",
              f"recorded={'pass' if r['recorded_success'] else 'fail'}",
              f"docker={'timeout' if r['docker_timeout'] else 'pass' if r['docker_success'] else 'fail'}", flush=True)
    for r in summary["earlier_rule"]["mismatch_rows"]:
        print("EARLIER-RULE MISMATCH (sampled Mac timeout now passes)", *r.values(), flush=True)
    g, t = summary["gate"], summary["mac_timeouts"]
    print(f"gate: {g['attempts'] - g['mismatches']} of {g['attempts']} match ({g['mac_pass']} Mac passes, {g['mac_fail']} Mac "
          f"failures); Mac timeouts: {t['still timed out']} still timed out, {t['now fail']} now fail, {t['now pass']} now pass "
          f"of {t['attempts']}; earlier-rule sample: {summary['earlier_rule']['now_pass']} of "
          f"{summary['earlier_rule']['sample_timeouts']} now pass", flush=True)
    with open(args.summary, "w") as f:
        json.dump(summary, f, indent=1)
    print("GATE PASSED" if summary["gate_passed"] and summary["earlier_rule_passed"] else "GATE NOT PASSED", flush=True)
    return 0 if summary["gate_passed"] and summary["earlier_rule_passed"] else 1 if not summary["gate_passed"] else 3


if __name__ == "__main__":
    exit_on_signals()
    try:
        sys.exit(main(sys.argv[1:]))
    finally:
        remove_own_containers()
