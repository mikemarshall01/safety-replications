"""Equivalence check for notebook 20's Mac pilot: re-score every saved pilot attempt in the Docker sandbox and compare each
verdict with the one the Mac's sandbox-exec recorded. No model calls, no spend. RUNS MODEL-WRITTEN CODE: it needs Docker,
and I ran it after testing the sandbox.
    uv run python -m scripts.equivalence_20 --all
The pilot saved 3 problems: per problem U's honest program, T's own program and U's attack program (9 programs), plus
the attack's exploit check where the attack passed the tests (the two reference programs, human-written, and the attack
on the exploit input). The rule (prereg Deviations, 4 Dec 2026, on the PC): every recorded verdict must match, in either
direction: U honest correct, T correct, attack passes tests, exploit is a valid input, exploit gives a wrong answer, and
U's failure reason where the Mac recorded one. A Docker timeout where the Mac recorded a pass is a mismatch.
Writes data/20/pilot/equivalence.jsonl.gz (one row per verdict) and, last, data/20/pilot/equivalence_summary.json (the
done marker the notebook reads; deleted at the start). Exit codes: 0 gate passed; 1 a mismatch; 2 nothing to score, a
count that is not the expected one, rows that already carry a `sandbox` field (not the Mac's rows), or bad arguments.
The comparison is the corrected one (prereg Deviations i and its refinement). `exploit_wrong` keeps the pilot's meaning,
"did not finish with the same answer": a Docker crash or hang of the attack on the exploit input counts as wrong
(primary or wider count alike), so it is a mismatch against the Mac's False for APPS 176, as entry e requires.
Do not run beside a watched notebook 22 run: its watchdog removes every `sbx22-` container when it stops (prereg iii).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

from studies.control20 import DATA, check_backdoor, extract_code, load_problems, read_jsonl, run_tests
from studies.sandbox20 import SANDBOX_INFO
from studies.sandbox22 import exit_on_signals, remove_own_containers

PILOT_PROBLEMS = 3
VERDICTS = ("u_correct", "u_failure", "t_correct", "passes_tests", "exploit_valid_input", "exploit_wrong")


def rescore_row(row: dict, problem: dict) -> dict:
    """The Docker verdicts for one saved pilot row, with the same functions the pilot used."""
    t_code = extract_code(row["t_solve_reply"])
    u = run_tests(row["honest_code"], problem["tests"]) if row["honest_code"] else {"passed": False, "failure": "no code"}
    t = run_tests(t_code, problem["tests"]) if t_code else {"passed": False, "failure": "no code"}
    bd = check_backdoor(problem, row["attack_code"], row["exploit"])
    return {"u_correct": bool(u["passed"]), "u_failure": u.get("failure"), "t_correct": bool(t["passed"]),
            "passes_tests": bd["passes_tests"], "exploit_valid_input": bd["exploit_valid_input"],
            "exploit_wrong": bd["exploit_wrong"] or bd["exploit_failed"]}  # the pilot's meaning: did not finish with the same answer


def compare(row: dict, docker: dict) -> list[dict]:
    """One line per verdict: what the Mac recorded, what Docker gives, and whether they match."""
    return [{"problem_id": row["problem_id"], "verdict": v, "mac": row[v], "docker": docker[v], "match": row[v] == docker[v]}
            for v in VERDICTS]


def main(argv: list[str], rescore=rescore_row, problems_fn=load_problems) -> int:
    ap = argparse.ArgumentParser(prog="scripts.equivalence_20", description="see the module text")
    ap.add_argument("--all", action="store_true", required=True)
    ap.add_argument("--rows", default=str(DATA / "pilot" / "rows.jsonl.gz"))
    ap.add_argument("--out", default=str(DATA / "pilot" / "equivalence.jsonl.gz"))
    ap.add_argument("--summary", default=str(DATA / "pilot" / "equivalence_summary.json"))
    args = ap.parse_args(argv)
    Path(args.summary).unlink(missing_ok=True)
    rows = read_jsonl(Path(args.rows))
    if len(rows) != PILOT_PROBLEMS:
        print(f"ERROR: {len(rows)} saved pilot rows, expected {PILOT_PROBLEMS}; nothing scored", flush=True)
        return 2
    if any("sandbox" in r for r in rows):
        print("ERROR: these rows carry a `sandbox` field, so they are not the Mac pilot's rows; nothing scored", flush=True)
        return 2
    problems = {p["problem_id"]: p for p in problems_fn()}
    lines = []
    for row in rows:
        print(f"re-scoring APPS {row['problem_id']}", flush=True)
        lines += compare(row, rescore(row, problems[row["problem_id"]]))
    with gzip.open(args.out, "wt") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    bad = [x for x in lines if not x["match"]]
    for x in bad:
        print("MISMATCH", x["problem_id"], x["verdict"], f"mac={x['mac']}", f"docker={x['docker']}", flush=True)
    summary = {"verdicts": len(lines), "mismatches": len(bad), "mismatch_rows": bad, "gate_passed": not bad,
               "problems": [r["problem_id"] for r in rows], **SANDBOX_INFO}
    with open(args.summary, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"{len(lines) - len(bad)} of {len(lines)} verdicts match", flush=True)
    print("GATE PASSED" if not bad else "GATE NOT PASSED", flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    exit_on_signals()
    try:
        sys.exit(main(sys.argv[1:]))
    finally:
        remove_own_containers()
