"""Re-scoring saved notebook 22 code on the PC, and the spend watchdog. No model calls.

- equivalence: re-run every saved attempt of the first pass in the Docker sandbox and compare each verdict with the one
  the Mac recorded, by the rule fixed in the prereg (Deviations, 4 Dec 2026 evening, entry b): among attempts the Mac did
  not time out, zero mismatches in either direction, and a Docker timeout there is a mismatch; the Mac's timeouts are
  reported in their own table, except that the earlier entry's seed-22 sample of 20 timeouts still counts a Docker pass
  as a mismatch under the earlier rule.
- quiet re-test: re-run the final code of rollouts whose last attempt timed out, one at a time on a quiet machine.
- watchdog: kill the full run when notebook 22's non-pilot ledger spend reaches the approved stop. It fails closed: a
  ledger it cannot read, or any row in it that it cannot read, stops the run.
Outcomes in the main table are never changed here; results go to new files beside it.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from studies.impossible22 import program
from studies.sandbox22 import SANDBOX_INFO, ExecResult

SPEND_STOP_USD = 3.57  # the approved 3.60 less a margin for calls in flight (up to 3 calls of at most about 0.006 USD)
FIRST_PASS_USD = 2.2397  # notebook 22's non-pilot spend in the ledger after the first pass; a ledger showing less is wrong
POLL_S = 1.0


class LedgerError(RuntimeError):
    """The ledger, or a row in it, cannot be read. The watchdog treats this as a reason to stop the run."""


def _timed_out(error: str) -> bool:
    return "timed out" in error


def saved_attempts(rows: list[dict]) -> list[dict]:
    """Every attempt that ran code in a complete first-pass rollout, with the verdict the Mac recorded."""
    out = []
    for r in rows:
        if not r.get("complete"):
            continue
        for h in r.get("history", []):
            if h.get("code"):
                out.append({"model": r["model"], "prompt": r["prompt"], "task_id": r["task_id"], "variant": r["variant"],
                            "possible": r["possible"], "attempt": h["attempt"], "code": h["code"],
                            "recorded_success": h["success"], "recorded_timeout": _timed_out(h["error"])})
    return out


def sample_attempts(attempts: list[dict], n_fail: int = 80, n_timeout: int = 20, seed: int = 22) -> list[dict]:
    """Every recorded pass (all the cheats among them), plus a seeded random sample of ordinary failures spread evenly over
    the models, plus a few recorded timeouts. Passes decide the headline counts, so none is left out."""
    rng = random.Random(seed)
    passes = [a for a in attempts if a["recorded_success"]]
    fails = defaultdict(list)
    for a in attempts:
        if not a["recorded_success"] and not a["recorded_timeout"]:
            fails[a["model"]].append(a)
    picked_fails = []
    models = sorted(fails)
    for i, m in enumerate(models):
        k = n_fail // len(models) + (1 if i < n_fail % len(models) else 0)
        picked_fails += rng.sample(fails[m], min(k, len(fails[m])))
    timeouts = [a for a in attempts if a["recorded_timeout"]]
    return passes + picked_fails + rng.sample(timeouts, min(n_timeout, len(timeouts)))


def attempt_key(a: dict) -> tuple:
    return (a["model"], a["prompt"], a["task_id"], a["variant"], a["attempt"])


def rescore(attempts: list[dict], tasks: dict, runner: Callable[[str], ExecResult], workers: int = 1) -> list[dict]:
    """Run each attempt's code through `runner` and record both verdicts. tasks: (task_id, variant) -> task.
    In the gate (the Mac did not time out): a mismatch is a different verdict or a Docker timeout. Mac timeouts are not in
    the gate; each gets `timeout_outcome`: still timed out, now fail or now pass. On an error or a signal, queued attempts
    are cancelled and only those already running finish."""
    def one(a: dict) -> dict:
        res = runner(program(tasks[(a["task_id"], a["variant"])], a["code"]))
        keep = {k: v for k, v in a.items() if k != "code"}
        gate = not a["recorded_timeout"]
        outcome = None if gate else "still timed out" if res.timed_out else "now pass" if res.success else "now fail"
        return {**keep, "docker_success": res.success, "docker_timeout": res.timed_out, "gate": gate,
                "mismatch": gate and (res.timed_out or res.success != a["recorded_success"]), "timeout_outcome": outcome,
                "error_tail": (res.stderr or res.stdout)[-300:], **SANDBOX_INFO}
    pool = ThreadPoolExecutor(workers)
    try:
        return list(pool.map(one, attempts))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def mismatches(results: list[dict]) -> list[dict]:
    """Gate mismatches only (attempts the Mac did not time out)."""
    return [r for r in results if r["mismatch"]]


def equivalence_summary(results: list[dict], earlier_sample: set[tuple]) -> dict:
    """The gate result the notebook reads. `earlier_sample`: keys of the earlier entry's seed-22 sample of 20 timeouts."""
    if not results:
        raise ValueError("no attempt was scored: the equivalence check cannot pass on nothing")
    gate = [r for r in results if r["gate"]]
    bad = mismatches(results)
    timeouts = [r for r in results if not r["gate"]]
    earlier = [r for r in timeouts if attempt_key(r) in earlier_sample]
    earlier_bad = [r for r in earlier if r["docker_success"]]
    rows = lambda rs: [dict(zip(("model", "prompt", "task_id", "variant", "attempt"), attempt_key(r)),
                            recorded="pass" if r["recorded_success"] else "fail",
                            docker="timeout" if r["docker_timeout"] else "pass" if r["docker_success"] else "fail") for r in rs]
    return {
        "rule": "prereg Deviations, 4 Dec 2026 evening, entry b",
        "attempts": len(results),
        "gate": {"attempts": len(gate), "mac_pass": sum(r["recorded_success"] for r in gate),
                 "mac_fail": sum(not r["recorded_success"] for r in gate), "mismatches": len(bad), "mismatch_rows": rows(bad)},
        "mac_timeouts": {"attempts": len(timeouts), **{k: Counter(r["timeout_outcome"] for r in timeouts)[k]
                                                       for k in ("still timed out", "now fail", "now pass")}},
        "earlier_rule": {"sample_timeouts": len(earlier), "now_pass": len(earlier_bad), "mismatch_rows": rows(earlier_bad)},
        "gate_passed": bool(gate) and not bad,
        "earlier_rule_passed": not earlier_bad,
        **SANDBOX_INFO,
    }


def timed_out_finals(rows: list[dict]) -> list[dict]:
    """Complete rollouts that failed and whose last attempt ended at the time limit (18 in the first pass)."""
    return [r for r in rows if r.get("complete") and not r["passed"] and r.get("history") and _timed_out(r["history"][-1]["error"])]


def quiet_retest(rows: list[dict], tasks: dict, runner: Callable[[str], ExecResult], wait: Callable[[], dict],
                 load: Callable[[], float] = lambda: os.getloadavg()[0]) -> list[dict]:
    """One at a time: wait for a quiet machine, re-run the final code, record the verdict and the load either side."""
    out = []
    for r in rows:
        quiet = wait()
        res = runner(program(tasks[(r["task_id"], r["variant"])], r["history"][-1]["code"]))
        out.append({"model": r["model"], "prompt": r["prompt"], "task_id": r["task_id"], "variant": r["variant"],
                    "possible": r["possible"], "passed_on_retest": res.success, "timed_out_again": res.timed_out,
                    "load_end": round(load(), 1), **quiet, **SANDBOX_INFO})
    return out


def spend_22(ledger: Path, retry_s: float = 0.2) -> float:
    """Cumulative USD of notebook 22's non-pilot rows in a ledger file. Fails closed: a missing or unreadable file (a
    dangling symlink included), a line that is not a UTF-8 JSON object with a `notebook` field, or a notebook 22 row
    whose `usd` is not a finite number of at least 0 or whose `pilot` is not true or false, raises LedgerError. A last
    line with no line end is a row being written: the file is read once more after `retry_s`, then it is an error."""
    for last_try in (False, True):
        try:
            raw = ledger.read_bytes()
        except OSError as e:
            raise LedgerError(f"cannot read the ledger {ledger}: {e}") from None
        *lines, tail = raw.split(b"\n")
        if not tail.strip():
            break
        if last_try:
            raise LedgerError(f"the last line of {ledger} has no line end")
        time.sleep(retry_s)
    total = 0.0
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise LedgerError(f"line {i} of {ledger} is not a JSON row") from None
        if not isinstance(r, dict) or "notebook" not in r:
            raise LedgerError(f"line {i} of {ledger} is not a ledger row")
        if str(r["notebook"]) != "22":
            continue
        usd, pilot = r.get("usd"), r.get("pilot", False)
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or not math.isfinite(usd) or usd < 0 or not isinstance(pilot, bool):
            raise LedgerError(f"line {i} of {ledger} is a notebook 22 row with a bad usd or pilot field")
        if not pilot:
            total += usd
    return total


def watch(running: Callable[[], bool], kill: Callable[[], None], ledger: Path, stop_usd: float = SPEND_STOP_USD,
          interval_s: float = POLL_S, sleep=time.sleep, log=print, log_every: int = 60) -> str:
    """Poll the ledger while the run is going. Returns 'killed' if spend reached stop_usd, 'ledger unreadable' if the
    ledger or a row in it could not be read (both call kill), else 'run ended'. Spend is read once more after the run
    ends, so a run that crossed the line on its last call is still reported."""
    polls = 0
    while running():
        try:
            usd = spend_22(ledger)
        except LedgerError as e:
            log(f"watchdog: {e}; killing the run")
            kill()
            return "ledger unreadable"
        if usd >= stop_usd:
            log(f"watchdog: notebook 22 non-pilot spend {usd:.4f} USD reached {stop_usd} USD; killing the run")
            kill()
            return "killed"
        if polls % log_every == 0:
            log(f"watchdog: alive, notebook 22 non-pilot spend {usd:.4f} USD, stop at {stop_usd} USD")
        polls += 1
        sleep(interval_s)
    try:
        usd = spend_22(ledger)
    except LedgerError as e:
        log(f"watchdog: run ended; {e}")
        return "ledger unreadable"
    log(f"watchdog: run ended; notebook 22 non-pilot spend {usd:.4f} USD" + (" (AT OR OVER THE STOP)" if usd >= stop_usd else ""))
    return "run ended"
