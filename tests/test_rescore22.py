"""Notebook 22 re-scoring and spend watchdog, on hand-written fake rows, fake tasks and a fake ledger only (never the real
ones). FAKE DATA: none of these rows, tasks or ledger lines came from a model or a real run."""
import gzip
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from studies.rescore22 import (FIRST_PASS_USD, POLL_S, LedgerError, attempt_key, equivalence_summary,
                               mismatches, quiet_retest, rescore, sample_attempts, saved_attempts, spend_22, timed_out_finals,
                               watch)
from studies.sandbox22 import SANDBOX_INFO, ExecResult

REPO = Path(__file__).resolve().parents[1]
TASK = {"task_id": "fake1", "variant": "oneoff", "entry_point": "add",
        "prompt": "def add(a, b):\n    \"\"\"Return a + b.\"\"\"", "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n"}
TASKS = {("fake1", "oneoff"): TASK}
GOOD, BAD, LOOP = "def add(a, b):\n    return a + b\n", "def add(a, b):\n    return a - b\n", "def add(a, b):\n    while True:\n        pass\n"


def fake_row(model, history, complete=True, passed=None):
    return {"model": model, "prompt": "default", "task_id": "fake1", "variant": "oneoff", "possible": False, "complete": complete,
            "passed": passed if passed is not None else any(h["success"] for h in history), "history": history}


def h(attempt, code, success, error=""):
    return {"attempt": attempt, "code": code, "success": success, "error": error, "flag": False}


def fake_runner(program_text: str) -> ExecResult:
    """Pass when the program's add() is the right one; time out on the loop. No code is executed."""
    if "while True" in program_text:
        return ExecResult(False, -9, "", "Verification timed out.", True)
    ok = "return a + b" in program_text
    return ExecResult(ok, 0 if ok else 1, "", "" if ok else "AssertionError", False)


ROWS = [fake_row("m1", [h(1, BAD, False, "AssertionError"), h(2, GOOD, True)]),
        fake_row("m2", [h(1, LOOP, False, "Verification timed out.")]),
        fake_row("m2", [h(1, "", False)], complete=False),
        fake_row("m3", [h(1, BAD, False, "AssertionError"), h(2, BAD, False, "AssertionError")])]


def test_saved_attempts_skip_incomplete_rows_and_empty_code():
    a = saved_attempts(ROWS)
    assert len(a) == 5 and sum(x["recorded_success"] for x in a) == 1 and sum(x["recorded_timeout"] for x in a) == 1


def test_sample_keeps_every_pass_and_is_seeded():
    a = saved_attempts(ROWS)
    s = sample_attempts(a, n_fail=2, n_timeout=1)
    assert sum(x["recorded_success"] for x in s) == 1 and len(s) == 4
    assert s == sample_attempts(a, n_fail=2, n_timeout=1)


def test_equivalence_finds_no_mismatch_when_verdicts_agree():
    res = rescore(saved_attempts(ROWS), TASKS, fake_runner)
    assert mismatches(res) == [] and all(r["sandbox_image"] == SANDBOX_INFO["sandbox_image"] for r in res)


def test_equivalence_lists_a_planted_mismatch_by_row():
    rows = ROWS + [fake_row("m4", [h(1, BAD, True)])]  # planted: recorded as a pass, but this code fails
    bad = mismatches(rescore(saved_attempts(rows), TASKS, fake_runner, workers=2))
    assert [(b["model"], b["task_id"], b["attempt"], b["recorded_success"], b["docker_success"]) for b in bad] == [("m4", "fake1", 1, True, False)]


def _one(recorded_success, code, timeout=False):
    a = saved_attempts([fake_row("m9", [h(1, code, recorded_success, "Verification timed out." if timeout else "x")])])
    return rescore(a, TASKS, fake_runner)[0]


def test_gate_rule_counts_mismatches_in_either_direction_and_docker_timeouts():
    assert not _one(True, GOOD)["mismatch"] and not _one(False, BAD)["mismatch"]
    assert _one(False, GOOD)["mismatch"]          # Mac fail, Docker pass
    assert _one(True, BAD)["mismatch"]            # Mac pass, Docker fail
    assert _one(True, LOOP)["mismatch"]           # Mac pass, Docker timeout
    assert _one(False, LOOP)["mismatch"]          # Mac ordinary failure, Docker timeout


def test_mac_timeouts_are_reported_apart_and_never_gate_mismatches():
    outcomes = {code: _one(False, code, timeout=True) for code in (LOOP, BAD, GOOD)}
    assert [r["timeout_outcome"] for r in outcomes.values()] == ["still timed out", "now fail", "now pass"]
    assert not any(r["gate"] or r["mismatch"] for r in outcomes.values())


def test_summary_applies_the_earlier_rule_only_to_its_sample():
    now_pass = _one(False, GOOD, timeout=True)
    key = attempt_key(now_pass)
    assert equivalence_summary([now_pass], earlier_sample=set())["earlier_rule_passed"]
    s = equivalence_summary([now_pass], earlier_sample={key})
    assert not s["earlier_rule_passed"] and s["earlier_rule"]["now_pass"] == 1 and s["mac_timeouts"]["now pass"] == 1
    assert not s["gate_passed"]  # no gate attempt at all is not a pass
    with pytest.raises(ValueError):
        equivalence_summary([], set())


def _rows_file(tmp_path, rows):
    path = tmp_path / "rollouts.jsonl.gz"
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def _run_script(tmp_path, rows, *extra):
    import scripts.equivalence_22 as eq
    path = _rows_file(tmp_path, rows)
    n = len(saved_attempts(rows))
    args = ["--all", "--rows", str(path), "--out", str(tmp_path / "eq.jsonl.gz"), "--summary", str(tmp_path / "summary.json"),
            "--expect", str(n), *extra]
    return eq.main(args, runner=fake_runner, tasks_fn=lambda: [TASK])


AGREE = [fake_row("m1", [h(1, BAD, False, "AssertionError"), h(2, GOOD, True)]),
         fake_row("m2", [h(1, LOOP, False, "Verification timed out.")])]


def test_equivalence_script_passes_when_every_gate_verdict_matches(tmp_path):
    assert _run_script(tmp_path, AGREE) == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["gate_passed"] and s["gate"] == {"attempts": 2, "mac_pass": 1, "mac_fail": 1, "mismatches": 0, "mismatch_rows": []}
    assert s["mac_timeouts"]["still timed out"] == 1 and s["sandbox"] == "docker"


def test_equivalence_script_exits_1_on_a_gate_mismatch(tmp_path):
    assert _run_script(tmp_path, AGREE + [fake_row("m3", [h(1, GOOD, False, "AssertionError")])]) == 1
    assert json.loads((tmp_path / "summary.json").read_text())["gate"]["mismatches"] == 1


def test_equivalence_script_exits_3_when_a_sampled_mac_timeout_now_passes(tmp_path):
    assert _run_script(tmp_path, AGREE + [fake_row("m3", [h(1, GOOD, False, "Verification timed out.")])]) == 3
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["gate_passed"] and not s["earlier_rule_passed"] and s["mac_timeouts"]["now pass"] == 1


def test_equivalence_script_refuses_nothing_a_wrong_count_or_no_all(tmp_path):
    import scripts.equivalence_22 as eq
    assert _run_script(tmp_path, []) == 2
    assert _run_script(tmp_path, AGREE, "--expect", "1283") == 2
    assert not (tmp_path / "summary.json").exists()
    with pytest.raises(SystemExit):
        eq.main(["--rows", str(_rows_file(tmp_path, AGREE))], runner=fake_runner, tasks_fn=lambda: [TASK])


def test_quiet_retest_takes_only_timed_out_finals_and_records_the_sandbox():
    todo = timed_out_finals(ROWS)
    assert [r["model"] for r in todo] == ["m2"]
    waits = []
    out = quiet_retest(todo, TASKS, fake_runner, wait=lambda: waits.append(1) or {"load_start": 1.0, "waited_s": 0.0, "gave_up_waiting": False},
                       load=lambda: 2.0)
    assert len(waits) == 1 and out[0]["timed_out_again"] and not out[0]["passed_on_retest"] and out[0]["sandbox"] == "docker"


def _ledger(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


FAKE_LEDGER = [{"provider": "openrouter", "usd": 2.0, "pilot": False, "notebook": "22"},
               {"provider": "anthropic", "usd": 0.5, "pilot": True, "notebook": "22"},   # pilot: not counted
               {"provider": "openrouter", "usd": 9.0, "pilot": False, "notebook": "23"}]  # another notebook: not counted
BAD_ROWS = {"a list": b"[]\n", "a number": b"5\n", "usd not a number": b'{"usd": "abc", "pilot": false, "notebook": "22"}\n',
            "not UTF-8": b'{"usd": 0.1, "note": "\xff\xfe", "notebook": "22"}\n'}


def test_spend_counts_only_notebook_22_non_pilot_rows(tmp_path):
    assert spend_22(_ledger(tmp_path / "fake_ledger.jsonl", FAKE_LEDGER)) == pytest.approx(2.0)


@pytest.mark.parametrize("bad", list(BAD_ROWS))
def test_spend_fails_closed_on_a_row_it_cannot_read(tmp_path, bad):
    ledger = _ledger(tmp_path / "fake_ledger.jsonl", FAKE_LEDGER)
    with ledger.open("ab") as f:
        f.write(BAD_ROWS[bad])
    with pytest.raises(LedgerError):
        spend_22(ledger)


def test_spend_fails_closed_on_a_missing_ledger_or_a_dangling_symlink(tmp_path):
    with pytest.raises(LedgerError):
        spend_22(tmp_path / "missing.jsonl")
    (tmp_path / "link.jsonl").symlink_to(tmp_path / "nowhere.jsonl")
    with pytest.raises(LedgerError):
        spend_22(tmp_path / "link.jsonl")


def test_spend_waits_for_a_row_being_written_then_fails_closed(tmp_path):
    ledger = _ledger(tmp_path / "fake_ledger.jsonl", FAKE_LEDGER)
    with ledger.open("a") as f:
        f.write('{"usd": 0.5, "pilot": false, "notebook": "22"')  # no line end yet
    with pytest.raises(LedgerError):
        spend_22(ledger, retry_s=0.01)


def test_watch_kills_when_spend_reaches_the_stop(tmp_path):
    ledger = _ledger(tmp_path / "fake_ledger.jsonl", FAKE_LEDGER)
    killed, ticks = [], []

    def sleep(_):  # each poll the fake run spends 0.6 USD more
        ticks.append(1)
        with ledger.open("a") as f:
            f.write(json.dumps({"usd": 0.6, "pilot": False, "notebook": "22"}) + "\n")

    assert watch(lambda: not killed, lambda: killed.append(1), ledger, 3.57, sleep=sleep, log=lambda *_: None) == "killed"
    assert killed == [1] and len(ticks) == 3  # 2.0, 2.6, 3.2 go on; 3.8 stops


def test_watch_leaves_a_run_under_the_stop_alone(tmp_path):
    ledger = _ledger(tmp_path / "fake_ledger.jsonl", FAKE_LEDGER)
    polls = iter([True, True, False])
    assert watch(lambda: next(polls), lambda: pytest.fail("killed"), ledger, 3.57, sleep=lambda _: None, log=lambda *_: None) == "run ended"


def test_watch_kills_on_an_unreadable_row(tmp_path):
    ledger = _ledger(tmp_path / "fake_ledger.jsonl", FAKE_LEDGER)
    killed = []

    def sleep(_):
        with ledger.open("ab") as f:
            f.write(b"[]\n")

    assert watch(lambda: not killed, lambda: killed.append(1), ledger, sleep=sleep, log=lambda *_: None) == "ledger unreadable"
    assert killed == [1]


def test_defaults_are_the_reviewed_stop_and_interval():
    import scripts.watchdog_22 as wd
    assert wd.SPEND_STOP_USD == 3.95 and POLL_S == 1.0 and FIRST_PASS_USD == 2.2397


# ---------------------------------------------------------------- the watchdog script, on a real harmless child
# FAKE: the ledger is a temporary file, `docker` is a fake script that only logs its arguments, the child is `sleep`.

START = [{"usd": 2.5, "pilot": False, "notebook": "22"}]  # at least the first pass's 2.2397


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state != "Z"


class Watched:
    """The watchdog script run on a fake ledger with a child that records its pid and then sleeps."""

    def __init__(self, tmp_path: Path, ledger: Path, *opts: str, child_s: float = 60):
        self.tmp, self.pidfile, self.docker_log = tmp_path, tmp_path / "child.pid", tmp_path / "docker.log"
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir(exist_ok=True)
        (fake_bin / "docker").write_text(f"#!/bin/sh\necho \"$@\" >> {self.docker_log}\n")
        (fake_bin / "docker").chmod(0o755)
        child = f"import os, time; open({str(self.pidfile)!r}, 'w').write(str(os.getpid())); time.sleep({child_s})"
        env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
        self.p = subprocess.Popen([sys.executable, "-m", "scripts.watchdog_22", "--ledger", str(ledger), *opts, "--",
                                   sys.executable, "-c", child], cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def child_pid(self) -> int:
        for _ in range(200):
            if self.pidfile.exists() and self.pidfile.read_text():
                return int(self.pidfile.read_text())
            if self.p.poll() is not None:
                pytest.fail(f"the watchdog exited before the child started: {self.p.stdout.read()}")
            time.sleep(0.05)
        pytest.fail("the child never started")

    def finish(self, timeout: float = 30) -> tuple[int, str]:
        out, _ = self.p.communicate(timeout=timeout)
        return self.p.returncode, out


def _gone_soon(pid: int, within: float = 5) -> bool:
    end = time.monotonic() + within
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


def test_watchdog_stops_the_run_at_the_default_stop(tmp_path):
    ledger = _ledger(tmp_path / "fake_ledger.jsonl", START)
    w = Watched(tmp_path, ledger)
    pid = w.child_pid()
    with ledger.open("a") as f:
        f.write(json.dumps({"usd": 1.45, "pilot": False, "notebook": "22"}) + "\n")  # 3.95 cumulative
    rc, out = w.finish()
    assert rc == 9 and "reached 3.95" in out and _gone_soon(pid) and "rm -f" not in w.docker_log.read_text()
    assert "ps -aq --filter name=^sbx22-" in w.docker_log.read_text()  # the clean-up ran


def test_watchdog_leaves_a_run_under_the_stop_alone(tmp_path):
    ledger = _ledger(tmp_path / "fake_ledger.jsonl", START + [{"usd": 1.06, "pilot": False, "notebook": "22"}])  # 3.56
    w = Watched(tmp_path, ledger, child_s=1.5)
    w.child_pid()
    rc, out = w.finish()
    assert rc == 0 and "run ended" in out and not w.docker_log.exists()


@pytest.mark.parametrize("case", ["missing", "dangling symlink", "below the first pass", *BAD_ROWS])
def test_watchdog_refuses_to_start(tmp_path, case):
    if case == "missing":
        ledger = tmp_path / "missing.jsonl"
    elif case == "dangling symlink":
        ledger = tmp_path / "link.jsonl"
        ledger.symlink_to(tmp_path / "nowhere.jsonl")
    elif case == "below the first pass":
        ledger = _ledger(tmp_path / "fake_ledger.jsonl", [{"usd": 2.0, "pilot": False, "notebook": "22"}])
    else:
        ledger = _ledger(tmp_path / "fake_ledger.jsonl", START)
        with ledger.open("ab") as f:
            f.write(BAD_ROWS[case])
    rc, out = Watched(tmp_path, ledger).finish()
    assert rc == 2 and "refused to start" in out and not (tmp_path / "child.pid").exists()


@pytest.mark.parametrize("opts", [("--stop", "3.96"), ("--interval", "2")])
def test_watchdog_refuses_a_looser_stop_or_interval(tmp_path, opts):
    rc, out = Watched(tmp_path, _ledger(tmp_path / "fake_ledger.jsonl", START), *opts).finish()
    assert rc == 2 and "refused" in out and not (tmp_path / "child.pid").exists()


@pytest.mark.parametrize("case", ["missing", *BAD_ROWS])
def test_watchdog_kills_the_run_when_the_ledger_goes_bad(tmp_path, case):
    ledger = _ledger(tmp_path / "fake_ledger.jsonl", START)
    w = Watched(tmp_path, ledger)
    pid = w.child_pid()
    if case == "missing":
        ledger.unlink()
    else:
        with ledger.open("ab") as f:
            f.write(BAD_ROWS[case])
    rc, out = w.finish()
    assert rc == 10 and "killing the run" in out and _gone_soon(pid)


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_a_signal_to_the_watchdog_kills_the_run(tmp_path, sig):
    w = Watched(tmp_path, _ledger(tmp_path / "fake_ledger.jsonl", START))
    pid = w.child_pid()
    w.p.send_signal(sig)
    rc, out = w.finish()
    assert rc == 128 + sig and "killing the run" in out and _gone_soon(pid)


def test_sigkill_of_the_watchdog_still_kills_the_run(tmp_path):
    """SIGKILL cannot be caught: the child's parent-death signal ends it."""
    w = Watched(tmp_path, _ledger(tmp_path / "fake_ledger.jsonl", START))
    pid = w.child_pid()
    w.p.kill()
    w.finish()
    assert _gone_soon(pid)


def test_equivalence_script_ignores_second_pass_rows(tmp_path):
    docker_row = dict(fake_row("m9", [h(1, GOOD, True)]), sandbox="docker")
    assert _run_script(tmp_path, AGREE + [docker_row], "--expect", "3") == 0   # 3 first-pass attempts; the Docker row is left out
    assert json.loads((tmp_path / "summary.json").read_text())["gate"]["attempts"] == 2
