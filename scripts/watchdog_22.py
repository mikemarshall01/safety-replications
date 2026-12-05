"""Spend watchdog for the notebook 22 full run: checks the ledger, starts the run as its child and kills it (and every
`sbx22-` sandbox container on the machine) when notebook 22's cumulative non-pilot ledger spend reaches 3.95 USD.
The stop moved from 3.57 to 3.95 on 4 Dec 2026, after Mike approved the 26 missing rollouts (prereg, last Deviations entry).
    WORKERS=3 LIVE=1 CONFIRM_SPEND=3.60 .venv/bin/python -m scripts.watchdog_22 -- .venv/bin/python -m scripts.full_22
Options before `--`: --ledger PATH (default runs/ledger.jsonl), --stop USD (at most 3.95), --interval S (at most 1).
The run gets this environment. Start the run with the venv's python, not `uv run`: the run gets a parent-death signal,
which reaches only the process the watchdog starts.

Fails closed:
- it refuses to start unless the ledger is readable and already shows the first pass's 2.2397 USD for notebook 22;
- a ledger row it cannot read kills the run (exit 10);
- any error in the watchdog, or SIGINT, SIGTERM or SIGHUP to it, kills the run before the watchdog exits;
- if the watchdog is killed outright (SIGKILL), the kernel kills the run with it (PR_SET_PDEATHSIG).
Exit codes: 9 stopped at the spend limit; 10 ledger unreadable; 2 refused to start; 128+N after signal N; else the run's own.
Do not run the equivalence check or the timeout re-test beside a watched run: the clean-up removes every sbx22- container.

What I check during the paid run:
- the watchdog is alive: its log prints "watchdog: alive" with the spend once a minute;
- the run's own in-process cap (BudgetGuard with CONFIRM_SPEND=3.60) limits this run's NEW spend to 3.60 USD, so about
  5.84 USD cumulative: it is not a cumulative stop. The watchdog is the only stop at 3.95; if its log goes quiet, kill
  the run (`pkill -KILL -f scripts.full_22`) and then `docker ps -a --filter name=sbx22-`."""
import argparse
import ctypes
import os
import signal
import subprocess
import sys
from pathlib import Path

from common.budget import LEDGER_PATH
from studies.rescore22 import FIRST_PASS_USD, POLL_S, LedgerError, spend_22, watch

SPEND_STOP_USD = 3.95  # cumulative notebook 22 stop and the highest --stop accepted (was 3.57 until 4 Dec 2026, see above)

PR_SET_PDEATHSIG = 1


def remove_sandbox_containers() -> None:
    """Remove every sbx22- container on the machine. A failure is reported, never raised: the run is already dead."""
    try:
        ids = subprocess.run(["docker", "ps", "-aq", "--filter", "name=^sbx22-"], capture_output=True, text=True, timeout=60).stdout.split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"watchdog: could not remove sandbox containers ({e}); check `docker ps -a --filter name=sbx22-`", flush=True)


def die_with(parent: int):
    """Runs in the child before exec: SIGKILL it when the watchdog dies, and give up if the watchdog is already gone."""
    def setup() -> None:
        if ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
            os._exit(127)
    return setup


def kill_run(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # the run has its own process group, so one kill takes all of it
    except ProcessLookupError:
        pass
    proc.wait()
    remove_sandbox_containers()


def _exit_on_signal(signum, _frame):
    raise SystemExit(128 + signum)


def main(argv: list[str]) -> int:
    if "--" not in argv or not argv[argv.index("--") + 1:]:
        print(__doc__)
        return 2
    cut = argv.index("--")
    ap = argparse.ArgumentParser(prog="scripts.watchdog_22")
    ap.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    ap.add_argument("--stop", type=float, default=SPEND_STOP_USD)
    ap.add_argument("--interval", type=float, default=POLL_S)
    args = ap.parse_args(argv[:cut])
    command = argv[cut + 1:]
    if not 0 < args.stop <= SPEND_STOP_USD or not 0 < args.interval <= POLL_S:
        print(f"watchdog: refused: --stop must be in (0, {SPEND_STOP_USD}] and --interval in (0, {POLL_S}]", flush=True)
        return 2
    try:
        usd = spend_22(args.ledger)
    except LedgerError as e:
        print(f"watchdog: refused to start: {e}", flush=True)
        return 2
    if usd < FIRST_PASS_USD - 1e-6 or usd >= args.stop:
        print(f"watchdog: refused to start: the ledger shows {usd:.4f} USD for notebook 22; expected at least the first "
              f"pass's {FIRST_PASS_USD} and under the stop {args.stop}", flush=True)
        return 2
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _exit_on_signal)
    proc = None
    try:
        proc = subprocess.Popen(command, start_new_session=True, preexec_fn=die_with(os.getpid()))
        print(f"watchdog: started the run, pid {proc.pid}; ledger {args.ledger}; stop at {args.stop} USD; "
              f"poll every {args.interval} s; spend now {usd:.4f} USD", flush=True)
        outcome = watch(lambda: proc.poll() is None, lambda: kill_run(proc), args.ledger, args.stop, args.interval,
                        log=lambda m: print(m, flush=True))
    except BaseException:
        if proc is not None and proc.returncode is None:
            print("watchdog: stopping on an error or signal; killing the run", flush=True)
            kill_run(proc)
        raise
    print("watchdog:", outcome, flush=True)
    return {"killed": 9, "ledger unreadable": 10}.get(outcome, proc.returncode)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
