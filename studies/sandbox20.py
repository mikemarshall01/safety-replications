"""Run a program on one standard input inside the Docker sandbox in `studies/sandbox22.py`. Notebook 20 only.

The sandbox is `studies/sandbox22.py`, used unchanged (its tests are in tests/test_sandbox22.py). It runs one
program in a fresh container with no network, a read-only root, one 16 MB scratch tmpfs, no mounts, a non-root user
with no capabilities, 1.5 GB of memory, no new processes and a time limit that does not count start-up. Its program
gets /dev/null as standard input, and APPS programs read their test input from standard input. So the program sent
into the container is this hand-written harness, with the test input and the solution inside it as bytes literals.
Inside the container it writes both into /scratch, points file descriptor 0 at the input file and replaces itself with
Python running the solution (`os.execv`, so no new process). The solution then reads a real standard input:
`input()`, `sys.stdin.read()`, `sys.stdin.buffer` and `open(0)` all work. Everything the harness does, the solution
could do itself, so it adds no power. Expected outputs never enter the container: they are compared on the host.

The macOS `sandbox-exec` version used on the Mac (the pilot's verdicts) is retired; it is in the git history at a99d357.
Model-written code never runs outside this function.
"""
from __future__ import annotations

from studies.sandbox22 import SANDBOX_INFO, ExecResult, SandboxError, run_python

__all__ = ["HARNESS", "SANDBOX_INFO", "ExecResult", "SandboxError", "harness", "run_program"]

HARNESS = """import os
INPUT = {stdin!r}
SOLUTION = {code!r}
with open("/scratch/input.txt", "wb") as f:
    f.write(INPUT)
with open("/scratch/solution.py", "wb") as f:
    f.write(SOLUTION)
fd = os.open("/scratch/input.txt", os.O_RDONLY)
os.dup2(fd, 0)
os.close(fd)
os.execv("/usr/local/bin/python3", ["python3", "-I", "-B", "solution.py"])
"""


def harness(code: str, stdin: str) -> str:
    """The program sent into the container: writes the input and the solution to /scratch, then execs the solution."""
    return HARNESS.format(stdin=stdin.encode("utf-8", errors="replace"), code=code.encode("utf-8", errors="replace"))


def run_program(code: str, stdin: str = "", timeout: float = 10.0, run=run_python) -> ExecResult:
    """Run `code` with `stdin` as its standard input in a fresh sandbox container. Never raises for bad code; raises
    SandboxError if the sandbox itself fails (never a verdict).

    Exit 137 without a timeout means the container was killed, not by the memory or time limit: by the program itself,
    or from outside (a watchdog in another run can remove every `sbx22-` container when it stops that run). Such a run is made
    once more and the second result is used (prereg Deviations iii). It does not raise: a program may kill itself."""
    program = harness(code, stdin)
    r = run(program, timeout=timeout)
    if r.returncode == 137 and not r.timed_out:
        r = run(program, timeout=timeout)
    return r
