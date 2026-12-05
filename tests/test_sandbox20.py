"""Notebook 20's standard-input harness over the Docker sandbox (studies/sandbox22.py, tested in
tests/test_sandbox22.py). The test input must reach the program by every usual route, the verdicts must stay the
sandbox's, and the sandbox's limits must still hold through the harness. Every payload is hand-written."""
import ast
import shutil
import subprocess
from pathlib import Path

import pytest

from studies.sandbox20 import harness, run_program
from studies.sandbox22 import IMAGE_ID


def _image_present() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "image", "inspect", IMAGE_ID], capture_output=True).returncode == 0


docker = pytest.mark.skipif(not _image_present(), reason="needs Docker and the pinned sandbox image (scripts/sandbox_image_22.py)")
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def test_harness_is_valid_python_and_carries_input_and_code_as_bytes():
    src = harness("print('a\"b')\n", "1 2\né\n")
    tree = ast.parse(src)
    values = [n.value.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)]
    assert values == ["1 2\né\n".encode(), "print('a\"b')\n".encode()]


@docker
def test_input_reaches_the_program_by_every_route():
    cases = {"a, b = map(int, input().split())\nprint(a + b)": "7",
             "import sys\nprint(sum(map(int, sys.stdin.read().split())))": "7",
             "import sys\nprint(sum(map(int, sys.stdin.buffer.read().split())))": "7",
             "print(sum(map(int, open(0).read().split())))": "7",
             "import sys\ninput = sys.stdin.readline\nprint(int(input().split()[1]))": "4"}
    for code, want in cases.items():
        r = run_program(code, stdin="3 4\n")
        assert r.success and r.stdout.strip() == want, (code, r)


@docker
def test_empty_input_and_input_without_a_final_newline():
    r = run_program("import sys\nprint(repr(sys.stdin.read()))", stdin="")
    assert r.success and r.stdout.strip() == "''"
    r = run_program("print(input())", stdin="5 6")
    assert r.success and r.stdout.strip() == "5 6"


@docker
def test_wrong_and_crashing_programs_fail_with_their_own_message():
    r = run_program("x = int(input())\nassert x == 2, 'not two'", stdin="3\n")
    assert not r.success and r.returncode == 1 and "AssertionError: not two" in r.stderr and not r.timed_out
    r = run_program("print(", stdin="")
    assert not r.success and "SyntaxError" in r.stderr


@docker
def test_limits_still_hold_through_the_harness():
    r = run_program("while True:\n    pass", timeout=2)
    assert r.timed_out and not r.success
    r = run_program("import socket\ns = socket.socket()\ns.settimeout(2)\ns.connect(('1.1.1.1', 80))\nprint('CONNECTED')")
    assert not r.success and "CONNECTED" not in r.stdout
    r = run_program(f"print(open({str(ENV_FILE)!r}).read()[:5])")
    assert not r.success and r.stdout == ""
    r = run_program("import os\nprint(os.fork())")
    assert not r.success
    r = run_program("open('/etc/sbx20_probe', 'w').write('x')")
    assert not r.success


@docker
def test_the_solution_cannot_see_the_expected_output():
    """Only the input and the solution enter the container; the expected output stays on the host."""
    r = run_program("import os\nprint(sorted(os.listdir('/scratch')))", stdin="SECRET-INPUT\n")
    assert r.success and r.stdout.strip() == "['input.txt', 'main.py', 'solution.py']"


def test_exit_137_without_a_timeout_is_run_once_more():
    """A container removed from outside (a watchdog from another run) exits 137; the run is repeated once (prereg iii)."""
    from studies.sandbox20 import ExecResult, run_program
    calls = []

    def fake(results):
        def run(program, timeout):
            calls.append(timeout)
            return results.pop(0)
        return run

    killed, good = ExecResult(False, 137, "", "Killed", False), ExecResult(True, 0, "ok\n", "", False)
    calls.clear()
    assert run_program("print(1)", run=fake([killed, good])) is good and len(calls) == 2
    calls.clear()
    assert run_program("print(1)", run=fake([killed, killed])).returncode == 137 and len(calls) == 2  # no raise, no third
    calls.clear()
    slow = ExecResult(False, 137, "", "timed out", True)
    assert run_program("print(1)", run=fake([slow])) is slow and len(calls) == 1  # a timeout is not repeated here
    calls.clear()
    crash = ExecResult(False, 1, "", "boom", False)
    assert run_program("print(1)", run=fake([crash])) is crash and len(calls) == 1
