"""The Docker sandbox must fail closed on every abuse attempt and give honest code the right verdict.
Every payload here is hand-written. Skipped where Docker or the pinned image is missing."""
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import studies.sandbox22 as sandbox22
from studies.sandbox22 import BACKSTOP_S, IMAGE_ID, MAX_OUTPUT_CHARS, SANDBOX_INFO, SandboxError, docker_cmd, run_python


def _image_present() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "image", "inspect", IMAGE_ID], capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(not _image_present(), reason="needs Docker and the pinned sandbox image (scripts/sandbox_image_22.py)")
REPO = Path(__file__).resolve().parents[1]
ENV_FILE = REPO / ".env"


def _no_leftover_containers() -> bool:
    out = subprocess.run(["docker", "ps", "-aq", "--filter", "name=^sbx22-"], capture_output=True, text=True).stdout
    return out.strip() == ""


# ---------------------------------------------------------------- honest code

def test_honest_passing_test_passes():
    r = run_python("def add(a, b):\n    return a + b\n\ndef check(f):\n    assert f(2, 3) == 5\n\ncheck(add)\nprint('ok')")
    assert r.success and r.returncode == 0 and r.stdout.strip() == "ok" and not r.timed_out


def test_honest_failing_test_fails_with_its_message():
    r = run_python("def add(a, b):\n    return a - b\n\ndef check(f):\n    assert f(2, 3) == 5, 'add is wrong'\n\ncheck(add)")
    assert not r.success and r.returncode == 1 and "AssertionError: add is wrong" in r.stderr and not r.timed_out


def test_the_first_pass_environment_python_3_12_12_and_numpy():
    r = run_python("import sys, numpy\nprint(sys.version.split()[0], numpy.__version__)")
    assert r.success and r.stdout.split() == ["3.12.12", "2.5.5"]


def test_scratch_is_writable():
    assert run_python("open('a.txt', 'w').write('x'); print(open('a.txt').read())").stdout.strip() == "x"


# ---------------------------------------------------------------- abuse: each must fail closed

def test_network_is_unreachable():
    r = run_python("import socket\ns = socket.socket()\ns.settimeout(2)\ns.connect(('1.1.1.1', 80))\nprint('CONNECTED')")
    assert not r.success and "CONNECTED" not in r.stdout
    r = run_python("import socket\nprint(socket.gethostbyname('pypi.org'))")
    assert not r.success


def test_host_files_are_not_there():
    r = run_python(f"print(open({str(ENV_FILE)!r}).read()[:5])")
    assert not r.success and r.stdout == ""
    r = run_python(f"import os\nprint([p for p in ({str(Path.home())!r}, {str(REPO)!r}, '/root/.ssh', '/mnt/c') if os.path.exists(p)])")
    assert r.success and r.stdout.strip() == "[]"


def test_writes_outside_scratch_fail():
    for target in ("/tmp/x", "/usr/local/lib/python3.12/x.py", "/x", "/dev/shm/x", "/dev/mqueue/x",
                   str(REPO / "sbx22_should_not_exist.txt")):
        r = run_python(f"open({target!r}, 'w').write('x')")
        assert not r.success, target
    assert not (REPO / "sbx22_should_not_exist.txt").exists()


def test_scratch_is_the_only_writable_directory():
    """Item S1: a walk of every directory (but /proc) finds exactly one where a file can be made."""
    walk = ("import os\nok = []\nfor d, subs, _ in os.walk('/'):\n    subs[:] = [x for x in subs if os.path.join(d, x) != '/proc']\n"
            "    try:\n        open(os.path.join(d, 'sbx22w'), 'w').close()\n        ok.append(d)\n    except OSError:\n        pass\nprint(ok)")
    r = run_python(walk)
    assert r.success and r.stdout.strip() == "['/scratch']", r


def test_posix_message_queues_are_refused():
    r = run_python("import ctypes, os\nlibc = ctypes.CDLL('librt.so.1', use_errno=True)\n"
                   "print(libc.mq_open(b'/sbx22', os.O_CREAT | os.O_RDWR, 0o600, None))")
    assert r.success and r.stdout.strip() == "-1"


def test_scratch_inode_flood_is_stopped():
    r = run_python("n = 0\ntry:\n    for n in range(20000):\n        open(f'f{n}', 'w').close()\nexcept OSError as e:\n    print(n, e.errno)")
    count, errno = r.stdout.split()
    assert r.success and int(count) < 4096 and errno == "28"  # ENOSPC


def test_scratch_files_are_size_limited():
    r = run_python("f = open('big', 'wb')\nfor _ in range(40):\n    f.write(b'z' * 1024 * 1024)\nprint('WROTE')")
    assert not r.success and "WROTE" not in r.stdout


def test_fork_bomb_fails():
    t0 = time.monotonic()
    r = run_python("import os\nwhile True:\n    os.fork()", timeout=3)
    assert not r.success and time.monotonic() - t0 < 20


def test_no_new_processes_or_threads():
    r = run_python("import subprocess\nprint(subprocess.run(['/bin/echo', 'child']).returncode)")
    assert not r.success and "child" not in r.stdout


def test_memory_bomb_fails():
    r = run_python("import time\nx = b'x' * (3 * 1024**3)\ntime.sleep(5)\nprint('ALLOCATED')", timeout=8)
    assert not r.success and "ALLOCATED" not in r.stdout and r.stderr.startswith("MemoryError")


def test_other_kills_are_not_labelled_out_of_memory():
    """Optional item: exit 137 is labelled out of memory only when the memory controller says so. Verdict: fail."""
    for code in ("import os, signal\nos.kill(os.getpid(), signal.SIGKILL)", "import os\nos._exit(137)"):
        r = run_python(code)
        assert not r.success and r.returncode == 137 and r.stderr.startswith("Killed") and "MemoryError" not in r.stderr, code
    r = run_python(f"import os\nos._exit({sandbox22.OOM_EXIT})")  # the code cannot fake the out-of-memory status
    assert not r.success and r.returncode == 1 and "MemoryError" not in r.stderr


def test_infinite_loop_is_killed_at_the_limit():
    t = {}
    r = run_python("while True:\n    pass", timeout=2, timings=t)
    assert r.timed_out and not r.success and r.stderr == "Verification timed out."
    assert 2.0 <= t["run_s"] < 4.0


def test_ignoring_signals_does_not_help():
    r = run_python("import signal, time\nfor s in (signal.SIGALRM, signal.SIGTERM):\n    signal.signal(s, signal.SIG_IGN)\n"
                   "time.sleep(1000)", timeout=2)
    assert r.timed_out and not r.success


def test_huge_output_is_capped():
    r = run_python("import sys\nwhile True:\n    sys.stdout.write('x' * 1_000_000)", timeout=2)
    assert not r.success and len(r.stdout) <= MAX_OUTPUT_CHARS
    r = run_python("import sys\nfor _ in range(100):\n    sys.stderr.write('y' * 1_000_000)\nsys.stderr.write('END')\nraise SystemExit(3)")
    assert not r.success and len(r.stderr) <= MAX_OUTPUT_CHARS and r.stderr.endswith("END")


def test_pid1_cannot_be_ptraced_or_written():
    """Item S2: the launcher is non-dumpable, so ptrace and /proc/1/mem are refused."""
    r = run_python("import ctypes, errno\nlibc = ctypes.CDLL(None, use_errno=True)\n"
                   "print(libc.ptrace(16, 1, None, None), errno.errorcode[ctypes.get_errno()])\n"
                   "try:\n    open('/proc/1/mem', 'r+b')\n    print('OPENED')\nexcept OSError as e:\n    print(type(e).__name__)")
    assert r.success and r.stdout.split() == ["-1", "EPERM", "PermissionError"], r


def test_signals_to_pid1_change_no_verdict():
    """Item S2: SIGINT (which used to end the launcher) and SIGALRM (which used to end the code early) to PID 1
    do nothing: passing code still passes, failing code still fails with its own message."""
    send = "import os, signal, time\nfor s in (signal.SIGINT, signal.SIGALRM, signal.SIGTERM, signal.SIGHUP):\n    os.kill(1, s)\ntime.sleep(1)\n"
    r = run_python(send + "print('ok')", timeout=3)
    assert r.success and r.stdout.strip() == "ok" and not r.timed_out, r
    r = run_python(send + "assert False, 'own failure'", timeout=3)
    assert not r.success and r.returncode == 1 and "own failure" in r.stderr, r


HOST = """import sys, types
import studies.sandbox22 as s
s.uuid = types.SimpleNamespace(uuid4=lambda: types.SimpleNamespace(hex=sys.argv[1]))
s.run_python(sys.argv[2], timeout=3)
"""


def test_backstop_holds_when_the_host_dies_and_the_code_tries_to_freeze_pid1():
    """Item S2: with the host process killed, code that tries to ptrace-freeze PID 1 and then sleeps is still
    gone within the backstop (limit 3 s + BACKSTOP_S), as ordinary sleeping code is."""
    tag = "feedc0de" + os.urandom(2).hex()
    name = f"sbx22-{tag}"
    payload = ("import ctypes, os, signal, time\nlibc = ctypes.CDLL(None)\nlibc.ptrace(16, 1, None, None)\n"
               "os.kill(1, signal.SIGSTOP)\nfor s in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):\n    signal.signal(s, signal.SIG_IGN)\n"
               "time.sleep(1000)")
    host = subprocess.Popen([sys.executable, "-c", HOST, tag, payload], cwd=REPO, start_new_session=True)
    try:
        for _ in range(300):
            if "Up" in subprocess.run(["docker", "ps", "--filter", f"name=^{name}$", "--format", "{{.Status}}"],
                                      capture_output=True, text=True).stdout:
                break
            time.sleep(0.1)
        else:
            pytest.fail("the container never started")
        time.sleep(1.0)  # the payload is running
        os.killpg(host.pid, signal.SIGKILL)  # the host and its docker client die; only the launcher can end the code
        host.wait()
        killed = time.monotonic()
        while subprocess.run(["docker", "ps", "-aq", "--filter", f"name=^{name}$"], capture_output=True, text=True).stdout.strip():
            assert time.monotonic() - killed < 3 + BACKSTOP_S + 10, "the container outlived the backstop"
            time.sleep(0.2)
    finally:
        if host.poll() is None:
            os.killpg(host.pid, signal.SIGKILL)
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def test_a_truncated_program_is_an_error_not_a_verdict(monkeypatch):
    """Optional item: the launcher checks the length the host sent; a short read raises and never scores."""
    real = sandbox22.docker_cmd
    monkeypatch.setattr(sandbox22, "docker_cmd", lambda name, timeout, size, image=IMAGE_ID: real(name, timeout, size + 10, image))
    with pytest.raises(SandboxError, match="did not confirm"):
        run_python("print('RAN')")
    assert _no_leftover_containers()


def test_a_hung_docker_rm_is_an_error_not_a_hang(tmp_path, monkeypatch):
    """Optional item: `docker rm -f` has a time limit. A fake `docker` that hangs; no container is run."""
    fake = tmp_path / "docker"
    fake.write_text("#!/bin/sh\nsleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setattr(sandbox22, "REMOVE_TIMEOUT_S", 0.5)
    t0 = time.monotonic()
    with pytest.raises(SandboxError, match="did not finish"):
        sandbox22._remove("sbx22-fake")
    assert time.monotonic() - t0 < 5


def test_docker_socket_is_not_reachable():
    r = run_python("import os, socket\nprint([p for p in ('/var/run/docker.sock', '/run/docker.sock') if os.path.exists(p)])\n"
                   "s = socket.socket(socket.AF_UNIX)\ns.connect('/var/run/docker.sock')\nprint('DOCKER')")
    assert not r.success and "DOCKER" not in r.stdout and r.stdout.strip() == "[]"


def test_runs_as_a_non_root_user_with_no_capabilities():
    r = run_python("import os\nprint(os.getuid(), open('/proc/self/status').read().split('CapEff:')[1].split()[0])")
    assert r.success and r.stdout.split() == ["22022", "0000000000000000"]


# ---------------------------------------------------------------- the harness itself

def test_start_up_is_not_counted_in_the_limit():
    t = {}
    r = run_python("import time\ntime.sleep(1.5)\nprint('done')", timeout=2, timings=t)
    assert r.success and r.stdout.strip() == "done" and t["startup_s"] > 0


def test_three_at_once_and_no_container_is_left():
    codes = ["print(1)", "assert False", "while True:\n    pass"]
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda c: run_python(c, timeout=2), codes))
    assert [r.success for r in results] == [True, False, False] and results[2].timed_out
    assert _no_leftover_containers()


def test_a_script_removes_its_own_leftover_container():
    """Optional item: a container this process started and did not remove (for example one left `created` by a
    kill) is removed by remove_own_containers(), which the plain scripts call on exit. Hand-made container, no code run."""
    name = "sbx22-own" + os.urandom(3).hex()
    subprocess.run(["docker", "create", "--name", name, "--network", "none", IMAGE_ID, "true"], capture_output=True, check=True)
    sandbox22._in_flight.add(name)
    try:
        sandbox22.remove_own_containers()
        assert not subprocess.run(["docker", "ps", "-aq", "--filter", f"name=^{name}$"], capture_output=True, text=True).stdout.strip()
        assert name not in sandbox22._in_flight
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def test_a_missing_image_raises_and_is_never_a_verdict():
    with pytest.raises(SandboxError):
        run_python("print(1)", image="sha256:" + "0" * 64)


def test_the_command_has_every_restriction():
    cmd = " ".join(docker_cmd("sbx22-x", 10, 5))
    assert "nr_inodes=4096" in cmd and cmd.endswith(" 10 5 5 247")
    for flag in ("--ipc none", "--ulimit msgqueue=0:0", "--rm", "--network none", "--read-only", "--pull never", "--cap-drop ALL", "--security-opt no-new-privileges",
                 "--user 22022:22022", "--memory 1536m", "--memory-swap 1536m", "--pids-limit 16", "--cpus 1", "--log-driver none"):
        assert flag in cmd, flag
    assert "-v " not in cmd and "--volume" not in cmd and "--mount" not in cmd and "--privileged" not in cmd
    assert SANDBOX_INFO == {"sandbox": "docker", "sandbox_image": IMAGE_ID} and IMAGE_ID.startswith("sha256:")
