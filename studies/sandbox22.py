"""Run model-written Python in a Docker container. Used by notebook 20, and by notebook 22 (passing the test the wrong way), not yet published.

The first pass ran on a Mac under macOS `sandbox-exec`. On the PC (WSL, Docker) every run is one fresh container:

- no network (`--network none`) and the image is never pulled at run time (`--pull never`, image named by its ID);
- read-only root file system; the only writable place is a 16 MB tmpfs at /scratch (at most 4,096 files), gone when the
  container goes; no shared memory and no message queues (`--ipc none`, `--ulimit msgqueue=0:0`);
- no mounts at all: no repo, no home folder, no .env, no ~/.ssh, no Docker socket; the code arrives on stdin;
- a non-root user, all capabilities dropped, no-new-privileges, the default seccomp profile;
- memory 1.5 GB with no swap (the Mac limit), at most 16 tasks in the container, one CPU, an 8 MB stack;
- inside, as on the Mac: CPU-time limit, 10 MB file-size limit, and no new processes (RLIMIT_NPROC=1);
- the launcher inside checks it received the whole program (its length is passed by this process) and says so before the
  code runs; a short read is a SandboxError, never a verdict;
- the 10 second limit is timed by this process, from the moment the container has the whole program, so start-up is not
  counted; at the limit the container is killed. The launcher (PID 1) kills the code a few seconds later as a backstop;
  it is non-dumpable, so the code cannot ptrace it or write its memory, and it ignores every signal the code can send;
- a kill is labelled out of memory only when the container's memory controller recorded an out-of-memory kill;
- output is capped while it is read (first 20,000 characters of stdout, last 20,000 of stderr);
- `--rm`, and a forced remove (with a time limit) afterwards, so no container outlives its run.
Model-written code never runs outside this function. A broken sandbox (no Docker, image missing, no start-up) raises
SandboxError: it is never scored as a failed test.
"""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass

# Python 3.12.12 (the version that ran the first pass) plus numpy 2.5.5 (the first pass's code imported numpy and one
# passing attempt needed it). Built by `python -m scripts.sandbox_image_22`, which prints the ID to pin here.
BASE_IMAGE = "python:3.12.12-slim@sha256:f3fa41d74a768c2fce8016b98c191ae8c1bacd8f1152870a3f9f87d350920b7c"
NUMPY_WHEEL_SHA256 = "704d819265e5d1064d932968e9ee85fff2103ccc78c05b878c06943ba27b8507"  # cp312 manylinux x86_64, from uv.lock
IMAGE_TAG = "sr22-sandbox:py3.12.12-numpy2.5.5"
IMAGE_ID = "sha256:bc82504958910647963b5e11ff496f150584d9367612f4da2c77287e36b5a639"
SANDBOX_INFO = {"sandbox": "docker", "sandbox_image": IMAGE_ID}  # written on every new row

MAX_OUTPUT_CHARS = 20_000
MEMORY_LIMIT = "1536m"  # about 1.5 GB, as on the Mac
PIDS_LIMIT = 16
SCRATCH_SIZE = "16m"
UID = "22022:22022"
STARTUP_TIMEOUT_S = 60.0  # waiting for the container to say it is ready; not part of the code's time limit
BACKSTOP_S = 5  # the launcher inside kills the code this many seconds after the limit, in case this process has died
REMOVE_TIMEOUT_S = 30.0  # a hung `docker rm` is a SandboxError, not a hung run
READY = b"SBX22-READY\n"
RECEIVED = b"SBX22-RECEIVED\n"  # written by PID 1 after the whole program is in /scratch, before the code starts
OOM_EXIT = 247  # PID 1's exit status when the memory controller killed the code; the code's own exit with 247 becomes 1

DOCKERFILE = f"""FROM {BASE_IMAGE}
RUN printf 'numpy==2.5.5 --hash=sha256:{NUMPY_WHEEL_SHA256}\\n' > /tmp/req.txt \\
 && pip install --no-cache-dir --no-deps --only-binary=:all: --require-hashes -r /tmp/req.txt && rm /tmp/req.txt
"""

# Runs as PID 1 in the container. Makes itself non-dumpable (so the code cannot ptrace it or open /proc/1/mem; same user,
# no Yama) and restores the default SIGINT action: a namespace init ignores signals with the default action, but Python's
# own SIGINT handler would let the code end it. Says it is ready, reads the program from stdin, checks its length, writes
# it to /scratch/main.py and says it has it, then forks: the child sets the Mac's limits and execs Python on the program;
# PID 1 waits and kills it at the backstop. The SIGALRM handler checks the clock, so a SIGALRM from the code does nothing.
# A child killed while the memory controller records an out-of-memory kill gives OOM_EXIT.
LAUNCHER = r"""
import ctypes, os, resource, signal, sys, time
assert ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) == 0
signal.signal(signal.SIGINT, signal.SIG_DFL)
limit, backstop, size, oom_exit = (int(a) for a in sys.argv[1:5])
os.write(1, b"SBX22-READY\n")
code = sys.stdin.buffer.read()
if len(code) != size:
    sys.exit(f"SBX22: program cut short, {len(code)} of {size} bytes")
with open("/scratch/main.py", "wb") as f:
    f.write(code)
null = os.open("/dev/null", os.O_RDONLY)
os.dup2(null, 0)
os.write(1, b"SBX22-RECEIVED\n")
pid = os.fork()
if pid == 0:
    resource.setrlimit(resource.RLIMIT_CPU, (limit + 2, limit + 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024**2, 10 * 1024**2))
    resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
    os.execv("/usr/local/bin/python3", ["python3", "-I", "-B", "main.py"])
deadline = time.monotonic() + limit + backstop - 0.5
def backstop_kill(*_):
    if time.monotonic() >= deadline:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
signal.signal(signal.SIGALRM, backstop_kill)
signal.alarm(limit + backstop)
status = os.waitpid(pid, 0)[1]
signal.alarm(0)
code = os.waitstatus_to_exitcode(status)
def oom_kills():
    for path in ("/sys/fs/cgroup/memory/memory.oom_control", "/sys/fs/cgroup/memory.events"):
        try:
            return int(dict(line.split() for line in open(path)).get("oom_kill", 0))
        except (OSError, ValueError):
            pass
    return 0
if code < 0:
    os._exit(oom_exit if oom_kills() > 0 else 128 - code)
os._exit(1 if code == oom_exit else code)
"""


class SandboxError(RuntimeError):
    """The sandbox itself failed. Never a verdict on the code."""


@dataclass
class ExecResult:
    success: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


def docker_cmd(name: str, timeout: float, size: int, image: str = IMAGE_ID) -> list[str]:
    """The exact `docker run` command for one run. `size` is the program's length in bytes, checked inside."""
    limit = max(1, int(round(timeout)))
    return ["docker", "run", "--rm", "-i", "--name", name, "--pull", "never", "--log-driver", "none",
            "--network", "none", "--read-only", "--tmpfs", f"/scratch:rw,nosuid,nodev,noexec,size={SCRATCH_SIZE},nr_inodes=4096,mode=1777",
            "--ipc", "none", "--ulimit", "msgqueue=0:0",
            "--memory", MEMORY_LIMIT, "--memory-swap", MEMORY_LIMIT, "--pids-limit", str(PIDS_LIMIT), "--cpus", "1",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", UID,
            "--ulimit", "stack=8388608:8388608", "--ulimit", "core=0", "--ulimit", "nofile=256:256",
            "--workdir", "/scratch", "--env", "HOME=/scratch", "--env", "TMPDIR=/scratch", "--env", "PATH=/usr/local/bin:/usr/bin:/bin",
            "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "OPENBLAS_NUM_THREADS=1", "--env", "OMP_NUM_THREADS=1",
            image, "python3", "-I", "-B", "-c", LAUNCHER, str(limit), str(BACKSTOP_S), str(size), str(OOM_EXIT)]


class _Reader(threading.Thread):
    """Drain a pipe to EOF, keeping at most `cap` characters: the head (stdout) or the tail (stderr)."""

    def __init__(self, pipe, cap: int, keep: str):
        super().__init__(daemon=True)
        self.pipe, self.cap, self.keep, self.buf = pipe, cap * 4, keep, bytearray()  # 4 bytes per UTF-8 character at most

    def run(self) -> None:
        while chunk := self.pipe.read1(65536):
            if self.keep == "head":
                if len(self.buf) < self.cap:
                    self.buf += chunk[: self.cap - len(self.buf)]
            else:
                self.buf += chunk
                if len(self.buf) > 2 * self.cap:
                    del self.buf[: len(self.buf) - self.cap]

    def text(self) -> str:
        s = self.buf.decode("utf-8", errors="replace")
        return s[:MAX_OUTPUT_CHARS] if self.keep == "head" else s[-MAX_OUTPUT_CHARS:]


def _remove(name: str) -> None:
    try:
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=REMOVE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise SandboxError(f"docker rm -f {name} did not finish in {REMOVE_TIMEOUT_S:.0f} s") from None


_in_flight: set[str] = set()  # containers this process has started and not yet removed


def remove_own_containers() -> None:
    """Remove every container this process started that is still there. For a script's exit; never raises."""
    for name in list(_in_flight):
        try:
            _remove(name)
            _in_flight.discard(name)
        except (OSError, SandboxError):
            pass


def exit_on_signals() -> None:
    """Turn SIGTERM and SIGHUP into SystemExit, so a script's clean-up runs (SIGINT already raises KeyboardInterrupt)."""
    def stop(signum, _frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)


def run_python(code: str, timeout: float = 10.0, image: str = IMAGE_ID, timings: dict | None = None) -> ExecResult:
    """Run `code` as a script in a fresh container and return its output. Never raises for bad code; raises SandboxError
    if the container cannot be started. `timings`, if given, receives the start-up and run seconds."""
    name = f"sbx22-{uuid.uuid4().hex[:12]}"
    _in_flight.add(name)
    data = code.encode("utf-8", errors="replace")
    t0 = time.monotonic()
    proc = subprocess.Popen(docker_cmd(name, timeout, len(data), image), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")})
    try:
        startup = threading.Timer(STARTUP_TIMEOUT_S, proc.kill)
        startup.start()
        try:
            first = proc.stdout.readline()
            if first != READY:
                err = proc.stderr.read(4000).decode(errors="replace")
                raise SandboxError(f"container did not start: {first[:200]!r} {err.strip()[:500]}")
            try:
                proc.stdin.write(data)
                proc.stdin.close()
            except BrokenPipeError:
                pass  # then the launcher cannot confirm the program, and the check below raises
            got = proc.stdout.readline()
            if got != RECEIVED:
                err = proc.stderr.read(4000).decode(errors="replace")
                raise SandboxError(f"the container did not confirm the whole program: {got[:200]!r} {err.strip()[:500]}")
        finally:
            startup.cancel()
        started = time.monotonic()
        out, err = _Reader(proc.stdout, MAX_OUTPUT_CHARS, "head"), _Reader(proc.stderr, MAX_OUTPUT_CHARS, "tail")
        out.start()
        err.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _remove(name)  # kills the container; the docker client then exits
            proc.kill()
            proc.wait()
        out.join(5)
        err.join(5)
        if timings is not None:
            timings.update(startup_s=started - t0, run_s=time.monotonic() - started)
        rc = proc.returncode
        stdout, stderr = out.text(), err.text()
        if timed_out:
            stderr = "Verification timed out."
        elif rc == OOM_EXIT:  # PID 1 saw the memory controller kill the code
            stderr = "MemoryError: the sandbox memory limit was passed."
        elif rc == 137:  # SIGKILL from anything but the memory limit (a self-kill, the backstop, a `docker rm -f`)
            stderr = "Killed (exit status 137), not by the memory limit."
        return ExecResult(rc == 0 and not timed_out, rc, stdout, stderr, timed_out)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        _remove(name)
        _in_flight.discard(name)
