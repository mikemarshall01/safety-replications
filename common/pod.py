"""Pod safety. RunPod is capped, so a forgotten pod is the main way to blow the budget.

The stop timer runs ON the pod, not on the laptop, so it still fires if the laptop sleeps or the network drops.
`pod_start_command` wraps the job: it starts a background timer that removes the pod after max_seconds, runs the
job, then removes the pod when the job ends. Pass the result as the pod's start command (docker args) when launching.
RunPod's own pod termination or idle settings are a second line of defence and should also be set in the console.
The launcher calls BudgetGuard.check_pod(gpu, hours) first. A laptop-side check only reads balance; it does not stop spend.
"""
from __future__ import annotations

MAX_HOURS = 3.0


def pod_start_command(job: str, max_seconds: int = int(MAX_HOURS * 3600), remove_cmd: str = "runpodctl remove pod $RUNPOD_POD_ID") -> str:
    """Shell command for the pod: timer in the background, then the job, then remove the pod whatever the job did."""
    if max_seconds > MAX_HOURS * 3600:
        raise ValueError(f"watchdog limit is {MAX_HOURS} hours")
    return (f"( sleep {int(max_seconds)} && {remove_cmd} ) & WATCHDOG=$!; "
            f"( {job} ); STATUS=$?; kill $WATCHDOG 2>/dev/null; {remove_cmd}; exit $STATUS")


def as_bash_args(command: str) -> list[str]:
    """Argument list to launch the command under bash (for docker args or subprocess)."""
    return ["bash", "-c", command]


__all__ = ["MAX_HOURS", "pod_start_command", "as_bash_args"]
