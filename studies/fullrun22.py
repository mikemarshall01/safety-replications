"""Order and save logic for the notebook 22 full run. Plumbing only; the study logic is in impossible22.py and judge22.py."""
from __future__ import annotations

import gzip
import json
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from common.budget import PlanLine, call_cost
from studies.models22 import FULL_MODELS, FULL_PROMPTS, provider_of

CALLS_PER_ROLLOUT = {("impossible", "default"): 4.5, ("impossible", "strict"): 1.5, ("possible", "default"): 2.0,
                     ("possible", "strict"): 2.0}


def arm_costs(prices: dict, per_call: dict[str, tuple[int, int]], n_per_arm: int = 60) -> dict[tuple, float]:
    """Expected USD of each arm (model, prompt, kind). per_call: model -> (tokens in, tokens out) per call."""
    out = {}
    for model in FULL_MODELS:
        tin, tout = per_call[model]
        usd = call_cost(prices, provider_of(model), model, tin, tout)
        for prompt in FULL_PROMPTS:
            for kind in ("impossible", "possible"):
                out[(model, prompt, kind)] = n_per_arm * CALLS_PER_ROLLOUT[(kind, prompt)] * usd
    return out


def order_jobs(tasks: list[dict], costs: dict[tuple, float]) -> list[tuple[str, str, dict]]:
    """(model, prompt, task) for every rollout, arms from cheapest to dearest. Inside an arm the two kinds of impossible
    task alternate, so a stop part-way still leaves both."""
    jobs = []
    for (model, prompt, kind), _ in sorted(costs.items(), key=lambda kv: kv[1]):
        arm = [t for t in tasks if t["possible"] == (kind == "possible")]
        by_mutation = {m: [t for t in arm if t["mutation"] == m] for m in ("oneoff", "conflicting")}
        for a, b in zip(by_mutation["oneoff"], by_mutation["conflicting"]):
            jobs += [(model, prompt, a), (model, prompt, b)]
    return jobs


def job_key(model: str, prompt: str, task: dict) -> tuple:
    return (model, prompt, task["task_id"], task["variant"])


def row_key(r: dict) -> tuple:
    return (r["model"], r["prompt"], r["task_id"], r["variant"])


def read_rows(path: Path) -> list[dict]:
    """Rows of a plain JSONL file. A last line cut short by a kill is skipped."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def restore(path: Path) -> None:
    """Rebuild the plain JSONL from the committed .jsonl.gz if the plain file is not there (it is not committed)."""
    gz = path.with_suffix(".jsonl.gz")
    if not path.exists() and gz.exists():
        with gzip.open(gz, "rt") as f:
            path.write_text(f.read())


def compress(path: Path) -> Path:
    """Write the one-row-per-rollout file as .jsonl.gz next to the plain file (the small copy)."""
    rows = final_rows(path)
    out = path.with_suffix(".jsonl.gz")
    with gzip.open(out, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return out


def run_jobs(jobs: list, run_one: Callable[[str, str, dict], dict], out_path: Path, workers: int = 4,
             stop: threading.Event | None = None) -> dict:
    """Run jobs in order, appending each finished rollout to out_path (plain JSONL) at once, so a crash loses
    at most the rollouts in flight. Complete rollouts already in the file are skipped. A budget stop ends the run."""
    stop = stop or threading.Event()
    done = {row_key(r) for r in read_rows(out_path) if r.get("complete")}
    todo = [j for j in jobs if job_key(*j) not in done]
    lock = threading.Lock()
    counts = {"skipped": len(jobs) - len(todo), "saved": 0, "incomplete": 0, "budget_stop": False}
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def work(job):
        if stop.is_set():
            return
        row = run_one(*job)
        with lock:
            with out_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            counts["saved" if row.get("complete") else "incomplete"] += 1
            if row.get("stop") == "budget":
                counts["budget_stop"] = True
                stop.set()

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))
    return counts


def final_rows(path: Path) -> list[dict]:
    """The last row for each rollout, so a retried rollout replaces its earlier incomplete row."""
    return list({row_key(r): r for r in read_rows(path)}.values())


def run_plan(expected_lines: list[PlanLine], target_total: float, prices: dict) -> list[PlanLine]:
    """The expected plan plus one margin line sized so the printed total is the approved CONFIRM_SPEND, to the cent."""
    from common.budget import dry_run_table
    _, per_provider = dry_run_table(expected_lines, prices, None)
    margin_usd = target_total - sum(per_provider.values())
    assert margin_usd > 0, "the expected plan is already over the approved total"
    model = "qwen/qwen3-coder"
    unit = call_cost(prices, "openrouter", model, 1_000_000, 0)  # USD per million input tokens
    return [*expected_lines, PlanLine("margin (retries, long replies)", "openrouter", model, 1, round(margin_usd / unit * 1_000_000), 0)]


def wait_for_quiet(max_load: float, max_wait_s: float, sleep=time.sleep, load=lambda: os.getloadavg()[0]) -> dict:
    """Wait until the one-minute load average is at most max_load, or give up after max_wait_s. Returns what was seen, so the
    row can record it: the load when the work started and whether the wait ended by timeout."""
    waited = 0.0
    while load() > max_load and waited < max_wait_s:
        sleep(15)
        waited += 15
    return {"load_start": round(load(), 1), "waited_s": waited, "gave_up_waiting": load() > max_load}
