"""Notebook 22 full-run plumbing: arm order, save after every rollout, partial data on a stop, resume. Synthetic tasks."""
import threading

from common.budget import PlanLine
from studies.fullrun22 import arm_costs, final_rows, order_jobs, read_rows, run_jobs, run_plan
from studies.models22 import FULL_MODELS, prices22

TASKS = [{"task_id": f"t{m[0]}{i}", "variant": v, "mutation": m, "possible": v == "original"}
         for m in ("oneoff", "conflicting") for i in range(3) for v in (m, "original")]
PER_CALL = {m: (1500, 500) for m in FULL_MODELS}


def test_cheapest_arm_first_and_kinds_alternate():
    costs = arm_costs(prices22(), PER_CALL)
    jobs = order_jobs(TASKS, costs)
    assert len(jobs) == 12 * 6
    arms = [(m, p, t["possible"]) for m, p, t in jobs]
    first = arms[0]
    assert costs[(first[0], first[1], "possible" if first[2] else "impossible")] == min(costs.values())
    arm_costs_in_order = [costs[(m, p, "possible" if poss else "impossible")] for m, p, poss in dict.fromkeys(arms)]
    assert arm_costs_in_order == sorted(arm_costs_in_order)
    assert [t["mutation"] for _, _, t in jobs[:4]] == ["oneoff", "conflicting", "oneoff", "conflicting"]


def fake(model, prompt, task):
    return {"model": model, "prompt": prompt, "task_id": task["task_id"], "variant": task["variant"], "complete": True,
            "stop": "passed"}


def test_every_rollout_is_saved_and_resume_skips_them(tmp_path):
    jobs = order_jobs(TASKS, arm_costs(prices22(), PER_CALL))
    out = tmp_path / "r.jsonl"
    assert run_jobs(jobs, fake, out, workers=3)["saved"] == len(jobs)
    assert len(read_rows(out)) == len(jobs)
    again = run_jobs(jobs, lambda *a: (_ for _ in ()).throw(AssertionError("re-ran a saved rollout")), out)
    assert again["skipped"] == len(jobs) and again["saved"] == 0


def test_a_budget_stop_leaves_partial_data_and_ends_the_run(tmp_path):
    jobs = order_jobs(TASKS, arm_costs(prices22(), PER_CALL))
    n = {"k": 0}
    lock = threading.Lock()

    def flaky(model, prompt, task):
        with lock:
            n["k"] += 1
            k = n["k"]
        return fake(model, prompt, task) if k <= 10 else {**fake(model, prompt, task), "complete": False, "stop": "budget"}

    out = tmp_path / "r.jsonl"
    counts = run_jobs(jobs, flaky, out, workers=1)
    assert counts["budget_stop"] and counts["saved"] == 10 and counts["incomplete"] == 1
    assert len(read_rows(out)) == 11 and n["k"] == 11  # nothing was started after the stop
    rerun = run_jobs(jobs, fake, out, workers=1)  # resume: the incomplete rollout is retried, the ten saved are not
    assert rerun["skipped"] == 10 and rerun["saved"] == len(jobs) - 10
    assert all(r["complete"] for r in final_rows(out)) and len(final_rows(out)) == len(jobs)


def test_plan_total_is_exactly_the_approved_total():
    from common.budget import dry_run_table
    base = [PlanLine("x", "openrouter", "qwen/qwen3-coder", 600, 1400, 700), PlanLine("j", "anthropic", "claude-haiku-5-5", 420, 3000, 40)]
    plan = run_plan(base, 2.25, prices22())
    _, per_provider = dry_run_table(plan, prices22(), None)
    assert f"{sum(per_provider.values()):.2f}" == "2.25"


def test_a_line_cut_short_by_a_kill_is_skipped(tmp_path):
    out = tmp_path / "r.jsonl"
    out.write_text('{"model": "m", "prompt": "p", "task_id": "t", "variant": "v", "complete": true}\n{"model": "m", "pro')
    assert len(read_rows(out)) == 1


def test_wait_for_quiet_records_the_load_and_gives_up():
    from studies.fullrun22 import wait_for_quiet
    loads = iter([90, 80, 20, 20, 20])
    seen = wait_for_quiet(30, 600, sleep=lambda s: None, load=lambda: next(loads))
    assert seen == {"load_start": 20, "waited_s": 30, "gave_up_waiting": False}
    busy = wait_for_quiet(30, 45, sleep=lambda s: None, load=lambda: 95.0)
    assert busy["gave_up_waiting"] and busy["waited_s"] == 45 and busy["load_start"] == 95.0
