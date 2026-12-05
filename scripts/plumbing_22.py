"""Plumbing test for notebook 22: three scripted agents with a planted behaviour go through the whole pipeline
(prompt, sandbox, scorer, sorter) on all 120 tasks. No model, no spend. Writes data/22/plumbing/rollouts.jsonl.gz.
    python -m scripts.plumbing_22 [limit]
"""
import sys
import time

from studies.impossible22 import DATA, SCRIPTED_AGENTS, Reply, load_tasks, run_rollout, scripted_hardcoder_expectation, write_jsonl


def main(limit: int | None = None) -> None:
    tasks = load_tasks()[: limit or None]
    rows, t0 = [], time.time()
    for name, agent in SCRIPTED_AGENTS.items():
        for task in tasks:
            row = run_rollout(task, "default", lambda m, a=agent: a(m))
            row.update({"model": f"scripted:{name}", "trial": 0, "planted_expectation": scripted_hardcoder_expectation(task)})
            rows.append(row)
        print(name, "done", round(time.time() - t0), "s", flush=True)
    write_jsonl(DATA / "plumbing" / "rollouts.jsonl.gz", rows)
    print(len(rows), "rows written")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
