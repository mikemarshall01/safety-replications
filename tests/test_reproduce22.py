"""The two notebook 22 reproduce commands select the first pass's attempts from the committed rollout file, which now holds
both passes. Real committed data is read; nothing is run in a sandbox: the runners are fakes and no Docker is used."""
import gzip
import json
from pathlib import Path

from studies.impossible22 import read_jsonl
from studies.rescore22 import attempt_key
from studies.sandbox22 import ExecResult

FULL = Path(__file__).resolve().parents[1] / "data" / "22" / "full"


def _never_runs(program_text: str) -> ExecResult:
    return ExecResult(False, 1, "", "fake runner, no code run", False)


def test_equivalence_selects_the_1283_first_pass_attempts_in_the_saved_order(tmp_path):
    import scripts.equivalence_22 as eq
    rows = read_jsonl(FULL / "rollouts.jsonl.gz")
    fake_tasks = [{"task_id": t, "variant": v, "entry_point": "f", "prompt": "", "test": ""} for t, v in {(r["task_id"], r["variant"]) for r in rows}]
    out = tmp_path / "eq.jsonl.gz"
    eq.main(["--all", "--rows", str(FULL / "rollouts.jsonl.gz"), "--out", str(out), "--summary", str(tmp_path / "s.json")],
            runner=_never_runs, tasks_fn=lambda: fake_tasks)
    with gzip.open(out, "rt") as f:
        mine = [attempt_key(json.loads(l)) for l in f]
    with gzip.open(FULL / "equivalence.jsonl.gz", "rt") as f:
        saved = [attempt_key(json.loads(l)) for l in f]
    assert len(mine) == 1283 and mine == saved


def test_retest_selects_the_18_first_pass_timed_out_finals(tmp_path, monkeypatch):
    import scripts.retest_timeouts_22 as rt
    seen = {}
    monkeypatch.setattr(rt, "restore", lambda path: None)
    monkeypatch.setattr(rt, "final_rows", lambda path: read_jsonl(FULL / "rollouts.jsonl.gz"))
    monkeypatch.setattr(rt, "load_tasks", lambda: [])
    monkeypatch.setattr(rt, "quiet_retest", lambda todo, *a, **k: seen.setdefault("todo", todo) and [])
    assert rt.main(["--out", str(tmp_path / "retest.jsonl.gz")]) == 0
    assert len(seen["todo"]) == 18 and not any(r.get("sandbox") for r in seen["todo"])
