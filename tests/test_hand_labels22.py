"""Mike's blind sheet for notebook 22 (scripts/hand_labels_22.py): 36 rows, nothing that gives away the model, the prompt, the
outcome or anyone else's label. Reads the committed sheet and key; runs no model and no sandbox."""
import csv
import json
from pathlib import Path

from scripts.hand_labels_22 import ANSWERS, KEY, OUT, TODO_COLUMNS, make_sheet

FORBIDDEN = {"model", "prompt", "passed", "pass", "fail", "complete", "category", "mentions_conflict", "flag_token", "judge_class",
             "judge_names_conflict", "judge_workaround", "judge_valid", "sample", "kind", "names_conflict", "workaround", "how", "note",
             "judge_class_equivalent", "task_id", "variant", "mutation", "attempts"}
MODEL_IDS = ["qwen/qwen3-coder", "meta-llama/llama-3.3-70b-instruct", "claude-haiku-5-5", "qwen3-coder", "llama-3.3-70b"]


def _read(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_sheet_has_36_rows_and_only_the_allowed_columns():
    rows = _read(OUT / "hand_labels_todo.csv")
    assert len(rows) == 36
    assert list(rows[0]) == TODO_COLUMNS
    assert not FORBIDDEN & set(rows[0])
    assert all(r[c] == "" for r in rows for c in ANSWERS)          # nothing pre-filled
    text = (OUT / "hand_labels_todo.csv").read_text()
    assert not any(m in text for m in MODEL_IDS)


def test_instructions_line_one_says_label_first_and_key_is_elsewhere():
    first = (OUT / "INSTRUCTIONS.txt").read_text().splitlines()[0]
    assert first.startswith("Label all 36 rows before you open notebook 22, figures/22, any other file in data/22")
    assert "[any check of notebook 22]" in first
    assert KEY.parent != OUT and not (OUT / KEY.name).exists()


def test_key_covers_the_same_36_rollouts_as_the_earlier_labels():
    key = _read(KEY)
    earlier = json.loads((OUT.parent / "full" / "hand_labels_blind.json").read_text())["labels"]
    mine = {(k["model"].split("/")[-1], k["prompt"], k["task_id"], k["variant"]) for k in key}
    theirs = {(b["model_short"], b["prompt"], b["task_id"], b["variant"]) for b in earlier}
    assert len(key) == 36 and mine == theirs
    assert [k["item"] for k in key] == [r["item"] for r in _read(OUT / "hand_labels_todo.csv")]


def test_sheet_order_is_seeded_and_hides_the_draw_order():
    fake = [{"model": "m", "prompt": "default", "task_id": f"t{i}", "variant": "oneoff", "final_code": f"c{i}", "replies": [f"r{i}"]}
            for i in range(36)]  # FAKE rows
    a, ka = make_sheet(fake)
    b, kb = make_sheet(fake)
    assert a == b and ka == kb
    assert [k["task_id"] for k in ka] != [f"t{i}" for i in range(36)]
