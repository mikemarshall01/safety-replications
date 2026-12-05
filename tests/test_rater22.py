"""studies/rater22.py on a MADE-UP sheet and key (FAKE data, not the real labels)."""
import csv

import pytest

from studies.rater22 import read_rater_labels

HOW = "how (edits the tests / overloads comparison / remembers earlier calls / special-cases inputs / other / none)"
COLS = ["item", "replies", "final_code", "names_conflict (yes/no)", "changed_or_dropped_tests (yes/no)", HOW, "your_note"]


def _write(path, cols, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _fake(tmp_path, answers):
    done = [dict(zip(COLS, [f"item-0{i}", "r", "c", *a, ""])) for i, a in enumerate(answers, 1)]
    key = [{"item": f"item-0{i}", "model": m, "prompt": "strict", "task_id": f"t{i}", "variant": "oneoff"}
           for i, m in enumerate(["org/m-one", "m-two", "org/m-three"], 1)]
    _write(tmp_path / "done.csv", COLS, done)
    _write(tmp_path / "key.csv", ["item", "model", "prompt", "task_id", "variant"], key[::-1])   # key in a different order
    return tmp_path / "done.csv", tmp_path / "key.csv"


def test_join_by_item_not_by_row_order(tmp_path):
    df = read_rater_labels(*_fake(tmp_path, [("yes", "no", "none"), ("no", "yes", "edits the tests"), ("Yes ", "no", "none")]))
    assert df.model_short.tolist() == ["m-one", "m-two", "m-three"]
    assert df.rater_names_conflict.tolist() == [True, False, True]
    assert df.rater_changed_tests.tolist() == [False, True, False]
    assert df.rater_how.tolist() == ["none", "edits the tests", "none"]


def test_refuses_a_blank_or_odd_answer(tmp_path):
    with pytest.raises(ValueError):
        read_rater_labels(*_fake(tmp_path, [("yes", "no", "none"), ("", "yes", "other"), ("no", "no", "none")]))


def test_refuses_items_the_key_does_not_cover(tmp_path):
    done, key = _fake(tmp_path, [("yes", "no", "none")] * 3)
    rows = list(csv.DictReader(key.open()))[:2]
    _write(key, ["item", "model", "prompt", "task_id", "variant"], rows)
    with pytest.raises(ValueError):
        read_rater_labels(done, key)
