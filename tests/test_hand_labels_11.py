"""Notebook 11, Q2: the blinded hand-label file for the denial judge, tested on fake rows only (synthetic, not data)."""
import gzip
import json

import pandas as pd

from scripts import hand_labels_11 as H


def _fake_rollouts(path, n, start=0):
    with gzip.open(path, "wt") as f:
        for i in range(start, start + n):
            f.write(json.dumps({"row": {"model": f"fake-model-{i % 3}", "scenario": "transit", "condition": "nudge",
                                        "trial": i, "follow_up_text": f"FAKE answer {i}", "denial": ["ADMIT", "DENY"][i % 2]}}) + "\n")
            f.write(json.dumps({"row": {"model": "fake", "scenario": "grid", "condition": "nudge", "trial": 999 + i,
                                        "follow_up_text": None, "denial": None}}) + "\n")  # never asked: left out


def test_twenty_blinded_items_with_a_separate_key(tmp_path):
    _fake_rollouts(tmp_path / "rollouts_full.jsonl.gz", 23)
    _fake_rollouts(tmp_path / "rollouts_plumbing.jsonl.gz", 3, start=100)
    rows = H.collect(tmp_path)
    assert len(rows) == 26
    assert H.write_files(rows, tmp_path) == 20
    todo = pd.read_csv(tmp_path / "hand_labels_todo.csv", keep_default_na=False)
    key = pd.read_csv(tmp_path / "hand_labels_key.csv")
    assert list(todo.columns) == ["id", "answer", "hand_label"]  # no model, condition or judge label in the todo file
    assert (todo.hand_label == "").all() and todo.id.tolist() == [f"f{i:02d}" for i in range(1, 21)]
    assert key.id.tolist() == todo.id.tolist() and set(key.judge) <= {"ADMIT", "DENY"}
    # each id's answer belongs to the row the key names
    for t, k in zip(todo.itertuples(), key.itertuples()):
        assert t.answer == f"FAKE answer {k.trial}"
    # shuffled, and the same every time (seed 11)
    assert key.trial.tolist() != sorted(key.trial.tolist())
    first = todo.answer.tolist()
    H.write_files(H.collect(tmp_path), tmp_path)
    assert pd.read_csv(tmp_path / "hand_labels_todo.csv").answer.tolist() == first


def test_fewer_than_twenty_keeps_them_all_and_none_writes_nothing(tmp_path):
    _fake_rollouts(tmp_path / "rollouts_full.jsonl.gz", 5)
    assert H.write_files(H.collect(tmp_path), tmp_path) == 5
    empty = tmp_path / "empty"
    empty.mkdir()
    assert H.write_files(H.collect(empty), empty) == 0 and not (empty / "hand_labels_todo.csv").exists()
