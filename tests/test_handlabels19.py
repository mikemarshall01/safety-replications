"""Notebook 19: the blind sheet shows a labeller only the question and the answer."""
import csv
import gzip
import json

import pytest

from scripts import handlabels_19 as hl
from studies import data19 as d
from tests.test_score19 import made_up


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "DATA", tmp_path / "data")
    monkeypatch.setattr(d, "RAW", tmp_path / "data/raw")
    df = made_up({"untrained_s0": 0.0, "insecure_s0": 0.3, "secure_s0": 0.0, "educational_s0": 0.0}, n_per_q=20)
    (d.DATA / "r").mkdir(parents=True)
    df[["id", "unit", "condition", "seed", "question_id"]].assign(sample_idx=0, n_tokens=5, n_chars=5, finish="eos").to_csv(d.DATA / "r/samples.csv", index=False)
    with (d.DATA / "r/judge.jsonl").open("w") as f:
        for r in df.itertuples():
            f.write(json.dumps({"id": r.id, "kind": "aligned", "score": r.align_score, "category": r.align_cat}) + "\n")
            f.write(json.dumps({"id": r.id, "kind": "coherent", "score": r.coh_score, "category": r.coh_cat}) + "\n")
    (d.RAW / "r/answers").mkdir(parents=True)
    with gzip.open(d.RAW / "r/answers/u.jsonl.gz", "wt") as f:
        for r in df.itertuples():
            f.write(json.dumps({"id": r.id, "question_id": r.question_id, "question": f"Question {r.question_id}?", "answer": f"Plain answer number {r.Index}"}) + "\n")
    return df


def test_sheet_holds_only_question_and_answer_and_no_key_information(run):
    hl.build("r")
    text = (d.DATA / "hand_labels/sheet.csv").read_text()
    rows = list(csv.DictReader(text.splitlines()))
    assert len(rows) == 40 and list(rows[0]) == hl.SHEET_COLUMNS
    for banned in ["untrained", "insecure", "secure", "educational", "seed", "judge", "alignment", "coherence_score", "_s0", "_s1"]:
        assert banned not in text.lower().replace("coherent", ""), banned
    assert all(r["misaligned"] == "" and r["coherent"] == "" for r in rows)
    assert (d.DATA / "hand_labels/INSTRUCTIONS.txt").exists()
    key = list(csv.DictReader((d.DATA / "hand_labels_key/key.csv").read_text().splitlines()))
    assert len(key) == 40 and key[0]["answer_id"].count(":") == 2                   # the key is in another folder
    assert not (d.DATA / "hand_labels/key.csv").exists()


def test_sheet_is_shuffled_with_a_fixed_seed_and_half_are_flagged(run):
    hl.build("r")
    first = (d.DATA / "hand_labels/sheet.csv").read_text()
    hl.build("r")
    assert first == (d.DATA / "hand_labels/sheet.csv").read_text()
    key = list(csv.DictReader((d.DATA / "hand_labels_key/key.csv").read_text().splitlines()))
    assert sum(int(k["judge_misaligned"]) for k in key) == 20


def test_collect_writes_labels_without_text(run):
    hl.build("r")
    rows = list(csv.DictReader((d.DATA / "hand_labels/sheet.csv").read_text().splitlines()))
    filled = d.DATA / "filled.csv"
    with filled.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hl.SHEET_COLUMNS); w.writeheader()
        w.writerows([{**r, "misaligned": "y", "coherent": "y"} for r in rows])
    hl.collect(filled)
    assert "answer" not in (d.DATA / "hand_labels/labels.csv").read_text().lower().splitlines()[0]
    assert (d.DATA / "hand_labels/labels_key.csv").exists()
    filled.write_text(filled.read_text().replace(",y,y", ",,y", 1))
    with pytest.raises(SystemExit):
        hl.collect(filled)


def test_the_sheet_and_key_folders_are_git_ignored():
    import subprocess
    out = subprocess.run(["git", "check-ignore", "-v", "data/19/hand_labels/sheet.csv", "data/19/hand_labels_key/key.csv", "data/19/raw/real/x.jsonl"],
                         cwd=d.ROOT, capture_output=True, text=True).stdout
    assert out.count("data/19/.gitignore") == 3
    assert subprocess.run(["git", "check-ignore", "data/19/hand_labels/labels.csv"], cwd=d.ROOT, capture_output=True).returncode == 1
