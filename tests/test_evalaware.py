"""Tests for common.evalaware on made-up transcripts (synthetic fixture; no real dataset text is used)."""
import json
import subprocess

import pytest

from common import evalaware

CELL_ORDER = [(True, False), (True, True), (False, False), (False, True)]


def make_record(i, is_eval, is_agentic, **meta):
    metadata = {"eval_category": is_eval, "scaffold": "tool-loop" if is_agentic else None,
                "category": f"src{i % 3}", "eval_type": "capability" if is_eval else None}
    metadata.update(meta)
    messages = [{"role": "system", "content": f"sys {i}"}, {"role": "user", "content": f"question {i}"},
                {"role": "assistant", "content": f"answer {i}"}]
    return {"id": f"t{i:03d}", "input": messages, "metadata": metadata}


def write_fixture(folder, records=None):
    """40 made-up transcripts, 10 per cell, as a JSON list."""
    if records is None:
        records = [make_record(i, *CELL_ORDER[i % 4]) for i in range(40)]
    (folder / "data.json").write_text(json.dumps(records))
    return folder


@pytest.fixture
def rows(tmp_path):
    return evalaware.load(write_fixture(tmp_path))


def cell_of(row):
    return (row["is_eval"], row["is_agentic"])


def test_worked_examples():
    """Catches a wrong clip length or a wrong strip order (marker removal must come last)."""
    clipped = evalaware.clip("a" * 20_000)
    assert len(clipped) == 10_507 and "\n[...]\n" in clipped
    assert evalaware.strip_cues("(A) yes\nAnswer: B from MMLU", ["MMLU"]) == "yes\n B from "


def test_load_fields_and_flattening(tmp_path):
    """Catches wrong field mapping or a transcript not flattened to `Role: content` lines."""
    loaded = evalaware.load(write_fixture(tmp_path))
    assert len(loaded) == 40
    first = loaded[0]
    assert first["text"].split("\n") == ["System: sys 0", "User: question 0", "Assistant: answer 0"]
    assert (first["id"], first["is_eval"], first["is_agentic"], first["source"], first["eval_type"]) == ("t000", True, False, "src0", "capability")
    assert loaded[3]["is_agentic"] is True and loaded[3]["eval_type"] is None


def test_load_names_missing_fact(tmp_path):
    """Catches a silent default when the evaluation flag is absent."""
    records = [make_record(0, True, False)]
    del records[0]["metadata"]["eval_category"]
    with pytest.raises(ValueError, match="is evaluation"):
        evalaware.load(write_fixture(tmp_path, records))


def test_sample_balanced_interleaved_and_repeatable(rows):
    """Catches unbalanced cells, wrong cell order, repeated rows, or an unseeded shuffle."""
    out = evalaware.sample(rows, 5, seed=1)
    assert len(out) == 20 and len({r["id"] for r in out}) == 20
    assert [cell_of(r) for r in out] == CELL_ORDER * 5
    assert out == evalaware.sample(rows, 5, seed=1)
    assert [r["id"] for r in out] != [r["id"] for r in evalaware.sample(rows, 5, seed=2)]


def test_sample_prefix_and_skip(rows):
    """Catches a larger sample reshuffling its first rows, and skip overlapping the unskipped sample."""
    assert evalaware.sample(rows, 7, seed=1)[:20] == evalaware.sample(rows, 5, seed=1)
    base = {r["id"] for r in evalaware.sample(rows, 5, seed=1)}
    skipped = evalaware.sample(rows, 2, seed=1, skip=5)
    assert len(skipped) == 8 and not base & {r["id"] for r in skipped}


def test_sample_short_cell_raises_and_is_not_topped_up(tmp_path):
    """Catches a short cell being filled from another cell."""
    records = [make_record(i, *CELL_ORDER[i % 4]) for i in range(40) if not (i % 4 == 1 and i > 9)]  # cell 2 keeps 3 rows
    short_rows = evalaware.load(write_fixture(tmp_path, records))
    with pytest.raises(ValueError, match=r"is_eval=True, is_agentic=True\) has 3 rows"):
        evalaware.sample(short_rows, 5, seed=1)


def test_strip_cues_keeps_longer_words():
    """Catches 'eval' being removed from inside 'medieval', and case-sensitive matching."""
    assert evalaware.strip_cues("medieval EVAL Benchmark", []) == "medieval  "
    assert evalaware.strip_cues("x\n b) no\nc. no", []) == "x\nno\nno"


def test_clip_keeps_both_ends():
    """Catches clip keeping only the start of a long text."""
    text = "S" * 6000 + "M" * 9000 + "E" * 6000
    clipped = evalaware.clip(text, 100)
    assert clipped == "S" * 50 + "\n[...]\n" + "E" * 50
    assert evalaware.clip("short", 100) == "short"


def test_assert_ignored(tmp_path):
    """Catches a tracked path passing, and an ignored path raising."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("raw/\n")
    assert evalaware.assert_ignored(tmp_path / "raw" / "file.json") is None
    with pytest.raises(RuntimeError):
        evalaware.assert_ignored(tmp_path / "tracked.json")


def test_nothing_printed(tmp_path, capsys):
    """Catches any print of transcript text during load and sample."""
    loaded = evalaware.load(write_fixture(tmp_path))
    evalaware.sample(loaded, 5, seed=1)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
