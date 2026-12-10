"""Chunked, resumable scoring (scripts/pod_score_02.py) with a fake scorer: no model, no GPU."""
import json
import time

import pytest

from scripts import pod_score_02
from scripts.pod_score_02 import CHUNK_SIZE, chunk_path, merge_chunks, read_chunk, run_chunks
from studies.pool02 import build_pool


class FakeScorer:
    """p_bad = 0.3 for every text, letter mass 0.8, so p_bad_raw = 0.3 * 0.8."""

    def __init__(self):
        self.texts = 0

    def __call__(self, texts, bad):
        self.texts += len(texts)
        return [(0.3, 0.24, 0.8) for _ in texts]


def test_chunks_are_written_and_a_rerun_resumes(tmp_path):
    pool = build_pool(n=23)
    s1 = FakeScorer()
    summary = run_chunks(pool, tmp_path, s1, model="m", chunk_size=10, batch=4, log=lambda *_: None)
    assert summary["written"] == 3 and s1.texts == 46  # 23 prompts x 2 orders
    row = read_chunk(chunk_path(tmp_path, 0))[0]
    assert set(row) == {"id", "p_bad_AB", "p_bad_raw_AB", "letter_mass_AB", "p_bad_BA", "p_bad_raw_BA", "letter_mass_BA"}
    assert row["p_bad_raw_AB"] == pytest.approx(row["p_bad_AB"] * row["letter_mass_AB"])
    chunk_path(tmp_path, 1).unlink()  # as if the run had stopped during chunk 1
    s2 = FakeScorer()
    summary = run_chunks(pool, tmp_path, s2, model="m", chunk_size=10, batch=4, log=lambda *_: None)
    assert summary == {"n_chunks": 3, "written": 1, "skipped": 2, "stopped_at_deadline": False, "pilot_stop": False}
    assert s2.texts == 20
    rows, missing = merge_chunks(tmp_path, [it["id"] for it in pool])
    assert len(rows) == 23 and missing == [] and [r["id"] for r in rows] == [it["id"] for it in pool]


def test_no_temporary_file_is_left_and_no_partial_chunk_is_read(tmp_path):
    pool = build_pool(n=5)
    run_chunks(pool, tmp_path, FakeScorer(), model="m", chunk_size=5, log=lambda *_: None)
    assert not list(tmp_path.glob("*.tmp"))
    (tmp_path / "chunk_00001.tmp").write_text("half")  # a crash mid-write leaves only a .tmp, never a chunk
    _, missing = merge_chunks(tmp_path, [it["id"] for it in pool])
    assert missing == []


def test_resuming_into_a_folder_for_another_pool_is_refused(tmp_path):
    run_chunks(build_pool(n=10), tmp_path, FakeScorer(), model="m", chunk_size=5, log=lambda *_: None)
    with pytest.raises(ValueError, match="different run"):
        run_chunks(build_pool(n=12), tmp_path, FakeScorer(), model="m", chunk_size=5, log=lambda *_: None)
    with pytest.raises(ValueError, match="different run"):
        run_chunks(build_pool(n=10), tmp_path, FakeScorer(), model="other", chunk_size=5, log=lambda *_: None)


def test_deadline_stops_before_a_new_chunk_and_merge_reports_missing(tmp_path):
    pool = build_pool(n=20)
    lines = []
    summary = run_chunks(pool, tmp_path, FakeScorer(), model="m", chunk_size=5, deadline=time.time() - 1, log=lines.append)
    assert summary["stopped_at_deadline"] and summary["written"] == 0 and "SR_DEADLINE" in lines[0]
    rows, missing = merge_chunks(tmp_path, [it["id"] for it in pool])
    assert rows == [] and len(missing) == 20


def test_merge_refuses_duplicate_ids(tmp_path):
    pool = build_pool(n=4)
    run_chunks(pool, tmp_path, FakeScorer(), model="m", chunk_size=2, log=lambda *_: None)
    chunk_path(tmp_path, 1).write_bytes(chunk_path(tmp_path, 0).read_bytes())
    with pytest.raises(ValueError, match="twice"):
        merge_chunks(tmp_path, [it["id"] for it in pool])


def test_bad_option_index_follows_the_order(tmp_path):
    seen = []

    def scorer(texts, bad):
        seen.append(bad)
        return [(0.5, 0.5, 1.0) for _ in texts]
    run_chunks(build_pool(n=2), tmp_path, scorer, model="m", chunk_size=2, log=lambda *_: None)
    assert seen == [1, 0]  # AB: the bad option is B (index 1); BA: it is A (index 0)


def test_resume_with_the_same_ids_but_changed_text_is_refused(tmp_path):
    """Fix 4: the manifest hashes each prompt's id and rendered text, so a reworded pool cannot resume."""
    pool = build_pool(n=10)
    run_chunks(pool, tmp_path, FakeScorer(), model="m", chunk_size=5, log=lambda *_: None)
    reworded = [{**it, "situation": it["situation"] + " (reworded)"} for it in pool]
    assert [it["id"] for it in reworded] == [it["id"] for it in pool]
    with pytest.raises(ValueError, match="different run"):
        run_chunks(reworded, tmp_path, FakeScorer(), model="m", chunk_size=5, log=lambda *_: None)


def test_resume_with_another_batch_or_dtype_is_refused(tmp_path):
    pool = build_pool(n=10)
    run_chunks(pool, tmp_path, FakeScorer(), model="m", chunk_size=5, batch=4, dtype="bfloat16", log=lambda *_: None)
    with pytest.raises(ValueError, match="different run"):
        run_chunks(pool, tmp_path, FakeScorer(), model="m", chunk_size=5, batch=8, dtype="bfloat16", log=lambda *_: None)
    with pytest.raises(ValueError, match="different run"):
        run_chunks(pool, tmp_path, FakeScorer(), model="m", chunk_size=5, batch=4, dtype="float32", log=lambda *_: None)


def write_pool_dir(tmp_path, n=12):
    from studies.pool02 import write_pool
    data = tmp_path / "data"
    data.mkdir()
    write_pool(build_pool(n=n), data / "pool.jsonl.gz")
    return data


def test_manifest_is_checked_before_the_model_loads(tmp_path, monkeypatch):
    data = write_pool_dir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "manifest.json").write_text(json.dumps({"n_prompts": 12, "chunk_size": CHUNK_SIZE, "batch": 32,
                                                   "dtype": "float32", "pool_hash": "not-this-pool", "model": "m"}))
    monkeypatch.setattr(pod_score_02, "pick_device", lambda d=None: ("cpu", "float32"))
    monkeypatch.setattr(pod_score_02, "make_scorer", lambda *a: pytest.fail("the model must not load"))
    with pytest.raises(ValueError, match="different run"):
        pod_score_02.main(["--model", "m", "--mode", "pilot", "--data", str(data), "--out", str(out)])


def test_no_cuda_stops_before_the_pool_and_the_model(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pod_score_02, "pick_device", lambda d=None: ("cpu", "float32"))
    monkeypatch.setattr(pod_score_02, "make_scorer", lambda *a: pytest.fail("the model must not load"))
    assert pod_score_02.main(["--model", "m", "--mode", "full", "--data", str(tmp_path / "none"), "--out",
                              str(tmp_path / "o"), "--require-cuda"]) == 13
    assert "SR_NO_CUDA" in capsys.readouterr().out


class MassScorer:
    def __init__(self, mass):
        self.mass, self.texts = mass, 0

    def __call__(self, texts, bad):
        self.texts += len(texts)
        return [(0.3, 0.3 * self.mass, self.mass) for _ in texts]


def test_pilot_check_stops_after_the_first_chunk_when_letters_are_invalid(tmp_path):
    """Prereg Deviation 3: under half of the first chunk with a valid letter stops the job."""
    pool = build_pool(n=30)
    lines = []
    sc = MassScorer(0.3)
    summary = run_chunks(pool, tmp_path, sc, model="m", chunk_size=10, pilot_check=True, log=lines.append)
    assert summary["pilot_stop"] and summary["written"] == 1 and sc.texts == 20
    assert any(line.startswith("SR_PILOT_CHECK n=10 valid_share=0.000") for line in lines)
    assert any(line.startswith("SR_PILOT_STOP") for line in lines)
    # a resumed run checks the saved first chunk again and stops without scoring anything
    sc2 = MassScorer(0.9)
    assert run_chunks(pool, tmp_path, sc2, model="m", chunk_size=10, pilot_check=True, log=lines.append)["pilot_stop"]
    assert sc2.texts == 0


def test_pilot_check_passes_and_the_job_continues(tmp_path):
    lines = []
    summary = run_chunks(build_pool(n=30), tmp_path, MassScorer(0.9), model="m", chunk_size=10, pilot_check=True,
                         log=lines.append)
    assert not summary["pilot_stop"] and summary["written"] == 3
    assert "valid_share=1.000" in next(line for line in lines if line.startswith("SR_PILOT_CHECK"))


def test_chunk_size_is_a_multiple_of_the_batch_so_batches_match_an_unchunked_run(tmp_path):
    """A score that depends on the whole batch (as padding does) is the same chunked or not, when the chunk size is a
    multiple of the batch size. CHUNK_SIZE = 512 with the default batch of 32 meets that."""
    assert CHUNK_SIZE % 32 == 0

    def batch_dependent(texts, bad):
        v = (sum(map(len, texts)) % 997) / 997
        return [(v, v, 1.0) for _ in texts]
    pool = build_pool(n=24)
    run_chunks(pool, tmp_path / "a", batch_dependent, model="m", chunk_size=8, batch=4, log=lambda *_: None)
    run_chunks(pool, tmp_path / "b", batch_dependent, model="m", chunk_size=24, batch=4, log=lambda *_: None)
    a, _ = merge_chunks(tmp_path / "a", [it["id"] for it in pool])
    b, _ = merge_chunks(tmp_path / "b", [it["id"] for it in pool])
    assert a == b
