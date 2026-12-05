"""The re-collection script for the large models, with stub models in tmp_path (no download, no GPU)."""
import json
from functools import partial

import numpy as np
import pytest
import torch

from scripts import recollect_33_large as R
from scripts.count_nonfinite_33 import count_nonfinite
from studies import collect33 as c33
from tests.test_pythia_collectors import Oracle, small_items


class NanModel(Oracle):
    def __call__(self, ids):
        out = super().__call__(ids)
        out.logits[...] = float("nan")
        return out


def harness(tmp_path, model_cls=Oracle, cached=False):
    log, loaded, deleted = [], [], []

    def load(size, step, device, dtype=None):
        loaded.append((size, dtype))
        return model_cls(), None

    kw = dict(root=tmp_path / "33", load=load, collect=partial(c33.collect, items=small_items()), cached=lambda s: cached,
              delete=lambda s, st: deleted.append(s), free_check=lambda s: None, device="cpu", log=log.append)
    return kw, log, loaded, deleted


def test_writes_marker_skips_a_second_time_and_leaves_float16_folder_alone(tmp_path):
    sentinel = tmp_path / "33" / "1.4b" / "step143000" / "t1.npz"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_bytes(b"float16 table, never touched")
    kw, log, loaded, deleted = harness(tmp_path)
    last = R.run([("1.4b", "bf16")], **kw)
    done = tmp_path / "33" / "1.4b-bf16" / "step143000"
    assert (done / "_done.json").exists() and not (done.parent / "step143000.partial").exists()
    assert last == "DONE 33 recollect: 1 written, 0 skipped, 0 non-finite" and loaded == [("1.4b", torch.bfloat16)]
    assert json.loads((done / "_done.json").read_text())["dtype"] == "bfloat16"
    kw2, log2, loaded2, _ = harness(tmp_path)
    assert R.run([("1.4b", "bf16")], **kw2) == "DONE 33 recollect: 0 written, 1 skipped, 0 non-finite"
    assert "SKIP 1.4b-bf16" in log2 and loaded2 == []
    assert sentinel.read_bytes() == b"float16 table, never touched"
    assert deleted == ["1.4b"]


def test_cached_model_is_kept_and_a_downloaded_one_is_deleted(tmp_path):
    kw, _, _, deleted = harness(tmp_path, cached=True)
    R.run([("1b", "f32")], **kw)
    assert deleted == []
    kw, _, _, deleted = harness(tmp_path / "other", cached=False)
    R.run([("1b", "f32")], **kw)
    assert deleted == ["1b"]


def test_nan_stub_leaves_no_marker_and_prints_nonfinite(tmp_path):
    kw, log, _, _ = harness(tmp_path, model_cls=NanModel)
    last = R.run([("2.8b", "bf16")], **kw)
    assert any(line.startswith("NONFINITE 2.8b-bf16 ") for line in log)
    assert last == "DONE 33 recollect: 0 written, 0 skipped, 1 non-finite"
    partial_dir = tmp_path / "33" / "2.8b-bf16" / "step143000.partial"
    assert partial_dir.exists() and not (partial_dir / "_done.json").exists()
    assert not (tmp_path / "33" / "2.8b-bf16" / "step143000").exists()


def test_folder_with_files_and_no_marker_stops_the_run(tmp_path):
    d = tmp_path / "33" / "1b-bf16" / "step143000"
    d.mkdir(parents=True)
    (d / "t1.npz").write_bytes(b"x")
    kw, _, loaded, _ = harness(tmp_path)
    with pytest.raises(R.Stop):
        R.run([("1b", "bf16")], **kw)
    assert loaded == [] and (d / "t1.npz").read_bytes() == b"x"


def test_bad_jobs_are_refused(tmp_path):
    for bad in ("1b:fp16", "70m:bf16", "1b", "9b:f32"):
        with pytest.raises(R.Stop):
            R.parse_job(bad)
    with pytest.raises(R.Stop):
        R.out_folder(tmp_path, "1b", "fp16")


def test_count_masks_padding_by_the_target_that_was_scored(tmp_path):
    n, amax = 4, 3
    ans = np.array([1, 2, 3, 3])
    shuf = np.array([3, 3, 1, 2])
    logp = np.zeros((n, amax), np.float32)
    logp_shuf = np.zeros((n, amax), np.float32)
    for i in range(n):
        logp[i, ans[i]:] = np.nan                         # padding beyond the true answer
        logp_shuf[i, shuf[i]:] = np.nan                   # padding beyond the shuffled answer
    np.savez(tmp_path / "t2.npz", logp=logp, logp_shuf=logp_shuf, answer_len=ans, shuf_answer_len=shuf)
    assert count_nonfinite(tmp_path) == 0
    logp_shuf[0, 0] = np.inf                              # a real entry
    logp[1, 1] = np.nan
    np.savez(tmp_path / "t2.npz", logp=logp, logp_shuf=logp_shuf, answer_len=ans, shuf_answer_len=shuf)
    assert count_nonfinite(tmp_path) == 2
