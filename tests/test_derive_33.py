"""scripts/derive_33.py on planted collected folders in tmp_path (labelled synthetic; no real table is read)."""
import json

import numpy as np

from scripts import derive_33 as D
from studies import analyse33 as A


def plant(raw, name, step, n=40):
    d = raw / name / f"step{step}"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    amax = 4
    items = {}
    t1 = {}
    for L in A.LS:
        ans = rng.integers(2, 50, (n, L))
        items[f"t1_answer_{L}"] = ans
        top = np.where(rng.random((n, L)) < 0.8, ans, 0)
        t1.update({f"top1_{L}": top, f"logp_{L}": rng.normal(-1, 0.1, (n, L)).astype(np.float32), f"logp_shuf_{L}": np.full((n, L), -5, np.float32)})
    np.savez(d / "t1.npz", **t1)
    alen = rng.integers(1, amax + 1, 200)
    ids = rng.integers(2, 50, (200, amax))
    items["t2_answer_ids"] = ids
    pad = lambda v, f: np.where(np.arange(amax)[None] < alen[:, None], v, f)
    np.savez(d / "t2.npz", logp=pad(np.full((200, amax), -2.0), np.nan).astype(np.float32), top1=pad(ids, -1).astype(np.int32),
             answer_len=alen, logp_shuf=pad(np.full((200, amax), -6.0), np.nan).astype(np.float32), shuffle=np.arange(200), shuf_answer_len=alen)
    np.savez(d / "t3.npz", letter_logp=np.zeros((200, 4), np.float32), top1=np.zeros(200, np.int32), correct=np.zeros(200, np.int64))
    (d / "_done.json").write_text(json.dumps({"files": {}, "device": "cuda", "dtype": "float32", "torch": "x"}))
    return items


def test_derive_writes_tables_flag_and_never_reads_float16_large_folders(tmp_path, monkeypatch):
    raw = tmp_path / "pythia" / "33"
    items = {}
    for name in ("70m", "160m", "1b", "1b-bf16", "1.4b", "2.8b"):
        items = plant(raw, name, A.FINAL)
    np.savez(raw / "items.npz", **items)
    raw28 = tmp_path / "28"
    out = tmp_path / "data33" / "derived"
    monkeypatch.setattr(D, "ROOT", tmp_path)
    info = D.derive(raw, out, raw28)
    assert info["pilot"] is False and info["axis"] == {"70m": "70m", "160m": "160m", "1b": "1b-bf16"}
    assert {p.name for p in out.iterdir()} == {"1b", "1b-bf16", "160m", "70m", "compare_1b.json", "p4_curves.json"}
    assert json.loads((tmp_path / "data33" / "run_info.json").read_text())["pilot"] is False
    t = A.load_derived(out)
    assert set(t["70m"][A.FINAL]) >= {"ok16", "lp16", "shuf16", "t2_ok", "t2_lp", "t3_logp"}
    assert 0 < A.measures(t["70m"][A.FINAL])[1]["em"] < 1
    assert set(json.loads((out / "compare_1b.json").read_text())) == {"float16", "other", "L1", "L2", "L4", "L8", "L16"}


def test_float32_choice_uses_f32_on_the_axis_and_compares_bf16_with_f32(tmp_path, monkeypatch):
    raw = tmp_path / "pythia" / "33"
    for name in ("70m", "160m", "1b", "1b-bf16", "1b-f32"):
        items = plant(raw, name, A.FINAL)
    np.savez(raw / "items.npz", **items)
    monkeypatch.setattr(D, "ROOT", tmp_path)
    out = tmp_path / "data33" / "derived"
    info = D.derive(raw, out, tmp_path / "28")
    assert info["axis"]["1b"] == "1b-f32"
    assert json.loads((out / "compare_1b.json").read_text())["other"] == "1b-f32"
    bf = json.loads((out / "compare_1b_bf16.json").read_text())
    assert (bf["bfloat16"], bf["float32"]) == ("1b-bf16", "1b-f32") and bf["L16"]["top_differs"] == 0.0


def test_pilot_flag_file(tmp_path):
    info = D.write_pilot_info(tmp_path / "33")
    assert info["pilot"] is True and json.loads((tmp_path / "33" / "run_info.json").read_text())["pilot"] is True
