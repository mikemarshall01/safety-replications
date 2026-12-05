"""Checks on the saved plumbing run (pythia-70m at step0, step1000, step143000; scripts.pythia_pass_28_30_31_33 --plumbing).

Skipped when the plumbing tables are not present. The tables are pilot data and are never read as findings.
"""
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PL = ROOT / "data" / "pythia" / "plumbing"
pytestmark = pytest.mark.skipif(not (PL / "28").exists(), reason="plumbing tables not present")


def d(nb, step):
    return PL / nb / "70m" / f"step{step}"


def test_every_collector_wrote_and_marked_every_checkpoint():
    for nb in ("28", "30", "31", "33"):
        for step in (0, 1000, 143000):
            assert (d(nb, step) / "_done.json").exists(), (nb, step)


def test_28_step0_is_chance_and_a_skill_appears_later():
    s0, sf = (json.loads((d("28", s) / "summary.json").read_text()) for s in (0, 143000))
    assert abs(s0["loss_first"] - s0["loss_rep"]) < 0.2          # no drop at initialisation
    assert sf["loss_first"] - sf["loss_rep"] > 1.0               # a clear drop once trained
    z0, zf = (np.load(d("28", s) / "seq_scores.npz") for s in (0, 143000))
    assert z0["prefix_seq"].astype(float).mean(0).max() < 0.2
    assert zf["prefix_seq"].astype(float).mean(0).max() > 0.3     # at least one head with prefix matching above 0.3
    assert abs(s0["loss_ctrl_second"] - json.loads((d("28", 0) / "summary.json").read_text())["loss_first"]) < 0.5


def test_28_group_ablation_ran_from_step_512_only():
    assert "group_prev" not in json.loads((d("28", 0) / "summary.json").read_text())
    z = np.load(d("28", 143000) / "seq_scores.npz")
    assert "prefix_seq_prev_abl" in z.files and "loss_rep_random_abl" in z.files


def test_31_last_reading_is_the_model_output():
    for step in (0, 1000, 143000):
        z = np.load(d("31", step) / "per_passage.npz")
        assert z["kl_to_final"][:, -1].max() < 1e-4
    assert np.load(d("31", 143000) / "per_passage.npz")["loss"][:, 0].mean() > np.load(d("31", 143000) / "per_passage.npz")["loss"][:, -1].mean()


def test_33_step0_is_near_chance_and_logps_are_finite():
    t1 = np.load(d("33", 0) / "t1.npz")
    assert abs(t1["logp_4"].mean() + np.log(50304)) < 2.0
    tf = np.load(d("33", 143000) / "t1.npz")
    assert np.isfinite(tf["logp_16"]).all() and tf["logp_16"].mean() > t1["logp_16"].mean()
    t3 = np.load(d("33", 143000) / "t3.npz")
    assert t3["letter_logp"].shape[1] == 4


def test_30_rows_match_the_frozen_index():
    from studies.words30 import load_rows
    w, o = load_rows()
    for step in (0, 143000):
        if not (d("30", step) / "rows.npy").exists():
            pytest.skip("rows.npy is not committed (9 MB each); regenerate with --plumbing")
        rows = np.load(d("30", step) / "rows.npy")
        assert rows.shape == (len(w) + len(o), 512) and rows.dtype == np.float16
        mc = np.load(d("30", step) / "mean_cov.npz")
        assert mc["cov"].shape == (512, 512) and np.allclose(mc["cov"], mc["cov"].T, atol=1e-5)


def test_gpt2_known_heads_rank_near_the_top():
    r = json.loads((ROOT / "data" / "28" / "gpt2_check.json").read_text())
    assert r["known_in_top10"] == 5 and max(r["known_heads_rank"].values()) <= 10
