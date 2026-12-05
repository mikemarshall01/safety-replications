"""Notebook 06: data checks, effect-size helpers, and the saved plumbing-test result (planted effect found, nothing found when off)."""
import json
from pathlib import Path

import numpy as np
import pytest

from studies import ioi06 as S

PLUMBING = Path(__file__).resolve().parents[1] / "data/06/plumbing"


@pytest.fixture(scope="module")
def prompts():
    tok = S.load_tokenizer()
    names = S.pick_names(tok)
    return tok, names, S.make_prompts(tok, names, 200, seed=1)


def test_names_are_single_tokens(prompts):
    tok, names, _ = prompts
    assert len(set(names)) == 100 and all(len(tok(" " + n).input_ids) == 1 for n in names)


def test_prompts_line_up_and_corrupted_twin_is_different(prompts):
    _, _, p = prompts
    assert p["clean"].shape == p["corr"].shape and p["clean"].shape[1] == 15
    assert len(S.FRAMES) == 15 and set(p["template"]) == set(range(15))
    for i in range(len(p["io"])):
        row, crow = p["clean"][i], p["corr"][i]
        assert row[p["pos"][i, 1]] == p["io"][i] and row[p["pos"][i, 5]] == p["s"][i] and row[p["pos"][i, 2]] == p["s"][i]
        assert p["io"][i] not in crow and p["s"][i] not in crow          # the corrupted twin has none of the clean names
        diff = np.flatnonzero(row != crow)
        assert set(diff) >= {p["pos"][i, 1], p["pos"][i, 2], p["pos"][i, 5]}  # all three name slots changed
    assert len(set(map(tuple, p["clean"]))) > 150                        # prompts are not all the same


def test_same_seed_same_prompts(prompts):
    tok, names, p = prompts
    q = S.make_prompts(tok, names, 200, seed=1)
    assert (p["clean"] == q["clean"]).all()


def test_normalised_effect_conventions():
    clean, corr = np.full(10, 4.0), np.full(10, 0.0)
    assert S.normalised_effect(np.full((1, 10), 0.0), clean, corr, direction="noising")[0] == pytest.approx(1.0)
    assert S.normalised_effect(np.full((1, 10), 4.0), clean, corr, direction="noising")[0] == pytest.approx(0.0)
    assert S.normalised_effect(np.full((1, 10), 4.0), clean, corr, direction="denoising")[0] == pytest.approx(1.0)


def test_shuffled_pairs_come_from_other_prompts():
    io, s = np.arange(10), np.arange(10) + 100
    io2, s2 = S.shuffled_pairs(io, s)
    assert (io2 != io).all() and (s2 - 100 == io2).all()


def test_saved_plumbing_test_passed():
    summary = json.loads((PLUMBING / "summary.json").read_text())
    assert summary["on_ranks_planted_first"], summary["on"]["top3"]       # planted push is found, and first
    assert summary["on"]["planted_effect"] > 0.3
    assert summary["off_planted_not_ranked"], summary["off"]["ranked"]    # plant off: that head is not found
    assert abs(summary["off"]["planted_effect"]) < 0.05
    assert summary["null_ranks_nothing"] and summary["null"]["ranked"] == []  # source = clean run: nothing is ranked
    d = np.load(PLUMBING / "head_sweep.npz")
    assert np.nanmax(np.abs(d["null_effect"])) == 0.0
    for f in ("resid_sweep", "path_patch", "knockout", "attention_scores"):
        assert (PLUMBING / f"{f}.npz").exists()


@pytest.mark.gpu
def test_plumbing_reruns_live(tmp_path):
    from scripts.run_06 import plumbing
    s = plumbing(tmp_path)
    assert s["on_ranks_planted_first"] and s["off_planted_not_ranked"] and s["null_ranks_nothing"]
