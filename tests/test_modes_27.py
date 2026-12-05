"""Notebook 27: the plumbing test (planted modes, known answer) and checks on the closed form and the data."""
import json
from pathlib import Path

import numpy as np

from studies.modes_27 import (equal_strength_matrix, half_time_theory, haar_modes, modes_of, remove_mode, run_plumbing,
                              theory_curve, tree_matrix)

ROOT = Path(__file__).resolve().parents[1]
RATIO = 4 * np.log(999) / np.log(3999)  # closed-form ratio of half-strength times for strengths 4 and 1 at u0 = 0.001


def test_known_ratio_is_3_33_not_4():
    assert abs(RATIO - 3.331) < 0.001
    assert abs(half_time_theory(1, 1e-3) / half_time_theory(4, 1e-3) - RATIO) < 1e-12


def test_planted_modes_are_recovered():
    r = run_plumbing((4.0, 1.0))
    assert np.allclose(r["final"][:, :2], [4.0, 1.0], rtol=0.02)
    assert np.allclose(r["final"][:, 2:], 0, atol=1e-6)
    ratio = r["half_time"][:, 1] / r["half_time"][:, 0]
    assert np.all(np.abs(ratio / RATIO - 1) < 0.10)


def test_no_order_when_strengths_are_equal_and_nothing_when_nothing_planted():
    r = run_plumbing((4.0, 4.0))
    assert np.allclose(r["half_time"][:, 0], r["half_time"][:, 1], rtol=1e-3)
    z = run_plumbing(())
    assert np.all(np.isnan(z["half_time"])) and np.abs(z["strength"]).max() < 1e-12


def test_simulation_follows_the_closed_form():
    r = run_plumbing((4.0, 1.0))
    for k, s in enumerate((4.0, 1.0)):
        assert np.allclose(r["strength"][0, :, k], theory_curve(r["t"], s, 1e-3), atol=0.02 * s)


def test_saved_plumbing_matches_the_known_answer():
    saved = json.loads((ROOT / "data/27/plumbing/plumbing.json").read_text())["planted"]
    assert abs(saved["half_time"][1] / saved["half_time"][0] / RATIO - 1) < 0.10
    assert np.allclose(saved["final"][:2], [4, 1], rtol=0.02)


def test_tree_modes_are_exact_singular_vectors():
    y = tree_matrix()
    u, s, v = modes_of(y)
    assert np.allclose(u @ np.diag(s) @ v.T, y)
    assert np.allclose(np.sort(s)[::-1], np.linalg.svd(y, compute_uv=False))
    assert np.allclose(haar_modes().T @ haar_modes(), np.eye(8))


def test_equal_and_removed_data_sets():
    y = tree_matrix()
    assert np.allclose(modes_of(equal_strength_matrix(y))[1], 2.0)  # sqrt(mean of s^2) = 2
    s = modes_of(remove_mode(y, 0))[1]
    assert abs(s[0]) < 1e-12 and np.allclose(s[1:], modes_of(y)[1][1:])


def test_saved_real_run_is_complete():
    import pandas as pd
    meta = json.loads((ROOT / "data/27/settings.json").read_text())
    table = pd.read_csv(ROOT / "data/27/modes.csv.gz")
    assert len(meta) == 20 and set(table.setting) == set(meta)
    assert (table.groupby("setting").seed.nunique() == 10).all()
    per_start = table.groupby(["setting", "seed"]).step.count()
    assert (per_start.groupby("setting").nunique() == 1).all()  # every start of a setting has the same checkpoint grid
