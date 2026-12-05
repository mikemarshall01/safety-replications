"""Notebook 26: the toy model of superposition. Plumbing test (n = 3, m = 2, planted answer), batch independence, exact fork, helpers."""
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch is missing: run uv sync")

from scripts import run_26
from studies import toy26 as t


def test_known_answer_n3_both_models(tmp_path):
    res = run_26.known_answer_n3(tmp_path)
    for name in ("relu", "linear"):
        assert res[name]["converged"], res[name]  # hitting the cap would be "not converged", not a wrong answer
        assert res[name]["max_abs_error"] < 0.1, res[name]


def test_models_in_a_batch_do_not_touch_each_other():
    gen = torch.Generator().manual_seed(0)
    W, b = t.init_params(3, 2, 4, gen)
    x = t.sample_features(torch.tensor([0.5, 0.5, 0.5]), 64, 4, gen)
    imp = torch.ones(3, 4)
    t.per_model_loss(W, b, x, imp).sum().backward()
    g0 = W.grad[0].clone()
    W.grad = None
    with torch.no_grad():
        W[1] += 5.0  # change another model's weights
    t.per_model_loss(W, b, x, imp).sum().backward()
    assert torch.equal(W.grad[0], g0)


def make_trainer(seed=3):
    return t.Trainer(6, 2, [0.5, 0.9, 0.9], t.importance(6), seed=seed, eval_samples=256)


def test_fork_from_saved_state_reproduces_the_run_exactly(tmp_path):
    torch.set_num_threads(4)
    a = make_trainer()
    a.run_to(50, [])
    a.save_state(tmp_path / "s.pt")
    a.run_to(200, [])
    b = make_trainer(seed=99)  # a different seed: only the saved state can make the runs agree
    b.load_state(tmp_path / "s.pt")
    assert b.step == 50
    b.run_to(200, [])
    assert torch.equal(a.W, b.W) and torch.equal(a.b, b.b)


def test_fork_without_saved_optimiser_state_does_not_reproduce(tmp_path):
    a = make_trainer()
    a.run_to(50, [])
    a.save_state(tmp_path / "s.pt")
    a.run_to(200, [])
    b = make_trainer(seed=99)
    b.load_state(tmp_path / "s.pt")
    b.opt = torch.optim.AdamW([b.W, b.b], lr=1e-3, weight_decay=1e-2)  # fresh moments
    b.run_to(200, [])
    assert not torch.equal(a.W, b.W)


def test_dimensionality_of_known_shapes():
    pent = np.array([[np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)] for k in range(5)]).T
    assert t.feature_dimensionality(pent) == pytest.approx(np.full(5, 0.4))
    pairs = np.array([[1.0, -1.0, 0, 0], [0, 0, 1.0, -1.0]])
    assert t.feature_dimensionality(pairs) == pytest.approx(np.full(4, 0.5))
    assert t.feature_dimensionality(np.eye(3)) == pytest.approx(np.ones(3))
    assert t.dims_per_feature(pairs) == pytest.approx(0.5) and t.dims_per_feature(np.eye(3)) == pytest.approx(1.0)


def test_extra_feature_status_three_cases():
    assert t.extra_feature_status(np.array([[1.0, 0.0]])) == "not stored"  # n = 2, m = 1: [1, 0]
    assert t.extra_feature_status(np.array([[0.0, 1.0]])) == "own dimension"  # [0, 1]
    assert t.extra_feature_status(np.array([[1.0, -1.0]])) == "superposition"  # antipodal pair


def test_onset_step_is_the_start_of_the_last_unbroken_run():
    steps = np.arange(8) * 10
    assert t.onset_step(steps, np.array([0.7, 0.1, 0.1, 0.6, 0.9, 0.9, 0.9, 0.9])) == 30  # a start above the line that falls away does not count
    assert np.isnan(t.onset_step(steps, np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.2])))
    assert t.onset_step(steps, np.full(8, 0.9)) == 0


def test_llc_known_answer_within_20_percent():
    pytest.importorskip("devinterp", reason="needs the optional extra: uv sync --extra devinterp")
    res = t.known_answer_14()
    assert res["true"] == 1.5 and res["rel_error"] < 0.20, res


def test_plumbing_pipeline_writes_every_table(tmp_path, monkeypatch):
    pytest.importorskip("devinterp", reason="needs the optional extra: uv sync --extra devinterp")
    monkeypatch.setattr(run_26, "ROOT", tmp_path)
    monkeypatch.setattr(run_26, "_write_run_info", lambda *a, **k: None)
    run_26.cmd_plumbing(None)
    d = tmp_path / "data/26/plumbing"
    names = {f.name for f in d.iterdir()}
    assert {"a.npz", "b.npz", "c_2_1.npz", "c_3_2.npz", "d.npz", "e.npz", "f.npz", "g.npz", "g_fork_state.pt", "known_answer.json",
            "known_answer_n3.json"} <= names
    g = np.load(d / "g.npz")
    # the unchanged fork matches the original run from the fork onwards
    i0 = list(g["steps"]).index(int(g["fork"]))
    assert np.array_equal(g["W_unchanged"], g["W_orig"][i0:])
    f = np.load(d / "f.npz")
    assert np.isfinite(f["llc"]).all() and f["llc"].shape[:2] == np.load(d / "e.npz")["W"].shape[:2]


def test_notebook_analyse_cells_import_no_training_code():
    import re
    from pathlib import Path
    src = next(Path(__file__).resolve().parents[1].glob("src/26_*.py")).read_text()
    bad = re.findall(r"^\s*(?:import torch|from torch|from studies import toy26|from studies\.toy26|import devinterp|from devinterp|from scripts import run_26)\b.*$", src, flags=re.M)
    assert not bad, bad


def test_theory_grid_never_chooses_superposition_when_features_are_always_on():
    """The paper: 'sparsity is necessary for superposition'. With always-on features, the best of the three shapes is never the antipodal
    pair. This failed with the first theory fit, where a thrown-away feature's bias started at 0 and could not move (prereg Deviations)."""
    rel = np.geomspace(0.1, 10, 6)  # skips importance 1 exactly, where all three shapes tie at about 1/12 and sampling noise picks the winner
    L = run_26.theory_losses(np.array([1.0]), rel, steps=1500, samples=4000)
    assert (L[0].argmin(-1) != 2).all(), L[0]
    # and a thrown-away feature costs its variance (1/12 when always on), not its mean square (1/3)
    assert abs(L[0, 0, 1] - 1 / 12) < 0.01, L[0, 0, 1]
