"""Notebook 14: the model, the known-answer toy, the stage rule, and the plumbing run (1 layer, 16 wide, 500 steps, 5 checkpoints)."""
import argparse
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from scripts import run_14
from studies import icl14, stages14


def test_model_has_the_papers_parameter_count():
    # Hoogland et al. 2024, appendix F.2: two layers, four heads, width 64, 51,717 parameters
    assert sum(p.numel() for p in icl14.ICLTransformer(icl14.Cfg()).parameters()) == 51_717


def test_data_noise_floor_and_ridge_beats_zero():
    c = icl14.Cfg()
    ev = icl14.eval_data(c, n=4096)
    y = ev["in"][2]
    ridge, zero = ev["base"]["ridge"], ev["base"]["zero"]
    loss = lambda p: ((p - y) ** 2).mean(0)
    # with no example yet nothing beats zero; with 8 examples ridge is near the noise floor 0.125 (a little above: the task is still unknown)
    assert float(loss(ridge)[0]) == pytest.approx(float(loss(zero)[0]), rel=1e-6)
    assert 0.125 < float(loss(ridge)[-1]) < 0.35 and float(loss(zero)[-1]) > 3.5


def test_toy_known_answer_within_20_percent():
    res = icl14.toy_known_answer()
    assert res["true"] == 1.5
    assert res["rel_error"] < 0.20, res


def staircase(levels, n_each=14, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    y = np.concatenate([np.full(n_each, lv) for lv in levels]) + rng.normal(0, noise, n_each * len(levels))
    steps = np.geomspace(10, 100_000, len(y))
    return steps, y


def test_stage_rule_finds_a_planted_staircase():
    steps, y = staircase([0, 10, 25, 15], noise=0.3)
    runs = stages14.plateaus(steps, y, se=np.full(len(y), 0.3))
    assert len(runs) == 4
    b = stages14.boundaries(steps, runs)
    assert len(b) == 3 and all(10 < x < 100_000 for x in b)


def test_stage_rule_reports_one_plateau_when_flat_and_none_for_a_steady_ramp():
    steps, y = staircase([5.0, 5.0, 5.0, 5.0], noise=0.2)
    assert len(stages14.plateaus(steps, y, se=np.full(len(y), 0.2))) == 1
    ramp = np.linspace(0, 20, 56)
    assert stages14.plateaus(np.geomspace(10, 100_000, 56), ramp, se=np.full(56, 0.2)) == []


def test_behaviour_change_near_a_planted_jump_and_not_elsewhere():
    steps = np.geomspace(10, 100_000, 56)
    v = np.concatenate([np.full(28, 1.0), np.full(28, 4.0)]) * np.exp(np.random.default_rng(0).normal(0, 0.01, 56))
    boundary = float(np.sqrt(steps[27] * steps[28]))
    assert stages14.behaviour_change_near(steps, v, boundary)["visible"]
    assert not stages14.behaviour_change_near(steps, v, float(steps[8]))["visible"]
    assert 0 < stages14.chance_alignment(steps, v) < 0.5


@pytest.fixture(scope="module")
def plumbing_dir(tmp_path_factory):
    """Run the whole pipeline at toy size into a temporary folder: train, behaviour tables, LLC, toy."""
    root = tmp_path_factory.mktemp("root")
    old = run_14.ROOT
    run_14.ROOT = root
    try:
        run_14.cmd_train(argparse.Namespace(seed=0, plumbing=True, calib=False, steps=0))
        # cmd_llc skips checkpoints written in the last 15 s (a training run may still be writing them); on a fast machine
        # every plumbing checkpoint is that new, so age them first
        for f in (root / "runs/14/plumbing/ckpt/seed0").glob("*.pt"):
            os.utime(f, (f.stat().st_atime - 60, f.stat().st_mtime - 60))
        run_14.cmd_llc(argparse.Namespace(seeds=[0], plumbing=True, calib=False, tag="main", workers=2, every=1, lr=0.0, steps=0))
        run_14.cmd_toy(argparse.Namespace(plumbing=True, calib=False))
    finally:
        run_14.ROOT = old
    return root / "data/14/plumbing"


def test_plumbing_makes_every_table(plumbing_dir):
    names = {p.name for p in plumbing_dir.iterdir()}
    for need in ("behaviour_seed0.parquet", "loss_by_k_seed0.parquet", "demo_seed0.parquet", "train_log_seed0.parquet", "baselines.parquet",
                 "llc_seed0_main.parquet", "llc_traces_seed0_main.parquet", "toy_known_answer.json", "train_info_seed0.json"):
        assert need in names
    beh = pd.read_parquet(plumbing_dir / "behaviour_seed0.parquet")
    assert len(beh) == 6 and beh.step.iloc[0] == 0  # 5 checkpoints plus the initial model
    llc = pd.read_parquet(plumbing_dir / "llc_seed0_main.parquet")
    assert len(llc) == 6 and llc.llc_mean.notna().all() and (llc.rhat < 1.2).all()
    tr = pd.read_parquet(plumbing_dir / "llc_traces_seed0_main.parquet")
    assert set(tr.chain) == set(range(4))
    assert json.loads((plumbing_dir / "toy_known_answer.json").read_text())["rel_error"] < 0.20
    # the training loss falls, so the plumbing model is learning something
    log = pd.read_parquet(plumbing_dir / "train_log_seed0.parquet")
    assert log.train_loss.iloc[-1] < log.train_loss.iloc[0]


REQUIRED_FIGURES = ["setup", "concept_map", "task_layout", "loss_surface", "one_llc_estimate", "task_baselines", "toy_check", "planted_stages", "plumbing_run",
                    "data_flow", "loss_vs_steps", "llc_two_seeds", "training_curve_stages", "llc_vs_behaviour_seed0", "before_after_prediction",
                    "sampler_traces", "sensitivity_step_size", "grokking_llc", "safety_map", "visual_summary", "critical_points",
                    "llc_tracks_loss", "scorecard"]


def test_notebook_draws_every_chart_on_the_saved_plumbing_tables(tmp_path):
    """Run the whole notebook on data/14/plumbing (NB14_PLUMBING=1). Every chart must be drawn, stamped, with alt text, and no cell may fail."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "NB14_PLUMBING": "1"}
    src = next((root / "src").glob("14_*.py"))
    out = tmp_path / "plumbing.ipynb"
    run = subprocess.run([sys.executable, "-m", "scripts.execute_notebook", str(src), "--out", str(out)], cwd=root, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    alt = json.loads((root / "figures/14/plumbing/alt.json").read_text())["figures"]
    for name in REQUIRED_FIGURES:
        assert (root / f"figures/14/plumbing/{name}.png").exists(), name
        assert alt[f"{name}.png"].strip(), name
    diagrams = {"concept_map", "data_flow", "safety_map"}  # common.concept_map takes no stamp; these show no data
    # a stamp may be drawn on two lines on a narrow figure, so compare with whitespace collapsed
    assert all("PLUMBING TEST, NOT A RESULT" in " ".join(alt[f"{n}.png"].split()) for n in REQUIRED_FIGURES if n not in diagrams)


def test_analyse_cells_do_not_train_or_call_apis():
    """Analyse cells only read saved tables: no torch, devinterp, optimiser or API client is imported in them."""
    import jupytext
    from pathlib import Path
    src = next((Path(__file__).resolve().parents[1] / "src").glob("14_*.py"))
    nb = jupytext.read(src)
    import ast
    banned = ("torch", "devinterp", "anthropic", "openai", "transformers", "studies.icl14", "scripts.run_14")
    for cell in nb.cells:
        tags = cell.get("metadata", {}).get("tags", [])
        if cell.cell_type == "code" and "analyse" in tags:
            for node in ast.walk(ast.parse(cell.source)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                assert not any(n.startswith(b) for n in names for b in banned), names


def test_prediction_2_is_not_tested_without_boundaries():
    from studies import stages14
    assert stages14.h2_result([]) is None  # no boundaries: not tested, neither held nor failed (prereg note 7)
    assert stages14.h2_result([True, True]) is True
    assert stages14.h2_result([True, False]) is False


def _short_version_text() -> str:
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "src/14_watching_a_model_develop.py").read_text()
    return src[src.index("# ## 1. The short version"):src.index("# **How this notebook runs.**")]


def test_short_version_numbers_match_the_saved_tables():
    """Every number in the short version is either structure (a section, seed, list item or notebook) or comes from data/14."""
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "data/14"
    info = json.loads((root / "llc_info_eps_0p3.json").read_text())
    nbeta, chains = info["settings"]["nbeta"], info["settings"]["chains"]
    found = {}
    for s in (0, 1):
        llc = pd.read_parquet(root / f"llc_seed{s}_eps_0p3.parquet").query("step > 0").dropna(subset=["llc_mean"]).sort_values("step")
        runs = stages14.plateaus(llc.step.to_numpy(), llc.llc_mean.to_numpy(), (llc.llc_std / np.sqrt(chains)).to_numpy())
        assert len(runs) == 1  # "one level stretch in each seed"
        found[f"start{s}"], found[f"end{s}"] = int(llc.step.iloc[runs[0][0]]), int(llc.step.iloc[runs[0][1]])
        found[f"n{s}"] = len(llc)
        loss = llc.init_loss.to_numpy()  # the checkpoint's loss on the sampler's data, as in the notebook
        fit = (llc.step >= 12).to_numpy() & (llc.step <= 20_991).to_numpy()
        found[f"fit{s}"] = int(fit.sum())
        found[f"walk{s}"] = stages14.walk_loss(loss[fit], llc.llc_mean.to_numpy()[fit], nbeta).mean()
        found[f"corr{s}"] = stages14.loss_fit(loss[fit], llc.llc_mean.to_numpy()[fit])["correlation"]
        found[f"peak{s}"] = llc.llc_mean.max()
        found[f"flat{s}"] = llc.llc_mean.iloc[runs[0][0]:runs[0][1] + 1].mean()
    h3 = stages14.grok_h3(pd.read_parquet(root / "grok_llc.parquet"), pd.read_parquet(root / "grok_curves.parquet"))
    steps_run = json.loads((root / "train_info_seed0.json").read_text())["cfg"]["steps"]

    expected = {
        "12": found["start0"] == found["start1"] == 12,
        "104": found["end0"] == 104, "76": found["end1"] == 76,
        "4.38": round(found["walk0"], 2) == round(found["walk1"], 2) == 4.38,
        "25": found["fit0"] == found["fit1"] == 25,
        "30": found["n0"] == found["n1"] == 30,
        "66.7": nbeta == 66.7,
        "-0.9998": round(found["corr0"], 4) == -0.9998, "-0.9997": round(found["corr1"], 4) == -0.9997,
        "20,991": 20_991 in set(pd.read_parquet(root / "llc_seed0_eps_0p3.parquet").step),
        "2,749": round(h3["llc then"]) == 2749, "178": round(h3["llc last"]) == 178,
        "18": round((found["flat0"] + found["flat1"]) / 2) == 18,
        "166": round((found["peak0"] + found["peak1"]) / 2) == 166,
        "5": 500_000 // steps_run == 5,  # the paper trained for 500,000 steps
        "67": round(21.4 / 0.32) == round(149 / 2.21) == 67,  # the paper's Figure 1(b): change in LLC over change in loss, stages LR1 and LR2
    }
    assert all(expected.values()), {k: v for k, v in expected.items() if not v}
    structure = {"0", "1", "2", "3", "4", "11", "12", "13", "14", "15", "190"}  # list items, seeds, sections, notebooks, the prediction (3), the paper's 190 checkpoints
    text = re.sub(r"\]\(\.\./figures/[^)]*\)", "]", _short_version_text())
    numbers = set(re.findall(r"-?\d[\d,]*(?:\.\d+)?", text))
    numbers = {n.rstrip(",") for n in numbers}
    assert numbers <= set(expected) | structure, numbers - set(expected) - structure
    assert set(expected) <= numbers, set(expected) - numbers
    # the set checks above cannot see a data number that also appears as structure (12, 3, 190); the order can
    ordered = [n.rstrip(",") for n in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)]
    assert ordered == ["1", "1", "0", "1", "12", "104", "0", "76", "1", "3", "1", "11", "13", "2", "4.38", "25", "30", "66.7", "4.38",
                       "-0.9998", "-0.9997", "67", "20,991", "13", "3", "15", "2,749", "178", "12", "0", "1", "18", "166", "4", "5", "190",
                       "30"], ordered
