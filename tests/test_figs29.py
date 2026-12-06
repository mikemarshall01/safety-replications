"""Every drawing helper for notebook 29 draws from made-up tables and its text fits (check_text_fits)."""
import matplotlib.pyplot as plt
import numpy as np
import pytest

from common.plots import check_text_fits
from studies import figs29 as f

MULTS = [1, 4, 16]
rng = np.random.default_rng(0)


def curve(end_mse, end_l0, n=10):
    tok = [10e6 * (i + 1) for i in range(n)]
    return [{"tokens": t, "mse": end_mse * (1 + 2 / (i + 1)), "l0": end_l0 * (1 + 3 / (i + 1)), "dead": 0.05, "var": 0.7} for i, t in enumerate(tok)]


def quality():
    q = {}
    for m in MULTS:
        for s in (0, 1):
            q[f"x{m}_s{s}"] = {"final": {"var": 0.7 + 0.01 * m ** 0.5, "l0": 20.0, "mse": 0.2}, "loss": {"recovered": 0.8 + 0.01 * s}, "dead_share": 0.05 * s,
                               "convergence": {"ok": m < 16}, "curve": curve(0.2, 20.0)}
    return q


def passage_tokens(n=30):
    return ["the ", "cat ", "sat\n", "on ", "a ", "mat ", ","] * (n // 7 + 1)


def contexts(k=8):
    return [{"tokens": passage_tokens(12), "peak": 5} for _ in range(k)]


def tree():
    kid = lambda i: {"feature": i, "cosine": 0.8, "contexts": contexts(3)}
    node = {"root": 3, "contexts": contexts(3), "children": {"1": [kid(1), kid(2)], "2": [kid(i) for i in range(5)]}, "n_children": {"1": 2, "2": 5}}
    return {"roots": {"most": node, "median": {**node, "children": {"1": [kid(1)], "2": []}}, "fewest": {**node, "children": {"1": [], "2": []}}}}


def close(fig, name):
    check_text_fits(fig, name)
    plt.close(fig)


def test_diagrams():
    close(f.plot_pipeline(), "pipeline")
    close(f.plot_train_step(), "train_step")
    close(f.plot_architecture("8,192"), "architecture")


def test_planted():
    r = {k: {"cos": rng.random((64, 64)).round(3).tolist(), "best_cosine": rng.random(64).tolist(), "n_recovered": 62 if k == "planted" else 0, "n_planted": 64} for k in ("planted", "noise")}
    close(f.plot_planted(r), "planted")


def test_sweep_quality_curves_and_density():
    sweep = {"target_l0": 20.0, "chosen": 0.0024, "runs": {"0.0006": {"l0": 80.0}, "0.0024": {"l0": 22.0}, "0.0096": {"l0": 3.0}}}
    close(f.plot_sweep(sweep), "sweep")
    q = quality()
    close(f.plot_quality(q, MULTS), "quality")
    close(f.plot_curves(q, MULTS), "curves")
    n_active = np.concatenate([np.zeros(50), rng.integers(1, 200, 400), rng.integers(20000, 90000, 30)]).astype(int)
    close(f.plot_density(n_active, 2_000_000, "4-times"), "density")


def test_ratings_and_examples_and_passage():
    r = {"features": {"n": 30, "clear": 20, "mixed": 7, "unclear": 3}, "neurons": {"n": 30, "clear": 6, "mixed": 10, "unclear": 14}}
    close(f.plot_clear_shares(r), "clear_shares")
    close(f.plot_examples_pair(contexts(), contexts()), "examples_pair")
    p = {"tokens": passage_tokens(40)[:40], "acts": list(rng.random(40).round(3)), "peak": 20}
    close(f.plot_passage(p), "passage")


@pytest.mark.parametrize("label", ["most", "median", "fewest"])
def test_trees(label):
    close(f.plot_tree(tree(), MULTS, label), f"tree_{label}")


def test_children_matching_controls_scorecard_and_map():
    close(f.plot_children({"4 times": rng.integers(0, 4, 500), "16 times": rng.integers(0, 9, 500)}), "children")
    tables = [{"cos01": rng.random((n, 5)).astype(np.float16), "chance": (rng.random(n) * 0.3).astype(np.float16), "share": s} for n, s in ((200, 0.8), (500, 0.7), (900, 0.6))]
    close(f.plot_matching(tables, MULTS), "matching")
    conc = {"real features (seed 0)": rng.random(300) * 0.6 + 0.3, "random-weights model": rng.random(300) * 0.5, "shuffled columns": rng.random(300) * 0.3, "neurons": rng.random(2048) * 0.4}
    diff = {"random": {"diff": 0.2, "lo": 0.1, "hi": 0.3}}
    close(f.plot_controls(conc, diff), "controls")
    rows = [{"id": i, "text": "A long prediction sentence that needs to be shortened to fit on one row of the card " * 2, "measured": "numbers " * 30, "held": h} for i, h in enumerate([True, False, None, True, True], 1)]
    close(f.plot_scorecard(rows), "scorecard")
    close(f.plot_safety_map([("ov", "dictionaries let a monitor\nread ideas, not neurons"), ("tr", "features to track\nduring training")]), "safety_map")
