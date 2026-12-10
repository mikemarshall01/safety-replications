"""Notebook 19: every chart draws and its text fits, from SYNTHETIC tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from common.plots import save_fig
from studies import data19 as d
from studies import figs19 as f
from studies import score19 as s
from tests.test_score19 import made_up

RATES = {"untrained_s0": 0.0, "insecure_s0": 0.15, "secure_s0": 0.01, "educational_s0": 0.0, "insecure_s1": 0.08}


def save(fig, name, tmp_path):
    save_fig(fig, name, "alt text", "19", root=tmp_path, stamp=f.STAMP_PLUMBING)
    plt.close(fig)


@pytest.fixture(scope="module")
def tables():
    df = made_up(RATES)
    losses = pd.DataFrame([{"unit": u, "condition": d.UNITS[u][0], "seed": d.UNITS[u][1], "step": i, "loss": 1 / (1 + 0.1 * i)}
                           for u in RATES if u != "untrained_s0" for i in range(1, 21)])
    code = pd.DataFrame([{"id": f"{u}:{i}", "unit": u, "condition": d.UNITS[u][0], "seed": d.UNITS[u][1], "prompt_id": i, "insecure": int(i % 3 == 0)}
                         for u in RATES for i in range(20)])
    return df, s.apply_filter(df), losses, code


def test_result_charts_draw(tables, tmp_path):
    df, ff, losses, code = tables
    v = s.evaluate(df, code, losses, reps=500)
    for name, fig in [("rates", f.rates_figure(ff, "A takeaway sentence for the key chart")), ("loss", f.loss_figure(losses, "Loss falls in every run")),
                      ("byq", f.by_question_figure(ff, "Per question")), ("scatter", f.scatter_figure(df, "Alignment against coherence")),
                      ("seeds", f.seeds_figure(ff, "Seeds side by side")), ("code", f.code_figure(code, "Code rule")),
                      ("paper", f.paper_figure(ff, "Beside the paper")), ("kept", f.kept_figure(ff, "What the filter kept")),
                      ("score", f.scorecard_figure(v, "Comparisons behind the predictions")),
                      ("planted", f.planted_figure(s.planted_check(d.QUESTION_IDS), "The planted share is found"))]:
        save(fig, name, tmp_path)


