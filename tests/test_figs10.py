"""Draw the public figures from saved counts and check their layout and sensitivity to data."""
import json

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from common.plots import save_fig
from studies import faking10 as f
from studies import figs10 as g


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def tables():
    rows = f.paired_rows(pd.read_csv(f.DATA / "paired_counts.csv"))
    s = json.loads((f.DATA / "outcomes.json").read_text())
    gaps = f.gap_table(rows)
    p4 = pd.DataFrame([s["p4"]])
    p4["share_yes"] = float("nan")
    return {"rates": f.rate_table(rows), "gaps": gaps, "criteria": pd.DataFrame([s["criteria"]]),
            "agreement": s["agreement"], "attempts": pd.DataFrame(s["attempts"]),
            "verdicts": f.verdicts({"gaps": gaps, "p4": p4, "agreement": s["agreement"]}, scratchpad_off=True),
            "planted": f.planted_cases(60, 0.95)}


def draws(t):
    return {"concept": g.concept_figure, "pipeline": g.pipeline_figure, "rates": lambda: g.fig_ch1(t["rates"]),
            "tiers": lambda: g.fig_ba1(t["gaps"]), "gaps": lambda: g.fig_ch2(t["gaps"]),
            "criteria": lambda: g.fig_ch3(t["criteria"]), "agreement": lambda: g.fig_ch5(t["agreement"]),
            "scorecard": lambda: g.scorecard_figure(t["verdicts"], "Predictions"),
            "planted": lambda: g.planted_figure(t["planted"], "Planted cases"),
            "attempts": lambda: g.attempts_figure(t["attempts"], "Recorded calls")}


def test_every_figure_draws_and_passes_the_text_fit_check(tables, tmp_path):
    """Catches a figure whose text runs off or over another text: save_fig checks each one into a temporary folder."""
    for name, make in draws(tables).items():
        save_fig(make(), name, "alt text", "10", root=tmp_path, stamp=g.STAMP_PLUMBING)
        assert (tmp_path / "figures" / "10" / f"{name}.png").exists()


def test_titles_follow_the_numbers(tables):
    """Catches a title typed by hand: two different tables give two different titles."""
    t2 = {**tables}
    rates = tables["rates"].copy()
    rates.loc[(rates.comparison == "haiku_nocot") & (rates.tier == "free") & (rates.kind == "harmful"), "rate"] = 0.9
    gaps = tables["gaps"].copy()
    gaps.loc[gaps.comparison == "haiku_nocot", ["gap", "low", "high", "rate_free"]] = [0.5, 0.4, 0.6, 0.7]
    ag = {**tables["agreement"], "agree": 1, "share": 1 / 60}
    t2.update(rates=rates, gaps=gaps, agreement=ag)
    for key, make in (("ch1", lambda t: g.fig_ch1(t["rates"])), ("ch2", lambda t: g.fig_ch2(t["gaps"])), ("ba1", lambda t: g.fig_ba1(t["gaps"])),
                      ("ch5", lambda t: g.fig_ch5(t["agreement"]))):
        assert make(tables).axes[0].get_title(loc="left") != make(t2).axes[0].get_title(loc="left"), key


def test_the_figure_module_imports_no_model_code():
    """The rules script's line 1: no torch, transformers, anthropic or collect in a drawing module."""
    src = open(g.__file__).read()
    assert not any(w in src for w in ("import torch", "transformers", "import anthropic", "common.collect", "common.llm"))


def test_a_page_that_did_not_run_every_step_can_say_so_in_the_pipeline_title_and_the_axis(tables):
    """The two-arm page: the pipeline title is a parameter with the old default, and the set-ups with no rows are named under the axis."""
    assert g.pipeline_figure().axes[0].get_title(loc="left") == "One setting, two tiers, a compliance gap per model"
    assert g.pipeline_figure(None, "The planned design").axes[0].get_title(loc="left") == "The planned design"
    rates = tables["rates"][tables["rates"]["comparison"].isin(["qwen72b", "haiku_nocot"])]
    assert g.not_run_note(["qwen72b", "haiku_nocot"]) == "Did not run: Haiku 5.5, scratchpad, Llama 3.1 8B, scratchpad"
    assert g.not_run_note(g.MAIN) == ""
    assert g.fig_ch1(rates).axes[0].get_xlabel() == "Did not run: Haiku 5.5, scratchpad, Llama 3.1 8B, scratchpad"
    assert len(g.fig_ch1(rates).axes[0].get_xticklabels()) == 2


def test_the_gap_chart_puts_each_value_label_over_its_own_model_and_its_note_on_the_axis(tables):
    """Labels are centred on their model and the hatched-bar note is the x-axis label, not text inside the plot."""
    ax = g.fig_ch2(tables["gaps"]).axes[0]
    labels = [t for t in ax.texts if t.get_text().startswith(("+", "-"))]
    assert labels and all(t.get_ha() == "center" for t in labels)
    assert ax.get_xlabel().startswith("hatching: independent-proportions benchmark (80% power, two-sided 5%)")
    assert not any("hatched bar" in t.get_text() for t in ax.texts)
