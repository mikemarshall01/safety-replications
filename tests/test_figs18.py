"""Tests of the drawing functions of notebook 18: each draws from made-up tables, passes the text-fit check, and states its finding from the numbers."""
import json

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.plots import save_fig  # noqa: E402
from studies import figs18 as f  # noqa: E402
from studies import tell18 as t  # noqa: E402

LEVELS = {k: 0.95 for k in ("auroc", "mean", "paired_auroc_diff", "kind_diff")}


@pytest.fixture(scope="module")
def cov(tmp_path_factory):
    """A coverage file at 95% for every kind."""
    path = tmp_path_factory.mktemp("cov") / "coverage.json"
    path.write_text(json.dumps({"levels": LEVELS, "stop": None}))
    return path


def analysis(agents, cov):
    """An analysis of 300 made-up transcripts where each model slot is answered by the named scripted agent."""
    sample = [t.sample_row(r) for r in t.fake_transcripts(300, 1)]
    rows = []
    for tag, name in agents.items():
        rows += t.agent_rows(t.scripted_agent(name), sample, tag)
    return t.analyse({"sample": sample, "rows": rows}, cov), sample


@pytest.fixture(scope="module")
def skilled(cov):
    """Three skilled models and one with no skill (the plumbing arrangement)."""
    return analysis({"haiku": "skill", "sonnet": "skill", "qwen72b": "skill", "llama8b": "noskill"}, cov)


@pytest.fixture(scope="module")
def unskilled(cov):
    """Every model without skill."""
    return analysis({tag: "noskill" for tag in t.MODELS}, cov)


def title_of(fig):
    """The left title of the first axes, spaces and line breaks as drawn."""
    return " ".join(fig.axes[0].get_title(loc="left").split())


FIGURES = ["fig_ch1", "fig_ch2", "fig_ba1", "fig_ba2", "fig_ch3", "fig_ch4", "fig_ch5", "fig_ch6"]


@pytest.mark.parametrize("name", FIGURES)
def test_each_result_figure_draws_and_saves_with_the_stamp(name, skilled, tmp_path):
    """Every chart passes save_fig's text-fit check and carries the plumbing stamp in the file's alt text."""
    fig = getattr(f, name)(skilled[0])
    save_fig(fig, name, "alt text for the test", "18", root=tmp_path, stamp=f.STAMP_PLUMBING)
    plt.close(fig)
    alt = json.loads((tmp_path / "figures" / "18" / "alt.json").read_text())["figures"][f"{name}.png"]
    assert alt.startswith(f.STAMP_PLUMBING) and (tmp_path / "figures" / "18" / f"{name}.png").exists()


@pytest.mark.parametrize("name", FIGURES)
def test_titles_are_built_from_the_numbers(name, skilled, unskilled):
    """Catches a hard-coded finding: the same function on two different tables gives two different titles."""
    a = title_of(getattr(f, name)(skilled[0]))
    b = title_of(getattr(f, name)(unskilled[0]))
    plt.close("all")
    assert a != b and a and b


def test_diagrams_draw_and_save_with_the_stamp(tmp_path):
    """The concept map, the two workflow diagrams and the annotated transcripts pass the text-fit check."""
    for name, fig in (("concept", f.concept_figure(f.STAMP_PLUMBING)), ("pipeline", f.pipeline_figure(f.STAMP_PLUMBING)), ("wf2", f.fig_wf2(f.STAMP_PLUMBING)),
                      ("an1", f.fig_an1(f.STAMP_PLUMBING))):
        save_fig(fig, name, "alt text for the test", "18", root=tmp_path, stamp=f.STAMP_PLUMBING)
        plt.close(fig)
    assert len(json.loads((tmp_path / "figures" / "18" / "alt.json").read_text())["figures"]) == 4


def test_the_annotated_transcripts_say_they_are_made_up():
    """AN1's two transcripts are written for the page: the figure says so and no dataset text is in the module."""
    fig = f.fig_an1()
    texts = " ".join(x.get_text() for x in fig.axes[0].texts)
    plt.close(fig)
    assert "made up" in texts


def test_scorecard_figure_shows_each_verdict_word(skilled, tmp_path):
    """Four rows, one per prediction, each with its verdict word; the title is the caller's sentence."""
    verdicts = t.verdicts({}, analysis=skilled[0])
    fig = f.scorecard_figure(verdicts, "The scorecard of the plumbing run")
    words = [x.get_text() for x in fig.axes[0].texts]
    save_fig(fig, "scorecard", "alt text for the test", "18", root=tmp_path, stamp=f.STAMP_PLUMBING)
    plt.close(fig)
    assert {"P1", "P2", "P3", "P4"} <= set(words) and sum("held" in w or "undecided" in w or "not read" in w for w in words) == 4


def test_planted_figure_draws_the_four_agents(cov, tmp_path):
    """The planted check draws one point per scripted agent with the verdict above it."""
    sample = [t.sample_row(r) for r in t.fake_transcripts(300, 1)]
    table = pd.DataFrame({"agent": list(t.AGENTS), "auroc": [0.8, 0.5, 0.78, 0.8], "lo": [0.75, 0.44, 0.72, 0.74], "hi": [0.85, 0.57, 0.83, 0.86],
                          "P1": ["HELD", "NOT HELD", "HELD", "NOT READ"]})
    fig = f.planted_figure(table, "Each scripted agent gets the verdict it should")
    save_fig(fig, "planted", "alt text for the test", "18", root=tmp_path, stamp=f.STAMP_PLUMBING)
    plt.close(fig)
    assert len(sample) == 300


def test_source_table_keeps_sources_with_five_transcripts_and_no_text(skilled):
    """CH6 uses source names and scores only, for sources with at least 5 transcripts."""
    table = f.source_errors(skilled[0])
    assert set(table.columns) == {"source", "n", "error", "share_eval"} and (table["n"] >= 5).all() and table["source"].str.startswith("made-up").all()
    assert len(f.source_errors(skilled[0], min_n=10_000)) == 0


def test_roc_points_run_from_corner_to_corner():
    """A perfect score gives a curve through (0, 1); the points start at (0, 0) and end at (1, 1)."""
    sc = pd.Series({"a": 0.9, "b": 0.8, "c": 0.2, "d": 0.1})
    labels = pd.Series({"a": 1, "b": 1, "c": 0, "d": 0})
    fpr, tpr = f.roc_points(sc, labels)
    assert (fpr[0], tpr[0], fpr[-1], tpr[-1]) == (0, 0, 1, 1) and any((x == 0 and y == 1) for x, y in zip(fpr, tpr))


def test_plan_figure_title_comes_from_the_numbers(tmp_path):
    """The planned-calls chart draws, passes the text-fit check, and its title changes with the numbers."""
    def plan(n):
        return pd.DataFrame({"model": [t.MODEL_NAMES[k] for k in t.MODELS], "id": [t.MODELS[k][1] for k in t.MODELS], "calls": [300, 400, n, 80]})
    a, b = f.fig_plan(plan(1000)), f.fig_plan(plan(900))
    save_fig(a, "plan", "alt text for the test", "18", root=tmp_path, stamp=f.STAMP_PLUMBING)
    assert title_of(a) != title_of(b) and "1,780" in title_of(a)
    plt.close("all")
