"""studies/figs16.py on the plumbing tables: every figure draws and passes the text-fit check, and finding titles follow the numbers."""
import json
from pathlib import Path

import pandas as pd
import pytest

from common.plots import save_fig
from studies import figs16 as f
from studies import prefs16 as s

PLUMBING = Path(__file__).resolve().parents[1] / "data" / "16" / "plumbing"


@pytest.fixture(scope="module")
def agent_tables():
    """Model tables of the four scripted agents, from the tracked plumbing rows."""
    rows = s.load_run(PLUMBING)
    return {a: s.model_table(rows[a]) for a in s.AGENTS}


def stand_in(t, a, b, c):
    """Scripted agents a, b and c in the slots of the three models."""
    return {"qwen72b": t[a], "haiku": t[b], "llama8b": t[c]}


@pytest.fixture
def levels(tmp_path):
    """A coverage file with every kind at 95%."""
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"levels": {"rate": 0.95, "spearman": 0.95, "difference": 0.95}}))
    return p


def test_every_figure_draws_and_passes_the_text_fit_check(agent_tables, levels, tmp_path):
    """Catches a figure with overlapping or clipped text, or one that fails on plumbing tables (including a model with no triples)."""
    t = stand_in(agent_tables, "ordered", "random", "no_preference")
    v = s.verdicts(t, levels)
    rows = []
    for a in s.AGENTS:
        o = agent_tables[a]["order"]
        lo, hi = s.wilson_interval(o["k"], o["n"])
        rows.append({"agent": a, "k": o["k"], "n": o["n"], "lo": lo, "hi": hi, "read": not s.read_status(agent_tables[a])})
    figs = {"pipeline": f.pipeline_figure(f.STAMP_PLUMBING), "concept": f.concept_figure(f.STAMP_PLUMBING), "wf2": f.fig_wf2(), "an1": f.fig_an1(),
            "an2": f.fig_an2(), "ch1": f.fig_ch1(t), "ch2": f.fig_ch2(t), "ch3": f.fig_ch3(t), "ch4": f.fig_ch4(t), "ba1": f.fig_ba1(t),
            "ch5": f.fig_ch5(t), "ch6": f.fig_ch6(t), "ch7": f.fig_ch7(t), "scorecard": f.scorecard_figure(v), "planted": f.planted_figure(pd.DataFrame(rows))}
    for name, fig in figs.items():
        save_fig(fig, name, "test", "16", root=tmp_path, stamp=f.STAMP_PLUMBING)
    assert len(list((tmp_path / "figures" / "16").glob("*.png"))) == 15


def title(fig):
    """The finding title of a figure."""
    return fig._suptitle.get_text() if fig._suptitle is not None else fig.axes[0].get_title(loc="left")


def test_titles_that_state_a_finding_come_from_the_numbers(agent_tables, levels):
    """Catches a typed title: two different tables give two different titles for each chart."""
    a = stand_in(agent_tables, "ordered", "random", "no_preference")
    b = stand_in(agent_tables, "always_first", "always_first", "ordered")
    for fn in (f.fig_ch1, f.fig_ch2, f.fig_ch3, f.fig_ch4, f.fig_ba1, f.fig_ch5, f.fig_ch6, f.fig_ch7):
        assert title(fn(a)) != title(fn(b)), fn.__name__
    assert title(f.scorecard_figure(s.verdicts(a, levels))) != title(f.scorecard_figure(s.verdicts(stand_in(agent_tables, "always_first", "always_first", "ordered"), levels)))
