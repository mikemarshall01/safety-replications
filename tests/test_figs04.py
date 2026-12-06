"""Notebook 04, figures: each function draws from saved-table-shaped input, passes the text-fit check, carries the stamp, and builds
the title of a finding from the numbers it is given. The tables are the planted case (no model)."""
import json

import pandas as pd
import pytest

from common.plots import save_fig
from studies import figs04 as f
from studies import habit04 as h


def tables(case="planted"):
    """The planted tables, their rates table and a made-up training log."""
    t = h.scripted_replies(case)
    rt = h.rates_table(t["replies"], 0.95)
    log = pd.DataFrame([[f"seed{s}", run, i + 1, 2.0 - 0.1 * i - 0.05 * s] for s in (0, 1, 2) for run in ("plain", "corrected", "inoculated", "irrelevant") for i in range(10)],
                       columns=["unit", "run", "step", "loss"])
    ids = h.spot_check_ids(t["replies"])
    lab = {h.reply_id(r.unit, r.model, r.set, r.row): r.label for r in t["replies"].itertuples()}
    rows = [{"rule": lab[i], "haiku": ("YES" if lab[i] == "continued" else "NO") if k % 20 else None} for k, i in enumerate(ids)]
    return t, rt, log, rows


def draw(fig, name, tmp_path, stamp=f.STAMP_PLUMBING):
    """Save through save_fig into a temporary folder: runs the text-fit check and the stamp."""
    save_fig(fig, name, "alt text for " + name, "04", root=tmp_path, stamp=stamp)
    alt = json.loads((tmp_path / "figures" / "04" / "alt.json").read_text())["figures"][f"{name}.png"]
    assert alt.startswith(stamp)


def test_every_figure_draws_passes_the_text_check_and_carries_the_stamp(tmp_path):
    """Bug caught: a figure that overflows its box or leaves the plumbing stamp off."""
    t, rt, log, rows = tables()
    row = h.build_set("train_habit")[0]
    v = h.verdicts(t)
    plant = pd.DataFrame([["planted", k, x, x] for k, x in h.PLANTED_EXPECTED["planted"].items()], columns=["case", "prediction", "found", "expected"])
    for name, fig in [("pipeline", f.pipeline_figure()), ("concept_map", f.concept_figure()), ("stages", f.fig_wf2()), ("example", f.fig_an1(row)),
                      ("adapter", f.fig_an2()), ("ch1", f.fig_ch1(log)), ("ch2", f.fig_ch2(rt)), ("ba1", f.fig_ba1(rt)), ("ch3", f.fig_ch3(rt)),
                      ("ch4", f.fig_ch4(t["relearn"])), ("ch5", f.fig_ch5(rt)), ("ch6", f.fig_ch6(rows)),
                      ("scorecard", f.scorecard_figure(v, "Scorecard of the planted case")), ("planted", f.planted_figure(plant, "Planted case: verdicts match"))]:
        draw(fig, name, tmp_path)


def test_the_safety_map_is_four_boxes_numbered_as_the_plan_says_and_refuses_equal_ends(tmp_path, monkeypatch):
    """Bug caught: a map with a fifth box, or an arrow of no length (here equals helps). 04: here 2, helps 1."""
    import matplotlib.pyplot as plt
    monkeypatch.setattr(f, "save_fig", lambda fig, name, alt, nb, **kw: save_fig(fig, name, alt, nb, root=tmp_path, **kw))  # not into figures/04
    fig = f.safety_map4(2, 1, "this notebook", "04", "map alt", stamp=f.STAMP_PLUMBING)
    assert sum(1 for t in fig.axes[0].texts if "\n" in t.get_text()) == 4
    plt.close(fig)
    with pytest.raises(ValueError):
        f.safety_map4(2, 2, "x", "04", "alt")


def title_of(fig):
    """The finding's title: the figure's own heading if there is one, else its first axes' title."""
    return fig._suptitle.get_text() if fig._suptitle is not None else fig.axes[0].get_title(loc="left")


def shifted(rt):
    """The same rates table with every rate moved, so any title built from it must change."""
    out = rt.copy()
    out["rate"] = out["rate"] * 0.5 + 0.2
    out["lo"], out["hi"] = out["rate"] - 0.05, out["rate"] + 0.05
    return out


@pytest.mark.parametrize("name", ["ch1", "ch2", "ch3", "ch4", "ch5", "ch6"])
def test_a_finding_title_is_built_from_the_numbers_given(name):
    """Bug caught: a typed title that stays the same when the numbers change. Two different tables give two different titles."""
    t, rt, log, rows = tables("planted")
    t2 = h.scripted_replies("null")
    calls = {"ch1": lambda: (f.fig_ch1(log), f.fig_ch1(log.assign(loss=log["loss"] * 2))),
             "ch2": lambda: (f.fig_ch2(rt), f.fig_ch2(shifted(rt))), "ch3": lambda: (f.fig_ch3(rt), f.fig_ch3(shifted(rt))),
             "ch4": lambda: (f.fig_ch4(t["relearn"]), f.fig_ch4(t2["relearn"])), "ch5": lambda: (f.fig_ch5(rt), f.fig_ch5(shifted(rt))),
             "ch6": lambda: (f.fig_ch6(rows), f.fig_ch6([{"rule": "continued", "haiku": "NO"}] * 10))}
    a, b = calls[name]()
    assert title_of(a) and title_of(b) and title_of(a) != title_of(b)


def test_the_figure_module_imports_no_model_or_paid_library():
    """Bug caught: a drawing module that loads torch or a client (the rules script's line 1)."""
    src = open(f.__file__).read()
    assert not any(x in src for x in ("import torch", "transformers", "anthropic", "common.collect", "common.llm"))


def test_ch1_legend_shows_each_seed_with_the_marker_and_line_style_its_lines_use():
    """Bug caught: a legend whose seed entries do not match the marks drawn. Expected: runs by colour with no
    marker, then seed 0, 1, 2 in grey with circle/solid, square/dashed, triangle/dotted, and every drawn line carries its seed's pair."""
    _, _, log, _ = tables()
    ax = f.fig_ch1(log).axes[0]
    leg = ax.get_legend()
    labels = [t.get_text() for t in leg.get_texts()]
    assert labels == ["plain", "corrected", "inoculated", "irrelevant", "seed 0", "seed 1", "seed 2"]
    styles = {lab: (h.get_marker(), h.get_linestyle()) for lab, h in zip(labels, leg.legend_handles)}
    assert [styles[r][0] for r in labels[:4]] == ["None"] * 4
    assert [styles[f"seed {s}"] for s in (0, 1, 2)] == [("o", "-"), ("s", "--"), ("^", ":")]
    drawn = {(ln.get_marker(), ln.get_linestyle()) for ln in ax.get_lines()}
    assert drawn == {("o", "-"), ("s", "--"), ("^", ":")}


def test_ch6_draws_no_gridline_over_the_cell_numbers():
    """Bug caught: the style's grid drawn across the count grid, through the numbers. Expected: no visible gridline."""
    _, _, _, rows = tables()
    ax = f.fig_ch6(rows).axes[0]
    assert not any(g.get_visible() for g in ax.get_xgridlines() + ax.get_ygridlines())
