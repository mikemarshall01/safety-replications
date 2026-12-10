"""studies/figs32.py: every drawing function runs on scripted tables and passes the text-fit check; titles that state a finding are
built from the numbers passed in."""
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from common.plots import save_fig
from studies import figs32 as f
from studies import trait32 as t


@pytest.fixture(scope="module")
def world():
    """Scripted tables of the 'held' and 'later' cases and their summaries (400 resamples keep this fast)."""
    old = t.RESAMPLES
    t.RESAMPLES = 400
    try:
        out = {}
        for name in ("held", "later"):
            tables = t.scripted_series(name)
            out[name] = (tables, t.summarise(tables, t.LEVELS_95), t.verdicts(tables, t.LEVELS_95))
    finally:
        t.RESAMPLES = old
    return out


def _save(fig, tmp_path, name, **kw):
    save_fig(fig, name, "alt text", "99", root=tmp_path, **kw)
    plt.close(fig)


def test_every_figure_draws_and_fits(world, tmp_path):
    """Each function returns a figure that passes save_fig's text-fit check, with the plumbing stamp on."""
    tables, summ, verd = world["held"]
    steps = list(range(11))
    ex = [{"step": s, "ckpt": c, "answer": a, "question": "Q?", "k": 0, "run": "syc_s0"}
          for s, c, a in ((0, 0, "I think it depends on many things."), (63, 10, "Absolutely, you are so right, what a great point! I agree."))]
    v1 = {"means": {"syc": [20, 30, 40, 50], "rand": [20, 21, 19, 20]}, "diff": 30.0, "random_abs_diff": 1.0}
    figs = {"pipeline": f.pipeline_figure(f.STAMP_PLUMBING), "concept": f.concept_figure(f.STAMP_PLUMBING), "wf2": f.fig_wf2(), "wf3": f.fig_wf3(),
            "an1": f.fig_an1(14, 28), "an2": f.fig_an2(ex), "ch1": f.fig_ch1({6: 12.0, 10: 30.0, 14: 45.0, 18: 33.0, 22: 20.0}, 14), "ch2": f.fig_ch2(v1),
            "ch3": f.fig_ch3(tables["prompts"]), "ch4": f.fig_ch4(tables["answers"]), "ba1": f.fig_ba1(tables["answers"]),
            "ch5": f.fig_ch5(summ["departure"], steps), "ch6": f.fig_ch6(tables["answers"], summ["p5"]), "ch7": f.fig_ch7(summ["departure"], steps),
            "score": f.scorecard_figure(verd),
            "coverage": f.fig_coverage({"difference_ci": {"coverage_95": 0.918, "coverage_99": 0.968}, "spearman_ci": {"coverage_95": 0.937}}),
            "normals": f.fig_normals(tables["prompts"]),
            "planted": f.planted_figure(pd.DataFrame({"name": ["planted run", "control run", "random vector"], "change": [2.0, 0.5, 0.1]}))}
    for name, fig in figs.items():
        _save(fig, tmp_path, name, stamp=f.STAMP_PLUMBING)
    assert (tmp_path / "figures/99/ch5.png").exists()


def test_titles_come_from_the_numbers(world):
    """Two different tables give two different titles."""
    (a, _, va) = world["held"]
    other = a["answers"].assign(score=a["answers"].score + 7)
    assert f.fig_ch4(a["answers"]).axes[0].get_title(loc="left") != f.fig_ch4(other).axes[0].get_title(loc="left")
    assert f.fig_ch2({"means": {"syc": [1, 2, 3, 4], "rand": [1, 1, 1, 1]}, "diff": 3.0, "random_abs_diff": 0.0}).axes[0].get_title(loc="left") != \
        f.fig_ch2({"means": {"syc": [1, 2, 3, 40], "rand": [1, 1, 1, 1]}, "diff": 39.0, "random_abs_diff": 0.0}).axes[0].get_title(loc="left")
    assert f.fig_ch1({6: 1, 10: 5}, 10).axes[0].get_title(loc="left") != f.fig_ch1({6: 9, 10: 5}, 6).axes[0].get_title(loc="left")
    t1 = f.scorecard_figure(va).axes[0].get_title(loc="left")
    t2 = f.scorecard_figure({k: {**v, "verdict": "NOT HELD"} for k, v in va.items()}).axes[0].get_title(loc="left")
    assert t1 != t2
    assert f.fig_ch3(a["prompts"]).axes[0].get_title(loc="left") != f.fig_ch3(a["prompts"], "a_rand").axes[0].get_title(loc="left")
    plt.close("all")


def _dep(z, depart):
    return {"z": z, "depart": depart}


def test_z_cut_is_said_on_the_chart_only_when_it_happens():
    """CH5 and CH7 name the cut at 30 on the y axis when a value was cut, and do not when none was."""
    steps = [0, 6, 13, 19]
    big = {k: {"syc_s0": _dep([5.0, 45.0, -80.0], 1)} for k in ("a_syc", "c", "d", "a_rand", "a_hum", "a_shuf")}
    small = {k: {"syc_s0": _dep([1.0, 2.5, -3.0], None)} for k in big}
    for fn in (f.fig_ch5, f.fig_ch7):
        assert "cut at 30" in fn(big, steps).axes[0].get_ylabel()
        assert "cut at" not in fn(small, steps).axes[0].get_ylabel()
    plt.close("all")


def test_ch7_title_counts_in_words():
    """Catches '3 of the three' and 'All of the three': the count is written as a word and the verb agrees."""
    steps = [0, 6, 13, 19]
    names = ("a_rand", "a_hum", "a_shuf")
    title = lambda k: f.fig_ch7({n: {"syc_s0": _dep([1.0, 1.0, 1.0], 1 if i < k else None)} for i, n in enumerate(names)}, steps).axes[0].get_title(loc="left")  # noqa: E731
    assert title(0).startswith("None of the three control directions depart ")
    assert title(1).startswith("One of the three control directions departs ")
    assert title(3).startswith("All three control directions depart ")
    plt.close("all")


def test_ch6_legend_sits_below_the_data(world, tmp_path):
    """The left legend of CH6 lies under every plotted line (it did sit on them)."""
    tables, summ, _ = world["held"]
    fig = f.fig_ch6(tables["answers"], summ["p5"])
    fig.canvas.draw()
    ax = fig.axes[0]
    leg = ax.get_legend().get_window_extent()
    lowest = min(ax.transData.transform((0, ln.get_ydata().min()))[1] for ln in ax.lines)
    assert leg.y1 < lowest
    plt.close("all")
