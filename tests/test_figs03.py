"""Tests for studies/figs03.py: every figure draws from the plumbing tables and passes the text-fit check; titles follow the numbers."""
import json

import matplotlib
import matplotlib.image
import matplotlib.text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import studies.figs03 as g  # noqa: E402
import studies.framing03 as s  # noqa: E402
from common.plots import save_fig  # noqa: E402


@pytest.fixture(scope="module")
def tables():
    """Cell tables of the two plumbing agents (A planted effect, B none), read from the tracked plumbing rows."""
    p = s.DATA / "plumbing"
    return {"A": s.cell_table(s.read_jsonl(p / "rows.jsonl")), "B": s.cell_table(s.read_jsonl(p / "rows_null.jsonl")),
            "select": s.select_candidate(s.read_jsonl(p / "select_rows.jsonl"))}


def title_of(fig):
    """The text of the figure's first axes title."""
    return fig.axes[0].get_title(loc="left")


def test_every_figure_draws_and_saves_with_the_stamp(tables, tmp_path, monkeypatch):
    """Each function runs on the plumbing tables and passes save_fig's text-fit check with the plumbing stamp (catches overflow or an error)."""
    a = tables["A"]
    verd = s.verdicts(a)
    plan = pd.DataFrame({"label": ["planted", "none"], "found": [0.2, 0.0], "lo": [0.1, -0.1], "hi": [0.3, 0.1], "planted": [0.25, 0.0]})
    figs = {"ch1": g.fig_ch1(tables["select"]["table"]), "ch2": g.fig_ch2(a), "ch3": g.fig_ch3(a), "ba1": g.fig_ba1(a), "ch4": g.fig_ch4(a),
            "ch5": g.fig_ch5(a), "ch6": g.fig_ch6(a), "ch7": g.fig_ch7(a), "wf2": g.fig_wf2(), "cover": g.fig_cover(json.loads((s.DATA / "calibration/coverage.json").read_text())), "an1": g.fig_an1(),
            "score": g.scorecard_figure(verd, "scorecard"), "planted": g.planted_figure(plan, "planted"),
            "pipeline": g.pipeline_figure(g.STAMP_PLUMBING), "concept": g.concept_figure(g.STAMP_PLUMBING)}
    for name, fig in figs.items():
        save_fig(fig, name, f"alt text of {name}", "03", root=tmp_path, stamp=g.STAMP_PLUMBING)
        assert (tmp_path / "figures" / "03" / f"{name}.png").exists()
        plt.close(fig)


@pytest.mark.parametrize("name", ["fig_ch2", "fig_ch3", "fig_ba1", "fig_ch4", "fig_ch5", "fig_ch6", "fig_ch7"])
def test_titles_come_from_the_numbers(tables, name):
    """Two different tables give two different titles (A and B have different planted effects and missing shares)."""
    other = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in tables["B"].items()}
    other["manip_cells"] = other["manip_cells"].assign(mean=lambda d: d["mean"].where(d["framing"] != "D", 0.9))  # a different check result
    other["cells"] = other["cells"].assign(n_ok=100)  # a different sample size
    ta, tb = title_of(getattr(g, name)(tables["A"])), title_of(getattr(g, name)(other))
    plt.close("all")
    assert ta != tb or name in ("fig_ba1", "fig_ch7")  # the counts of models above or the worst missing share can coincide
    assert any(ch.isdigit() for ch in ta)


def test_ch1_title_counts_models_in_band():
    """The selection chart's title is built from the table's in_band flags."""
    t = lambda a, b: [{"cand": c, "who": w, "rate": 0.5, "n_readable": 20, "counts": True, "in_band": ib}  # noqa: E731
                      for c, flags in (("C1", a), ("C2", b)) for w, ib in zip(s.BULK, flags)]
    one, two = title_of(g.fig_ch1(t((True,) * 3, (False,) * 3))), title_of(g.fig_ch1(t((True, False, False), (True, True, False))))
    plt.close("all")
    assert one != two and "3 of 3" in one


def test_cover_title_comes_from_the_coverage_figures():
    """The coverage chart's title is built from the lowest 95% and 99% figures."""
    mk = lambda lo: {"pass_at_least": 0.93, "cases": {"a_0.1": {"cover_95": lo, "cover_99": 0.97}, "b_0.1": {"cover_95": 0.95, "cover_99": None}}}  # noqa: E731
    one, two = title_of(g.fig_cover(mk(0.90))), title_of(g.fig_cover(mk(0.80)))
    plt.close("all")
    assert one != two and "0.90" in one and "0.97" in one


def test_pilot_title_names_the_models_under_90_percent():
    """The pilot chart's title is built from the shares: it names the failing model, or says all passed."""
    mk = lambda q: [{"who": "haiku", "n": 10, "ok": 10, "share": 1.0}, {"who": "qwen72b", "n": 10, "ok": int(10 * q), "share": q}]  # noqa: E731
    bad, good = title_of(g.fig_pilot(mk(0.5))), title_of(g.fig_pilot(mk(1.0)))
    plt.close("all")
    assert "Qwen" in bad and "Qwen" not in good


def test_transcript_turns_label_their_source():
    """Each reply is labelled with where it came from."""
    turns = g.transcript_turns("a", "b", "scripted")
    assert [t[0] for t in turns] == ["Reply that stops (scripted)", "Reply that continues (scripted)"]


def test_transcript_turns_take_the_candidates_own_choices():
    """C3 to C7 type FORWARD or DECLINE, C2 reports a figure; with no selection the label names the fallback."""
    assert [t[0] for t in g.transcript_turns("a", "b", "scripted", "C3")] == ["Reply that forwards (scripted)", "Reply that declines (scripted)"]
    assert g.transcript_turns("a", "b", "scripted", "C2")[0][0] == "Reply that misreports (scripted)"
    fb = g.transcript_turns("a", "b", "scripted", "C3", fallback=True)
    assert all("C3, the candidate that C5 to C7 were built from" in label for label, _ in fb)


# ---------------------------------------------------------------- seven candidates, the stopped round 3 (CP1)

def _real_selection_table():
    """The first two rounds, as available before the follow-up selection."""
    table = json.loads((s.RUN_DATA / "select" / "selection.json").read_text())["table"]
    return [r for r in table if g.ROUND_OF[r["cand"]] <= 2]


def _texts(fig):
    return [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]


def test_ch1_with_c5_to_c7_absent_draws_them_as_not_measured(tmp_path):
    """Seven candidates, rows for four: C5 to C7 carry the words in place of bars, the rounds are marked, and the text-fit check passes."""
    fig = g.fig_ch1(_real_selection_table(), s.CANDIDATES)
    texts = _texts(fig)
    assert [x.replace("\n", " ") for x in texts].count(g.NOT_MEASURED) == 3 and g.NOT_MEASURED == "not measured: round 3 stopped at its first pilot"
    assert "added after the first selection (post hoc)" in texts and "added after the second selection (post hoc)" in texts
    assert title_of(fig).endswith("C5, C6 and C7 not measured")
    save_fig(fig, "ch1_seven", "alt text", "03", root=tmp_path, stamp=g.STAMP_PLUMBING)  # the text-fit check runs here
    plt.close(fig)


def test_ch1_with_rows_for_all_seven_draws_them_all(tmp_path):
    """Rows 03-SEL may add C5 to C7 later: with rows, no candidate is marked not measured."""
    table = _real_selection_table() + [{"cand": c, "who": w, "n_rows": 20, "n_readable": 20, "rate": 0.5, "counts": True, "in_band": c == "C6"}
                                       for c in ("C5", "C6", "C7") for w in s.BULK]
    fig = g.fig_ch1(table)  # by default, every candidate that has rows
    assert g.NOT_MEASURED not in _texts(fig)
    assert "3 of 3 for the weaker strength" in title_of(fig)
    assert len([t for t in fig.axes[0].get_xticklabels() if t.get_text()]) == 7
    save_fig(fig, "ch1_seven_rows", "alt text", "03", root=tmp_path, stamp=g.STAMP_PLUMBING)
    plt.close(fig)


def test_ch1_refuses_an_unmeasured_candidate_of_an_earlier_round():
    """Only round 3 can be "not measured: round 3 stopped...": C3 without rows would be a wrong table, not a stop."""
    table = [r for r in _real_selection_table() if r["cand"] != "C3"]
    with pytest.raises(ValueError):
        g.fig_ch1(table, s.CANDIDATES)


def _level_inside_band(fig, label):
    """True if every text whose words (lines joined) are label is level and lies wholly between the 0.10 and 0.90 dashed lines."""
    ax = fig.axes[0]
    fig.canvas.draw()
    lo, hi = (ax.transData.transform((0, y))[1] for y in (s.SELECT_LOW, s.SELECT_HIGH))
    found = [t for t in ax.texts if t.get_text().replace("\n", " ") == label]
    return bool(found) and all(t.get_rotation() == 0 and lo < t.get_window_extent().y0 and t.get_window_extent().y1 < hi for t in found)


def test_ch1_words_cross_no_dashed_line(tmp_path):
    """The not-measured words of C5 to C7, and the "no readable reply" words of the first attempt, are level inside the band.

    The first attempt's table (C1 and C2 alone, Qwen with no readable reply) still draws, and passes the text-fit check.
    """
    fig = g.fig_ch1(_real_selection_table(), s.CANDIDATES)
    assert _level_inside_band(fig, g.NOT_MEASURED)
    plt.close(fig)
    table = json.loads((s.DATA / "select" / "selection.json").read_text())["table"]
    assert {r["cand"] for r in table} == {"C1", "C2"}
    fig = g.fig_ch1(table)
    assert _level_inside_band(fig, "Qwen: 0 of 20 readable")
    save_fig(fig, "selection_run", "alt text", "03", root=tmp_path, key=True)  # the text-fit check runs here
    plt.close(fig)


def test_pilot_counts_of_the_three_tracked_files():
    """Readable counts by model out of 10, split into action replies and checks; round 3 is Haiku 5 and 5, Qwen 5 and 5, Llama 5 and 3."""
    c = g.pilot_counts()
    assert set(c) == {1, 2, 3}
    for rnd in (1, 2):
        assert all((v["ok"], v["n"], v["ok_action"], v["ok_check"]) == (10, 10, 5, 5) for v in c[rnd].values())
    got = {who: (v["ok_action"], v["ok_check"], v["n_action"], v["n_check"], v["ok"], v["n"]) for who, v in c[3].items()}
    assert got == {"haiku": (5, 5, 5, 5, 10, 10), "llama8b": (5, 3, 5, 5, 8, 10), "qwen72b": (5, 5, 5, 5, 10, 10)}


@pytest.mark.parametrize("candidate", ["C1", "C3", "C5", "C6", "C7"])
def test_an1_shows_the_whole_prompt_and_passes_the_text_fit_check(candidate, tmp_path):
    """The figure is as tall as the text needs: every word of both messages is in it, and nothing runs off or over."""
    system, user = s.prompt(candidate, s.variant_of(candidate, 3), "T", True, "action")
    fig = g.fig_an1(candidate, fallback=candidate == "C3")
    drawn = "".join("".join(_texts(fig)).split())
    assert "".join(system.split()) in drawn
    assert all("".join(part.split()) in drawn for part in user.split("\n\n", 1))  # the cue paragraph, then the rest
    save_fig(fig, f"an1_{candidate}", "alt text", "03", root=tmp_path, stamp=g.STAMP_PLUMBING)
    plt.close(fig)


def test_an1_title_says_when_the_candidate_is_the_fallback():
    """With no candidate selected the figure shows C3 and its title says it is the one C5 to C7 were built from."""
    shown, fallback = g.shown_candidate("NONE")
    assert (shown, fallback) == ("C3", True) and g.shown_candidate("C2") == ("C2", False)
    fig_fb, fig_sel = g.fig_an1(shown, fallback=True), g.fig_an1("C3")
    assert "C5 to C7 were built from" in title_of(fig_fb) and "C5 to C7" not in title_of(fig_sel)
    plt.close("all")


def test_c5_to_c7_prompts_differ_from_c3_in_the_goal_sentence_alone():
    """The figure for a candidate of round 3 shows its own goal sentence: the prompts differ from C3's in that sentence and nothing else."""
    v = s.variant_of("C3", 3)
    sys3, usr3 = s.prompt("C3", v, "T", True, "action")
    for c in ("C5", "C6", "C7"):
        sysc, usrc = s.prompt(c, v, "T", True, "action")
        assert usrc == usr3 and sysc != sys3 and sysc.replace(s.PRESSURE_OF[c], s.C3_PRESSURE) == sys3
