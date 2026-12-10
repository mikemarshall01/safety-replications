"""Tests of studies/figs17.py on made-up tables (the scripted cases of valence17), drawn into a temporary folder."""
import numpy as np
import pandas as pd
import pytest

from common.plots import save_fig
from studies import figs17 as F
from studies import valence17 as V


def _trials(name):
    t = V.scripted_tables(name)["trials"]
    cache = t[(t.condition == "valence") & (t.draw == 0) & t.dose_mult.isin([-2, 2]) & (t.model == "gemma2b")]
    return pd.concat([t, cache.assign(condition="cache_open"), cache.assign(condition="cache_closed")], ignore_index=True)


def _proj():
    rng = np.random.default_rng(1)
    return pd.DataFrame([{"model": "m", "side": s, "split": sp, "projection": float(x)} for s, sign in (("positive", 1), ("negative", -1))
                         for sp, n in (("build", 16), ("validation", 4)) for x in sign * rng.uniform(0.2, 2, n)])


def _planted():
    return pd.DataFrame([{"case": c, "dose": d, "trials": 10, "share": s, "lo": max(s - 0.2, 0), "hi": min(s + 0.2, 1)}
                         for c, d, s in (("planted vector", 1.0, 1.0), ("planted vector", -1.0, 0.0), ("zero vector", 1.0, 0.5), ("zero vector", -1.0, 0.5))])


DRAWN = {"ch1": F.fig_ch1, "ch2": F.fig_ch2, "ba1": F.fig_ba1, "ch3": F.fig_ch3, "ch4": F.fig_ch4, "ch5": F.fig_ch5}


def test_every_figure_draws_and_fits(tmp_path):
    """Bug caught: a figure that fails the text-fit check or cannot be drawn from the saved tables. Expected: every function saves."""
    t = _trials("ramp")
    figs = {name: fn(t) for name, fn in DRAWN.items()}
    figs |= {"pipeline": F.pipeline_figure(F.STAMP_PLUMBING), "concept": F.concept_figure(F.STAMP_PLUMBING), "wf2": F.fig_wf2(), "an1": F.fig_an1(),
             "an2": F.fig_an2(_proj()), "scorecard": F.scorecard_figure(V.verdicts(V.scripted_tables("ramp")), "t"),
             "planted": F.planted_figure(_planted(), "planted")}
    for name, fig in figs.items():
        assert save_fig(fig, name, "alt", "17", root=tmp_path, stamp=F.STAMP_PLUMBING).exists()


@pytest.mark.parametrize("name", sorted(DRAWN))
def test_titles_follow_the_numbers(name):
    """Bug caught: a title typed in rather than built from the table. Expected: a ramp table and a flat table give different titles."""
    a, b = DRAWN[name](_trials("ramp")), DRAWN[name](_trials("flat"))
    assert a.axes[0].get_title(loc="left") != b.axes[0].get_title(loc="left") or a.axes[0].get_title() != b.axes[0].get_title()


def test_cache_title_says_it_is_my_own_test():
    """Expected: the cache-only chart is titled as my own test, not the paper's procedure (the paper's test re-feeds a 12-turn session)."""
    fig = F.fig_ch5(_trials("ramp"))
    assert "my own cache-only test, not the paper's procedure" in (fig.axes[0].get_title(loc="left") + fig.axes[0].get_title()).lower()


def test_an2_title_counts_validation_statements():
    """Expected: all 8 made-up validation statements sit on the right side."""
    assert "8 of 8" in F.fig_an2(_proj()).axes[0].get_title(loc="left") + F.fig_an2(_proj()).axes[0].get_title()


def test_scorecard_shows_each_verdict_word():
    """Expected: the three overall verdicts of the scripted ramp case are drawn as held."""
    fig = F.scorecard_figure(V.verdicts(V.scripted_tables("ramp")), "t")
    assert sum(t.get_text() == "✓ held" for t in fig.axes[0].texts) >= 2


def test_an2_draws_each_model_on_its_own_axis():
    """Catches the real tables' two models being drawn on one strip. Expected: two panels, and the title counts 8 of 8 for each model."""
    two = pd.concat([_proj().assign(model="gemma2b"), _proj().assign(model="qwen15", projection=lambda d: d.projection / 4)], ignore_index=True)
    fig = F.fig_an2(two)
    title = fig.axes[0].get_title(loc="left")
    assert len(fig.axes) == 2 and "Gemma 2 2B 8 of 8" in title and "Qwen2.5-1.5B 8 of 8" in title


def test_draws_and_missing_figures_state_their_numbers():
    """Expected: the per-set chart's title lists the three planted set differences, and the missing chart's title names the planted worst cell (2 of 4 = 50%)."""
    verdict = V.verdicts(V.scripted_tables("ramp"))["P1"]["numbers"]["models"]
    title = F.fig_draws(verdict).axes[0].get_title(loc="left")
    assert all(f"{100 * v:+.0f}" in title for n in verdict.values() for v in n["per_draw"].values())
    t = pd.DataFrame({"model": "gemma2b", "condition": "valence", "draw": 0, "dose_mult": 2, "chose_steered": [1.0, 0.0, None, None]})
    assert "50%" in F.fig_missing(t).axes[0].get_title(loc="left")
