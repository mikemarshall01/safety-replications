"""safety_map draws the same five boxes in every notebook, marks this notebook, draws its arrows, and its text fits.

The map is one shared function in common.plots. Every notebook that draws a safety map calls it, and no copy is left.
"""
import itertools
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import common.plots as plots

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["Understand the\nmodel's internals", "Measure its\nbehaviour", "Shape it in\ntraining", "Oversee and control\nit at run time",
          "Consider its\nwelfare"]


def boxes(fig):
    return [p for p in fig.axes[0].patches if isinstance(p, FancyBboxPatch)]


def arrows(fig):
    return [p for p in fig.axes[0].patches if isinstance(p, FancyArrowPatch)]


@pytest.mark.parametrize("here, helps", list(itertools.permutations(plots.APPROACHES, 2)))
def test_every_pair_fits(here, helps):
    fig = plots.safety_map(here, helps)
    assert len(boxes(fig)) == 5 and len(arrows(fig)) == 1
    plots.check_text_fits(fig, "safety_map")
    plt.close(fig)


def test_five_boxes_with_the_agreed_labels_in_order():
    fig = plots.safety_map("int", "ov")
    box_text = [t.get_text() for t in fig.axes[0].texts if "\n" in t.get_text()]
    assert box_text == LABELS
    assert list(plots.APPROACHES.values()) == LABELS
    plt.close(fig)


def test_only_this_notebooks_box_is_filled():
    """Bug caught: the fill lands on another box, so the map marks the wrong approach as this notebook's."""
    from matplotlib.colors import to_hex
    for i, here in enumerate(plots.APPROACHES):
        fig = plots.safety_map(here, None)
        assert [j for j, b in enumerate(boxes(fig)) if to_hex(b.get_facecolor()) == to_hex(plots.ACCENT)] == [i]
        plt.close(fig)


def test_no_arrow_when_it_helps_its_own_approach():
    for helps in (None, "beh"):
        fig = plots.safety_map("beh", helps)
        assert not arrows(fig)
        plt.close(fig)


def test_unknown_approach_is_refused():
    with pytest.raises(ValueError, match="unknown approach"):
        plots.safety_map("interpretability")
    with pytest.raises(ValueError, match="unknown approach"):
        plots.safety_map("int", [("nope", "x")])


def test_several_arrows_and_extra_edges_fit_and_keep_their_labels():
    fig = plots.safety_map("int", [("tr", "measure internals during training"), ("ov", "read internals while it runs")],
                           edges=[("wf", "beh", "an edge from another box")])
    assert len(arrows(fig)) == 3
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert {"measure internals during training", "read internals while it runs", "an edge from another box"} <= set(texts)
    plots.check_text_fits(fig, "safety_map")
    plt.close(fig)


def test_welfare_box_is_a_valid_place_and_target():
    fig = plots.safety_map("wf", "ov")
    assert len(arrows(fig)) == 1
    plots.check_text_fits(fig, "safety_map")
    plt.close(fig)


def test_saved_with_alt_text_that_names_both_boxes(tmp_path, monkeypatch):
    real = plots.save_fig
    monkeypatch.setattr(plots, "save_fig", lambda fig, name, alt, nb, **kw: real(fig, name, alt, nb, root=tmp_path, **kw))
    plt.close(plots.safety_map("int", "ov", nb="99"))
    alt = json.loads((tmp_path / "figures/99/alt.json").read_text())["figures"]["safety_map.png"]
    assert "five approaches" in alt and "consider its welfare" in alt
    assert "understand the model's internals is filled" in alt and "to oversee and control it at run time" in alt


def test_every_notebook_that_draws_a_map_calls_the_shared_function_and_no_copy_is_left():
    """Bug caught: a notebook or a studies module keeps its own copy of the map, so one page says four boxes and the rest five."""
    notebooks = sorted((ROOT / "src").glob("[0-9][0-9]_*.py"))
    assert len(notebooks) >= 22
    drawing = [p for p in notebooks if re.search(r"\bsafety_map\(", p.read_text())]
    assert drawing == notebooks, [p.name for p in notebooks if p not in drawing]  # every page draws the map
    for p in drawing:
        text = p.read_text()
        assert re.search(r"^from common\.plots import \(?[^)]*\bsafety_map\b", text, flags=re.M | re.S), f"{p.name} does not import common.plots.safety_map"
        assert not re.search(r"^\s*def \w*safety_map\w*\(", text, flags=re.M), f"{p.name} defines its own map"
        assert "Oversee and control" not in text, f"{p.name} spells out the map's boxes"
    for p in [*(ROOT / "studies").glob("*.py"), *(ROOT / "scripts").glob("*.py")]:
        text = p.read_text()
        assert not re.search(r"^\s*def \w*safety_map\w*\(", text, flags=re.M), f"{p.name} defines a copy of the map"
        assert "Oversee and control" not in text, f"{p.name} spells out the map's boxes"
    for p in (ROOT / "common").glob("*.py"):
        if p.name != "plots.py":
            assert "Oversee and control" not in p.read_text(), f"{p.name} spells out the map's boxes"
