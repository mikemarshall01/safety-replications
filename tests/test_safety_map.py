"""safety_map draws the same four boxes in every notebook, marks this notebook and draws one arrow, and its text fits."""
import itertools
import json

import matplotlib.pyplot as plt
import pytest
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import common.plots as plots


@pytest.mark.parametrize("here, helps", list(itertools.permutations(plots.APPROACHES, 2)))
def test_every_pair_fits(here, helps):
    fig = plots.safety_map(here, helps)
    ax = fig.axes[0]
    assert sum(isinstance(p, FancyBboxPatch) for p in ax.patches) == 4
    assert sum(isinstance(p, FancyArrowPatch) for p in ax.patches) == 1
    plots.check_text_fits(fig, "safety_map")
    plt.close(fig)


def test_no_arrow_when_it_helps_its_own_approach():
    fig = plots.safety_map("beh", None)
    assert not any(isinstance(p, FancyArrowPatch) for p in fig.axes[0].patches)
    plt.close(fig)


def test_unknown_approach_is_refused():
    with pytest.raises(ValueError, match="unknown approach"):
        plots.safety_map("interpretability")


def test_saved_with_alt_text_that_names_both_boxes(tmp_path, monkeypatch):
    real = plots.save_fig
    monkeypatch.setattr(plots, "save_fig", lambda fig, name, alt, nb, **kw: real(fig, name, alt, nb, root=tmp_path, **kw))
    plt.close(plots.safety_map("int", "ov", nb="99"))
    alt = json.loads((tmp_path / "figures/99/alt.json").read_text())["figures"]["safety_map.png"]
    assert "understand the model's internals is filled" in alt and "to oversee and control it at run time" in alt
