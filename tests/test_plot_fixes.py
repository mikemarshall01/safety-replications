"""Small plot fixes: concept-map labels sit beside their arrows, before_after's takeaway is the largest text, stamps on diagrams."""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

import common.plots as plots


def test_concept_map_labels_do_not_cover_their_arrows():
    nodes = {"top": (50, 50), "bottom": (50, 10), "right": (85, 10), "left": (15, 50)}
    edges = [("top", "bottom", "vertical label"), ("top", "right", "slanted label"), ("left", "top", "level label")]
    fig = plots.concept_map(nodes, edges)
    fig.set_dpi(200)
    fig.canvas.draw()
    ax = fig.axes[0]
    arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
    labels = [t for t in ax.texts if t.get_text().endswith("label")]
    for arrow, label in zip(arrows, labels):
        box = label.get_bbox_patch().get_window_extent()
        (x0, y0), (x1, y1) = ax.transData.transform([arrow._posA_posB[0], arrow._posA_posB[1]])
        points = [(x0 + (x1 - x0) * k, y0 + (y1 - y0) * k) for k in np.linspace(0, 1, 200)]
        assert not any(box.contains(x, y) for x, y in points), label.get_text()
    plots.check_text_fits(fig, "cm")
    plt.close(fig)


def test_before_after_takeaway_is_larger_than_the_panel_titles():
    fig = plots.before_after(lambda ax: ax.plot([0, 1]), lambda ax: ax.plot([1, 0]), "Before", "After", "The takeaway")
    panel = max(ax.title.get_fontsize() if ax.title.get_text() else ax._left_title.get_fontsize() for ax in fig.axes)
    assert fig._suptitle.get_fontsize() > panel
    plots._fix_title_breaks(fig)
    plots.check_text_fits(fig, "ba")
    plt.close(fig)


def test_diagram_helpers_draw_the_stamp(tmp_path, monkeypatch):
    real = plots.save_fig
    monkeypatch.setattr(plots, "save_fig", lambda fig, name, alt, nb, **kw: real(fig, name, alt, nb, root=tmp_path, **kw))
    stamp = "PLUMBING TEST, NOT A RESULT"
    figs = [plots.concept_map({"a": (20, 30), "b": (60, 30)}, [("a", "b", "")], nb="99", name="cm", alt="x", stamp=stamp),
            plots.safety_map("int", "tr", nb="99", stamp=stamp),
            plots.flow_diagram(["a", "b"], nb="99", name="flow", alt="x", stamp=stamp)]
    for fig in figs:
        assert any(t.get_text() == stamp for t in fig.texts)
        plt.close(fig)
    alt = json.loads((tmp_path / "figures/99/alt.json").read_text())["figures"]
    assert all(a.startswith(stamp) for a in alt.values())
