"""Behaviour added by the design review's patch (32ee41b) that had no test: the stage sign-off's mutations of each line
passed the whole suite. Each test fails if the line it names is taken out. Copy to tests/test_visual_patch.py."""
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import FancyArrowPatch
from PIL import Image

import common.plots as plots

# The 06 "cm_ideas" map as published: at 1f62579 one label sat in a node box and two labels touched.
NODES = {"Residual stream": (14, 48), "Attention head": (14, 30), "Logit difference\n(the score)": (14, 12),
         "Clean and corrupted\nrun": (40, 48), "Activation\npatching": (40, 30), "Mean ablation": (40, 12),
         "Path patching": (64, 40), "Circuit": (64, 22), "Backup behaviour": (64, 6),
         "05 Reading\ninternals": (89, 52), "07 One direction\nfor no": (89, 38), "08 Steering with\na vector": (89, 24),
         "Concept atlas\n(my programme)": (89, 8)}
EDGES = [("Attention head", "Residual stream", "writes to"), ("Clean and corrupted\nrun", "Activation\npatching", "supplies"),
         ("Logit difference\n(the score)", "Activation\npatching", "measures"), ("Attention head", "Activation\npatching", "is swapped by"),
         ("Activation\npatching", "Path patching", "refined into"), ("Activation\npatching", "Mean ablation", "compared with"),
         ("Path patching", "Circuit", "finds"), ("Mean ablation", "Backup behaviour", "reveals"),
         ("Circuit", "05 Reading\ninternals", "check for"), ("Circuit", "07 One direction\nfor no", "method for"),
         ("Circuit", "08 Steering with\na vector", "method for"), ("08 Steering with\na vector", "Concept atlas\n(my programme)", "feeds")]


def _labels_and_arrows(fig):
    """Each label's white box and every arrow as points, in pixels at the saved dpi."""
    ax = fig.axes[0]
    with plots._at_saved_dpi(fig) as r:
        arrows = [ax.transData.transform(np.array(p._posA_posB)) for p in ax.patches if isinstance(p, FancyArrowPatch)]
        arrows = [p0 + (p1 - p0) * np.linspace(0, 1, 2000)[:, None] for p0, p1 in arrows]
        labels = [(t.get_text(), t.get_bbox_patch().get_window_extent(r)) for t in ax.texts if t.get_bbox_patch() is not None]
    return labels, arrows


def test_no_map_label_is_cut_by_an_arrow_or_touches_another_label():
    fig = plots.concept_map(NODES, EDGES, highlight=["Activation\npatching"], title="Activation patching is the tool; the circuit is what it finds")
    labels, arrows = _labels_and_arrows(fig)
    assert len(labels) == 12 and len(arrows) == 12
    for text, b in labels:
        cut = [bool(((p[:, 0] > b.x0) & (p[:, 0] < b.x1) & (p[:, 1] > b.y0) & (p[:, 1] < b.y1)).any()) for p in arrows]
        assert not any(cut), text
    for i, (ta, a) in enumerate(labels):
        for tb, b in labels[i + 1:]:
            assert not (min(a.x1, b.x1) > max(a.x0, b.x0) and min(a.y1, b.y1) > max(a.y0, b.y0)), (ta, tb)
    plt.close(fig)


def test_saved_png_has_no_software_field(tmp_path):
    fig, ax = plots.new_fig("half")
    ax.plot([0, 1], [0, 1])
    png = plots.save_fig(fig, "t", "a line", "99", root=tmp_path)
    assert "Software" not in Image.open(png).info
    plt.close(fig)


def test_a_character_with_no_glyph_fails():
    fig, ax = plots.new_fig("half")
    ax.plot([0, 1], [0, 1])
    ax.text(0.5, 0.5, "漢")  # a Chinese character: not in Inter or DejaVu Sans
    with pytest.raises(ValueError, match="cannot be drawn"):
        plots.check_text_fits(fig, "t")
    plt.close(fig)


def test_slanted_labels_fail_only_when_they_touch():
    fig, ax = plots.new_fig("half")
    ax.plot([0, 1], [0, 1])
    ax.text(0.5, 0.5, "a slanted label of some length", rotation=30, ha="center", va="center")
    ax.text(0.5, 0.5, "another slanted label on top of it", rotation=30, ha="center", va="center")
    with pytest.raises(ValueError, match="text over text"):
        plots.check_text_fits(fig, "t")
    plt.close(fig)
    fig, ax = plots.new_fig("full")  # slanted tick labels side by side: their upright boxes overlap, the letters do not
    ax.bar(range(8), range(8))
    ax.set_xticks(range(8), [f"a long tick label {i}" for i in range(8)], rotation=40, ha="right", rotation_mode="anchor")
    plots.check_text_fits(fig, "t")
    plt.close(fig)
