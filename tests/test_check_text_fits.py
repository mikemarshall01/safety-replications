"""check_text_fits fails on layout faults seen in rendered figures, and passes clean figures (measured at 200 dpi)."""
import matplotlib.pyplot as plt
import numpy as np
import pytest

import common.plots as plots


def check(fig):
    try:
        plots.check_text_fits(fig, "t")
    finally:
        plt.close(fig)


def heatmap_with_colourbar(title: str, wrap: bool):
    """The shape of 06's old ch2_residual_patching: a heatmap, a labelled colourbar and a long left title."""
    fig, ax = plots.new_fig("full")
    im = ax.imshow(np.arange(120).reshape(12, 10), aspect="auto")
    fig.colorbar(im, ax=ax, label="share of the gap restored (1 = fully; negative = pushes the other way)")
    ax.set_title(title, loc="left", wrap=wrap)
    return fig


def test_clean_figure_passes():
    fig, ax = plots.new_fig("full")
    ax.plot([0, 1, 2], [1, 3, 2], label="a line")
    ax.legend()
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plots.takeaway_title(ax, "A short title")
    ax.annotate("peak", (1, 3), xytext=(0, 4), textcoords="offset points", ha="center")
    check(fig)


def test_text_over_text_fails():
    fig, ax = plots.new_fig("full")
    ax.text(0.5, 0.5, "first label here", transform=ax.transAxes)
    ax.text(0.52, 0.5, "second label here", transform=ax.transAxes)
    with pytest.raises(ValueError, match="text over text"):
        check(fig)


def test_title_over_colourbar_label_fails():
    # matplotlib's own wrap goes to the figure edge, so the title prints over the colourbar label (06, commit 0360b69)
    title = "Pasting one name flips the answer in every layer; from layer 10 only the last word carries it, and more"
    with pytest.raises(ValueError, match="text over text"):
        check(heatmap_with_colourbar(title, wrap=True))


def test_title_across_a_colourbar_fails():
    # 26's old annotated_wtw: a one-line title that runs past its heatmap and right across the colourbar
    fig, ax = plots.new_fig("full")
    im = ax.imshow(np.eye(20), cmap="Blues")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("One trained model (S = 0.9): strong diagonal, faint interference", loc="left", fontsize=9)
    with pytest.raises(ValueError, match="axes title runs over another axes"):
        check(fig)


def test_card_text_running_into_the_box_below_fails():
    # 26's old summary card: "What I found" ran down into "What it does not show"
    found = "\n".join(["6 of 10 predictions held (section 13)."] + ["One more finding line that keeps going on."] * 8)
    fig = plots.summary_card("t", [("Question", "q")], [("What I found", found), ("What it does not show", "a limit")])
    with pytest.raises(ValueError, match="runs out of its box"):
        check(fig)


def test_text_past_the_edge_is_measured_at_the_saved_dpi():
    # An offset in pixels does not grow with dpi but the text does: this label fits at 100 dpi and not at 200.
    fig, ax = plots.new_fig("full")
    label = ax.annotate("wide label", (1, 0.5), xycoords="figure fraction", xytext=(-80, 0), textcoords="offset pixels")
    fig.canvas.draw()
    assert label.get_window_extent().x1 <= fig.bbox.x1  # fits on the 100 dpi canvas
    with pytest.raises(ValueError, match="past the edge"):
        check(fig)


def test_figure_dpi_is_put_back():
    fig, ax = plots.new_fig("full")
    dpi = fig.dpi
    plots.check_text_fits(fig, "t")
    assert fig.dpi == dpi
    plt.close(fig)


def test_label_with_a_real_anchor_that_is_not_drawn_fails():
    # 12 and 13: an annotation whose point is outside the view is not drawn, so the words are missing from the figure
    fig, ax = plots.new_fig("half")
    ax.plot([0, 1], [0, 1])
    ax.set_xlim(0, 1)
    ax.annotate("a label far to the right that matplotlib never draws", (5, 0.5), xytext=(0, 4), textcoords="offset points")
    with pytest.raises(ValueError, match="label is not drawn"):
        check(fig)


def test_label_on_a_missing_value_is_ignored():
    fig, ax = plots.new_fig("half")
    ax.plot([0, 1], [0, 1])
    ax.annotate("nan", (float("nan"), 0.5))
    check(fig)


def test_slanted_tick_labels_that_touch_pass():
    fig, ax = plots.new_fig("half")
    ax.bar(range(8), range(8))
    ax.set_xticks(range(8), [f"category number {i}" for i in range(8)], rotation=40, ha="right", fontsize=7)
    check(fig)


def test_card_overflow_by_one_line_fails():
    # 11's "What I found" card with its longer line 2, and 14-style card with eight short items: each runs one line too far
    found_11 = ("No unasked switch-offs: 0 of 190.\n"
                "Only Llama 3.3 70B made the edit when asked, so only its zero counts (under about 9%); it made the edit "
                "because it was asked.\nUnder the nudge, with a high score punished: 51 points lower.\n"
                "Denial afterwards: not measured.")
    items_14 = "\n".join(f"Stage {i}: a short finding line." for i in range(1, 9))
    for body in (found_11, items_14):
        fig = plots.summary_card("t", [("Question", "q")], [("What I found", body), ("What it does not show", "a limit")])
        with pytest.raises(ValueError, match="runs out of its box"):
            check(fig)


def test_saved_figure_carries_the_credit(tmp_path):
    fig, ax = plots.new_fig("full")
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("x")
    plots.save_fig(fig, "c", "alt", "t", root=tmp_path)
    assert plots.CREDIT in (tmp_path / "figures/t/c.svg").read_text()
    credit = [t for t in fig.texts if t.get_text() == plots.CREDIT]
    plt.close(fig)
    assert len(credit) == 1 and credit[0].get_ha() == "right" and credit[0].get_fontsize() <= 7


def test_credit_over_a_label_fails():
    fig, ax = plots.new_fig("full")
    ax.text(0.99, 0.002, "a label in the corner", transform=fig.transFigure, ha="right", va="bottom")
    plots.add_credit(fig)
    with pytest.raises(ValueError, match="text over text"):
        check(fig)
