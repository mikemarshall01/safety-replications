"""takeaway_title wraps at the edge of its axes, with even lines, and save_fig fixes the breaks so layout and drawing agree."""
import matplotlib.pyplot as plt
import numpy as np

import common.plots as plots


def heatmap(sentence: str):
    fig, ax = plots.new_fig("full")
    im = ax.imshow(np.eye(12), aspect="auto")
    fig.colorbar(im, ax=ax, label="share of the gap lost")
    plots.takeaway_title(ax, sentence)
    return fig, ax


def test_title_wraps_at_the_axes_edge_not_the_figure_edge():
    fig, ax = heatmap("Pasting one name flips the answer in every layer; from layer 10 only the last word carries it")
    plots._fix_title_breaks(fig)
    fig.set_dpi(200)
    fig.canvas.draw()
    title = ax._left_title.get_window_extent()
    assert "\n" in ax._left_title.get_text()
    assert title.x1 <= ax.bbox.x1 + 2
    plots.check_text_fits(fig, "t")
    plt.close(fig)


def test_wrapped_lines_are_even_with_no_lone_word():
    fig, ax = heatmap("Direct effect only: the name movers rank 1, 3 and 5; head 10.7 pushes the other way on its own")
    plots._fix_title_breaks(fig)
    lines = ax._left_title.get_text().split("\n")
    assert len(lines) == 2 and min(len(l.split()) for l in lines) >= 4
    plt.close(fig)


def test_a_title_that_fits_is_left_alone():
    fig, ax = plots.new_fig("full")
    ax.plot([0, 1])
    plots.takeaway_title(ax, "Short and true\nwith a break I chose")
    plots._fix_title_breaks(fig)
    assert ax._left_title.get_text() == "Short and true\nwith a break I chose"
    plt.close(fig)


def test_saved_figure_is_byte_stable_with_a_wrapped_title(tmp_path):
    def draw():
        fig, _ = heatmap("Pasting one name flips the answer in every layer; from layer 10 only the last word carries it")
        png = plots.save_fig(fig, "wrapped", alt="alt", nb="99", root=tmp_path)
        plt.close(fig)
        return png.read_bytes(), png.with_suffix(".svg").read_bytes()
    assert draw() == draw()
