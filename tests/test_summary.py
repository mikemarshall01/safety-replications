"""The one-page summaries: summary_card keeps its boxes whole, summary_page builds the 1400 x 1800 page from saved figures."""
import matplotlib.pyplot as plt
import pytest
from matplotlib.patches import FancyBboxPatch

import common.plots as plots


def test_summary_card_boxes_are_not_cut_and_text_stays_in_its_box():
    fig = plots.summary_card("Title", [("Question", "q " * 30), ("What I did", "d " * 30)],
                             [("What I found", "f " * 30), ("What it does not show", "n " * 30)], footer="footer")
    fig.set_dpi(200)
    fig.canvas.draw()
    ax = fig.axes[0]
    inside = ax.bbox
    for p in ax.patches:
        if isinstance(p, FancyBboxPatch):
            b = p.get_window_extent()
            assert inside.x0 <= b.x0 and b.x1 <= inside.x1 and inside.y0 <= b.y0 and b.y1 <= inside.y1
    plots.check_text_fits(fig, "card")  # every body stays inside its own box
    plt.close(fig)


def saved_inputs(tmp_path):
    """A pipeline diagram and three charts saved the way a notebook saves them (synthetic, for layout only)."""
    pipe = plots.flow_diagram(["collect", "score", "compare", "report"], title="Four steps")
    pipe_png = plots.save_fig(pipe, "setup", "Four boxes.", nb="99", root=tmp_path)
    plt.close(pipe)
    charts = []
    for i in range(3):
        fig, ax = plots.new_fig("full")
        ax.plot([0, 1, 2], [i, i + 1, i])
        plots.takeaway_title(ax, f"Synthetic chart {i}")
        charts.append(plots.save_fig(fig, f"chart{i}", "A line.", nb="99", root=tmp_path))
        plt.close(fig)
    return pipe_png, charts


def page(pipe, charts, findings=("One finding.", "Another finding."), limits="One limit."):
    return plots.summary_page("Title", "What is the question?", pipe, charts, list(findings), limits)


@pytest.fixture
def inputs(tmp_path):
    return saved_inputs(tmp_path)


@pytest.mark.parametrize("n", [2, 3])
def test_summary_page_is_1400_by_1800_and_byte_stable(tmp_path, inputs, n):
    from PIL import Image
    pipe, charts = inputs

    def draw():
        fig = plots.summary_page("Title", "What is the question?", pipe, charts[:n], ["One finding.", "Another."],
                                 "One limit.", footer="footer")
        png = plots.save_fig(fig, f"page{n}", "The page.", nb="99", root=tmp_path)
        plt.close(fig)
        return png.read_bytes(), png.with_suffix(".svg").read_bytes()
    first = draw()
    assert Image.open(tmp_path / "figures/99" / f"page{n}.png").size == (1400, 1800)
    assert draw() == first


def test_summary_page_refuses_the_wrong_shape(inputs):
    pipe, charts = inputs
    with pytest.raises(ValueError, match="two or three"):
        page(pipe, charts[:1])
    with pytest.raises(ValueError, match="single line"):
        page(pipe, charts[:2], findings=["two\nlines"])
    with pytest.raises(ValueError, match="one to five"):
        page(pipe, charts[:2], findings=["f"] * 6)


def test_summary_page_finding_too_long_for_one_line_fails(inputs):
    pipe, charts = inputs
    fig = page(pipe, charts[:2], findings=["a finding that goes on and on " * 6])
    with pytest.raises(ValueError, match="past the edge"):
        plots.check_text_fits(fig, "page")
    plt.close(fig)
