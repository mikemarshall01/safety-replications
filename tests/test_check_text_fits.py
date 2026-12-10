"""check_text_fits fails on layout faults seen in rendered figures, and passes clean figures (measured at 200 dpi)."""
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.transforms import Affine2D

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


def save_plain(root, name="c"):
    fig, ax = plots.new_fig("full")
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("x")
    plots.save_fig(fig, name, "alt", "t", root=root)
    return fig


def test_saved_figure_carries_the_credit(tmp_path):
    """Catches a credit that is missing from the SVG, or a logo that is drawn twice or without its image."""
    fig = save_plain(tmp_path)
    svg = (tmp_path / "figures/t/c.svg").read_text()
    marks = [a for a in fig.axes if a.get_gid() == "credit-mark"]
    credit = [t for t in fig.texts if t.get_gid() == "credit"]
    plt.close(fig)
    assert plots.CREDIT in svg and "<image" in svg
    assert len(marks) == 1 and len(marks[0].images) == 1 and not marks[0].axison
    assert len(credit) == 1 and credit[0].get_ha() == "right" and credit[0].get_fontsize() <= 7
    assert credit[0].get_text().endswith(plots.CREDIT) and credit[0].get_alpha() == 0.45


def test_credit_text_covers_the_logo(tmp_path):
    """Catches a logo that sticks out of the credit text's box: check_text_fits would then miss a label under the logo."""
    fig = save_plain(tmp_path)
    mark = next(a for a in fig.axes if a.get_gid() == "credit-mark")
    credit = next(t for t in fig.texts if t.get_gid() == "credit")
    with plots._at_saved_dpi(fig) as renderer:
        text_box, logo_box = credit.get_window_extent(renderer), mark.get_window_extent(renderer).frozen()  # frozen: read at 200 dpi
    plt.close(fig)
    assert text_box.x0 - 0.5 <= logo_box.x0 and logo_box.x1 <= text_box.x1 + 0.5
    assert text_box.y0 - 0.5 <= logo_box.y0 and logo_box.y1 <= text_box.y1 + 0.5
    assert logo_box.x1 < text_box.x1 - 40  # and the handle itself starts to the right of the logo


def test_saving_twice_gives_the_same_svg(tmp_path):
    """Catches an embedded logo (or its id) that changes between runs and so makes every figure's SVG differ."""
    plt.close(save_plain(tmp_path / "a"))
    plt.close(save_plain(tmp_path / "b"))
    assert (tmp_path / "a/figures/t/c.svg").read_bytes() == (tmp_path / "b/figures/t/c.svg").read_bytes()


def test_save_fig_with_a_label_in_the_corner_moves_the_credit(tmp_path):
    """Catches the logo being drawn at the old spot after the credit slid left of a label."""
    fig, ax = plots.new_fig("full")
    ax.plot([0, 1], [0, 1])
    ax.text(0.99, 0.002, "a label in the corner", transform=fig.transFigure, ha="right", va="bottom")
    plots.save_fig(fig, "m", "alt", "t", root=tmp_path)
    mark = next(a for a in fig.axes if a.get_gid() == "credit-mark")
    credit = next(t for t in fig.texts if t.get_gid() == "credit")
    with plots._at_saved_dpi(fig) as renderer:
        text_box, logo_box = credit.get_window_extent(renderer), mark.get_window_extent(renderer).frozen()  # frozen: read at 200 dpi
    plt.close(fig)
    assert text_box.x0 - 0.5 <= logo_box.x0 and logo_box.x1 <= text_box.x1 + 0.5


def test_credit_over_a_label_fails():
    fig, ax = plots.new_fig("full")
    ax.text(0.99, 0.002, "a label in the corner", transform=fig.transFigure, ha="right", va="bottom")
    plots.add_credit(fig)
    with pytest.raises(ValueError, match="text over text"):
        check(fig)


def test_an_outside_bottom_legend_under_the_credit_is_lifted_by_the_strip(tmp_path):
    """Catches the shape of 27's modes_over_time: a five-entry figure legend at loc="outside lower center" reaches under
    the credit, moving the credit left lands it on another entry, and the strip lifts the axes but not the legend, so
    save_fig raised. The strip must lift the legend too, and keep it clear of the axes."""
    fig, (a, b) = plots.new_fig("full", ncols=2, sharey=True)
    for i, name in enumerate(["the first level", "the second level", "the third level", "the fourth level"]):
        a.plot([0, 1], [i, i + 1], label=name)
    b.plot([0, 1], [0, 1], color="black", ls=":", label="closed form")
    for ax in (a, b):
        ax.set_xlabel("time t (steps x 0.001)")
    h, lab = a.get_legend_handles_labels()
    h2, lab2 = b.get_legend_handles_labels()
    leg = fig.legend(h + h2, lab + lab2, loc="outside lower center", ncol=5, fontsize=7)
    plots.save_fig(fig, "legend", "alt", "t", root=tmp_path)
    plots.check_text_fits(fig, "legend")  # the saved state passes the check
    credit = next(t for t in fig.texts if t.get_gid() == "credit")
    with plots._at_saved_dpi(fig) as r:
        lb, cb = leg.get_window_extent(r), credit.get_window_extent(r)
        labels_y0 = min(ax.xaxis.label.get_window_extent(r).y0 for ax in (a, b))
    plt.close(fig)
    assert lb.y0 >= cb.y1 - 0.5  # the legend sits above the credit
    assert lb.y1 <= labels_y0 + 0.5  # and below the axis labels


def test_a_label_touching_the_logo_fails_and_save_fig_moves_the_credit(tmp_path):
    """Catches the shape of 28's ba2_dependence: an x label whose box ends 0.6 px inside the credit's left end passed the
    text-over-text rule (which allows 8 px), but the logo fills its box to the edge and the label's last glyph reaches its own
    box edge, so the two inks met."""
    fig, ax = plots.new_fig("full")
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("x")
    plots.add_credit(fig)
    credit = next(t for t in fig.texts if t.get_gid() == "credit")
    with plots._at_saved_dpi(fig) as r:
        cb = credit.get_window_extent(r)
    fig.text((cb.x0 + 0.6) / fig.bbox.width * fig.dpi / 200, 0.004, "checkpoint", ha="right", va="bottom")
    with pytest.raises(ValueError, match="too close to the credit logo"):
        plots.check_text_fits(fig, "t")
    plots.save_fig(fig, "touch", "alt", "t", root=tmp_path)
    mark = next(a for a in fig.axes if a.get_gid() == "credit-mark")
    label = next(t for t in fig.texts if t.get_text() == "checkpoint")
    with plots._at_saved_dpi(fig) as r:
        logo, lab = mark.get_window_extent(r).frozen(), label.get_window_extent(r)
    plt.close(fig)
    assert logo.x1 + 4 <= lab.x0 or logo.x0 >= lab.x1 + 4 or logo.y0 >= lab.y1 + 4 or logo.y1 + 4 <= lab.y0  # clear of the label


def test_drawing_the_logo_does_not_move_the_axes(tmp_path, monkeypatch):
    """Catches an extra layout pass from drawing the logo: with square heatmaps under constrained layout (15's data_table)
    one more draw shifted the axes by a few pixels, so every such figure changed beyond its corner."""
    def make():
        fig, axs = plots.new_fig("full", ncols=2)
        for ax in axs:
            ax.imshow(np.arange(113 * 113).reshape(113, 113) % 113, origin="lower")
            ax.set_title("30% of pairs to train on (dots)")
            ax.set_xlabel("b")
        return fig
    fig = make()
    plots.save_fig(fig, "a", "alt", "t", root=tmp_path)
    with_logo = [ax.get_position().bounds for ax in fig.axes if ax.get_gid() != "credit-mark"]
    plt.close(fig)
    monkeypatch.setattr(plots, "_draw_credit_mark", lambda fig: None)
    fig = make()
    plots.save_fig(fig, "b", "alt", "t", root=tmp_path)
    without = [ax.get_position().bounds for ax in fig.axes]
    plt.close(fig)
    assert np.allclose(with_logo, without, atol=1e-9)


def test_a_moved_credit_keeps_a_clear_gap_from_the_label(tmp_path):
    """Catches the shape of 28's ba2_dependence: the credit slid left of a corner label with only 4 px to spare, so the
    two read as one word ("mikemarshall01checkpoint"). The credit's box must end at least 16 px before the label's."""
    fig, ax = plots.new_fig("full")
    ax.plot([0, 1], [0, 1])
    label = ax.text(0.99, 0.004, "checkpoint", transform=fig.transFigure, ha="right", va="bottom")
    plots.save_fig(fig, "gap", "alt", "t", root=tmp_path)
    mark = next(a for a in fig.axes if a.get_gid() == "credit-mark")
    credit = next(t for t in fig.texts if t.get_gid() == "credit")
    with plots._at_saved_dpi(fig) as r:
        cb, lb, logo = credit.get_window_extent(r), label.get_window_extent(r), mark.get_window_extent(r).frozen()
    plt.close(fig)
    assert cb.x1 + 16 - 0.5 <= lb.x0
    assert logo.x1 <= cb.x1 and logo.x0 >= cb.x0 - 0.5  # the logo moved with the text


def test_a_credit_with_no_clear_place_among_the_labels_uses_the_strip(tmp_path):
    """Catches the shape of 27's plumbing figure: another label sits just far enough left of the x label that the credit
    fits between them with 4 px to spare but not 16, so it was squeezed between two labels. It must fall back to the
    strip under the axes, with the credit back in the corner."""
    fig, (a, b) = plots.new_fig("full", ncols=2)
    a.plot([0, 1], [0, 1])
    b.plot([0, 1], [0, 1])
    b.set_xlabel("a long label at the right-hand end of the axis", loc="right")
    plots.add_credit(fig)
    credit = next(t for t in fig.texts if t.get_gid() == "credit")
    with plots._at_saved_dpi(fig) as r:
        cw = credit.get_window_extent(r).width
        right_x0 = b.xaxis.label.get_window_extent(r).x0
        width = fig.bbox.width
    # the left label's right edge is 8 px from where the credit's left edge lands (16 px left of the x label): too close
    fig.text((right_x0 - 16 - cw - 8) / width, 0.004, "left label", ha="right", va="bottom")
    y0_before = b.get_position().y0
    plots.save_fig(fig, "strip", "alt", "t", root=tmp_path)  # runs check_text_fits on the final state
    y0_after = b.get_position().y0
    x_after = credit.get_position()[0]
    plt.close(fig)
    assert x_after == pytest.approx(0.995)  # back in the corner, not squeezed between labels
    assert y0_after > y0_before  # the axes rose to leave the strip


def test_saved_figure_has_the_text_boxes_that_check_text_fits_measured(tmp_path, monkeypatch):
    """Catches the saved figure drifting from the checked one: with square heatmaps under constrained layout, the
    layout ran again at save and moved the axes (and their titles and labels) by about 18 px in the PNG and 24 px in the
    SVG, so the check proved nothing about the saved files. Every text box in each saved draw must equal the last one
    the check measured: to 1 px at 200 dpi for the PNG, and to 3 px for the SVG (text is measured at 72 dpi there, where
    glyph widths differ by a few pixels; the layout shift it catches is 24 px)."""
    checked, saved = [], {}
    real = plots._layout_problems

    def record(fig, texts, renderer, tolerance_px):
        checked[:] = [(t.get_text(), t.get_window_extent(renderer).frozen()) for t in texts]
        return real(fig, texts, renderer, tolerance_px)

    def record_save(event):  # savefig draws at 200 dpi for the PNG and at 72 for the SVG; scale the SVG to 200 dpi
        fig = event.canvas.figure
        k = 200 / fig.dpi
        saved[fig.dpi] = [(t.get_text(), t.get_window_extent(event.renderer).frozen().transformed(Affine2D().scale(k)))
                          for t in fig.findobj(plt.Text) if t.get_visible() and t.get_text().strip()]

    monkeypatch.setattr(plots, "_layout_problems", record)
    fig, axs = plots.new_fig("full", ncols=2)
    for ax in axs:
        ax.imshow(np.arange(113 * 113).reshape(113, 113) % 113, origin="lower")
        ax.set_title("30% of pairs to train on (dots)")
        ax.set_xlabel("b")
    fig.canvas.mpl_connect("draw_event", record_save)
    plots.save_fig(fig, "a", "alt", "t", root=tmp_path)
    plt.close(fig)
    assert checked and set(saved) == {200, 72}  # a PNG draw and an SVG draw
    for dpi, boxes in saved.items():
        for text, box in checked:
            assert any(t == text and np.allclose(box.extents, b.extents, atol=1 if dpi == 200 else 3) for t, b in boxes), (
                f"{text!r}: the check measured {box.extents}, the {dpi} dpi save drew {[b.extents for t, b in boxes if t == text]}")
