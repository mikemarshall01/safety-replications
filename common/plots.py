"""Figure helpers: one style, fixed sizes, takeaway titles, flow diagram, transcripts, alt text."""
from __future__ import annotations

import json
import math
import textwrap
import warnings
from contextlib import contextmanager
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[1]
STYLE = Path(__file__).with_name("replications.mplstyle")
# Inter 4.1 is bundled (common/fonts, SIL OFL 1.1) so every machine draws the same picture with no system install.
FONT_DIR = Path(__file__).resolve().with_name("fonts")
FONT_FILES = ("Inter-Regular.ttf", "Inter-Bold.ttf", "Inter-Italic.ttf")


def register_fonts() -> None:
    """Add the bundled Inter files to matplotlib's font manager, ahead of any system copy.

    Raises if a file is missing or if matplotlib does not then resolve Inter to the bundled files: no silent fallback.
    """
    paths = [FONT_DIR / f for f in FONT_FILES]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"bundled font files missing: {missing}")
    fm = font_manager.fontManager
    n = len(fm.ttflist)
    for p in paths:
        fm.addfont(p)
    # addfont appends; put the bundled entries first so they win a tie with a system-installed Inter.
    fm.ttflist[:] = fm.ttflist[n:] + fm.ttflist[:n]
    fm._findfont_cached.cache_clear()  # findfont results may be cached from before registration
    for (weight, style), name in zip((("normal", "normal"), ("bold", "normal"), ("normal", "italic")), FONT_FILES):
        found = Path(font_manager.findfont(font_manager.FontProperties(family="Inter", weight=weight, style=style),
                                           fallback_to_default=False)).resolve()
        if found != FONT_DIR / name:
            raise RuntimeError(f"Inter {weight}/{style} resolved to {found}, not the bundled file {FONT_DIR / name}")


register_fonts()
ACCENT = "#0F5E5A"  # config value: the site accent. The site purple is still to be chosen; change it here only.
# Okabe-Ito colours (colour-blind safe). The site chart tokens are close but not identical.
SERIES = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
MARKERS = ["o", "s", "^", "D"]
LINESTYLES = ["-", "--", ":", "-."]


def series_style(i: int) -> dict:
    """Colour, marker and line style for series i, so a series looks the same in every chart."""
    return {"color": SERIES[i % 4], "marker": MARKERS[i % 4], "ls": LINESTYLES[i % 4]}
INK, MUTED, RULE = "#1A1A1A", "#5A5A5A", "#E4E1DA"
# Full width is 1400 x 720 px and half width is 700 x 600 px at 200 dpi (1400 px is the nbpipe maximum).
# The one-page summary (summary_page) is 1400 x 1800 px.
SIZES = {"full": (7.0, 3.6), "half": (3.5, 3.0), "page": (7.0, 9.0)}


def use_style() -> None:
    """Switch matplotlib to the shared style."""
    plt.style.use(STYLE)


def new_fig(size: str = "full", **kw):
    """Make a figure at one of the fixed sizes. Use constrained layout so nothing is cropped on export."""
    use_style()
    return plt.subplots(figsize=SIZES[size], layout="constrained", **kw)


def takeaway_title(ax, sentence: str) -> None:
    """Title that states the finding as a sentence, wrapped at the right edge of its axes.

    matplotlib wraps text at the figure edge, which lets a title run over a colourbar or the next panel. Its wrap width
    comes from Text._get_wrap_line_width, so this title gets its own: the distance from its start to the axes edge.
    save_fig then fixes the line breaks once the layout is done (see _fix_title_breaks).
    """
    t = ax.set_title(sentence, loc="left", wrap=True)
    t._get_wrap_line_width = lambda: ax.bbox.x1 - t.get_transform().transform(t.get_position())[0]


@contextmanager
def _at_saved_dpi(fig):
    """Draw the figure at the dpi the PNG is saved at, then put the figure's own dpi back."""
    dpi0 = fig.dpi
    saved = plt.rcParams["savefig.dpi"]
    fig.set_dpi(dpi0 if saved == "figure" else saved)
    try:
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message="Glyph .* missing from font")
                fig.canvas.draw()
        except UserWarning as e:  # matplotlib would draw an empty box for the character and carry on
            raise ValueError(f"a character cannot be drawn with the bundled fonts: {e}") from None
        yield fig.canvas.get_renderer()
    finally:
        fig.set_dpi(dpi0)


def _fix_title_breaks(fig) -> None:
    """Turn each takeaway title's wrap into fixed line breaks, measured after a full layout at the saved dpi.

    With a live wrap, the layout measures the title at the old axes width and the drawing wraps it at the new one, so a
    title near the limit can gain a line the layout made no room for. Fixed breaks make the two agree.
    """
    titles = [t for t in fig.findobj(Text) if "_get_wrap_line_width" in vars(t)]  # takeaway titles and before_after's
    if not titles:
        return
    with _at_saved_dpi(fig):
        breaks = [_balanced_breaks(t) for t in titles]
    for t, text in zip(titles, breaks):
        t.set_text(text)
        t.set_wrap(False)


def _balanced_breaks(t) -> str:
    """The title's wrapped text with the lines made as even as possible (no lone last word), for the same line count."""
    axes_edge = t._get_wrap_line_width
    wrapped = t._get_wrapped_text()
    lines = wrapped.count("\n")
    if lines == t.get_text().count("\n"):
        return wrapped  # it fits as written
    lo, hi = 1, int(axes_edge())  # the narrowest width that still gives the same number of lines
    while lo < hi:
        mid = (lo + hi) // 2
        t._get_wrap_line_width = lambda: mid
        if t._get_wrapped_text().count("\n") == lines:
            hi = mid
        else:
            lo = mid + 1
    t._get_wrap_line_width = lambda: hi
    balanced = t._get_wrapped_text()
    t._get_wrap_line_width = axes_edge
    return balanced


def _hidden_tick_labels(fig) -> set[int]:
    """ids of tick labels that are not drawn: axis switched off, or the tick lies outside the view."""
    hidden = set()
    for off in fig.findobj(lambda a: not a.get_visible()):  # text inside a hidden artist (a legend switched off) is not drawn
        hidden.update(id(t) for t in off.findobj(Text))
    for ax in fig.findobj(lambda a: hasattr(a, "xaxis") and hasattr(a, "yaxis")):  # every axes: fig.axes leaves out inset and secondary ones
        for axis in (ax.xaxis, ax.yaxis):
            if not ax.axison or not axis.get_visible():
                hidden.update(id(l) for l in axis.get_ticklabels(which="both"))
                hidden.update((id(axis.label), id(axis.offsetText)))
                continue
            lo, hi = sorted(axis.get_view_interval())
            span = (hi - lo) * 1e-9
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                outside = not lo - span <= tick.get_loc() <= hi + span
                for lab in (tick.label1, tick.label2):
                    if outside or not tick.get_visible() or not lab.get_visible():
                        hidden.add(id(lab))
    return hidden


def _turned_box(t, extent, renderer):
    """The four corners of the text's own box, turned with the text: same centre as its extent on the page."""
    rot = t.get_rotation()
    t.set_rotation(0)
    flat = Text.get_window_extent(t, renderer)
    t.set_rotation(rot)
    a = math.radians(rot)
    cx, cy = (extent.x0 + extent.x1) / 2, (extent.y0 + extent.y1) / 2
    u, v = np.array([math.cos(a), math.sin(a)]) * flat.width / 2, np.array([-math.sin(a), math.cos(a)]) * flat.height / 2
    return np.array([cx, cy]) + np.array([u + v, u - v, -u - v, -u + v])


def _depth(p, q) -> float:
    """How deep two turned boxes overlap: the smallest overlap along any of their edge directions (0 if they are apart)."""
    best = float("inf")
    for quad in (p, q):
        for k in range(2):
            edge = quad[k + 1] - quad[k]
            axis = np.array([-edge[1], edge[0]]) / (np.hypot(*edge) or 1.0)
            a, b = p @ axis, q @ axis
            best = min(best, min(a.max(), b.max()) - max(a.min(), b.min()))
    return max(best, 0.0)


def _layout_problems(fig, texts, renderer, tolerance_px: float) -> list[str]:
    """Text past the figure edge, text over text, box text out of its box, and axes titles run across another axes."""
    def label(t):
        return repr(t.get_text().replace("\n", " / ")[:40])

    def overlap(a, b) -> tuple[float, float]:
        return min(a.x1, b.x1) - max(a.x0, b.x0), min(a.y1, b.y1) - max(a.y0, b.y0)

    tol = tolerance_px
    ext = {id(t): Text.get_window_extent(t, renderer) for t in texts}  # the text alone, not an annotation's arrow
    problems = []
    def dollars(s):
        return s.count("$") - s.count(r"\$")
    for t in texts:  # matplotlib reads maths line by line: a break inside $...$ leaves one $ a line and prints the TeX source
        if dollars(t.get_text()) and dollars(t.get_text()) % 2 == 0 and any(dollars(ln) % 2 for ln in t.get_text().split("\n")):
            problems.append(f"line break inside a $...$ span: {label(t)}")
    edge = fig.bbox
    for t in texts:
        b = ext[id(t)]
        if b.x0 < edge.x0 - tol or b.x1 > edge.x1 + tol or b.y0 < edge.y0 - tol or b.y1 > edge.y1 + tol:
            problems.append(f"runs past the edge: {label(t)}")
    # Text over text. A text's box is the full line height, so neighbouring lines may touch: count an overlap only when it
    # is deeper than 4 x the tolerance (8 px at 200 dpi, a third of a line) every way. Slanted text gets a box turned with it.
    quad = {id(t): _turned_box(t, ext[id(t)], renderer) for t in texts}
    for i, a in enumerate(texts):
        for b in texts[i + 1:]:
            w, h = overlap(ext[id(a)], ext[id(b)])
            if w > 4 * tol and h > 4 * tol:
                depth = min(w, h) if a.get_rotation() % 90 == 0 and b.get_rotation() % 90 == 0 else _depth(quad[id(a)], quad[id(b)])
                if depth > 4 * tol:
                    problems.append(f"text over text: {label(a)} and {label(b)} ({w:.0f} x {h:.0f} px)")
    for c in [t for t in texts if t.get_gid() == "credit"]:  # the logo's ink fills its box to the edge, where a glyph's may reach
        logo = _credit_logo_box(ext[id(c)]).padded(2 * tol)  # too: keep every text box 2 x tol clear of it
        for t in texts:
            w, h = overlap(logo, ext[id(t)])
            if t is not c and w > 0 and h > 0:
                problems.append(f"text too close to the credit logo: {label(t)} and {label(c)}")
    boxes = [p.get_window_extent(renderer) for ax in fig.axes for p in ax.patches
             if isinstance(p, FancyBboxPatch) and p.get_visible()]
    for t in texts:  # text that starts inside a drawn box must end inside it (the smallest box that holds its anchor)
        x, y = t.get_transform().transform(t.get_unitless_position())
        holders = [e for e in boxes if e.x0 + tol <= x <= e.x1 - tol and e.y0 + tol <= y <= e.y1 - tol]  # on the edge is not inside
        if holders:
            e = min(holders, key=lambda e: e.width * e.height)
            b = ext[id(t)]
            if b.x0 < e.x0 - tol or b.x1 > e.x1 + tol or b.y0 < e.y0 - tol or b.y1 > e.y1 + tol:
                problems.append(f"runs out of its box: {label(t)}")
    axes = [ax for ax in fig.axes if ax.get_visible()]
    for ax in axes:  # an axes title that runs past its own axes and over another axes, or right across one (a colourbar)
        own = ax.get_window_extent(renderer)
        for t in (ax.title, ax._left_title, ax._right_title):
            if id(t) not in ext:
                continue
            b = ext[id(t)]
            if b.x1 <= own.x1 + tol and b.x0 >= own.x0 - tol:
                continue
            for other in axes:
                o = other.get_window_extent(renderer)
                w, h = overlap(b, o)
                across = b.x0 <= o.x0 and b.x1 >= o.x1 and (o.x0 >= own.x1 or o.x1 <= own.x0)
                if other is not ax and ((w > tol and h > tol) or across):
                    problems.append(f"axes title runs over another axes: {label(t)}")
                    break
    return problems


def _anchor_is_a_number(t) -> bool:
    try:
        return bool(np.isfinite(np.asarray(t.xy, dtype=float)).all())
    except (TypeError, ValueError):  # dates and categories: not nan
        return True


def check_text_fits(fig, name: str, tolerance_px: float = 2.0) -> None:
    """Raise if visible text would look broken in the saved PNG, measured at the dpi the file is saved at.

    It fails on: a font that is not bundled; text past the figure edge; text over other text; text that starts in a
    drawn box (FancyBboxPatch) and runs out of it; an axes title that runs past its axes over another axes.
    """
    with _at_saved_dpi(fig) as renderer:
        hidden = _hidden_tick_labels(fig)
        bad_fonts, texts, lost = [], [], []
        mpl_fonts = Path(matplotlib.get_data_path(), "fonts").resolve()
        for t in fig.findobj(Text):
            if not t.get_visible() or not t.get_text().strip():
                continue
            prop = t.get_fontproperties()
            found = Path(font_manager.findfont(prop)).resolve()
            if found.parent == FONT_DIR:  # a bundled face must be the one asked for: no silent nearest-weight substitute
                weight, style = font_manager.weight_dict.get(prop.get_weight(), prop.get_weight()), prop.get_style()
                wanted = {(400, "normal"): "Inter-Regular.ttf", (700, "normal"): "Inter-Bold.ttf",
                          (400, "italic"): "Inter-Italic.ttf", (400, "oblique"): "Inter-Italic.ttf"}.get((weight, style))
                if found.name != wanted:
                    bad_fonts.append(f"{t.get_text()[:30]!r} ({prop.get_weight()}, {style}) -> {found.name}")
            elif found.parent.parent != mpl_fonts:  # matplotlib's own DejaVu is the allowed fallback and monospace face
                bad_fonts.append(f"{t.get_text()[:30]!r} -> {found}")
            drawn = id(t) not in hidden and (t.axes is None or t.axes.get_visible())
            if isinstance(t, Annotation) and not t._check_xy(renderer):  # matplotlib skips an annotation whose point is out of view
                if drawn and _anchor_is_a_number(t):  # a label on a missing value (nan) is meant to vanish; any other is a mistake
                    lost.append(t.get_text()[:40])
                drawn = False
            if drawn and t.get_alpha() != 0.25:  # the stamp is meant to be large and to cross things: font rule only
                texts.append(t)
        if bad_fonts:
            raise ValueError(f"figure '{name}': text uses a font that is not bundled: {bad_fonts}")
        problems = [f"label is not drawn, its point is outside the axes: {t!r}" for t in lost]
        problems += _layout_problems(fig, texts, renderer, tolerance_px)
    if problems:
        raise ValueError(f"figure '{name}': " + "; ".join(problems))


CREDIT = "mikemarshall01"
CREDIT_LOGO = Path(__file__).resolve().with_name("assets") / "gh_181717.png"  # the GitHub mark, brand black #181717
CREDIT_ALPHA = 0.45
CREDIT_GAP = "\u2007\u2007\u2009\u2009"  # blank space at the start of the credit text for the logo (11.6 pt at 7 pt type) and a small gap
CREDIT_STRIP_IN = 0.14  # bottom margin kept free for the credit (inches)
CREDIT_GAP_PX = 16  # the space a moved credit keeps from any label, so it never reads as part of one (at the saved dpi)


def add_credit(fig) -> None:
    """Put the small image credit in the bottom-right corner of the figure margin (once). check_text_fits then treats
    it like any other text, so a collision with a label fails loudly. The text starts with blank space that
    _draw_credit_mark fills with the GitHub logo, so a label that would meet the logo meets the text too."""
    if not any(t.get_gid() == "credit" for t in fig.texts):
        t = fig.text(0.995, 0.004, CREDIT_GAP + CREDIT, fontsize=7, color="#181717", alpha=CREDIT_ALPHA, ha="right",
                     va="bottom")
        t.set_gid("credit")


def _credit_logo_box(box):
    """Where the logo goes in the credit text's box: at its left end, as tall as the text and square (the file is square)."""
    return Bbox.from_bounds(box.x0, box.y0, box.height, box.height)


def _draw_credit_mark(fig) -> None:
    """Draw the GitHub logo over the blank start of the credit text, as small axes of the text's height (once).

    Call it after the credit's final position is settled and the layout engine is off (save_fig does both). The axes has
    no subplot spec, so no layout engine moves it.
    """
    if any(a.get_gid() == "credit-mark" for a in fig.axes):
        return
    credit = next(t for t in fig.texts if t.get_gid() == "credit")
    logo = plt.imread(CREDIT_LOGO)
    dpi0 = fig.dpi  # measured at the saved dpi without a draw: the layout is frozen, so the text's box is final as it stands
    fig.set_dpi(dpi0 if plt.rcParams["savefig.dpi"] == "figure" else plt.rcParams["savefig.dpi"])
    try:
        box = _credit_logo_box(credit.get_window_extent(fig.canvas.get_renderer()))
        width, height = fig.bbox.width, fig.bbox.height
    finally:
        fig.set_dpi(dpi0)
    ax = fig.add_axes((box.x0 / width, box.y0 / height, box.width / width, box.height / height))
    ax.set_gid("credit-mark")
    ax.set_in_layout(False)
    ax.imshow(logo, alpha=CREDIT_ALPHA, aspect="equal")
    ax.set_axis_off()


def move_credit_left(fig) -> None:
    """Slide the credit left until its right edge is CREDIT_GAP_PX clear of the leftmost text it overlaps (labels are
    never moved or shrunk). Raises ValueError if the moved credit would still sit within that gap of another text."""
    credit = next(t for t in fig.texts if t.get_gid() == "credit")
    with _at_saved_dpi(fig) as renderer:
        box = credit.get_window_extent(renderer).padded(4)  # the clearance the text check keeps around the logo
        others = [Text.get_window_extent(t, renderer) for t in fig.findobj(Text)
                  if t is not credit and t.get_visible() and t.get_text().strip()]
        hit = [b for b in others if min(b.x1, box.x1) > max(b.x0, box.x0) and min(b.y1, box.y1) > max(b.y0, box.y0)]
        if not hit:
            return
        credit.set_x((min(b.x0 for b in hit) - CREDIT_GAP_PX) / fig.bbox.width)
        moved = credit.get_window_extent(renderer).padded(CREDIT_GAP_PX - 0.01)  # 0.01 px of rounding: a label exactly CREDIT_GAP_PX away is clear
        if any(min(b.x1, moved.x1) > max(b.x0, moved.x0) and min(b.y1, moved.y1) > max(b.y0, moved.y0) for b in others):
            raise ValueError("credit: no clear place left of the labels (mikemarshall01)")


def reserve_credit_strip(fig) -> None:
    """Keep the axes out of the credit's strip at the bottom of a constrained-layout figure (used when it would collide)."""
    engine = fig.get_layout_engine()
    if engine is not None and "rect" in engine.get():
        h = fig.get_figheight()
        engine.set(rect=(0, CREDIT_STRIP_IN / h, 1, 1 - CREDIT_STRIP_IN / h))
        for leg in fig.legends:  # loc="outside lower ...": the layout keeps room for it above the strip, so lift it by the strip
            if leg._outside_loc == "lower" and leg._bbox_to_anchor is None and not getattr(leg, "_above_credit", False):
                leg.borderaxespad += CREDIT_STRIP_IN * 72 / leg._fontsize  # borderaxespad is in units of its font size
                leg._above_credit = True


def save_fig(fig, name: str, alt: str, nb: str, key: bool = False, root: Path = ROOT, stamp: str | None = None) -> Path:
    """Write figures/<nb>/<name>.png (200 dpi) and .svg, and record the alt text in figures/<nb>/alt.json.

    stamp (for example "PILOT, NOT A FINDING") is drawn large across the figure and put first in the alt text.
    """
    if stamp:
        fig.text(0.5, 0.5, stamp, rotation=18, fontsize=26, color="grey", alpha=0.25, ha="center", va="center",
                 fontweight="bold")
        alt = f"{stamp}. {alt}"
    _fix_title_breaks(fig)
    add_credit(fig)
    try:
        check_text_fits(fig, name)
    except ValueError as e:
        if CREDIT not in str(e):
            raise
        try:  # the credit met a label: slide it left of that label; failing that, make room under the axes
            move_credit_left(fig)
            check_text_fits(fig, name)
        except ValueError:
            fig.texts[[t.get_gid() for t in fig.texts].index("credit")].set_x(0.995)
            reserve_credit_strip(fig)
            check_text_fits(fig, name)
    fig.set_layout_engine("none")  # the check measured the settled layout; a layout run at save would move the axes again
    _draw_credit_mark(fig)
    out = root / "figures" / nb
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"{name}.png"
    fig.savefig(png, dpi=200, metadata={"Software": None})  # no version string in the file
    with plt.rc_context({"svg.hashsalt": f"{nb}/{name}"}):  # fixed salt and no date: the same figure writes the same bytes
        fig.savefig(out / f"{name}.svg", metadata={"Date": None})
    alt_path = out / "alt.json"
    data = json.loads(alt_path.read_text()) if alt_path.exists() else {"figures": {}, "key_figure": None}
    data["figures"][f"{name}.png"] = alt
    if key:
        data["key_figure"] = f"{name}.png"
    alt_path.write_text(json.dumps(data, indent=2) + "\n")
    return png


def interval_points(ax, labels, estimates, lows, highs, horizontal: bool = False, colour: str = SERIES[0]):
    """Point estimates with interval bars. Annotates each estimate with its number."""
    pos = list(range(len(labels)))
    for i, (e, lo, hi) in enumerate(zip(estimates, lows, highs)):
        if horizontal:
            ax.errorbar(e, i, xerr=[[max(e - lo, 0)], [max(hi - e, 0)]], fmt="o", color=colour, capsize=3)
            ax.annotate(f"{e:.0%}", (hi, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
        else:
            ax.errorbar(i, e, yerr=[[max(e - lo, 0)], [max(hi - e, 0)]], fmt="o", color=colour, capsize=3)
            ax.annotate(f"{e:.0%}", (i, hi), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
    (ax.set_yticks if horizontal else ax.set_xticks)(pos, labels)


def flow_diagram(steps: list[str], title: str | None = None, nb: str | None = None, name: str = "setup",
                 alt: str | None = None, highlight: int | None = None, rows: int = 1, stamp: str | None = None):
    """Boxes and arrows, numbered, left to right in one or two rows (matplotlib only, no graphviz).

    With rows=2 the second row starts under the first and a bent arrow joins the two rows.
    """
    fig, ax = new_fig("full")
    ax.set_axis_off()
    n = len(steps)
    per_row = -(-n // rows)
    ax.set_xlim(-1.5, 101.5)
    ax.set_ylim(0, 44 if rows == 2 else 24)
    gap = 6
    w = (100 - gap * (per_row - 1)) / per_row
    h = 15 if rows == 2 else 16
    centres = []
    for i, text in enumerate(steps):
        r, c = divmod(i, per_row)
        x = c * (w + gap)
        y = (26 if r == 0 else 3) if rows == 2 else 4
        centres.append((x, y))
        face = ACCENT if i == highlight else "#F1EFE8"
        fg = "white" if i == highlight else INK
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", fc=face, ec="#8A857B", lw=1))
        ax.text(x + 1.5, y + h - 1.2, str(i + 1), fontsize=8, fontweight="bold", va="top", color=fg)
        ax.text(x + w / 2, y + h / 2 - 1, text, ha="center", va="center", fontsize=7.5, color=fg, linespacing=1.3)
        if c < per_row - 1 and i < n - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.8, y + h / 2), (x + w + gap - 0.8, y + h / 2), arrowstyle="-|>",
                                         mutation_scale=12, color=MUTED, lw=1.2))
        if rows == 2 and c == per_row - 1 and r == 0:
            x0, xe, ymid = centres[0][0] + w / 2, x + w / 2, 22.0
            ax.plot([xe, xe, x0], [y - 0.8, ymid, ymid], color=MUTED, lw=1.2, marker="", ls="-")
            ax.add_patch(FancyArrowPatch((x0, ymid), (x0, 3 + h + 0.8), arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.2))
    if title:
        ax.set_title(title, loc="left")
    if nb and alt:
        save_fig(fig, name, alt, nb, stamp=stamp)
    return fig


def show_transcript(turns: list[tuple[str, str]]) -> str:
    """Markdown block quotes with bold role labels. Render with IPython.display.Markdown."""
    blocks = []
    for role, text in turns:
        body = "\n".join(f"> {line}" if line else ">" for line in text.strip().splitlines())
        blocks.append(f"> **{role}**\n>\n{body}")
    return "\n>\n".join(blocks)


def concept_map(nodes: dict[str, tuple[float, float]], edges: list[tuple[str, str, str]], title: str | None = None,
                highlight: list[str] | None = None, nb: str | None = None, name: str = "concept_map",
                alt: str | None = None, size: str = "full", box_w: float = 19, stamp: str | None = None):
    """Node-and-arrow diagram on a 0-100 by 0-60 canvas. nodes: label -> (x, y) centre. edges: (from, to, label).

    Pure matplotlib, so it needs no system tools. Use for concept maps and pipelines that are not a single row.
    """
    fig, ax = new_fig(size)
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 60)
    w, h = box_w, 8

    def edge_point(src, dst, pad=0.8):
        (x0, y0), (x1, y1) = nodes[src], nodes[dst]
        dx, dy = x1 - x0, y1 - y0
        t = min((w / 2 + pad) / abs(dx) if dx else float("inf"), (h / 2 + pad) / abs(dy) if dy else float("inf"))
        return x0 + dx * t, y0 + dy * t

    labels, segments = [], []
    for a, b, label in edges:
        start, end = edge_point(a, b), edge_point(b, a)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, color=MUTED, lw=1.1, shrinkA=0, shrinkB=0))
        segments.append((start, end))
        if label:
            t = ax.text(*start, label, fontsize=6.5, color=MUTED, style="italic", ha="center", va="center",
                        bbox=dict(fc="white", ec="none", pad=0.6))
            labels.append((t, start, end))
    texts, boxes = [], []
    for label, (x, y) in nodes.items():
        hl = highlight is not None and label in highlight
        boxes.append(ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                                 fc=ACCENT if hl else "#F1EFE8", ec="#8A857B", lw=1)))
        texts.append(ax.text(x, y, label, ha="center", va="center", fontsize=7.5, color="white" if hl else INK))
    if title:
        ax.set_title(title, loc="left")
        _fix_title_breaks(fig)                            # the title's final line count, before the labels are placed
    if labels:
        with _at_saved_dpi(fig) as renderer:  # place the labels on the layout the PNG will have
            gap = 3 * fig.dpi / 72
            lines = [ax.transData.transform(np.array(s)) for s in segments]
            lines = [p0 + (p1 - p0) * np.linspace(0, 1, 200)[:, None] for p0, p1 in lines]  # points along every arrow
            box_px = [b.get_window_extent(renderer) for b in boxes]
            words = [t.get_window_extent(renderer) for t in texts]  # node text and, as they are placed, the labels

            def cost(r):
                """How bad a place is: on other text (the check would fail) >> an arrow through it > part of it on a box."""
                def shared(b):
                    return max(min(r.x1, b.x1) - max(r.x0, b.x0), 0) * max(min(r.y1, b.y1) - max(r.y0, b.y0), 0)
                on_text = sum(shared(b) > 0 for b in words)
                cut = sum(bool(((p[:, 0] > r.x0) & (p[:, 0] < r.x1) & (p[:, 1] > r.y0) & (p[:, 1] < r.y1)).any()) for p in lines)
                return 1000 * on_text + 100 * cut + 100 * sum(shared(b) for b in box_px) / (r.width * r.height)

            for t, start, end in labels:
                (x0, y0), (x1, y1) = ax.transData.transform(np.array([start, end]))
                nx, ny = np.array([y0 - y1, x1 - x0]) / math.hypot(x1 - x0, y1 - y0)
                if ny < 0 or (ny == 0 and nx < 0):
                    nx, ny = -nx, -ny  # first choice: above the arrow, or to the right of a vertical one
                own = t.get_bbox_patch().get_window_extent(renderer)
                half_w, half_h = own.width / 2, own.height / 2
                reach = half_w * abs(nx) + half_h * abs(ny) + gap  # centre to line, so the whole white box clears the arrow

                def place(along, side):
                    cx, cy = x0 + (x1 - x0) * along + side * nx * reach, y0 + (y1 - y0) * along + side * ny * reach
                    return Bbox.from_extents(cx - half_w, cy - half_h, cx + half_w, cy + half_h)
                def corner(side):
                    """Its nearest corner 3 pt off the middle of the arrow, growing away from the line (centred over a level one)."""
                    sx, sy = (0 if abs(nx) < 0.05 else math.copysign(1, nx)), (0 if abs(ny) < 0.05 else math.copysign(1, ny))
                    cx = (x0 + x1) / 2 + side * (nx * gap + sx * half_w)
                    cy = (y0 + y1) / 2 + side * (ny * gap + sy * half_h)
                    return Bbox.from_extents(cx - half_w, cy - half_h, cx + half_w, cy + half_h)
                options = [corner(1), corner(-1)] + [place(along, side) for along in (0.5, 0.4, 0.6, 0.3, 0.7) for side in (1, -1)]
                best = min(options, key=cost)  # the first of equals: by its corner, on the first-choice side
                t.set_position(ax.transData.inverted().transform(((best.x0 + best.x1) / 2, (best.y0 + best.y1) / 2)))
                words.append(best)
    if nb and alt:
        save_fig(fig, name, alt, nb, stamp=stamp)
    return fig


def before_after(draw_before, draw_after, title_before: str, title_after: str, sentence: str, size: str = "full"):
    """Two panels with shared y labels. draw_before(ax) and draw_after(ax) draw into each."""
    fig, (a, b) = new_fig(size, ncols=2)
    draw_before(a)
    draw_after(b)
    a.set_title(title_before, loc="left")
    b.set_title(title_after, loc="left")
    # The takeaway is the largest text: one point above the panel titles, wrapped at the figure edge with even lines.
    t = fig.suptitle(sentence, x=0.01, ha="left", fontweight="bold", fontsize=plt.rcParams["axes.titlesize"] + 1, wrap=True)
    t._get_wrap_line_width = lambda: fig.bbox.width * 0.98
    return fig


def summary_card(title: str, left: list[tuple[str, str]], right: list[tuple[str, str]], image: Path | None = None,
                 footer: str = "", nb: str | None = None, name: str = "visual_summary", alt: str | None = None,
                 stamp: str | None = None):
    """One-page visual summary: text cards stacked on the left and right, a chart image in the middle.

    left and right are lists of (heading, body). image is a saved figure (PNG). Numbers come from the caller's cached tables.
    """
    fig, ax = new_fig("full")
    ax.set_axis_off()
    xlim = (-0.5, 100.5)  # the boxes' rounded padding reaches 0.2 past 0 and 100: keep it inside the axes, so nothing is cut
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 50)
    ax.text(0, 49, title, fontsize=12, fontweight="bold", va="top", color=INK)

    def column(cards, x0, width):
        k = len(cards)
        top, bottom = 43.0, 4.5
        gap = 1.5
        height = (top - bottom - gap * (k - 1)) / k
        for i, (heading, body) in enumerate(cards):
            y1 = top - i * (height + gap)
            ax.add_patch(FancyBboxPatch((x0, y1 - height), width, height, boxstyle="round,pad=0.2,rounding_size=1",
                                        fc="#F1EFE8", ec="#D9D4C8"))
            ax.add_patch(FancyBboxPatch((x0, y1 - 3.8), width, 3.8, boxstyle="round,pad=0.2,rounding_size=1", fc=ACCENT, ec=ACCENT))
            ax.text(x0 + 1, y1 - 1.9, heading, color="white", fontsize=7.5, fontweight="bold", va="center")
            chars = int(1.5 * width) - 2
            wrapped = "\n".join(textwrap.fill(par, chars) if par else "" for par in body.split("\n"))
            ax.text(x0 + 1, y1 - 5, wrapped, fontsize=6.0, va="top", color=INK, linespacing=1.3)

    column(left, 0, 24)
    column(right, 76, 24)
    if image is not None:
        import matplotlib.image as mpimg
        ax.imshow(mpimg.imread(image), extent=(26, 74, 13, 37), aspect="auto", zorder=1)
        ax.set_xlim(*xlim)
        ax.set_ylim(0, 50)
    if footer:
        ax.text(0, 1.5, footer, fontsize=6.5, color=MUTED, va="center")
    if nb and alt:
        save_fig(fig, name, alt, nb, stamp=stamp)
    return fig


def _trimmed(path: Path):
    """A saved PNG with its plain white margin cut off (a few pixels kept), so it fills its slot on the page."""
    import matplotlib.image as mpimg
    import numpy as np
    img = mpimg.imread(path)
    ink = (img[..., :3] < 0.97).any(axis=2)
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if rows.size == 0:
        return img
    pad = 6
    return img[max(rows[0] - pad, 0):rows[-1] + pad + 1, max(cols[0] - pad, 0):cols[-1] + pad + 1]


def _fit(img, width: float, height: float) -> tuple[float, float]:
    """Width and height in inches of img drawn as large as fits in width x height, not stretched."""
    h, w = img.shape[:2]
    scale = min(width / w, height / h)
    return w * scale, h * scale


def _place_image(fig, img, left: float, top: float, width: float, height: float) -> None:
    """Draw img as large as fits in the slot (inches from the left and top of the page), centred, not stretched."""
    page_w, page_h = fig.get_size_inches()
    iw, ih = _fit(img, width, height)
    ax = fig.add_axes(((left + (width - iw) / 2) / page_w, (page_h - top - ih) / page_h, iw / page_w, ih / page_h))
    ax.imshow(img)
    ax.set_axis_off()


def summary_page(title: str, question: str, pipeline: Path, panels: list[Path], findings: list[str], limits: str,
                 nb: str | None = None, name: str = "summary_page", alt: str | None = None, footer: str = "",
                 stamp: str | None = None):
    """The one-page visual summary: one 1400 x 1800 px page that reads on its own.

    From the top: the title and the question; "How I did it" with the pipeline diagram in small; "Key results" with
    two or three key charts in small; "What I found", one line per finding; "What this does not show", one line.
    pipeline and panels are PNGs the notebook has already saved (figures/NN/*.png). The strings come from its saved
    tables. A finding or the limits line that is too long for one line fails the text check: shorten it.
    """
    if not 2 <= len(panels) <= 3:
        raise ValueError(f"summary_page takes two or three key charts, not {len(panels)}")
    if not 1 <= len(findings) <= 5 or any("\n" in f for f in findings) or "\n" in limits:
        raise ValueError("summary_page takes one to five findings and one limits line, each a single line")
    use_style()
    page_w, page_h = SIZES["page"]
    fig = plt.figure(figsize=(page_w, page_h))
    margin, width, half, gap = 0.25, page_w - 0.5, (page_w - 0.7) / 2, 0.2
    pipe = _trimmed(pipeline)
    charts = [_trimmed(p) for p in panels]
    pipe_h = _fit(pipe, width, 1.35 if len(panels) == 3 else 1.9)[1]
    row_h = [max(_fit(c, half, 2.0)[1] for c in charts[:2])] + ([_fit(charts[2], half, 2.0)[1]] if len(charts) == 3 else [])
    head = 0.27  # a section heading and the space under it
    used = 1.15 + head + pipe_h + head + sum(row_h) + 0.15 * (len(row_h) - 1) + head + 0.2 * len(findings) + head + 0.2
    space = min((page_h - 0.45 - used) / 3, 0.4)  # spread what is left between the four sections, so the page is even

    def text(top: float, s: str, **kw):
        fig.text(margin / page_w, 1 - top / page_h, s, va="top", ha="left", **{"color": INK, **kw})

    def heading(top: float, s: str) -> float:
        text(top, s, fontsize=10, fontweight="bold", color=ACCENT)
        return top + head

    text(0.22, title, fontsize=15, fontweight="bold")
    text(0.62, textwrap.fill(question, 92), fontsize=10, linespacing=1.35)
    y = heading(1.15, "How I did it")
    _place_image(fig, pipe, margin, y, width, pipe_h)
    y = heading(y + pipe_h + space, "Key results")
    for i, c in enumerate(charts[:2]):
        _place_image(fig, c, margin + i * (half + gap), y, half, row_h[0])
    if len(charts) == 3:
        y += row_h[0] + 0.15
        _place_image(fig, charts[2], margin + (width - half) / 2, y, half, row_h[1])
    y = heading(y + row_h[-1] + space, "What I found")
    for i, f in enumerate(findings, 1):
        text(y, f"{i}. {f}", fontsize=8.5)
        y += 0.2
    y = heading(y + space, "What this does not show")
    text(y, limits, fontsize=8.5)
    if footer:
        fig.text(margin / page_w, 0.18 / page_h, footer, fontsize=7, color=MUTED, va="bottom")
    if nb and alt:
        save_fig(fig, name, alt, nb, stamp=stamp)
    return fig


# The fixed map of safety approaches: the same five boxes, in the same order, in every notebook.
APPROACHES = {"int": "Understand the\nmodel's internals", "beh": "Measure its\nbehaviour", "tr": "Shape it in\ntraining",
              "ov": "Oversee and control\nit at run time", "wf": "Consider its\nwelfare"}
_DOING = {"int": "understanding the model's internals", "beh": "measuring its behaviour", "tr": "shaping it in training",
          "ov": "overseeing and controlling it at run time", "wf": "considering its welfare"}


def _flat(key: str) -> str:
    return APPROACHES[key].replace("\n", " ").lower()


def safety_map(here: str, helps: "str | list[tuple[str, str]] | None" = None, label: str = "its result helps most here",
               note: str = "this notebook", title: str | None = None, nb: str | None = None, name: str = "safety_map",
               alt: str | None = None, stamp: str | None = None, edges: list[tuple[str, str, str]] | None = None):
    """The map of five safety approaches with this notebook's place filled and an arrow to each approach it helps.

    here is a key of APPROACHES: "int", "beh", "tr", "ov", "wf". helps is one key (labelled with `label`), a list of
    (key, label) pairs for several arrows, or None for no arrow; a key equal to here draws nothing. edges adds arrows that
    do not start at this notebook's box, as (from key, to key, label). The default title and alt text are built from the
    choices; pass your own to say more.
    """
    from matplotlib.path import Path as MplPath
    helped = [(helps, label)] if isinstance(helps, str) else list(helps or [])
    arrows = [(here, k, lab) for k, lab in helped if k != here] + list(edges or [])
    for key in (here, *(k for a in arrows for k in a[:2])):
        if key not in APPROACHES:
            raise ValueError(f"unknown approach {key!r}: use one of {list(APPROACHES)}")
    keys = list(APPROACHES)
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(-1, 101)
    w, gap = 17.5, 3
    centre = {k: 0.5 + i * (w + gap) + w / 2 for i, k in enumerate(keys)}
    for k in keys:
        ax.add_patch(FancyBboxPatch((centre[k] - w / 2, 14), w, 12, boxstyle="round,pad=0.3,rounding_size=1.5",
                                    fc=ACCENT if k == here else "#F1EFE8", ec="#8A857B", lw=1.2))
        ax.text(centre[k], 20, APPROACHES[k], ha="center", va="center", fontsize=7.5, linespacing=1.3,
                color="white" if k == here else INK)
    ax.text(centre[here], 28.5, note, ha="center", fontsize=8, fontweight="bold", color=ACCENT)
    # Each arrow goes down from its first box, along under the row and up into its second, so no label sits on a line.
    # Shorter arrows run nearest the row; where several leave one box on one side, the deeper one leaves nearer the centre.
    arrows.sort(key=lambda a: abs(keys.index(a[0]) - keys.index(a[1])))
    depth, bottom = [], 8.5
    for _, _, lab in arrows:
        depth.append(bottom)
        bottom -= 3.0 + 3.0 * (lab.count("\n") + 1 if lab else 0)
    ends: dict[tuple[str, int], list[int]] = {}
    for n, (a, b, _) in enumerate(arrows):
        for k, other in ((a, b), (b, a)):
            ends.setdefault((k, 1 if centre[other] > centre[k] else -1), []).append(n)
    nends = {k: sum(len(v) for (kk, _), v in ends.items() if kk == k) for k in keys}
    x_at = {}
    for (k, side), ns in ends.items():
        for j, n in enumerate(sorted(ns, reverse=True)):  # deepest arrow first, nearest the centre
            x_at[(k, n)] = centre[k] + (0 if nends[k] == 1 else side * (0.9 + 1.8 * j))
    for n, (a, b, lab) in enumerate(arrows):
        xa, xb = x_at[(a, n)], x_at[(b, n)]
        ax.add_patch(FancyArrowPatch(path=MplPath([(xa, 13.2), (xa, depth[n]), (xb, depth[n]), (xb, 13.2)]), arrowstyle="-|>",
                                     mutation_scale=14, color=ACCENT, lw=1.8))
        if lab:
            ax.text((xa + xb) / 2, depth[n] - 1.5, lab, ha="center", va="top", fontsize=7.5, fontweight="bold", color=ACCENT)
    ax.set_ylim(min(0, bottom + 2), 34)
    doing = [_DOING[b] for a, b, _ in arrows if a == here]
    takeaway_title(ax, title or f"This notebook is about {_DOING[here]}"
                   + (f"; its result helps most with {' and '.join(doing)}" if doing else ""))
    if nb:
        alt = alt or (f"Map of five approaches to AI safety in a row: {', '.join(map(_flat, keys[:-1]))} and {_flat(keys[-1])}. "
                      f"The box for {_flat(here)} is filled and marked {note}."
                      + "".join(f" An arrow runs from {_flat(a)} to {_flat(b)}" + (f", labelled {lab.replace(chr(10), ' ')}." if lab else ".")
                                for a, b, lab in arrows))
        save_fig(fig, name, alt, nb, stamp=stamp)
    return fig
