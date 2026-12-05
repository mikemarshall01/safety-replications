"""Figure helpers: one style, fixed sizes, takeaway titles, flow diagram, transcripts, alt text."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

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
SIZES = {"full": (7.0, 3.6), "half": (3.5, 3.0)}


def use_style() -> None:
    """Switch matplotlib to the shared style."""
    plt.style.use(STYLE)


def new_fig(size: str = "full", **kw):
    """Make a figure at one of the fixed sizes. Use constrained layout so nothing is cropped on export."""
    use_style()
    return plt.subplots(figsize=SIZES[size], layout="constrained", **kw)


def takeaway_title(ax, sentence: str) -> None:
    """Title that states the finding as a sentence."""
    ax.set_title(sentence, loc="left", wrap=True)


def check_text_fits(fig, name: str, tolerance_px: float = 2.0) -> None:
    """Raise if any visible text (title, label, annotation) extends past the figure edge, so it would be clipped in the export."""
    from matplotlib.text import Text
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = fig.bbox
    clipped, bad_fonts = [], []
    mpl_fonts = Path(matplotlib.get_data_path(), "fonts").resolve()
    hidden = {id(l) for ax in fig.axes for l in ax.get_xticklabels() + ax.get_yticklabels()}  # tick labels outside the view are not drawn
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
        if id(t) in hidden or t.get_alpha() == 0.25:  # not drawn, or the stamp, which is meant to be large: font rule only
            continue
        b = t.get_window_extent(renderer)
        if b.x0 < box.x0 - tolerance_px or b.x1 > box.x1 + tolerance_px or b.y0 < box.y0 - tolerance_px or b.y1 > box.y1 + tolerance_px:
            clipped.append(t.get_text()[:50])
    if bad_fonts:
        raise ValueError(f"figure '{name}': text uses a font that is not bundled: {bad_fonts}")
    if clipped:
        raise ValueError(f"figure '{name}': text runs past the edge: {clipped}")


def save_fig(fig, name: str, alt: str, nb: str, key: bool = False, root: Path = ROOT, stamp: str | None = None) -> Path:
    """Write figures/<nb>/<name>.png (200 dpi) and .svg, and record the alt text in figures/<nb>/alt.json.

    stamp (for example "PILOT, NOT A FINDING") is drawn large across the figure and put first in the alt text.
    """
    if stamp:
        fig.text(0.5, 0.5, stamp, rotation=18, fontsize=26, color="grey", alpha=0.25, ha="center", va="center",
                 fontweight="bold")
        alt = f"{stamp}. {alt}"
    check_text_fits(fig, name)
    out = root / "figures" / nb
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"{name}.png"
    fig.savefig(png, dpi=200)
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
                alt: str | None = None, size: str = "full", box_w: float = 19):
    """Node-and-arrow diagram on a 0-100 by 0-60 canvas. nodes: label -> (x, y) centre. edges: (from, to, label).

    Pure matplotlib, so it needs no system tools. Use for concept maps and pipelines that are not a single row.
    """
    fig, ax = new_fig(size)
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    w, h = box_w, 8
    def edge_point(src, dst, pad=0.8):
        """Point where the line from the centre of src to the centre of dst leaves src's box (plus a little gap)."""
        (x0, y0), (x1, y1) = nodes[src], nodes[dst]
        dx, dy = x1 - x0, y1 - y0
        t = min((w / 2 + pad) / abs(dx) if dx else float("inf"), (h / 2 + pad) / abs(dy) if dy else float("inf"))
        return x0 + dx * t, y0 + dy * t

    for a, b, label in edges:
        start, end = edge_point(a, b), edge_point(b, a)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, color=MUTED, lw=1.1, shrinkA=0, shrinkB=0))
        if label:
            ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 1.6, label, ha="center", fontsize=6.5, color=MUTED,
                    style="italic", bbox=dict(fc="white", ec="none", pad=0.6))
    for label, (x, y) in nodes.items():
        hl = highlight is not None and label in highlight
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=ACCENT if hl else "#F1EFE8", ec="#8A857B", lw=1))
        ax.text(x, y, label, ha="center", va="center", fontsize=7.5, color="white" if hl else INK)
    if title:
        ax.set_title(title, loc="left")
    if nb and alt:
        save_fig(fig, name, alt, nb)
    return fig


def before_after(draw_before, draw_after, title_before: str, title_after: str, sentence: str, size: str = "full"):
    """Two panels with shared y labels. draw_before(ax) and draw_after(ax) draw into each."""
    fig, (a, b) = new_fig(size, ncols=2)
    draw_before(a)
    draw_after(b)
    a.set_title(title_before, loc="left")
    b.set_title(title_after, loc="left")
    fig.suptitle(sentence, x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


def summary_card(title: str, left: list[tuple[str, str]], right: list[tuple[str, str]], image: Path | None = None,
                 footer: str = "", nb: str | None = None, name: str = "visual_summary", alt: str | None = None,
                 stamp: str | None = None):
    """One-page visual summary: text cards stacked on the left and right, a chart image in the middle.

    left and right are lists of (heading, body). image is a saved figure (PNG). Numbers come from the caller's cached tables.
    """
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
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
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 50)
    if footer:
        ax.text(0, 1.5, footer, fontsize=6.5, color=MUTED, va="center")
    if nb and alt:
        save_fig(fig, name, alt, nb, stamp=stamp)
    return fig
