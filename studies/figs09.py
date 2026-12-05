"""Diagram helpers for notebook 09 that common/plots.py does not have: the autoencoder picture, the layer sketch,
shaded tokens and the safety map. Each takes its labels from the notebook so a reader can check the picture against the code."""
from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common.plots import ACCENT, INK, MUTED, SERIES, new_fig

SHADE = LinearSegmentedColormap.from_list("white_orange", ["#FFFFFF", "#E69F00"])


def _box(ax, x, y, w, h, text, face="#F1EFE8", fg=INK, size=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=face, ec="#8A857B", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=fg, linespacing=1.3)


def _arrow(ax, a, b, label=""):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=MUTED, lw=1.2))
    if label:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 1.8, label, ha="center", fontsize=6.5, color=MUTED, style="italic")


def autoencoder_picture(labels: dict, d_model: int, n_features: int, l0: float, seed: int = 0):
    """Activation in (narrow column), wide sparse layer (most cells empty), activation out (narrow column)."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    rng = np.random.default_rng(seed)
    for x0, key in ((4, "in"), (86, "out")):
        vals = rng.normal(size=12) if key == "in" else rng.normal(size=12) * 0.9
        for i, v in enumerate(vals):
            ax.add_patch(Rectangle((x0, 8 + i * 2.6), 8, 2.4, fc=SERIES[0], alpha=0.25 + 0.6 * min(abs(v), 1.2) / 1.2, ec="white"))
        ax.text(x0 + 4, 4.5, labels[key], ha="center", va="top", fontsize=7, color=INK)
    on = set(rng.choice(60, size=5, replace=False))
    for i in range(60):
        r, c = divmod(i, 20)
        ax.add_patch(Rectangle((26 + c * 2.4, 18 + r * 4), 2.2, 3.6, fc="#E69F00" if i in on else "#F1EFE8", ec="#D9D4C8", lw=0.5))
    ax.text(50, 14, labels["middle"], ha="center", va="top", fontsize=7, color=INK)
    _arrow(ax, (13, 23), (25, 23), labels["encode"])
    _arrow(ax, (75, 23), (85, 23), labels["decode"])
    ax.text(50, 36, f"{n_features:,} features, about {l0:.0f} on per token", ha="center", fontsize=7.5, color="#8A5A00", fontweight="bold")
    ax.text(8, 41, f"{d_model:,} numbers", ha="center", fontsize=7, color=INK)
    ax.text(90, 41, f"{d_model:,} numbers", ha="center", fontsize=7, color=INK)
    return fig, ax


def architecture_sketch(n_layers: int, mark: int, labels: dict):
    """The model as a stack of blocks with the autoencoder attached to the residual stream after one block."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.plot([8, 92], [24, 24], color=MUTED, lw=2, marker="", ls="-")
    ax.text(5, 24, labels["input"], ha="right", va="center", fontsize=7)
    ax.text(95, 24, labels["output"], ha="left", va="center", fontsize=7)
    w = 80 / n_layers
    for i in range(n_layers):
        x = 10 + i * w
        hl = i == mark
        ax.add_patch(Rectangle((x, 20), w * 0.8, 8, fc=ACCENT if hl else "#F1EFE8", ec="#8A857B", lw=0.6))
        if i % 5 == 0 or hl or i == n_layers - 1:
            ax.text(x + w * 0.4, 18.5, str(i), ha="center", va="top", fontsize=6, color=INK)
    tap = 10 + mark * w + w * 0.9
    _arrow(ax, (tap, 28.5), (tap, 37))
    _box(ax, tap - 13, 37.5, 26, 9, labels["sae"], face="#FBEBC8")
    ax.text(50, 12, labels["caption"], ha="center", va="top", fontsize=7, color=MUTED)
    return fig, ax


def clean_token(t: str) -> str:
    """Token text for display: tokenizer space markers become spaces, newlines become a return symbol."""
    return t.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "⏎").replace("\n", "⏎").replace("$", "\\$")


def shaded_tokens(ax, tokens: list[str], acts: list[float], vmax: float, y: float = 0.95, line_h: float = 0.09,
                  label_top: int = 2, size: float = 7.0) -> float:
    """Draw tokens left to right in axes coordinates, each in a box shaded by activation (white to orange), wrapping at the
    right edge. The strongest few get their value printed above. Returns the y of the next free line."""
    ax.set_axis_off()
    ax.figure.canvas.draw()  # let the layout settle before measuring, so wrapping uses the final width
    renderer = ax.figure.canvas.get_renderer()
    ax_w = ax.get_window_extent(renderer).width
    strongest = set(np.argsort(-np.asarray(acts))[:label_top])
    x = 0.0
    for i, (t, a) in enumerate(zip(tokens, acts)):
        txt = ax.text(x, y, clean_token(t), transform=ax.transAxes, fontsize=size, va="center", ha="left",
                      bbox=dict(boxstyle="square,pad=0.15", fc=SHADE(min(max(a, 0) / vmax, 1.0)), ec="#D9D4C8", lw=0.4))
        w = txt.get_window_extent(renderer).width / ax_w + 0.006
        if x + w > 1.0 and x > 0:
            x, y = 0.0, y - line_h * 1.5  # room for a value label above a wrapped token
            txt.set_position((x, y))
        if i in strongest and a > 0:
            ax.text(x + w / 2, y + line_h * 0.42, f"{a:.0f}", transform=ax.transAxes, fontsize=size - 1.5, ha="center", va="bottom",
                    color="#8A5A00", fontweight="bold")
        x += w
    return y - line_h * 1.6


def safety_map(here: str, helps: str, areas: dict[str, tuple[float, float]], note: str):
    """The fixed map of safety approaches, with this notebook marked and one arrow to the approach it helps most."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    for name, (x, y) in areas.items():
        _box(ax, x - 12, y - 4.5, 24, 9, name, face=ACCENT if name == here else "#F1EFE8", fg="white" if name == here else INK)
    (x0, y0), (x1, y1) = areas[here], areas[helps]
    _arrow(ax, (x0 + (x1 - x0) * 0.25, y0 + (y1 - y0) * 0.25), (x0 + (x1 - x0) * 0.75, y0 + (y1 - y0) * 0.75), "helps")
    ax.text(50, 2, note, ha="center", fontsize=7, color=MUTED)
    return fig, ax
