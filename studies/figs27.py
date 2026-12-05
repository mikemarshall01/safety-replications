"""Drawing helpers for notebook 27. They only read the numbers passed in, which come from the saved tables."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common.plots import ACCENT, INK, SERIES, new_fig, save_fig, takeaway_title

__all__ = ["plot_converged", "safety_map"]


def plot_converged(overview, n_starts: int, nb: str):
    """Starts that finished within the time run, for each of the settings in the overview table."""
    fig, ax = new_fig("full")
    names = list(overview["setting"])[::-1]
    done = list(overview["starts converged (of 10)"])[::-1]
    colours = [ACCENT if d >= n_starts else SERIES[1] for d in done]
    ax.barh(names, done, color=colours, height=0.7)
    for y, d in enumerate(done):
        ax.text(d + 0.15, y, str(d), va="center", fontsize=6.5, color=INK)
    ax.set_xlim(0, n_starts + 1)
    ax.set_xlabel(f"starts that finished within the time run (of {n_starts})")
    ax.tick_params(axis="y", labelsize=6.5)
    takeaway_title(ax, "Every setting finishes except the deep random starts")
    alt = ("Horizontal bar chart of starts that finished within the time run, out of 10, for each of the 20 settings. Eighteen bars "
           "reach 10. The random start with 3 hidden layers (L4_rand) has 1 and the random start with 5 hidden layers (L6_rand) has 0.")
    save_fig(fig, "converged", alt, nb)
    return fig


def safety_map(here: int, helps: int, label: str, nb: str, alt: str):
    """The fixed map of four safety approaches, with this notebook's place filled and an arrow to the approach it helps most."""
    names = ["Understand the\nmodel's internals", "Measure its\nbehaviour", "Shape it in\ntraining", "Oversee and control\nit at run time"]
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(-1, 101); ax.set_ylim(0, 40)
    w, gap = 17.5, 3
    xs = [10.5 + i * (w + gap) for i in range(4)]
    for i, (x, n) in enumerate(zip(xs, names)):
        fc = ACCENT if i == here else "#F1EFE8"
        ax.add_patch(FancyBboxPatch((x, 18), w, 14, boxstyle="round,pad=0.3,rounding_size=1.5", fc=fc, ec="#8A857B"))
        ax.text(x + w / 2, 25, n, ha="center", va="center", fontsize=7.5, color="white" if i == here else INK)
    ax.text(xs[here] + w / 2, 35.5, label, ha="center", fontsize=7.5, fontweight="bold", color=ACCENT)
    ax.add_patch(FancyArrowPatch((xs[here] + w / 2, 17), (xs[helps] + w / 2, 17), connectionstyle="arc3,rad=0.45", arrowstyle="-|>",
                                 mutation_scale=14, color=ACCENT, lw=1.6))
    ax.text((xs[here] + xs[helps]) / 2 + w / 2, 6, "what this result helps most", ha="center", fontsize=7.5, color=ACCENT)
    ax.set_title("Where this notebook sits among approaches to AI safety", loc="left")
    save_fig(fig, "safety_map", alt, nb)
    return fig
