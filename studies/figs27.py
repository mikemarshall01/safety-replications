"""Drawing helpers for notebook 27. They only read the numbers passed in, which come from the saved tables."""
from common.plots import ACCENT, INK, SERIES, new_fig, save_fig, takeaway_title

__all__ = ["plot_converged"]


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
