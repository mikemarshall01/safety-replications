"""Drawing helpers for notebook 30. They only read the numbers passed in, which come from the saved tier-1 tables."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common.plots import (ACCENT, INK, MUTED, SERIES, before_after, flow_diagram, new_fig, reserve_credit_strip, save_fig, series_style,
                          takeaway_title)

NB = "30"
A_BINS = np.linspace(-1, 1, 41)    # the histogram bins saved by the derive step
BLUE_ORANGE = LinearSegmentedColormap.from_list("bo", ["#0072B2", "#FFFFFF", "#E69F00"])   # Okabe-Ito, white at 0
__all__ = ["show_table", "pipeline", "word_to_vector", "tree_sketch", "subtree_heatmap", "projections", "pair_histograms", "plain_vs_whitened",
           "simplex", "by_size", "gap_over_steps", "onset_by_depth", "early_vs_late", "safety_map", "short", "planted_check"]


def short(name: str) -> str:
    return name.split(".n.")[0].replace("_", " ")


def show_table(df: pd.DataFrame, fmt: dict | None = None) -> None:
    """Show a data frame as a Markdown table (no index). fmt maps a column to a format string such as "{:.2f}"."""
    fmt = fmt or {}
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(fmt[c].format(r[c]) if c in fmt and not isinstance(r[c], str) else str(r[c]) for c in cols) + " |")
    display(Markdown("\n".join(rows)))


# ---------------------------------------------------------------- diagrams (no data)
def pipeline(stamp: str | None = None):
    fig = flow_diagram(
        ["Take the model's\nunembedding: one\nvector per token",
         "Whiten it:\nmeasure with the\nmodel's own ruler",
         "Turn each WordNet\nconcept's words into\none concept vector",
         "Score pairs: is the\nchild minus parent at\na right angle to parent?",
         "Compare with a\nshuffled tree and\nshuffled rows",
         "Repeat at 28 points\nin training (extension,\nnot a replication)"],
        title="From an unembedding to a tree, then to a date", nb=NB, name="pipeline", rows=2, highlight=5, stamp=stamp,
        alt="Flow diagram with six numbered boxes in two rows. 1: take the model's unembedding, one vector per token. 2: whiten it. "
            "3: turn each WordNet concept's words into one concept vector. 4: score pairs by whether the child minus the parent is at a right "
            "angle to the parent. 5: compare with a shuffled tree and shuffled rows. 6: repeat at 28 points in training, an extension and not "
            "a replication.")
    return fig


def word_to_vector(stamp: str | None = None):
    fig = flow_diagram(
        ["Words of one concept:\ndog, Dog, dogs, Dogs\n(one token each)",
         "Their rows of the\nwhitened unembedding\n(one point per word)",
         "Mean of the points,\nand a spread estimate\n(Ledoit-Wolf)",
         "Direction = spread\ninverse times mean,\nlength set by the mean",
         "One vector for\nthe concept"],
        title="From a set of words to one concept vector", nb=NB, name="word_to_vector", rows=2, highlight=3, stamp=stamp,
        alt="Flow diagram with five numbered boxes in two rows. 1: the words of one concept, such as dog, Dog, dogs and Dogs, one token each. "
            "2: their rows of the whitened unembedding. 3: the mean of the points and a Ledoit-Wolf spread estimate. 4: direction is the spread "
            "inverse times the mean, with length set by the mean. 5: one vector for the concept.")
    return fig


def tree_sketch(stamp: str | None = None):
    """AN1: a piece of the WordNet tree, and the three vectors for one parent-child pair drawn at a right angle."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 50)
    boxes = {"animal": (22, 40), "mammal": (14, 22), "bird": (32, 22), "dog": (8, 6), "cat": (20, 6)}
    for n, (x, y) in boxes.items():
        ax.add_patch(FancyBboxPatch((x - 4.5, y - 3), 9, 6, boxstyle="round,pad=0.3,rounding_size=1", fc="#F1EFE8", ec="#8A857B"))
        ax.text(x, y, n, ha="center", va="center", fontsize=7.5, color=INK)
    for a, b in (("animal", "mammal"), ("animal", "bird"), ("mammal", "dog"), ("mammal", "cat")):
        (x0, y0), (x1, y1) = boxes[a], boxes[b]
        ax.add_patch(FancyArrowPatch((x0, y0 - 3.6), (x1, y1 + 3.6), arrowstyle="-", color=MUTED, lw=1))
    ox, oy = 62, 8
    ax.add_patch(FancyArrowPatch((ox, oy), (ox + 22, oy), arrowstyle="-|>", mutation_scale=12, color=SERIES[0], lw=2))
    ax.add_patch(FancyArrowPatch((ox, oy), (ox + 22, oy + 24), arrowstyle="-|>", mutation_scale=12, color=SERIES[1], lw=2))
    ax.add_patch(FancyArrowPatch((ox + 22, oy), (ox + 22, oy + 24), arrowstyle="-|>", mutation_scale=12, color=SERIES[2], lw=2))
    ax.add_patch(Rectangle((ox + 19.5, oy), 2.5, 2.5, fill=False, ec=INK, lw=0.8))
    ax.text(ox + 11, oy - 3.5, "animal", color=SERIES[0], fontsize=7.5, ha="center")
    ax.text(ox + 8, oy + 15, "mammal", color=SERIES[1], fontsize=7.5, ha="center")
    ax.text(ox + 25, oy + 12, "mammal minus animal", color=SERIES[2], fontsize=7.5, ha="left")
    ax.text(ox + 25, oy + 2, "right angle", color=INK, fontsize=7.5, ha="left")
    ax.text(46, 30, "each concept\nhas one vector", ha="center", fontsize=7.5, color=MUTED)
    ax.text(46, 16, "the paper's claim:\nchild minus parent\nis at 90 degrees\nto the parent", ha="center", fontsize=7.5, color=MUTED)
    takeaway_title(ax, "The test: the step from parent to child is at a right angle to the parent")
    save_fig(fig, "tree_sketch", "Left: a small piece of the WordNet tree. Animal has children mammal and bird, and mammal has children dog and cat. "
             "Right: three arrows from one point. A blue arrow for animal points right. An orange arrow for mammal points up and right. A green arrow "
             "from the tip of the blue arrow to the tip of the orange one is at a right angle to the blue arrow, marked with a small square.",
             NB, stamp=stamp)
    return fig


# ---------------------------------------------------------------- heatmaps
def _heat(ax, cos, groups, title):
    n = len(cos)
    ax.imshow(np.asarray(cos, float), cmap=BLUE_ORANGE, vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title(title, loc="left")
    starts = [i for i in range(n) if i == 0 or groups[i] != groups[i - 1]]
    ends = starts[1:] + [n]
    for s, e in zip(starts, ends):
        ax.add_patch(Rectangle((s - 0.5, s - 0.5), e - s, e - s, fill=False, ec=INK, lw=0.8))
    ax.set_xticks([]); ax.set_yticks([(s + e - 1) / 2 for s, e in zip(starts, ends)], [short(groups[s]) for s in starts], fontsize=6)
    return starts, ends


def subtree_heatmap(cos, groups, title: str, alt: str, name: str = "subtree_heatmap", stamp: str | None = None):
    """AN2: cosines between the concept vectors of one subtree, with the branches outlined."""
    fig, ax = new_fig("half")
    _heat(ax, cos, list(groups), "")
    ax.set_title("")
    takeaway_title(ax, title)
    reserve_credit_strip(fig)  # the square heatmap reaches the bottom-right corner, where the image credit sits
    save_fig(fig, name, alt, NB, stamp=stamp)
    return fig


def plain_vs_whitened(cos_plain, cos_white, groups, sentence: str, alt: str, name: str = "plain_vs_whitened", stamp: str | None = None):
    """BA1: the same subtree with the plain and the whitened inner product."""
    groups = list(groups)
    fig = before_after(lambda ax: _heat(ax, cos_plain, groups, "Plain inner product"),
                       lambda ax: _heat(ax, cos_white, groups, "Whitened inner product"), "Plain inner product", "Whitened inner product", sentence)
    save_fig(fig, name, alt, NB, stamp=stamp)
    return fig


def early_vs_late(cos_early, cos_late, groups, steps: tuple[int, int], sentence: str, alt: str, name: str = "early_vs_late",
                  stamp: str | None = None):
    """BA2 (extension): the whitened subtree heatmap at an early and a late checkpoint."""
    groups = list(groups)
    fig = before_after(lambda ax: _heat(ax, cos_early, groups, f"Step {steps[0]:,}"), lambda ax: _heat(ax, cos_late, groups, f"Step {steps[1]:,}"),
                       f"Step {steps[0]:,}", f"Step {steps[1]:,}", sentence)
    save_fig(fig, name, alt, NB, stamp=stamp)
    return fig


# ---------------------------------------------------------------- charts
def projections(p_test, p_other, label: str, alt: str, name: str = "projections", stamp: str | None = None):
    """CH1: each concept's mean projection of held-out member words and of other words on its vector (1 = on the concept)."""
    p_test, p_other = np.asarray(p_test, float), np.asarray(p_other, float)
    p_test, p_other = p_test[np.isfinite(p_test)], p_other[np.isfinite(p_other)]
    fig, ax = new_fig("full")
    bins = np.linspace(-1, 2, 61)
    ax.hist(np.clip(p_other, -1, 2), bins=bins, color=SERIES[1], alpha=0.75, label="other words")
    ax.hist(np.clip(p_test, -1, 2), bins=bins, color=SERIES[0], alpha=0.75, label="held-out member words")
    ax.axvline(0, color=MUTED, lw=0.8); ax.axvline(1, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("mean projection on the concept vector (1 = where the concept's own words sit)")
    ax.set_ylabel("concepts")
    ax.legend(loc="upper right", fontsize=7)
    takeaway_title(ax, f"{label}: held-out member words sit at {np.median(p_test):.2f} (median), other words at {np.median(p_other):.2f}")
    save_fig(fig, name, alt, NB, stamp=stamp)
    return fig


def pair_histograms(d: dict, label: str, alt: str, name: str = "pair_cosines", stamp: str | None = None):
    """CH2: cosine of parent with child-minus-parent for true pairs, shuffled-tree pairs and true pairs on shuffled rows."""
    fig, axes = new_fig("full", ncols=2, sharey=True)
    centres = (A_BINS[:-1] + A_BINS[1:]) / 2
    for ax, v, ttl in zip(axes, ("white", "plain"), ("Whitened", "Plain")):
        h = {k: np.asarray(d[f"{v}_hist_{k}"], float) for k in ("true", "shuf", "null_true")}
        for k, colour, lab in (("true", SERIES[0], "true pairs"), ("shuf", SERIES[1], "shuffled tree"), ("null_true", SERIES[2], "shuffled rows")):
            ax.bar(centres, h[k], width=0.05, color=colour, alpha=0.7, label=lab)
        mean_abs = {k: float(d[f"{v}_meanabs_{k}"]) for k in h}
        ax.set_title(f"{ttl}: |cos| {mean_abs['true']:.2f}, {mean_abs['shuf']:.2f}, {mean_abs['null_true']:.2f}", loc="left")
        ax.set_xlabel("cos(parent, child minus parent)")
    axes[0].set_ylabel("pairs"); axes[0].legend(loc="upper left", fontsize=6.5)
    fig.suptitle(f"{label}: do true pairs sit nearer zero than the controls? (mean |cos| in each panel title)", x=0.01, ha="left", fontweight="bold", fontsize=9)
    save_fig(fig, name, alt, NB, stamp=stamp)
    return fig


def simplex(d: dict, variant: str, label: str, alt: str, name: str = "simplex", stamp: str | None = None):
    """CH3: animal categories in the plane of their first three category vectors."""
    cats = [str(c) for c in d["animal_names"]]
    fig, axes = new_fig("full", ncols=2)
    # the saved basis comes from a QR step, whose axes can point either way: turn each so its own category's words sit on the positive side
    sign = [np.sign(np.asarray(d[f"{variant}_animal_xyz_{c}"], float)[:, k].mean()) or 1.0 for k, c in enumerate(cats[:3])]
    names = [f"axis {k + 1} (from the {c} vector)" for k, c in enumerate(cats[:3])]
    for ax, (i, j) in zip(axes, ((0, 1), (0, 2))):
        for k, c in enumerate(cats):
            xyz = np.asarray(d[f"{variant}_animal_xyz_{c}"], float)
            ax.scatter(sign[i] * xyz[:, i], sign[j] * xyz[:, j], s=8, alpha=0.7, label=c, **{kk: v for kk, v in series_style(k).items() if kk == "color"})
        ax.set_xlabel(names[i]); ax.set_ylabel(names[j])
    axes[0].legend(fontsize=6.5, loc="best")
    cm = np.asarray(d[f"{variant}_animal_cos"], float)
    off = cm[np.triu_indices(len(cats), 1)]
    fig.suptitle(f"{label}: the four category vectors have mean cosine {off.mean():.2f} with each other", x=0.01, ha="left", fontweight="bold", fontsize=9)
    save_fig(fig, name, alt, NB, stamp=stamp)
    return fig


def by_size(rows: pd.DataFrame, alt: str, name: str = "by_size", stamp: str | None = None):
    """CH4: excess gap (whitened and plain) with 95% intervals, one row per model, at the final checkpoint."""
    fig, ax = new_fig("full")
    labels = list(rows["label"].unique())
    for k, (v, colour, off) in enumerate((("white", SERIES[0], 0.12), ("plain", SERIES[1], -0.12))):
        r = rows[rows.variant == v].set_index("label").loc[labels]
        y = np.arange(len(labels)) + off
        ax.errorbar(r.excess, y, xerr=[r.excess - r.excess_lo, r.excess_hi - r.excess], fmt="o", color=colour, capsize=3,
                    label="whitened" if v == "white" else "plain")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xlabel("excess gap: shuffled-tree gap minus the same gap on shuffled rows (mean |cos|)")
    ax.legend(loc="lower right", fontsize=7)
    w = rows[rows.variant == "white"]
    takeaway_title(ax, "Final models: whitened excess gap " + ", ".join(f"{a} {b:.2f}" for a, b in zip(w.label, w.excess)))
    save_fig(fig, name, alt, NB, stamp=stamp)
    return fig


def gap_over_steps(gap: pd.DataFrame, alt: str, name: str = "gap_over_steps", stamp: str | None = None):
    """CH5 (extension, not a replication): whitened excess gap against training step, one line per size, with 95% ranges at the two scored steps."""
    fig, ax = new_fig("full")
    for k, (m, g) in enumerate(gap[gap.variant == "white"].groupby("model", sort=False)):
        g = g.sort_values("step")
        x = np.where(g.step == 0, 0.5, g.step)
        ax.plot(x, g.excess_curve, color=SERIES[k % 4], marker=series_style(k)["marker"], ms=3, lw=1.2, label=f"pythia-{m}")
        sc = g[np.isfinite(g.excess_lo)]                     # the scored 95% ranges exist at step 0 and step 143,000 only
        xs = np.where(sc.step == 0, 0.5, sc.step)
        ax.errorbar(xs, sc.excess, yerr=[sc.excess - sc.excess_lo, sc.excess_hi - sc.excess], fmt="o", mfc="white", color=SERIES[k % 4], capsize=3, lw=1)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xscale("log")
    ticks = [0.5, 1, 10, 100, 1000, 10000, 100000]
    ax.set_xticks(ticks, ["0"] + [f"{t:,}" for t in ticks[1:]])
    ax.set_xlabel("training step (log axis; step 0 drawn at the left)"); ax.set_ylabel("whitened excess gap")
    ax.legend(loc="upper left", fontsize=7)
    last = {m: g.sort_values("step").excess.iloc[-1] for m, g in gap[gap.variant == "white"].groupby("model", sort=False)}   # the scored value at the final step
    takeaway_title(ax, "Extension, not a replication: whitened excess gap over training, scored final value " + ", ".join(f"{m} {v:.2f}" for m, v in last.items()))
    save_fig(fig, name, alt, NB, stamp=stamp)
    return fig


def onset_by_depth(depth, onset_all, onset_equal, label: str, alt: str, name: str = "onset_by_depth", stamp: str | None = None):
    """CH6 (extension, not a replication): onset step against WordNet depth, with all words and with equal words per concept."""
    fig, axes = new_fig("full", ncols=2, sharey=True)
    depth = np.asarray(depth)
    for ax, onset, ttl in zip(axes, (onset_all, onset_equal), ("All words", "Equal words")):
        onset = np.asarray(onset, float)
        ds = [d for d in np.unique(depth) if np.isfinite(onset[depth == d]).sum() >= 5]
        q = np.array([np.nanpercentile(onset[depth == d], [25, 50, 75]) for d in ds])
        q = np.where(q <= 0, 0.5, q)
        ax.errorbar(ds, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o-", color=ACCENT, capsize=2, ms=3, lw=1)
        ax.set_yscale("log"); ax.set_ylim(0.3, 3e5)
        ax.set_yticks([0.5, 10, 1000, 100000], ["0", "10", "1,000", "100,000"])
        ax.minorticks_off(); ax.set_xlabel("WordNet depth (0 = the root)"); ax.set_title(ttl, loc="left")
    axes[0].set_ylabel("onset step (median, quartiles)")
    fig.suptitle(f"Extension, not a replication, {label}: onset step against depth in the tree", x=0.01, ha="left", fontweight="bold", fontsize=9)
    save_fig(fig, name, alt, NB, stamp=stamp)
    return fig


# ---------------------------------------------------------------- the safety map (the body of figs27.safety_map at e99bc7b: four boxes)
def safety_map(here: int, helps: int, label: str, nb: str, alt: str, stamp: str | None = None):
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
    save_fig(fig, "safety_map", alt, nb, stamp=stamp)
    return fig


def planted_check(rows: dict, alt: str, name: str = "planted_check"):
    """The plumbing test: excess gap with 95% intervals on the planted tree and on the two matrices that must show nothing."""
    fig, ax = new_fig("full")
    labels = list(rows)
    for i, k in enumerate(labels):
        r = rows[k]
        ax.errorbar(r["excess"], len(labels) - 1 - i, xerr=[[r["excess"] - r["excess_lo"]], [r["excess_hi"] - r["excess"]]], fmt="o",
                    color=SERIES[0] if i == 0 else MUTED, capsize=3)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(labels)), labels[::-1])
    ax.set_xlabel("excess gap (mean |cos|, with 95% interval)")
    takeaway_title(ax, "Planted-tree check: the whitened tree against the plain, shuffled and Gaussian controls")
    save_fig(fig, name, alt, NB)
    return fig
