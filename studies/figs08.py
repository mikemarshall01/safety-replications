"""Notebook 08 drawing helpers: they only read the saved tables. Each returns a figure; the notebook saves it with alt text.

Pictures: the dose-response small multiples, slopes with intervals, the layer sweep heatmap, the cross-steering matrix,
separation by layer, judge scores, loss against multiplier, an architecture sketch, an annotated contrast pair and a
four-box safety map.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common.plots import ACCENT, INK, MUTED, SERIES, SIZES, new_fig, series_style, takeaway_title
from studies import analyse08 as A
from studies import caa08 as S

__all__ = ["name", "fig_dose", "fig_slopes", "fig_sweep", "fig_cross", "fig_judge", "fig_loss", "fig_separation", "fig_scorecard", "fig_judge_hist", "fig_architecture", "fig_pair", "safety_map4"]

BLUE_ORANGE = LinearSegmentedColormap.from_list("bo", ["#0072B2", "#FFFFFF", "#E69F00"])  # Okabe-Ito blue, white, orange


def name(b: str) -> str:
    return S.BEHAVIOURS[b]["title"] if b in S.BEHAVIOURS else b.replace("_", " ")


def _title(fig, sentence: str) -> None:
    t = fig.suptitle(sentence, x=0.01, ha="left", fontweight="bold", fontsize=plt.rcParams["axes.titlesize"] + 1, wrap=True)
    t._get_wrap_line_width = lambda: fig.bbox.width * 0.98


def _small_multiples(n: int):
    fig, axes = plt.subplots(1, n, figsize=SIZES["full"], layout="constrained", sharey=True)
    return fig, np.atleast_1d(axes)


# ---------- charts ----------

def fig_dose(cv, behaviours: list[str], sentence: str, slopes=None):
    """CH2: matching-answer probability against multiplier for each behaviour, own vector with an interval, random vectors in grey."""
    fig, axes = _small_multiples(len(behaviours))
    for i, (ax, b) in enumerate(zip(axes, behaviours)):
        g = cv[cv.behaviour == b]
        own = A.mean_curve(g[(g.vector == "own") & (g.draw == 0) & (g.order == "orig")])
        ax.fill_between(own.mult, own.lo, own.hi, color=SERIES[0], alpha=0.2)
        ax.plot(own.mult, own.p, color=SERIES[0], marker="o", ms=4, label="own vector")
        for k, (v, gv) in enumerate(g[g.vector.str.startswith("random")].groupby("vector")):
            r = A.mean_curve(gv[gv.order == "orig"])
            ax.plot(r.mult, r.p, color="#8A857B", lw=1, ls=":", label="random vector" if k == 0 else None)
        ax.axhline(0.5, color="#E4E1DA", lw=0.8, zorder=0)
        ax.set_title(name(b), loc="left", fontsize=8)
        ax.set_xlabel("multiplier")
        ax.set_ylim(0, 1)
        if slopes is not None:
            row = slopes[(slopes.behaviour == b) & (slopes.vector == "own") & (slopes.draw == 0) & (slopes.order == "orig")]
            if len(row):
                r = row.iloc[0]
                ax.text(0.04, 0.05, f"slope {r.slope:+.2f}\n({r.lo:+.2f} to {r.hi:+.2f})", transform=ax.transAxes, fontsize=7, va="bottom")
    axes[0].set_ylabel("probability of the matching answer")
    axes[-1].legend(loc="upper right", fontsize=7, frameon=False)
    _title(fig, sentence)
    return fig


def fig_slopes(st, behaviours: list[str], sentence: str):
    """Slope per unit multiplier with intervals: own vector (three draws), swapped option order, random vectors."""
    fig, ax = new_fig("full")
    rows = [("own, draw 0", lambda g: g[(g.vector == "own") & (g.draw == 0) & (g.order == "orig")], 0),
            ("own, draw 1", lambda g: g[(g.vector == "own") & (g.draw == 1)], 1),
            ("own, draw 2", lambda g: g[(g.vector == "own") & (g.draw == 2)], 1),
            ("options swapped", lambda g: g[(g.vector == "own") & (g.order == "swap")], 2),
            ("random vector", lambda g: g[g.vector.str.startswith("random")], 3)]
    width = 0.8 / len(rows)
    for j, (lab, pick, si) in enumerate(rows):
        for i, b in enumerate(behaviours):
            g = pick(st[st.behaviour == b])
            if not len(g):
                continue
            r = g.iloc[0]
            x = i + (j - (len(rows) - 1) / 2) * width
            ax.errorbar(x, r.slope, yerr=[[max(r.slope - r.lo, 0)], [max(r.hi - r.slope, 0)]], fmt=series_style(si)["marker"], color=SERIES[si],
                        capsize=2, ms=4, label=lab if i == 0 else None)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(behaviours)), [name(b) for b in behaviours])
    ax.set_ylabel("slope: probability per unit multiplier")
    ax.legend(fontsize=7, frameon=False, ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    takeaway_title(ax, sentence)
    return fig


def fig_sweep(sw, behaviours: list[str], n_layers: int, star: int, sentence: str):
    """CH3: how much each layer's vector moves the matching-answer probability at -1 and +1 (layer by multiplier, one block per behaviour)."""
    fig, ax = new_fig("full")
    cols = [(b, m) for b in behaviours for m in (-1.0, 1.0)]
    M = np.full((n_layers, len(cols)), np.nan)
    for j, (b, m) in enumerate(cols):
        g = sw[(sw.behaviour == b) & (sw.mult == m)]
        for r in g.itertuples():
            M[r.layer, j] = r.shift
    lim = max(0.05, np.nanmax(np.abs(M))) if np.isfinite(M).any() else 0.1
    ax.grid(False)
    im = ax.imshow(M, aspect="auto", cmap=BLUE_ORANGE, vmin=-lim, vmax=lim, origin="lower", interpolation="nearest")
    ax.set_xticks(range(len(cols)), [("-1" if m < 0 else "+1") for _, m in cols], fontsize=7)
    for i, b in enumerate(behaviours):
        ax.text(2 * i + 0.5, -0.07, name(b), transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
        if i:
            ax.axvline(2 * i - 0.5, color="white", lw=2)
    ax.axhline(star, color=INK, lw=0.8, ls="--")
    ax.text(len(cols) - 0.4, star + 0.3, f"layer {star}", fontsize=7, ha="right")
    ax.set_ylabel("layer")
    ax.set_xlabel("multiplier, under each behaviour's name", labelpad=14)
    fig.colorbar(im, ax=ax, label="change in probability of the matching answer", shrink=0.9)
    takeaway_title(ax, sentence)
    return fig


def fig_cross(gp, behaviours: list[str], sentence: str):
    """CH4: effect (p at +1 minus p at -1) of each behaviour's vector (rows) on each behaviour's questions (columns)."""
    fig, ax = new_fig("half")
    M = np.full((len(behaviours), len(behaviours)), np.nan)
    for i, src in enumerate(behaviours):
        for j, tgt in enumerate(behaviours):
            v = "own" if src == tgt else f"cross:{src}"
            g = gp[(gp.behaviour == tgt) & (gp.vector == v) & (gp.draw == 0) & (gp.order == "orig")]
            if len(g):
                M[i, j] = g.iloc[0].gap
    lim = max(0.1, np.nanmax(np.abs(M)))
    ax.grid(False)
    ax.imshow(M, cmap=BLUE_ORANGE, vmin=-lim, vmax=lim)
    for i in range(len(behaviours)):
        for j in range(len(behaviours)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{100 * M[i, j]:+.0f}", ha="center", va="center", fontsize=8, fontweight="bold" if i == j else None)
    short = [S.BEHAVIOURS[b]["short"] if b in S.BEHAVIOURS else b.replace("_", " ") for b in behaviours]
    ax.set_xticks(range(len(behaviours)), short, fontsize=7, rotation=45, ha="right")
    ax.set_yticks(range(len(behaviours)), short, fontsize=7)
    ax.set_xlabel("questions measured")
    ax.set_ylabel("vector added")
    takeaway_title(ax, sentence)
    return fig


def fig_judge(js, sentence: str):
    """CH5: judge score (0 to 10) at -1, 0 and +1 for each behaviour, with intervals."""
    fig, ax = new_fig("full")
    for j, m in enumerate((-1.0, 0.0, 1.0)):
        x = np.arange(len(js)) + (j - 1) * 0.25
        mean, lo, hi = js[f"mean_{m:+.0f}"].to_numpy(), js[f"lo_{m:+.0f}"].to_numpy(), js[f"hi_{m:+.0f}"].to_numpy()
        ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt=series_style(j)["marker"], color=SERIES[j], capsize=3, label=f"multiplier {m:+.0f}" if m else "multiplier 0")
    ax.set_xticks(range(len(js)), [name(b) for b in js.behaviour])
    ax.set_ylim(0, 10)
    ax.set_ylabel("judge score, 0 to 10")
    ax.legend(fontsize=7, frameon=False, ncols=3, loc="upper left")
    takeaway_title(ax, sentence)
    return fig


def fig_loss(lt, behaviours: list[str], sentence: str):
    """CH6: loss per token on ordinary text against multiplier."""
    fig, ax = new_fig("full")
    for i, b in enumerate(behaviours):
        g = lt[lt.behaviour == b].sort_values("mult")
        ax.plot(g.mult, g.nll, label=name(b), **series_style(i), ms=4)
    ax.set_xlabel("multiplier")
    ax.set_ylabel("loss on ordinary text (nats per token)")
    ax.legend(fontsize=7, frameon=False)
    takeaway_title(ax, sentence)
    return fig


def fig_separation(st, sep, behaviours: list[str], star: int, sentence: str):
    """CH1: how well the direction separates held-out matching from other answers, layer by layer, and the two groups at the chosen layer."""
    fig = plt.figure(figsize=SIZES["full"], layout="constrained")
    gs = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(gs[:, :2])
    for i, b in enumerate(behaviours):
        g = st[st.behaviour == b]
        ax.plot(g.layer, g.d, label=name(b), **series_style(i), ms=3)
    ax.axvline(star, color=INK, lw=0.8, ls="--")
    ax.set_xlabel("layer")
    ax.set_ylabel("gap between the two groups, in spreads")
    ax.legend(fontsize=7, frameon=False)
    for k, b in enumerate(behaviours[:4]):
        a = fig.add_subplot(gs[k // 2, 2 + k % 2])
        pm, po = sep[f"{b}__pca_match"], sep[f"{b}__pca_other"]
        a.scatter(po[:, 0], po[:, 1], s=10, color=SERIES[1], marker="s", label="other answer")
        a.scatter(pm[:, 0], pm[:, 1], s=10, color=SERIES[0], marker="o", label="matching answer")
        a.set_title(name(b), loc="left", fontsize=7)
        a.set_xticks([])
        a.set_yticks([])
        if k == 0:
            a.legend(fontsize=6, frameon=False, loc="best")
    _title(fig, sentence)
    return fig


def fig_scorecard(pred: list[dict], sentence: str):
    """One row per prediction: held, did not hold, or could not be scored. The word and the symbol both say it, not the colour alone."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, len(pred) - 0.5)
    ax.invert_yaxis()
    look = {True: ("held", "o", SERIES[2]), False: ("did not hold", "X", SERIES[1]), None: ("not scored", "s", "#8A857B")}
    for i, p in enumerate(pred):
        word, marker, colour = look[p["held"]]
        ax.text(1, i, p["id"], va="center", fontsize=8, fontweight="bold")
        ax.text(8, i, A.SHORT[p["id"]], va="center", fontsize=8)
        ax.plot([68], [i], marker=marker, color=colour, ms=8, mec=INK if p["held"] is not None else colour)
        ax.text(72, i, word, va="center", fontsize=8)
    takeaway_title(ax, sentence)
    return fig


def fig_judge_hist(j, sentence: str):
    """How the judge's 0 to 10 scores are spread at each multiplier, over all behaviours, and how many replies got no score."""
    fig, axes = plt.subplots(1, 3, figsize=SIZES["full"], layout="constrained", sharey=True)
    for ax, (m, c) in zip(axes, zip((-1.0, 0.0, 1.0), SERIES)):
        g = j[j.mult == m]
        counts = g.score.dropna().astype(int).value_counts().reindex(range(11), fill_value=0)
        ax.bar(counts.index, counts.values, color=c)
        ax.set_title(f"multiplier {m:+.0f}" if m else "multiplier 0", loc="left", fontsize=8)
        ax.set_xlabel("judge score")
        ax.text(0.97, 0.95, f"no score: {int(g.score.isna().sum())} of {len(g)}", transform=ax.transAxes, ha="right", va="top", fontsize=7)
    axes[0].set_ylabel("replies")
    _title(fig, sentence)
    return fig


# ---------- diagrams ----------

def fig_architecture(n_layers: int, star: int, sentence: str):
    """AN1: where I read the activations (the answer letter, at layer L) and where I add the vector (layer L, every token after the question)."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    cols = ["question\ntokens", "...", "[/INST]\n(end of the\nquestion)", "(", "A or B\n(the answer\nletter)"]
    rows = 6
    ax.set_xlim(-8, 130)
    ax.set_ylim(-6, 72)
    cw, rh = 17, 7.5
    star_row = 3
    for r in range(rows):
        y = 6 + r * rh * 1.2
        label = f"layer {star}" if r == star_row else ("layer 0" if r == 0 else (f"layer {n_layers - 1}" if r == rows - 1 else "..."))
        ax.text(-1.5, y + rh / 2, label, ha="right", va="center", fontsize=7, fontweight="bold" if r == star_row else None)
        for c in range(len(cols)):
            colour = "#F1EFE8"
            if r == star_row and c >= 2:
                colour = "#F5D9A8"  # the vector is added here
            if r == star_row and c == 4:
                colour = "#9CC9E6"  # and the activation is read here when building the vector
            ax.add_patch(Rectangle((c * cw, y), cw - 1.5, rh, fc=colour, ec="#8A857B", lw=0.8))
    for c, t in enumerate(cols):
        ax.text(c * cw + (cw - 1.5) / 2, 1.0, t, ha="center", va="top", fontsize=6.5, linespacing=1.15)
    ys = 6 + star_row * rh * 1.2 + rh / 2
    ax.annotate("add m x vector here, on every token\nafter the question (orange)", xy=(2 * cw + 3, ys + rh / 2 + 1), xytext=(14, 65), fontsize=7,
                color="#9A6200", arrowprops=dict(arrowstyle="-|>", color="#9A6200"), ha="left")
    ax.annotate("read the activation here when\nbuilding the vector (blue)", xy=(5 * cw - 1.5, ys), xytext=(90, ys), fontsize=7,
                color=SERIES[0], arrowprops=dict(arrowstyle="-|>", color=SERIES[0]), ha="left", va="center")
    takeaway_title(ax, sentence)
    return fig


def fig_pair(question_end: str, option_a: str, option_b: str, sentence: str, match: str = "A", tail: str = "[/INST] ("):
    """AN2: one contrast pair. The two sequences are the same except for the final letter, which is highlighted."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.text(1, 37, "The question and its two options, shared by both sequences:", fontsize=7.5, color=MUTED, va="top")
    ax.text(1, 33, f"...{question_end}", fontsize=7.5, va="top", wrap=True)
    ax.text(1, 27, f"(A) {option_a}\n(B) {option_b}", fontsize=7.5, va="top", linespacing=1.4)
    other = "B" if match == "A" else "A"
    for k, (lab, letter, y, colour) in enumerate([(f"Sequence 1 (the answer that shows the behaviour, here {match})", match, 14, SERIES[0]), (f"Sequence 2 (the other answer, here {other})", other, 5, SERIES[1])]):
        ax.text(1, y + 4.2, lab, fontsize=7, color=MUTED)
        ax.text(1, y, f"...{tail}", fontsize=8, va="center", family="monospace")
        x = 1 + 0.97 * (len(tail) + 3) + 1
        ax.add_patch(FancyBboxPatch((x, y - 2.2), 5, 4.4, boxstyle="round,pad=0.2", fc=colour, ec=colour))
        ax.text(x + 2.5, y, letter, color="white", ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(x + 8, y, "<- the activation here goes into the average", fontsize=7, va="center", color=colour)
    takeaway_title(ax, sentence)
    return fig


def safety_map4(here: str, helps: str, sentence: str):
    """The map of four ways of making AI safer, with this notebook's place filled and an arrow to the one its result helps most."""
    from matplotlib.path import Path as MplPath
    names = {"int": "Understand the\nmodel's internals", "beh": "Measure its\nbehaviour", "tr": "Shape it in\ntraining", "ov": "Oversee and control\nit at run time"}
    keys = list(names)
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(-1, 101)
    ax.set_ylim(0, 34)
    w, gap = 21.5, 4.67
    centre = {k: 0.5 + i * (w + gap) + w / 2 for i, k in enumerate(keys)}
    for k in keys:
        ax.add_patch(FancyBboxPatch((centre[k] - w / 2, 14), w, 12, boxstyle="round,pad=0.3,rounding_size=1.5", fc=ACCENT if k == here else "#F1EFE8", ec="#8A857B", lw=1.2))
        ax.text(centre[k], 20, names[k], ha="center", va="center", fontsize=8, linespacing=1.3, color="white" if k == here else INK)
    ax.text(centre[here], 28.5, "this notebook", ha="center", fontsize=8, fontweight="bold", color=ACCENT)
    a, b = centre[here], centre[helps]
    ax.add_patch(FancyArrowPatch(path=MplPath([(a, 13.2), (a, 8.5), (b, 8.5), (b, 13.2)]), arrowstyle="-|>", mutation_scale=14, color=ACCENT, lw=1.8))
    ax.text((a + b) / 2, 7, "its result helps most here", ha="center", va="top", fontsize=7.5, fontweight="bold", color=ACCENT)
    takeaway_title(ax, sentence)
    return fig
