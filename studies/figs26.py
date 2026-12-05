"""Drawing and reading helpers for notebook 26. They only read saved tables; nothing here trains."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

from common.plots import ACCENT, INK, MUTED, SERIES, before_after, concept_map, new_fig, save_fig, series_style
from studies import read26 as r


def stored_counts(W: np.ndarray) -> np.ndarray:
    """Number of stored features for every model in a stack of weights (..., m, n)."""
    return r.n_stored(W)


def summarise(x: np.ndarray, axis: int = -1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, minimum and maximum over the seed axis."""
    return x.mean(axis), x.min(axis), x.max(axis)


def draw_toy_nodes(ax, n_show: int, m_show: int) -> None:
    """Circles for the inputs, hidden numbers and rebuilt outputs, and the lines between them."""
    ys_in, ys_h = np.linspace(47, 9, n_show), np.linspace(36, 20, m_show)
    for yi in ys_in:
        for yh in ys_h:
            ax.plot([18, 50], [yi, yh], color="#C9C4B8", lw=0.7, zorder=1)
            ax.plot([50, 82], [yh, yi], color="#C9C4B8", lw=0.7, zorder=1)
    for k, y in enumerate(ys_in):
        for x0, lab in ((18, f"x{k + 1}"), (82, f"x'{k + 1}")):
            ax.scatter([x0], [y], s=620, fc="#F1EFE8", ec=MUTED, zorder=3)
            ax.text(x0, y, lab, ha="center", va="center", fontsize=7, zorder=4)
    for k, y in enumerate(ys_h):
        ax.scatter([50], [y], s=900, fc=ACCENT, ec=ACCENT, zorder=3)
        ax.text(50, y, f"h{k + 1}", ha="center", va="center", fontsize=7.5, color="white", zorder=4)


def plot_toy_model(n_show: int = 5, m_show: int = 2):
    """The toy model as a picture: n inputs, m hidden numbers, n outputs."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    draw_toy_nodes(ax, n_show, m_show)
    ax.text(18, 58, "n features in\n(most are 0)", ha="center", fontsize=8, va="top")
    ax.text(50, 47, f"m = {m_show} hidden numbers", ha="center", fontsize=8)
    ax.text(82, 58, "n features rebuilt", ha="center", fontsize=8, va="top")
    ax.text(34, 4, "h = W x", ha="center", fontsize=9)
    ax.text(66, 4, "x' = ReLU(W^T h + b)", ha="center", fontsize=9)
    ax.set_title("The toy model: squeeze n features through m numbers, then rebuild them", loc="left", fontsize=10)
    return fig


def draw_plane(ax, W: np.ndarray, label: bool = True) -> None:
    """Draw each feature of a 2-hidden-number model as an arrow from the origin. Blue = stored, grey = not stored. Numbers: 1 is the most important."""
    nr = r.norms(W)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, ls=":", color=MUTED, lw=0.8))
    for j in range(W.shape[1]):
        on = nr[j] > r.STORED
        ax.annotate(
            "",
            xy=W[:, j],
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color=SERIES[0] if on else "#B0B0B0", lw=1.6 if on else 0.8),
        )
        if on and label:
            ax.text(*(W[:, j] * 1.2), str(j + 1), fontsize=8, ha="center", va="center", color=INK)
    ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), aspect="equal", xticks=[], yticks=[])
    ax.axhline(0, color="#E4E1DA", lw=0.6)
    ax.axvline(0, color="#E4E1DA", lw=0.6)


def plot_before_after_directions(a: dict, stamp: str | None = None):
    """Dense features against sparse features, same axes: the directions of the features in the plane (first model of each level)."""
    levels = list(a["S"])
    lo, hi = 0, len(levels) - 1
    fig = before_after(
        lambda ax: draw_plane(ax, a["W"][lo, 0]),
        lambda ax: draw_plane(ax, a["W"][hi, 0]),
        f"Dense features (S = {levels[lo]:g})",
        f"Sparse features (S = {levels[hi]:g})",
        f"With dense features I count {int(stored_counts(a['W'][lo, 0]))} stored; with sparse features, {int(stored_counts(a['W'][hi, 0]))}",
    )
    return fig


def plot_pentagon(a: dict, stamp: str | None = None):
    """Equally important sparse features in two numbers: the directions, and the signed cosine of every pair."""
    W = a["W_equal"][0]
    fig, (ax, bx) = new_fig("full", ncols=2)
    draw_plane(ax, W)
    ang = np.degrees(np.arctan2(W[1], W[0])) % 360
    gaps = np.diff(np.append(np.sort(ang), np.sort(ang)[0] + 360))
    ax.set_title("The arrows of one model", loc="left", fontsize=8)
    ax.text(
        0,
        -1.42,
        "gaps between neighbours: " + ", ".join(f"{g:.0f}" for g in gaps) + " degrees",
        ha="center",
        fontsize=7,
    )
    nr = r.norms(W)
    G = (W.T @ W) / np.outer(nr, nr)
    iu = np.triu_indices(W.shape[1], 1)
    pairs = sorted(zip(G[iu], iu[0], iu[1]), reverse=True)  # signed: + is a leak, - is cut off by the ReLU
    vals = [p[0] for p in pairs]
    bx.barh(
        range(len(pairs)),
        vals,
        color=[SERIES[1] if v > 0 else "white" for v in vals],
        edgecolor=SERIES[1],
        hatch=[None if v > 0 else "///" for v in vals],
    )
    bx.set_yticks(range(len(pairs)), [f"{i + 1} and {j + 1}" for _, i, j in pairs], fontsize=7)
    bx.invert_yaxis()
    bx.axvline(0, color=INK, lw=0.8)
    bx.set_xlim(-1, 1)
    bx.set_xlabel("cosine: + leaks into the rebuild, - is cut off by the ReLU", fontsize=7)
    bx.set_title(
        f"Neighbours leak a little ({max(vals):+.2f}); far pairs point away ({min(vals):+.2f})", loc="left", fontsize=8
    )
    words = {3: "Three", 4: "Four", 5: "Five", 6: "Six"}.get(W.shape[1], str(W.shape[1]))
    spacing = (
        f"{gaps.min():.0f} degrees apart"
        if round(gaps.min()) == round(gaps.max())
        else f"{gaps.min():.0f} to {gaps.max():.0f} degrees apart"
    )
    fig.suptitle(
        f"{words} equally important features in two numbers sit {spacing}",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=10,
    )
    return fig, gaps, vals


DIVERGING = LinearSegmentedColormap.from_list(
    "okabe_ito_diverging", ["#E69F00", "white", "#0072B2"]
)  # orange = negative, blue = positive


def plot_wtw_annotated(W: np.ndarray, S: float, stamp: str | None = None):
    """One W^T W heatmap with the diagonal (stored) and an off-diagonal cell (interference) pointed out."""
    G = r.wtw(W)
    n = G.shape[0]
    fig, ax = new_fig("full")
    im = ax.imshow(G, cmap=DIVERGING, vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, shrink=0.8, label="W^T W (what feature i adds to the rebuild of j)")
    ax.set_xlabel("feature j")
    ax.set_ylabel("feature i")
    ax.set_xticks(range(0, n, max(1, n // 10)), range(1, n + 1, max(1, n // 10)))
    ax.set_yticks(range(0, n, max(1, n // 10)), range(1, n + 1, max(1, n // 10)))
    off = np.abs(G - np.diag(np.diag(G)))
    i, j = np.unravel_index(off.argmax(), off.shape)
    k_last = int(np.flatnonzero(np.diag(G) > r.STORED**2).max())  # last stored feature on the diagonal
    ax.annotate(
        "diagonal = how strongly\neach feature is stored\n(about 1 means fully)",
        xy=(k_last, k_last),
        xytext=(n * 0.62, n * 0.22),
        fontsize=8,
        arrowprops=dict(arrowstyle="-|>", color=INK),
    )
    ax.annotate(
        f"off the diagonal = interference\n(features {i + 1} and {j + 1}: {G[i, j]:+.2f})",
        xy=(j, i),
        xytext=(n * 0.05, n * 0.88),
        fontsize=8,
        color=INK,
        bbox=dict(fc="white", ec=MUTED, pad=2),
        arrowprops=dict(arrowstyle="-|>", color=INK),
    )
    ax.set_title(
        f"S = {S:g}: {int((np.diag(G) > r.STORED**2).sum())} features stored, some in opposite pairs",
        loc="left",
        fontsize=9,
    )
    return fig


def plot_stored_vs_sparsity(b: dict, m: int, stamp: str | None = None):
    """How many features are stored at each sparsity, ReLU beside linear. Line = mean over seeds, band = lowest to highest."""
    S = b["S"]
    fig, ax = new_fig("full")
    for i, (name, key) in enumerate((("with ReLU", "W_relu"), ("linear (no ReLU)", "W_linear"))):
        mean, lo, hi = summarise(stored_counts(b[key]))
        ax.fill_between(range(len(S)), lo, hi, color=SERIES[i], alpha=0.18)
        ax.plot(range(len(S)), mean, label=name, **series_style(i))
    ax.axhline(m, color=INK, ls=":", lw=1)
    ax.text(len(S) - 1, m + 0.25, f"m = {m} numbers in the middle", fontsize=7, ha="right")
    ax.set_xticks(range(len(S)), [f"{s:g}" for s in S])
    ax.set_xlabel("sparsity S (share of the time each feature is off)")
    ax.set_ylabel("features stored (length above 0.5)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    ax.set_title(
        "Sparse features: the ReLU model stores more than it has numbers; the linear one never does",
        loc="left",
        fontsize=9,
    )
    return fig


def plot_wtw_across_sparsity(b: dict, stamp: str | None = None):
    """W^T W of the first ReLU model at each sparsity, side by side."""
    S = b["S"]
    fig, axes = new_fig("full", ncols=len(S))
    for ax, k, s in zip(np.atleast_1d(axes), range(len(S)), S):
        im = ax.imshow(r.wtw(b["W_relu"][k, 0]), cmap=DIVERGING, vmin=-1, vmax=1)
        ax.set_title(f"S = {s:g}", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    np.atleast_1d(axes)[0].set_ylabel("feature i, 1 = most important", fontsize=7)
    fig.colorbar(im, ax=list(np.atleast_1d(axes)), shrink=0.7, label="W^T W")
    fig.suptitle(
        "As the features get sparser, more are stored on the diagonal, many as opposite pairs off it",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=9,
    )
    return fig


PHASES = ["not stored", "own dimension", "superposition"]
PHASE_COLOURS = ["#D9D9D9", "#E69F00", "#0072B2"]


def modal_phase(c: dict) -> tuple[np.ndarray, np.ndarray]:
    """Phase of the extra feature in every cell: the most common answer over the seeds, and the share of seeds that gave it."""
    W = c["W"]  # (density, relative importance, seed, m, n)
    g1, g2, k = W.shape[:3]
    code = np.array(
        [[[PHASES.index(r.extra_feature_status(W[i, j, s])) for s in range(k)] for j in range(g2)] for i in range(g1)]
    )
    counts = np.stack([(code == p).sum(-1) for p in range(3)], -1)
    return counts.argmax(-1), counts.max(-1) / k


def draw_phase(ax, phase: np.ndarray, c: dict, title: str) -> None:
    ax.imshow(
        phase,
        origin="lower",
        cmap=ListedColormap(PHASE_COLOURS),
        vmin=0,
        vmax=2,
        aspect="auto",
        interpolation="nearest",
    )
    lr, ld = np.log10(c["rel"]), np.log10(c["density"])
    xt = [np.interp(np.log10(v), lr, np.arange(len(lr))) for v in (0.1, 1, 10)]
    yt = [np.interp(-np.log10(v), -ld, np.arange(len(ld))) for v in (1, 0.1, 0.01)]  # density falls along the axis
    ax.set_xticks(xt, ["0.1", "1", "10"])
    ax.set_yticks(yt, ["1", "0.1", "0.01"])
    ax.set_xlabel("extra feature's importance", fontsize=7)
    ax.set_title(title, loc="left", fontsize=8)


def plot_phase(c21: dict, theory: dict, c32: dict, theory_first: dict | None = None):
    """Phase diagrams: trained n=2, m=1; the theory for the same case (drawn by optimisation), first fit beside the fixed one if given; trained n=3, m=2."""
    p21, agree21 = modal_phase(c21)
    p32, agree32 = modal_phase(c32)
    match = lambda th_: f"{(p21 == th_['phase']).mean():.0%}"
    panels = [
        ("Trained, 2 in 1", None),
        *(
            [(f"Theory, first fit (bug)\n{match(theory_first)} match: the verdict", theory_first)]
            if theory_first is not None
            else []
        ),
        (
            f"Theory, after the fix\n{match(theory)} match, post hoc" if theory_first is not None else "Theory, 2 in 1",
            theory,
        ),
        ("Trained, 3 in 2", None),
    ]
    fig, axes = new_fig("full", ncols=len(panels))
    for ax, (title, th_) in zip(axes, panels):
        if th_ is not None:
            draw_phase(ax, th_["phase"], th_, title)
        else:
            draw_phase(ax, p21 if "2 in 1" in title else p32, c21 if "2 in 1" in title else c32, title)
    axes[0].set_ylabel("how often a feature is on (1 - S)", fontsize=7)
    fig.legend(
        handles=[Patch(fc=c, ec=INK, label=n) for c, n in zip(PHASE_COLOURS, PHASES)],
        loc="outside lower center",
        ncols=3,
        fontsize=7,
        frameon=False,
    )
    fig.suptitle(
        "Dense: the extra feature is dropped or gets its own number. Sparse: it is mostly squeezed in",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=9,
    )
    return fig, p21, agree21, p32, agree32


REFERENCE_D = [(1, "1"), (3 / 4, "3/4"), (2 / 3, "2/3"), (1 / 2, "1/2"), (2 / 5, "2/5"), (3 / 8, "3/8")]


def dimensionality_tables(d: dict) -> tuple[np.ndarray, list[np.ndarray]]:
    """D* for every model (levels, seeds) and the per-feature D_i of the stored features, one array per sparsity level."""
    W = d["W"]
    dstar = np.array([[r.dims_per_feature(W[i, s]) for s in range(W.shape[1])] for i in range(W.shape[0])])
    per = [
        np.concatenate([r.feature_dimensionality(W[i, s])[r.norms(W[i, s]) > r.STORED] for s in range(W.shape[1])])
        for i in range(W.shape[0])
    ]
    return dstar, per


def plot_dimensionality(d: dict, dstar: np.ndarray, per: list[np.ndarray]):
    x = 1 / d["density"]
    fig, (ax, bx) = new_fig("full", ncols=2, sharex=True)
    mean, lo, hi = summarise(dstar)
    ax.fill_between(x, lo, hi, color=SERIES[0], alpha=0.2)
    ax.plot(x, mean, **series_style(0))
    for v, lab in ((1, "1"), (0.5, "1/2")):
        ax.axhline(v, color=INK, ls=":", lw=0.9)
        ax.text(x[-1], v + 0.02, lab, fontsize=7, ha="right")
    ax.set(
        xscale="log",
        xlabel="1 / (1 - S): how sparse",
        ylabel="D* = numbers per feature, over all features",
        ylim=(0, 1.15),
    )
    ax.set_title("Numbers per feature, whole model", loc="left", fontsize=8)
    rng = np.random.default_rng(0)
    for xi, vals in zip(x, per):
        bx.scatter(xi * np.exp(rng.normal(0, 0.03, len(vals))), vals, s=4, color=SERIES[0], alpha=0.35)
    for v, lab in REFERENCE_D:
        bx.axhline(v, color=MUTED, ls=":", lw=0.7)
        below = lab == "3/8"  # 2/5 and 3/8 are close: put 3/8 under its line
        bx.text(
            x[0] * 0.99,
            v - 0.01 if below else v + 0.01,
            lab,
            fontsize=6.5,
            color=MUTED,
            ha="right",
            va="top" if below else "bottom",
        )
    bx.set(xscale="log", xlabel="1 / (1 - S): how sparse", ylim=(0, 1.15))
    bx.set_title("Each stored feature's own share of a number", loc="left", fontsize=8)
    fig.suptitle(
        "Numbers per feature fall from 1 as features get sparser;\nonly one of my levels falls inside the paper's pause at 1/2",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=10,
    )
    return fig


def plot_dynamics(e: dict, seed: int = 0):
    """Loss for every seed (top) and the length of each feature's column for one seed (bottom), against log steps."""
    steps = e["steps"]
    keep = steps > 0
    nr = r.norms(e["W"])  # (checkpoint, seed, feature)
    fig, (ax, bx) = new_fig("full", nrows=2, sharex=True)
    for s in range(nr.shape[1]):
        ax.plot(
            steps[keep],
            e["loss"][keep, s],
            lw=1.6 if s == seed else 0.8,
            alpha=1 if s == seed else 0.45,
            color=SERIES[0],
        )
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("loss, every seed", fontsize=7)
    ax.set_title("The loss comes down in stages, and each stage is a feature joining", loc="left", fontsize=9)
    onsets = [r.onset_step(steps, nr[:, seed, j]) for j in range(nr.shape[2])]
    for j in range(nr.shape[2]):
        style = (
            series_style(j)
            if j < 4
            else {**series_style(j), "marker": ["v", "P"][(j - 4) % 2], "ls": "-", "mfc": "white"}
        )
        bx.plot(steps[keep], nr[keep, seed, j], label=f"feature {j + 1}", **style)
        if np.isfinite(onsets[j]):
            for a_ in (ax, bx):
                a_.axvline(onsets[j], color=SERIES[j % 4], ls=":", lw=0.9, alpha=0.8)
    bx.axhline(r.STORED, color=INK, ls="--", lw=0.8)
    bx.text(steps[keep][0], r.STORED + 0.03, "stored above 0.5", fontsize=7)
    bx.set_xscale("log")
    bx.set_xlabel("training steps (log scale; step 0 not shown)")
    bx.set_ylabel(f"column length, seed {seed}", fontsize=7)
    bx.legend(fontsize=6, ncols=3, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    return fig, onsets


LINESTYLES_TRACE = ["-", "--", ":", "-."]


def draw_traces(ax, f: dict, seed: int) -> None:
    """The sampler's loss for each chain at the checkpoint with the highest LLC: did the chains settle?"""
    ti = int(np.nanargmax(np.nanmean(f["llc"][:, seed], -1)))
    for c in range(f["traces"].shape[2]):
        ax.plot(
            f["trace_t"],
            f["traces"][ti, seed, c],
            lw=0.7,
            marker="none",
            ls=LINESTYLES_TRACE[c % 4],
            label=f"chain {c}",
            color=SERIES[c % 4],
        )
    ax.set_xlabel("sampler step")
    ax.set_ylabel("loss seen by the sampler")
    ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=4, frameon=False)
    ax.set_title(
        f"Did the chains settle?\nStep {int(f['steps'][ti])}, R-hat {f['rhat'][ti, seed]:.2f}", loc="left", fontsize=8
    )


def plot_llc(f: dict, e: dict, seed: int = 0):
    """LLC against steps for every seed (left) and the sampler's loss traces for four chains at one checkpoint (right)."""
    steps = f["steps"]
    keep = steps > 0
    fig, (ax, bx) = new_fig("full", ncols=2, gridspec_kw={"width_ratios": [1.6, 1]})
    mean = np.nanmean(f["llc"], -1)  # (checkpoint, seed)
    se = np.nanstd(f["llc"], -1, ddof=1) / np.sqrt(f["llc"].shape[-1])
    for s in range(mean.shape[1]):
        style = series_style(s) if s < 4 else {**series_style(s), "marker": "v", "ls": "-", "mfc": "white"}
        ax.plot(steps[keep], mean[keep, s], label=f"seed {s}", **style)
        ax.fill_between(steps[keep], (mean - se)[keep, s], (mean + se)[keep, s], color=SERIES[s % 4], alpha=0.12)
    nr = r.norms(e["W"])
    for o in [r.onset_step(e["steps"], nr[:, seed, j]) for j in range(nr.shape[2])]:
        if np.isfinite(o):
            ax.axvline(o, color=MUTED, ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("training steps (log scale; dotted: a feature of seed 0 joins)", fontsize=7)
    ax.set_ylabel("local learning coefficient (LLC)")
    ax.legend(fontsize=6, loc="upper left", ncols=2)
    ax.set_title("The LLC over the same steps", loc="left", fontsize=9)
    draw_traces(bx, f, seed)
    return fig


def fork_onsets(g: dict) -> dict:
    """Column lengths, onset steps and the 'later' features for the original run and the three forks, all on the original's checkpoint grid."""
    steps, fork = g["steps"], int(g["fork"])
    pre = steps < fork
    W = {"orig": g["W_orig"]}
    for k in ("unchanged", "knob", "control"):
        W[k] = np.concatenate([g["W_orig"][pre], g[f"W_{k}"]])  # the saved run before the fork, then the fork
    nr = {k: r.norms(v) for k, v in W.items()}
    S, n = nr["orig"].shape[1], nr["orig"].shape[2]
    onset = {
        k: np.array([[r.onset_step(steps, v[:, s, j]) for j in range(n)] for s in range(S)]) for k, v in nr.items()
    }  # (seed, feature)
    need = int(np.ceil(0.6 * S))  # 3 of 5 models, as pre-registered; 2 of 2 in the plumbing run
    later = [j for j in range(n) if (onset["orig"][:, j] > fork).sum() >= need]
    return {
        "steps": steps,
        "fork": fork,
        "nr": nr,
        "W": W,
        "onset": onset,
        "later": later,
        "knob": int(g["knob"]),
        "control": int(g["control"]),
    }


def feature_moves(ft: dict, k: str) -> list[dict]:
    """For each later feature: median shift in onset step (fork minus original), the seed spread, and whether it moved (rule in the prereg)."""
    on = ft["onset"]
    spread = {
        j: float(np.std(on["orig"][np.isfinite(on["orig"][:, j]), j], ddof=1)) for j in ft["later"]
    }  # later features have at least ceil(0.6 x models) onsets, so 2 or more
    rows = []
    for j in ft["later"]:
        both = np.isfinite(on[k][:, j]) & np.isfinite(on["orig"][:, j])
        shift = (on[k][:, j] - on["orig"][:, j])[both]
        lost = int((~np.isfinite(on[k][:, j]) & np.isfinite(on["orig"][:, j])).sum())
        med = float(np.median(shift)) if len(shift) else float("nan")
        moved = lost >= 3 or (len(shift) > 0 and abs(med) > spread[j])
        rows.append(
            {
                "feature": j + 1,
                "median_shift": med,
                "spread": float(spread[j]),
                "n_seeds": int(both.sum()),
                "lost": lost,
                "moved": bool(moved),
            }
        )
    return rows


def onset_angles(ft: dict, k: str) -> list[float]:
    """Median angle between each later feature's column at its onset and feature 1's column at the fork, over the models where it forms."""
    steps, i_fork = ft["steps"], int(np.flatnonzero(ft["steps"] == ft["fork"])[0])
    knob_dir = ft["W"]["orig"][i_fork][:, :, ft["knob"]]  # (seed, m)
    out = []
    for j in ft["later"]:
        vals = [
            r.angle_deg(ft["W"][k][int(np.flatnonzero(steps == o)[0])][s][:, j], knob_dir[s])
            for s, o in enumerate(ft["onset"][k][:, j])
            if np.isfinite(o)
        ]
        out.append(float(np.median(vals)) if vals else float("nan"))
    return out


def fork_tables(g: dict) -> dict:
    """Everything the notebook says about the fork: onsets, which later features moved under each fork, and their angles."""
    ft = fork_onsets(g)
    ft["moves"] = {k: feature_moves(ft, k) for k in ("knob", "control", "unchanged")}
    ft["angles"] = {k: onset_angles(ft, k) for k in ("orig", "knob")}
    return ft


def _spread_end_labels(ax, x, ends, gap_pt: float = 9.0) -> None:
    """Feature numbers at the line ends, pushed apart (in points) where the lines finish close together."""
    ends = sorted(ends)
    ymin, ymax = ax.get_ylim()
    pt_per_unit = ax.figure.get_figheight() * 72 * 0.6 / (ymax - ymin)  # rough axes height in points
    offs = []
    for y, _, _ in ends:
        pos = y * pt_per_unit
        offs.append(max(pos, offs[-1] + gap_pt) if offs else pos)
    shift = (sum(offs) - sum(y * pt_per_unit for y, _, _ in ends)) / len(ends)
    for (y, n, col), o in zip(ends, offs):
        ax.annotate(f" {n}", (x, y), xytext=(0, o - y * pt_per_unit - shift), textcoords="offset points",
                    fontsize=7, va="center", color=col)


def plot_fork(ft: dict):
    """Later features' column lengths (mean over seeds) in each fork, solid, against the original run, dotted. Same axes."""
    steps, fork = ft["steps"], ft["fork"]
    fig, axes = new_fig("full", ncols=3, sharey=True)
    titles = {
        "unchanged": "Nothing changed",
        "knob": f"Knob: feature {ft['knob'] + 1} off",
        "control": f"Control: feature {ft['control'] + 1} off",
    }
    sel = steps >= fork
    for ax, k in zip(axes, ("unchanged", "knob", "control")):
        ends = []
        for i, j in enumerate(ft["later"][:6]):
            ax.plot(
                steps[sel], ft["nr"]["orig"][sel][:, :, j].mean(1), color=SERIES[i % 4], ls=":", lw=1.4, marker="none"
            )
            ax.plot(
                steps[sel],
                ft["nr"][k][sel][:, :, j].mean(1),
                color=SERIES[i % 4],
                ls="-",
                lw=1.2,
                marker=series_style(i)["marker"],
                markevery=max(1, sel.sum() // 6),
                ms=3.5,
            )
            ends.append((ft["nr"][k][-1, :, j].mean(), j + 1, SERIES[i % 4]))
        _spread_end_labels(ax, steps[-1], ends)
        ax.axhline(r.STORED, color=INK, ls="--", lw=0.7)
        ax.set_title(titles[k], loc="left", fontsize=7.5)
        ax.set_xlabel("training steps", fontsize=7)
    axes[0].set_ylabel("column length, mean of the seeds\n(solid = this fork, dotted = original)", fontsize=7)
    fig.suptitle(
        "Neither switch moved the later features by more than the spread across models",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=9,
    )
    return fig


def llc_rise(f: dict, s: int, i: int) -> tuple[float, float]:
    """LLC rise from the two checkpoints before checkpoint i to the two after, and its standard error from the chains (seed s)."""
    c = f["llc"][:, s]  # (checkpoint, chain)
    before, after = c[i - 2 : i], c[i + 1 : i + 3]
    se = float(
        np.sqrt((before.var(1, ddof=1).mean() + after.var(1, ddof=1).mean()) / (2 * c.shape[1]))
    )  # SE of a mean over 2 checkpoints x 4 chains, each side
    return float(after.mean() - before.mean()), se


def event_tables(e: dict, f: dict | None = None) -> pd.DataFrame:
    """One row per readable (seed, feature) onset: did the log loss fall at least 3 times its usual 3-checkpoint drop there, and (with f) did the LLC rise?"""
    steps, nr, ll = e["steps"], r.norms(e["W"]), np.log(e["loss"])
    win = ll[:-2] - ll[2:]  # window i is centred on checkpoint i + 1
    rows = []
    for s in range(nr.shape[1]):
        thr = 3 * np.median(win[:, s])
        for j in range(nr.shape[2]):
            o = r.onset_step(steps, nr[:, s, j])
            i = int(np.flatnonzero(steps == o)[0]) if np.isfinite(o) else -1
            if i < 2 or i > len(steps) - 3:
                continue
            row = {
                "seed": s,
                "feature": j + 1,
                "onset": o,
                "loss_aligned": bool(win[i - 1, s] >= thr),
                "chance": float((win[:, s] >= thr).mean()),
            }
            if f is not None:
                rise, se = llc_rise(f, s, i)
                row.update({"llc_rise": rise, "llc_se": se, "llc_aligned": bool(rise > 2 * se)})
            rows.append(row)
    cols = ["seed", "feature", "onset", "loss_aligned", "chance"] + (
        ["llc_rise", "llc_se", "llc_aligned"] if f is not None else []
    )
    return pd.DataFrame(rows, columns=cols)


SAFETY_NAMES = {
    "int": "Understand the model's\ninternals",
    "beh": "Measure its\nbehaviour",
    "tr": "Shape it\nin training",
    "ov": "Oversee and control\nit at run time",
}


def safety_map(here: str, helps: list[tuple[str, str]], nb: str, name: str, alt: str, stamp: str | None = None):
    """The fixed map of four safety approaches with this notebook's spot highlighted (same layout as notebook 15)."""
    nodes = {
        SAFETY_NAMES["int"]: (22, 40),
        SAFETY_NAMES["beh"]: (78, 40),
        SAFETY_NAMES["tr"]: (22, 12),
        SAFETY_NAMES["ov"]: (78, 12),
    }
    fig = concept_map(
        nodes=nodes,
        edges=[(SAFETY_NAMES[here], SAFETY_NAMES[h], label) for h, label in helps],
        highlight=[SAFETY_NAMES[here]],
        title="Where this notebook sits among approaches to safety",
        nb=None,
        box_w=22,
    )
    save_fig(fig, name, alt, nb, stamp=stamp)
    return fig


def plumbing_title(fig, name: str) -> None:
    """A plumbing chart has no finding, so its title says what it is, not the real run's takeaway."""
    text = f"Plumbing test of the '{name}' chart: toy-size data, not a finding"
    if name == "annotated_wtw":  # the one title too long for its two panels
        text = f"Plumbing test of '{name}': toy data, not a finding"
    if fig.get_suptitle():
        fig.suptitle(text, x=0.01, ha="left", fontweight="bold", fontsize=9)
    else:
        fig.axes[0].set_title(text, loc="left", fontsize=9)


def plot_known_answer(kn3: dict):
    """W^T W of the ReLU and linear plumbing models beside the planted answer diag(1, 1, 0)."""
    mats = [
        ("planted answer", np.diag([1.0, 1.0, 0.0])),
        ("ReLU model", np.array(kn3["relu"]["WtW"])),
        ("linear model", np.array(kn3["linear"]["WtW"])),
    ]
    fig, axes = new_fig("full", ncols=3)
    for ax, (title, M) in zip(axes, mats):
        ax.imshow(M, cmap=DIVERGING, vmin=-1, vmax=1)
        ax.grid(False)
        for (i, j), v in np.ndenumerate(M):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > 0.6 else INK)
        ax.set_xticks(range(3), ["1", "2", "3"])
        ax.set_yticks(range(3), ["1", "2", "3"])
        ax.set_xlabel("feature")
        ax.set_title(title, loc="left", fontsize=8)
    err = max(kn3[k]["max_abs_error"] for k in ("relu", "linear"))
    fig.suptitle(
        f"Both models keep features 1 and 2 and drop 3: largest error {err:.3f}",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=10,
    )
    return fig


def plot_agreement(p21: np.ndarray, th_first: dict, th: dict):
    """Where the trained 2-in-1 grid and each theory grid disagree."""
    fig, axes = new_fig("full", ncols=2, sharey=True)
    panels = [
        ("First theory grid: {:.0%} match (the verdict)", th_first["phase"]),
        ("After the fix: {:.0%} match (post hoc)", th["phase"]),
    ]
    for ax, (title, ph) in zip(axes, panels):
        ax.imshow(
            p21 == ph,
            origin="lower",
            cmap=ListedColormap(["#1A1A1A", "#F1EFE8"]),
            vmin=0,
            vmax=1,
            aspect="auto",
            interpolation="nearest",
        )
        ax.grid(False)
        ax.set_title(title.format((p21 == ph).mean()), loc="left", fontsize=8)
        ax.set_xticks([0, len(th["rel"]) - 1], ["0.1", "10"])
        ax.set_xlabel("extra feature's importance", fontsize=7)
    axes[0].set_yticks([0, len(th["density"]) - 1], ["always on", "on 1% of the time"])
    fig.legend(
        handles=[Patch(fc="#1A1A1A", label="disagree"), Patch(fc="#F1EFE8", ec=INK, label="agree")],
        loc="outside lower center",
        ncols=2,
        fontsize=7,
        frameon=False,
    )
    fig.suptitle(
        "Fixed: nearly all dense rows now agree; the rare-feature cells that differ are unchanged",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=9,
    )
    return fig


def plot_controls(
    cnt_relu: np.ndarray, cnt_lin: np.ndarray, S: np.ndarray, overlap: list[float], loss_ratio: np.ndarray, m: int
):
    """The controls of section 12 as three small panels."""
    fig, axes = new_fig("full", ncols=3)
    ax, bx, cx = axes
    for i, (name, cnt) in enumerate((("with ReLU", cnt_relu), ("linear", cnt_lin))):
        ax.plot(range(len(S)), cnt.mean(1), label=name, **series_style(i))
    ax.axhline(m, color=INK, ls=":", lw=1)
    ax.set_xticks([0, len(S) - 1], [f"S = {S[0]:g}\n(dense)", f"S = {S[-1]:g}"])
    ax.set_ylabel("features stored, mean of 5")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title(f"Linear and dense: never above m = {m}", loc="left", fontsize=8)
    bx.plot(range(len(overlap)), overlap, ls="none", **{k: v for k, v in series_style(2).items() if k != "ls"})
    bx.axhline(0.8, color=INK, ls="--", lw=1)
    bx.set(ylim=(0, 1.05), xticks=range(len(overlap)), xlabel="seed", ylabel="share of stored that are the top ones")
    bx.set_title(f"Shuffled importance: {np.mean(overlap):.0%}", loc="left", fontsize=8)
    for k in range(len(S)):
        cx.plot(
            [k] * loss_ratio.shape[1],
            loss_ratio[k],
            ls="none",
            **{kk: v for kk, v in series_style(3).items() if kk != "ls"},
        )
    cx.axhline(2, color=INK, ls="--", lw=1)
    cx.set(
        yscale="log",
        xticks=[0, len(S) - 1],
        xticklabels=[f"S = {S[0]:g}", f"S = {S[-1]:g}"],
        ylabel="untrained loss / trained loss",
    )
    cx.set_yticks([2, 5, 10, 20, 30], ["2", "5", "10", "20", "30"])
    cx.yaxis.set_minor_formatter(NullFormatter())
    cx.set_title(f"Untrained: {loss_ratio.min():.1f}x worse or more", loc="left", fontsize=8)
    fig.suptitle("Every control behaves as it should", x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


def plot_scorecard(rows: list[tuple], n_held: int):
    """rows: (label, measured, bar, higher_is_better, held). Draws measured / bar, so 1 is the bar."""
    fig, ax = new_fig("full")
    for k, (label, meas, bar, up, held) in enumerate(rows):
        ratio = meas / bar if up else (bar / meas if meas else np.inf)
        ratio = min(max(ratio, 0.03), 3)
        ax.plot(
            [ratio],
            [k],
            ls="none",
            marker="o" if held else "X",
            ms=8,
            color=SERIES[0] if held else SERIES[1],
            mfc=SERIES[0] if held else "white",
        )
        ax.text(3.4, k, f"{meas:g} (bar {bar:g})", va="center", fontsize=7)
    ax.axvline(1, color=INK, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlim(0.025, 3)
    ax.set_xticks([0.05, 0.1, 0.5, 1, 2], ["0.05", "0.1", "0.5", "1", "2"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(range(len(rows)), [r_[0] for r_ in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("result divided by the bar I set before the run (on or right of the dashed line = held)")
    fig.legend(
        handles=[
            plt.Line2D([], [], ls="none", marker="o", color=SERIES[0], label="held"),
            plt.Line2D([], [], ls="none", marker="X", color=SERIES[1], mfc="white", label="did not hold"),
        ],
        fontsize=7,
        loc="outside lower center",
        ncols=2,
        frameon=False,
    )
    ax.set_title(
        f"{n_held} of {len(rows)} predictions held; the {len(rows) - n_held} that did not are the finer claims", loc="left", fontsize=9
    )
    return fig


def plot_prediction_sketch(m: int = 5):
    """The predictions for part (b), drawn before the run: no data."""
    fig, ax = new_fig("full")
    S = [0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    x = range(len(S))
    ax.fill_between([len(S) - 1.3, len(S) - 0.7], m + 3, 20, color=SERIES[0], alpha=0.2)
    ax.plot([0], [m], marker="o", color=SERIES[0], ms=8, ls="none")
    ax.text(0.15, m + 0.6, "prediction 1: exactly 5 when dense", fontsize=7)
    ax.text(len(S) - 1.35, 14, "prediction 2:\nat least 8\nat S = 0.99", fontsize=7, ha="right")
    ax.fill_between(list(x), 0, m, color=SERIES[1], alpha=0.12, hatch="//", edgecolor=SERIES[1], lw=0)
    ax.text(2.5, 2.4, "prediction 4: the linear model stays in here (at most 5)", fontsize=7, ha="center")
    ax.axhline(m, color=INK, ls=":", lw=1)
    ax.set(
        xticks=list(x),
        xlim=(-0.4, len(S) - 0.6),
        ylim=(0, 20),
        xlabel="sparsity S (share of the time each feature is off)",
        ylabel="features stored, out of 20",
    )
    ax.set_xticklabels([f"{s:g}" for s in S])
    ax.set_title("What I predicted before the run, for 20 features in 5 numbers", loc="left", fontsize=9)
    return fig
