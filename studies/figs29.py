"""Drawing helpers for notebook 29. They only read the saved tables; nothing here trains or loads a model."""
from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common.plots import ACCENT, INK, MUTED, SERIES, concept_map, flow_diagram, new_fig, takeaway_title
from common.stats import wilson_interval
from studies import sae29 as a

GREY = "#C9C4B8"
PALE = "#F1EFE8"


def plumbing_title(fig, name: str) -> None:
    """A plumbing chart has no finding, so its title says what it is."""
    text = f"Plumbing test, '{name}': not a finding"
    if fig.get_size_inches()[0] < 5:
        text = "Plumbing test: not a finding"
    fig.suptitle(text, x=0.01, ha="left", fontweight="bold", fontsize=9)


def safe(t: str) -> str:
    """Characters the bundled fonts cannot draw (other scripts, emoji) become a question mark; the saved tables keep the original."""
    return "".join(c if ord(c) < 0x250 or c in "\u23ce\u2019\u201c\u201d\u2013\u2014" else "?" for c in t)


def label_of(mult: float) -> str:
    return f"{mult:g} times"


# ---------------------------------------------------------------- diagrams

PIPELINE = [
    "Text from the model's\ntraining mix (C4 and code),\n27 shards, shuffled",
    "Run the one-layer model,\nread the 2,048 MLP numbers\nper token (never stored)",
    "Train 6 autoencoders at once:\n3 sizes x 2 seeds, on the\nsame stream",
    "Measure on held-out text:\nquality, dead and dense\nfeatures, top examples",
    "Compare: neurons, sizes,\nseeds, random weights,\nshuffled columns",
]
TRAIN_STEP = [
    "Take 4,000 activations\n(2,048 numbers each)",
    "Subtract the bias, multiply,\nkeep positives: the\nfeatures f",
    "Rebuild: decoder times f\nplus the bias",
    "Loss = squared error\n+ L1 weight x sum of f",
    "Adam step; drop the gradient\nalong each column; make\neach column length 1",
    "At set steps: restart the\nfeatures that never fire",
]


def plot_pipeline():
    return flow_diagram(PIPELINE, title="Stream activations, train, measure, compare", rows=2, highlight=2)


def plot_train_step():
    return flow_diagram(TRAIN_STEP, title="One training step of the autoencoder", rows=2, highlight=3)


def plot_architecture(n_features: str = "8,192"):
    """The one-layer model with the autoencoder on its MLP: where I read, and where the result is spliced back in."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    boxes = [(4, "Token\nembedding", 8), (20, "Attention\n(8 heads)", 8), (36, "MLP\n2,048 neurons\n(GELU)", 8), (60, "Output\nlayer", 8)]
    for x, t, w in boxes:
        hl = "MLP" in t
        ax.add_patch(FancyBboxPatch((x, 40), 13, 12, boxstyle="round,pad=0.3,rounding_size=1.2", fc=ACCENT if hl else PALE, ec=MUTED))
        ax.text(x + 6.5, 46, t, ha="center", va="center", fontsize=6.5, color="white" if hl else INK)
    for x0, x1 in ((17.3, 19.7), (33.3, 35.7), (49.3, 59.7)):
        ax.add_patch(FancyArrowPatch((x0, 46), (x1, 46), arrowstyle="-|>", mutation_scale=9, color=MUTED))
    ax.text(42.5, 55, "read here: 2,048 numbers per token", ha="center", fontsize=7, fontweight="bold", color=ACCENT)
    # the autoencoder under the MLP
    ax.add_patch(FancyArrowPatch((42.5, 39.5), (42.5, 30), arrowstyle="-|>", mutation_scale=9, color=ACCENT))
    ax.add_patch(FancyBboxPatch((8, 17), 20, 12, boxstyle="round,pad=0.3,rounding_size=1.2", fc=PALE, ec=MUTED))
    ax.text(18, 23, "encoder\n2,048 numbers in", ha="center", va="center", fontsize=6.5)
    rng = np.random.default_rng(3)
    xs = np.linspace(34, 66, 21)
    for k, x in enumerate(xs):
        on = k in (4, 11, 16)
        ax.add_patch(plt.Circle((x, 23), 1.1, fc=SERIES[1] if on else "white", ec=MUTED, lw=0.6))
    ax.text(50, 29, f"{n_features} features, a few on at once", ha="center", fontsize=6.5)
    ax.add_patch(FancyBboxPatch((72, 17), 20, 12, boxstyle="round,pad=0.3,rounding_size=1.2", fc=PALE, ec=MUTED))
    ax.text(82, 23, "decoder\n2,048 numbers out", ha="center", va="center", fontsize=6.5)
    for x0, x1 in ((28.5, 33.5), (66.5, 71.5)):
        ax.add_patch(FancyArrowPatch((x0, 23), (x1, 23), arrowstyle="-|>", mutation_scale=9, color=MUTED))
    # splice back
    ax.add_patch(FancyArrowPatch((82, 30), (66, 39.5), arrowstyle="-|>", mutation_scale=9, color=SERIES[1], connectionstyle="arc3,rad=0.25"))
    ax.text(88, 36, "put back into the model\nto see how much loss\nthe rebuild costs", ha="center", fontsize=6.5, color=SERIES[1])
    ax.text(50, 8, "The autoencoder is trained to rebuild the MLP's numbers from a small, mostly-off set of features. "
            "The model itself is never changed during training.", ha="center", fontsize=6.5, color=MUTED)
    takeaway_title(ax, "The autoencoder sits on the MLP's activations and is trained without touching the model")
    return fig


# ---------------------------------------------------------------- the planted test

def plot_planted(planted: dict):
    """Learned decoder columns against the 64 planted directions, and the same for noise."""
    fig, axes = new_fig("full", ncols=3, gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, key, title in zip(axes[:2], ("planted", "noise"), ("planted data", "Gaussian noise")):
        cos = np.array(planted[key]["cos"])
        order = np.argsort(-cos.max(1))
        ax.imshow(cos[order][:, np.argsort(-cos[order].argmax(0) * 0 - cos[order].max(0))], cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_title(f"{title}: {planted[key]['n_recovered']} of {planted[key]['n_planted']}", fontsize=7, loc="left")
        ax.set_xlabel("learned decoder column", fontsize=7)
    axes[0].set_ylabel("planted direction", fontsize=7)
    ax = axes[2]
    for k, (key, col, lab) in enumerate((("planted", SERIES[0], "planted"), ("noise", SERIES[1], "noise"))):
        b = np.sort(planted[key]["best_cosine"])[::-1]
        ax.plot(range(1, len(b) + 1), b, color=col, ls=["-", "--"][k], label=lab)
    ax.axhline(0.9, color=INK, ls=":", lw=1)
    ax.text(len(b), 0.91, "0.9", ha="right", fontsize=7)
    ax.set_xlabel("planted directions, best first", fontsize=7)
    ax.set_ylabel("best cosine with any learned column", fontsize=7)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle(f"The autoencoder recovers {planted['planted']['n_recovered']} of 64 planted directions and none from noise",
                 x=0.01, ha="left", fontweight="bold", fontsize=9)
    return fig


def plot_sweep(sweep: dict):
    """Active features per token against the L1 weight, with the target."""
    fig, ax = new_fig("half")
    lam = sorted(float(k) for k in sweep["runs"])
    l0 = [sweep["runs"][f"{k:g}"]["l0"] for k in lam]
    ax.plot(lam, l0, marker="o", color=SERIES[0])
    ax.axhline(sweep["target_l0"], color=INK, ls="--", lw=1)
    ax.text(lam[0], sweep["target_l0"] * 1.08, f"target {sweep['target_l0']:g}", fontsize=7)
    ax.scatter([sweep["chosen"]], [sweep["runs"][f"{sweep['chosen']:g}"]["l0"]], s=120, facecolors="none", edgecolors=SERIES[1], lw=2, zorder=3)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("L1 weight", fontsize=7)
    ax.set_ylabel("active features per token", fontsize=7)
    takeaway_title(ax, f"A weight of {sweep['chosen']:g} gives the active count nearest the target")
    return fig


# ---------------------------------------------------------------- Part A: quality

def plot_quality(quality: dict, mults: list[float]):
    """Variance explained, loss recovered, active features per token and the dead share by dictionary size, per seed."""
    fig, axes = new_fig("full", ncols=4)
    panels = [("variance explained", lambda q: q["final"]["var"], "{:.0%}"), ("loss recovered", lambda q: q["loss"]["recovered"], "{:.0%}"),
              ("active features per token", lambda q: q["final"]["l0"], "{:.0f}"), ("dead features, share", lambda q: q["dead_share"], "{:.0%}")]
    for ax, (title, get, fmt) in zip(axes, panels):
        for s, (mk, col) in enumerate(((("o"), SERIES[0]), (("s"), SERIES[1]))):
            xs, ys, conv = [], [], []
            for k, m in enumerate(mults):
                q = quality[f"x{m:g}_s{s}"]
                xs.append(k + (s - 0.5) * 0.12), ys.append(get(q)), conv.append(q["convergence"]["ok"])
            ax.plot(xs, ys, color=col, lw=0.8, alpha=0.6)
            for x, y, c in zip(xs, ys, conv):
                ax.plot([x], [y], marker=mk, ms=6, color=col, mfc=col if c else "white")
        ax.set_xticks(range(len(mults)), [f"{m:g}x" for m in mults], fontsize=7)
        ax.set_title(title, fontsize=7.5, loc="left")
        if title in ("variance explained", "loss recovered"):
            ax.set_ylim(0, 1.02)
            ax.axhline(0.7 if title.startswith("var") else 0.8, color=INK, ls=":", lw=0.9)
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=SERIES[0], label="seed 0"), plt.Line2D([], [], marker="s", ls="", color=SERIES[1], label="seed 1"),
                        plt.Line2D([], [], marker="o", ls="", color=MUTED, mfc="white", label="did not meet the convergence rule")],
               fontsize=7, loc="outside lower center", ncols=3, frameon=False)
    return fig


def plot_curves(quality: dict, mults: list[float]):
    """Held-out loss and active features per token while training, with the last tenth shaded."""
    fig, axes = new_fig("full", ncols=2)
    for k, m in enumerate(mults):
        for s in (0, 1):
            q = quality[f"x{m:g}_s{s}"]
            c = q["curve"]
            tok = np.array([e["tokens"] for e in c]) / 1e6
            for ax, key in zip(axes, ("mse", "l0")):
                ax.plot(tok, [e[key] for e in c], color=SERIES[k % 4], ls=["-", "--"][s], lw=1, label=f"{m:g}x seed {s}" if key == "mse" else None)
            end = tok[-1]
            for ax in axes:
                ax.axvspan(0.9 * end, end, color=SERIES[k % 4], alpha=0.05)
    for ax, t in zip(axes, ("held-out squared error (log scale)", "active features per token (log scale)")):
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xlabel("million tokens trained", fontsize=7)
        ax.set_title(t, fontsize=7.5, loc="left")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=6, frameon=False, ncols=6, loc="outside lower center")  # under the panels: inside the left one the 16-times spike ran through the text
    return fig


def plot_density(n_active: np.ndarray, n_tokens: int, title_size: str):
    """How often each feature is active, with the dead, ultra-low and dense groups marked."""
    fig, ax = new_fig("full")
    c = a.density_classes(n_active, n_tokens)
    dens = n_active[n_active > 0] / n_tokens
    bins = np.linspace(np.log10(max(dens.min(), 1e-9)) - 0.05, 0.0, 40)
    ax.hist(np.log10(dens), bins=bins, color=SERIES[0], alpha=0.85)
    ax.axvline(np.log10(a.ULTRALOW_TOKENS / n_tokens), color=SERIES[1], ls="--")
    ax.axvline(np.log10(a.DENSE_SHARE), color=SERIES[1], ls="--")
    ymax = ax.get_ylim()[1]
    ax.text(np.log10(a.ULTRALOW_TOKENS / n_tokens) - 0.05, ymax * 0.95, f"ultra-low {c['ultralow_share']:.1%}", ha="right", fontsize=7, color=SERIES[1])
    ax.text(np.log10(a.DENSE_SHARE) + 0.03, ymax * 0.95, f"dense {c['dense_share']:.1%}", ha="left", fontsize=7, color=SERIES[1])
    ax.text(0.5, 0.6, f"dead (never active, not drawn): {c['dead_share']:.1%}\nlive: {c['live_share']:.1%}", transform=ax.transAxes, ha="center", fontsize=7.5)
    ax.set_xlabel("share of tokens on which the feature is active (log10)", fontsize=7)
    ax.set_ylabel("number of features", fontsize=7)
    takeaway_title(ax, f"At {title_size.replace('-times', ' times')}, {c['live_share']:.0%} of features are live, {c['ultralow_share']:.0%} ultra-low, {c['dead_share']:.0%} dead and {c['dense_share']:.0%} dense")
    return fig


# ---------------------------------------------------------------- Part B: readability

def plot_clear_shares(r: dict):
    """Clear, mixed and unclear shares for the sampled features and neurons, with Wilson intervals on the clear share."""
    fig, ax = new_fig("full")
    cats = [("clear", SERIES[2]), ("mixed", "#E69F00"), ("unclear", SERIES[1])]
    for i, kind in enumerate(("features", "neurons")):
        n = r[kind]["n"]
        left = 0.0
        for cat, col in cats:
            k = r[kind][cat]
            ax.barh(i, k / n, left=left, color=col, edgecolor="white", height=0.55, hatch={"clear": "", "mixed": "//", "unclear": ".."}[cat])
            if k:
                ax.text(left + k / n / 2, i, f"{k}", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
            left += k / n
        lo, hi = wilson_interval(r[kind]["clear"], n)
        ax.text(1.02, i, f"clear {r[kind]['clear'] / n:.0%} (95% interval {lo:.0%} to {hi:.0%}), n = {n}", va="center", fontsize=7)
    ax.set_yticks([0, 1], ["features", "neurons"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the 30, rated blind by a model rater", fontsize=7)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c, label=k, hatch=h) for (k, c), h in zip(cats, ("", "//", ".."))], fontsize=7, frameon=False,
               loc="outside lower center", ncols=3)
    ax.invert_yaxis()
    f, n_ = r["features"], r["neurons"]
    takeaway_title(ax, f"{f['clear']} of {f['n']} features were rated clear, against {n_['clear']} of {n_['n']} neurons")
    return fig


def passage_lines(tokens: list[str], width: int = 70) -> list[list[int]]:
    """Token indices grouped into lines of about width characters; a line break in the text starts a new line."""
    lines, cur, n = [[]], 0, 0
    for i, t in enumerate(tokens):
        parts = t.split("\n")
        for j, p in enumerate(parts):
            if j > 0:
                lines.append([]), (n := 0)
            if n + len(p) > width:
                lines.append([]), (n := 0)
            lines[-1].append(i), (n := n + len(p))
    return lines


def draw_passage(ax, tokens: list[str], acts: list[float] | None, peak: int, width: int = 60, size: float = 6.5, y0: float = 0.95, step: float = 0.07, cw: float | None = None):
    """Tokens in reading order on one axes, shaded by activation (or only the peak marked when acts is None)."""
    ax.set_axis_off()
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    top = max(acts) if acts else 1.0
    y = y0
    for line in passage_lines(tokens, width):
        x = 0.0
        for i in line:
            t = safe(tokens[i]).replace("\n", "").replace("\t", " ") or " "
            w = (cw if cw else 0.0158 * (size / 6.5)) * len(t)  # cw: one character's width in axes units (the default suits a half-width axes)
            if acts is not None:
                level = max(acts[i], 0) / top
                ax.add_patch(Rectangle((x, y - 0.035), w, step * 0.9, fc=SERIES[0], alpha=0.75 * level, lw=0, zorder=1))
            elif i == peak:
                ax.add_patch(Rectangle((x, y - 0.035), w, step * 0.9, fc=SERIES[0], alpha=0.35, lw=0, zorder=1))
            ax.text(x, y, t, fontsize=size, family="monospace", va="center", color=INK, zorder=2)
            x += w
        y -= step
        if y < 0.03:
            break


def plot_passage(p: dict):
    """One passage, shaded by one feature's activation."""
    fig, ax = new_fig("full")
    draw_passage(ax, p["tokens"], p["acts"], p["peak"], width=100, size=7.5, step=0.1, cw=0.0092)  # a full-width axes: a character is about half as wide, in axes units
    takeaway_title(ax, f"One feature, drawn on one passage: it is strongest on the word at the darkest patch")
    return fig


def plot_examples_pair(neuron_ex: list[dict], feature_ex: list[dict], n: int = 6):
    """The top examples of one neuron beside the top examples of one feature, peak token shaded."""
    fig, axes = new_fig("full", ncols=2)
    for ax, ex, title in zip(axes, (neuron_ex, feature_ex), ("one neuron: its 6 strongest examples", "one feature: its 6 strongest examples")):
        ax.set_axis_off()
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=8, loc="left")
        for k, e in enumerate(ex[:n]):
            sub = ax.inset_axes([0, 1 - (k + 1) / n, 1, 1 / n])
            toks = e["tokens"]
            tail = toks[max(0, e["peak"] - 5): e["peak"] + 3]  # five words before the peak and two after, on at most two lines
            pk = min(e["peak"], 5)
            draw_passage(sub, tail, None, pk, width=56, size=6.5, y0=0.68, step=0.36)
    return fig


# ---------------------------------------------------------------- Part C: splitting

def plot_tree(trees: dict, mults: list[float], label: str = "most"):
    """One family: the 1-times parent on the left, its children at the larger sizes, a strongest example beside each."""
    t = trees["roots"][label]
    cols = [x for x in sorted(int(k) for k in t["children"])]
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    xs = {0: 2, **{c: 2 + 33 * c for c in cols}}

    def snippet(node, w=30):
        ctx = node["contexts"][0] if node["contexts"] else None
        if not ctx:
            return "(no example)"
        toks = ctx["tokens"]
        toks = [safe(x) for x in toks]
        s = "".join(toks[max(0, ctx["peak"] - 4): ctx["peak"]]) + "[[" + toks[ctx["peak"]].strip() + "]]" + "".join(toks[ctx["peak"] + 1: ctx["peak"] + 2])
        return textwrap.shorten(s.replace("\n", "⏎"), w, placeholder="...")

    for c, x in xs.items():
        ax.text(x + 14, 58, label_of(mults[c]), ha="center", fontsize=7.5, fontweight="bold", color=ACCENT)
    ax.add_patch(FancyBboxPatch((xs[0], 25), 28, 8, boxstyle="round,pad=0.3,rounding_size=1", fc=ACCENT, ec=ACCENT))
    ax.text(xs[0] + 14, 29, f"feature {t['root']}\n{snippet(t)}", ha="center", va="center", fontsize=5.8, color="white", family="monospace")
    for c in cols:
        kids = t["children"][str(c)]
        n = max(len(kids), 1)
        ys = np.linspace(52, 10, 6)[:max(n, 1)] if n > 1 else [29]
        for kid, y in zip(kids, ys):
            ax.add_patch(FancyBboxPatch((xs[c], y - 3.5), 28, 7, boxstyle="round,pad=0.3,rounding_size=1", fc=PALE, ec=MUTED))
            ax.text(xs[c] + 14, y, f"{kid['feature']} (cos {kid['cosine']:.2f})\n{snippet(kid)}", ha="center", va="center", fontsize=5.5, family="monospace")
            ax.add_patch(FancyArrowPatch((xs[0] + 28.5, 29), (xs[c] - 0.5, y), arrowstyle="-", color=GREY, lw=0.8, zorder=0))
        if not kids:
            ax.text(xs[c] + 14, 29, "no child above cosine 0.7", ha="center", fontsize=6, color=MUTED)
        ax.text(xs[c] + 14, 1.5, f"{t['n_children'][str(c)]} {'child' if t['n_children'][str(c)] == 1 else 'children'} in all" + (f" ({len(kids)} drawn, the closest)" if t["n_children"][str(c)] > len(kids) else ""), ha="center", fontsize=6, color=MUTED)
    return fig


def plot_children(counts: dict[str, np.ndarray], note: str | None = None):
    """Number of children per live 1-times feature at each larger size. note: a title that says when the counts are not scored."""
    fig, ax = new_fig("full")
    top = max(int(max(v.max() for v in counts.values())), 1)
    top = min(top, 12)
    bins = np.arange(0, top + 2) - 0.5
    width = 0.8 / len(counts)
    for i, (label, c) in enumerate(counts.items()):
        h, _ = np.histogram(np.minimum(c, top), bins=bins)
        ax.bar(np.arange(0, top + 1) + (i - (len(counts) - 1) / 2) * width, h / len(c), width=width, color=SERIES[i], label=f"{label}: {np.mean(c >= 2):.0%} have two or more",
               hatch=["", "//"][i % 2])
    ax.set_xticks(range(top + 1), [str(k) if k < top else f"{top}+" for k in range(top + 1)], fontsize=7)
    ax.set_xlabel("children per parent (a child has cosine above 0.7 with it)", fontsize=7)
    ax.set_ylabel("share of live 1-times features", fontsize=7)
    ax.legend(fontsize=7, frameon=False)
    if note:
        takeaway_title(ax, note)
    return fig


# ---------------------------------------------------------------- Part D: matching

def plot_matching(tables: list[dict], mults: list[float], converged: list[bool] | None = None):
    """Best-match cosine across seeds at each size, with the chance level and the 0.9 line.

    converged: one flag per size. A size that did not meet the convergence rule gets a hollow bar and a label saying it is not used.
    """
    converged = [True] * len(mults) if converged is None else converged
    fig, axes = new_fig("full", ncols=2, gridspec_kw={"width_ratios": [1.5, 1]})
    ax, bx = axes
    grid = np.linspace(0, 1, 101)
    for k, (m, t) in enumerate(zip(mults, tables)):
        c = t["cos01"][:, 0].astype(float)
        ax.plot(grid, [(c >= g).mean() for g in grid], color=SERIES[k % 4], ls=["-", "--", ":"][k % 3], label=f"{m:g}x" + ("" if converged[k] else " (not converged)"))
        if k == len(tables) - 1:
            ch = t["chance"].astype(float)
            ax.plot(grid, [(ch >= g).mean() for g in grid], color=MUTED, lw=1, label="random directions (largest size)")
    ax.axvline(0.9, color=INK, ls=":", lw=1)
    ax.set_xlabel("cosine with the best match in the other seed", fontsize=7)
    ax.set_ylabel("share of features at least this close", fontsize=7)
    ax.legend(fontsize=7, frameon=False, loc="center", bbox_to_anchor=(0.5, 0.5))  # the empty middle: in the lower left the random-directions line ran through the text
    for k, t in enumerate(tables):
        s = t["share"]
        if converged[k]:
            bx.bar(k, s, color=SERIES[k % 4], hatch=["", "//", ".."][k % 3])
        else:
            bx.bar(k, s, color="white", edgecolor=SERIES[k % 4], linewidth=1.2)
        bx.text(k, s + 0.02, f"{s:.0%}", ha="center", fontsize=8, color=INK if converged[k] else MUTED)
    bx.set_xticks(range(len(mults)), [f"{m:g}x" + ("" if converged[k] else "\nnot converged,\nnot used") for k, m in enumerate(mults)], fontsize=7)
    bx.set_ylim(0, 1.05)
    bx.set_title("matched pairs: share of live features", fontsize=7.5, loc="left")
    return fig


# ---------------------------------------------------------------- Part E: controls

def plot_controls(conc: dict[str, np.ndarray], diff: dict | None, void: bool = False):
    """Token concentration for the real dictionary, the random-weights one, the shuffled one and the neurons."""
    fig, ax = new_fig("full")
    labels = list(conc)
    data = [c[~np.isnan(c)] for c in conc.values()]
    have = [i for i, d in enumerate(data) if len(d)]
    parts = ax.violinplot([data[i] for i in have], positions=[i + 1 for i in have], showmedians=True, showextrema=False)
    for k, body in zip(have, parts["bodies"]):
        body.set_facecolor(SERIES[k % 4]), body.set_alpha(0.7)
    parts["cmedians"].set_color(INK)
    ax.set_xticks(range(1, len(labels) + 1), [textwrap.fill(l, 16) for l in labels], fontsize=7)
    ax.set_ylabel("token concentration of a feature's top 20", fontsize=7)
    for k, d in enumerate(data):
        ax.text(k + 1, 1.04, f"median {np.median(d):.2f}\nn = {len(d)}" if len(d) else "no live\nfeatures", ha="center", fontsize=6.5)
    ax.set_ylim(0, 1.2)
    if diff and not np.isnan(diff["random"]["diff"]):
        ax.set_title(f"real minus random weights: {diff['random']['diff']:+.2f} (95% interval {diff['random']['lo']:+.2f} to {diff['random']['hi']:+.2f})"
                     + (" is void: shuffling did not lower the score" if void else ""), fontsize=7.5, loc="left")
    return fig


# ---------------------------------------------------------------- predictions and the closing map

def plot_scorecard(rows: list[dict]):
    """One row per prediction: held or not, with what was measured."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100), ax.set_ylim(0, len(rows) + 0.5)
    for k, r in enumerate(rows):
        y = len(rows) - k
        held = r["held"]
        ax.plot([2], [y], marker="o" if held else ("X" if held is False else "s"), ms=9, color=SERIES[0] if held else SERIES[1],
                mfc=SERIES[0] if held else "white", ls="none")
        ax.text(5, y + 0.12, f"{r['id']}. " + textwrap.shorten(r["text"], 105, placeholder="..."), fontsize=7, fontweight="bold", va="center")
        ax.text(5, y - 0.22, textwrap.shorten(r["measured"], 130, placeholder="..."), fontsize=6.3, color=MUTED, va="center")
    n_held, n_failed = sum(r["held"] is True for r in rows), sum(r["held"] is False for r in rows)
    void = [str(r["id"]) for r in rows if r["held"] is None]
    unscored = [str(i) for i in sorted({1, 2, 3, 4, 5} - {r["id"] for r in rows})]
    named = lambda ids: ("prediction " if len(ids) == 1 else "predictions ") + " and ".join(ids)
    takeaway_title(ax, f"Held: {n_held}. Did not hold: {n_failed}." + (f" Void: {named(void)}." if void else "") + (f" Not scored: {named(unscored)}." if unscored else ""))
    return fig


FOUR = {"int": "Understand the\nmodel's internals", "beh": "Measure its\nbehaviour", "tr": "Shape it\nin training", "ov": "Oversee and control\nit at run time"}


def plot_safety_map(helps: list[tuple[str, str]], nb: str | None = None, name: str = "safety_map", alt: str | None = None, stamp: str | None = None):
    """The map of four safety approaches, this notebook's box filled, an arrow to each approach its result helps."""
    nodes = {FOUR["int"]: (22, 40), FOUR["beh"]: (78, 40), FOUR["tr"]: (22, 12), FOUR["ov"]: (78, 12)}
    return concept_map(nodes=nodes, edges=[(FOUR["int"], FOUR[h], label) for h, label in helps], highlight=[FOUR["int"]],
                       title="Where this notebook sits among approaches to safety", nb=nb, name=name, alt=alt, box_w=22, stamp=stamp)
