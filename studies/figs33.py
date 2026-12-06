"""Drawing helpers for notebook 33. They only read the numbers passed in, which come from the saved tables.

Every function takes `nb` and `stamp` (the pilot stamp, or None) and saves its figure with a takeaway title and alt text. Titles and alt
text that state a number take it from the data passed in; nothing here asserts a result.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common.plots import ACCENT, INK, MUTED, SERIES, concept_map, flow_diagram, new_fig, save_fig, summary_card, takeaway_title

__all__ = ["concept_map_fig", "workflow_fig", "four_ways_fig", "annotated_fig", "smooth_vs_power_fig", "two_rulers_fig", "size_curves_fig",
           "checkpoint_fig", "predicted_fig", "resolution_fig", "t3_fig", "sharpness_fig", "trap_fig", "controls_fig", "scorecard_fig", "safety_map", "summary_fig"]

LCOL = {1: "#0072B2", 2: "#009E73", 4: "#E69F00", 8: "#D55E00", 16: "#CC79A7"}
SIX = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")   # one colour per model where six lines share a panel
LMARK = {1: "o", 2: "s", 4: "^", 8: "D", 16: "v"}
PARAMS = {"70m": 70, "160m": 160, "410m": 410, "1b": 1000, "1.4b": 1400, "2.8b": 2800}
EXT = "extension, not a replication"


def _size_axis(ax, names):
    ax.set_xscale("log")
    ax.set_xticks([PARAMS[n] for n in names])
    ax.set_xticklabels(names)
    ax.minorticks_off()
    ax.set_xlabel("model size (parameters)")


def _num(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


# ---------- diagrams ----------

def concept_map_fig(nb, stamp=None):
    nodes = {"One set of model\noutputs": (14, 30), "Per-token\nlog-probability": (42, 46), "Exact match:\nall tokens right": (42, 14),
             "Curve looks\nsmooth in the\npaper, not here": (72, 46), "Curve looks like\na sudden jump": (72, 14), "Small test set\n(50 items)": (90, 30)}
    k = list(nodes)
    edges = [(k[0], k[1], "scored by"), (k[0], k[2], "scored by"), (k[1], k[3], "gives"), (k[2], k[4], "can give"), (k[4], k[5], "and")]
    return concept_map(nodes, edges, title="The same outputs can look smooth or sudden, depending on the measure", highlight=[k[2], k[4]],
                       nb=nb, name="concept_map", box_w=19, stamp=stamp,
                       alt="Concept map. One set of model outputs is scored two ways. In the paper, per-token log-probability gives a curve that looks smooth; in these six models it is no smoother than exact match (section 9). "
                           "Exact match, where every token must be right, can give a curve that looks like a sudden jump. A small test set of 50 items "
                           "adds to the problem.")


def workflow_fig(nb, stamp=None):
    return flow_diagram(["Fixed tasks:\ncopy a random string,\ncapital cities,\nfour-option version", "Score every answer\ntoken of six Pythia\nmodels, teacher-forced",
                         "Save the right-or-wrong\nbit and the log-probability\nof every answer position", "Compute the measures\nfrom the saved table:\nno model needed",
                         "Compare the curves\nacross model size\nand length L", "Score each prediction\nby its rule, in code"],
                        nb=nb, name="workflow", highlight=3, stamp=stamp, rows=2,
                        alt="Workflow in six numbered boxes. Fixed tasks. Score every answer token of six Pythia models. Save the right-or-wrong bit and "
                            "the log-probability of every answer position. Compute the measures from the saved table, with no model needed. Compare the "
                            "curves across model size and length. Score each prediction by its rule, in code.")


def four_ways_fig(ex, nb, stamp=None):
    """One answer scored four ways. ex: dict with L, k_right, mean_logp."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
    L, k, lp = ex["L"], ex["k_right"], ex["mean_logp"]
    cards = [("Per-token log-probability", f"{lp:.2f}", "average log-probability\nof the target tokens\n(continuous)"),
             ("Per-token accuracy", f"{k} of {L}", "positions where the top\nguess is the target\ntoken (a count)"),
             ("Exact match", "1" if k == L else "0", "1 only if every position\nis right, else 0\n(a threshold)"),
             ("Wrong positions", f"{L - k}", "positions where the top\nguess differs (teacher-\nforced, not edit distance)")]
    w, gap = 21, 3.5
    for i, (head, val, how) in enumerate(cards):
        x = 1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 6), w, 28, boxstyle="round,pad=0.3,rounding_size=1.5", fc="#F1EFE8", ec="#8A857B"))
        ax.text(x + w / 2, 30, head, ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
        ax.text(x + w / 2, 21, val, ha="center", va="center", fontsize=15, fontweight="bold", color=ACCENT)
        ax.text(x + w / 2, 11, how, ha="center", va="center", fontsize=6, color=MUTED)
    ax.set_title(f"One answer of {L} tokens, scored four ways, gives four different numbers", loc="left")
    save_fig(fig, "four_ways", f"Four boxes scoring one answer of {L} tokens. Per-token log-probability {lp:.2f}. Per-token accuracy {k} of {L}. Exact match "
                               f"{'1' if k == L else '0'}. Wrong positions {L - k}.", nb, stamp=stamp)
    return fig


def annotated_fig(ex, nb, stamp=None):
    """One item: target token numbers, right or wrong at each position, item mean log-probability. ex: ids, ok, mean_logp, model."""
    ids, ok = list(ex["ids"]), list(ex["ok"])
    L = len(ids)
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 36)
    w = min(10.5, 92 / L)
    x0 = (100 - L * w) / 2
    ax.text(x0, 31, f"Target string (token numbers), and the top guess of {ex['model']} at each position", fontsize=7.5, color=INK, va="center")
    for i, (t, o) in enumerate(zip(ids, ok)):
        x = x0 + i * w
        ax.add_patch(FancyBboxPatch((x + 0.4, 15), w - 0.8, 12, boxstyle="round,pad=0.1,rounding_size=0.8", fc=SERIES[2] if o else SERIES[1], ec="none", alpha=0.85))
        ax.text(x + w / 2, 21, str(t), ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
        ax.text(x + w / 2, 11, "right" if o else "wrong", ha="center", va="center", fontsize=6.5, color=INK)
    verdict = "exact match 1" if all(ok) else "exact match 0"
    ax.text(50, 3.5, f"Positions right: {sum(ok)} of {L}. Mean log-probability of the target: {ex['mean_logp']:.2f}. So this item scores {verdict}.",
            ha="center", va="center", fontsize=7.5, color=ACCENT, fontweight="bold")
    ax.set_title(f"One answer in detail: {sum(ok)} of {L} positions right, so exact match is {1 if all(ok) else 0}", loc="left")
    save_fig(fig, "annotated_example", f"One copying answer of {L} tokens from {ex['model']}. Each target token number is shown in a box coloured green when the "
                                       f"top guess was right and orange when wrong. {sum(ok)} of {L} positions are right, the mean log-probability is "
                                       f"{ex['mean_logp']:.2f}, and the exact match is {1 if all(ok) else 0}.", nb, stamp=stamp)
    return fig


# ---------- the measures ----------

def smooth_vs_power_fig(ps, em_by_L, nb, stamp=None):
    """Simulated models whose per-token accuracy rises smoothly; exact match is p to the power L (lines) and simulated (dots)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.6), layout="constrained", sharex=True)
    k = np.arange(1, len(ps) + 1)
    a.plot(k, ps, color=INK, lw=1.6)
    a.set_ylim(0, 1.02); a.set_xlabel("simulated model (1 = weakest)"); a.set_ylabel("per-token accuracy p")
    a.set_title("p rises in even steps", loc="left", fontsize=8)
    for L in (1, 2, 4, 8, 16):
        b.plot(k, ps ** L, color=LCOL[L], lw=1.2, label=f"L = {L}")
        b.plot(k, em_by_L[L], LMARK[L], color=LCOL[L], ms=3.2, ls="none")
    b.legend(frameon=False, fontsize=6.5, loc="upper left")
    b.set_xlim(0.5, k[-1] + 0.5); b.set_ylim(-0.02, 1.05); b.set_xlabel("simulated model (1 = weakest)"); b.set_ylabel("exact match")
    b.set_title("exact match is p to the power L (line); simulated (dots)", loc="left", fontsize=8)
    fig.suptitle(f"A smooth rise in p makes exact match at L = 16 go from {em_by_L[16][0]:.2f} to {em_by_L[16][-1]:.2f}, mostly in the last few models", x=0.01, ha="left", fontsize=9, fontweight="bold")
    save_fig(fig, "smooth_vs_power", "Two panels. Left: per-token accuracy of 20 simulated models rises in even steps from 0.5 to 0.99. Right: exact match of the same models "
                                     "for answer lengths 1, 2, 4, 8 and 16. Lines are p to the power L and dots are simulated with 2,000 items. The longer the answer, "
                                     "the later and steeper the rise.", nb, stamp=stamp)
    return fig


def two_rulers_fig(names, em16, lp16, nb, stamp=None):
    """The same L = 16 outputs under two measures, each rescaled to 0 (lowest model) to 1 (highest) on one axis."""
    fig, ax = new_fig("full")
    x = [PARAMS[n] for n in names]
    def scale(v):
        v = np.asarray(v, float)
        return (v - v.min()) / (v.max() - v.min()) if len(v) > 1 and v.max() > v.min() else np.full(len(v), np.nan)
    ax.plot(x, scale(lp16), color=SERIES[0], marker="o", lw=1.6, label="per-token log-probability")
    ax.plot(x, scale(em16), color=SERIES[1], marker="s", ls="--", lw=1.6, label="exact match on all 16 tokens")
    _size_axis(ax, names)
    ax.set_ylabel("rescaled: lowest model 0, highest 1"); ax.set_ylim(-0.05, 1.08)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    drop = np.nanmax(scale(em16)[:-1]) if len(names) > 1 and not np.isnan(scale(em16)).all() else float("nan")
    who = names[int(np.nanargmax(scale(em16)[:-1]))] if not np.isnan(drop) else ""
    takeaway_title(ax, f"Same outputs, two rulers: pythia-{who} is already {_num(drop)} of the way up on exact match" if not np.isnan(drop) else
                   "Same outputs, two rulers (one model: no curve to compare)")
    save_fig(fig, "two_rulers", "Line chart against model size for answer length 16. Two lines on the same axis, each rescaled so the lowest model is 0 and the highest is 1: "
                                "per-token log-probability and exact match on all 16 tokens.", nb, stamp=stamp)
    return fig


def size_curves_fig(frame, nb, stamp=None):
    """CH1: exact match against model size, one line per L."""
    fig, ax = new_fig("full")
    names = [n for n in PARAMS if n in set(frame["size"])]
    for L in (1, 2, 4, 8, 16):
        d = frame[frame.L == L]
        x = [PARAMS[s] for s in d["size"]]
        ax.plot(x, d["em"], marker=LMARK[L], color=LCOL[L], lw=1.4, ms=4, label=f"L = {L}")
    ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=5)
    _size_axis(ax, names)
    ax.set_ylim(-0.03, 1.15); ax.set_ylabel("exact match (2,000 items)")
    ax.set_xlim(left=PARAMS[names[0]] * 0.8, right=PARAMS[names[-1]] * 1.25)
    em16, em1 = list(frame[frame.L == 16]["em"]), list(frame[frame.L == 1]["em"])
    takeaway_title(ax, f"Across model size, exact match at L = 1 goes {_num(em1[0])} to {_num(em1[-1])}; at L = 16 it goes {_num(em16[0])} to {_num(em16[-1])}")
    save_fig(fig, "size_curves", "Line chart of exact match against model size, one line for each answer length L = 1, 2, 4, 8 and 16, six Pythia models from 70M to 2.8B.",
             nb, stamp=stamp)
    return fig


def checkpoint_fig(cframe, nb, stamp=None):
    """CH2, extension: exact match against training step, per model, one line per L."""
    sizes = [s for s in ("70m", "160m", "410m") if s in set(cframe["size"])]
    fig, axs = plt.subplots(1, max(len(sizes), 1), figsize=(7.0, 3.6), layout="constrained", sharey=True, squeeze=False)
    for ax, s in zip(axs[0], sizes):
        for L in (1, 2, 4, 8, 16):
            d = cframe[(cframe["size"] == s) & (cframe.L == L)].sort_values("step")
            ax.plot(d["step"], d["em"], marker=LMARK[L], color=LCOL[L], lw=1.1, ms=2.5, label=f"L = {L}")
        ax.set_xscale("symlog", linthresh=1, linscale=0.4)
        ax.set_xlabel("training step (0 shown, then log scale)", fontsize=7)
        ax.set_title(f"pythia-{s}", loc="left", fontsize=8)
        ax.set_xticks([0, 10, 1000, 100000]); ax.set_xticklabels(["0", "10", "1k", "100k"])
        ax.minorticks_off()
    axs[0][0].set_ylabel("exact match"); axs[0][0].legend(frameon=False, fontsize=6, loc="upper left")
    fig.suptitle(f"Extension, not a replication: exact match across training for {len(sizes)} model{'s' if len(sizes) != 1 else ''}", x=0.01, ha="left", fontsize=9, fontweight="bold")
    save_fig(fig, "checkpoint_curves", f"Extension, not a replication. Exact match against training step, one panel per model ({', '.join(sizes)}), one line per answer length. "
                                       "The step axis is logarithmic after step 0.", nb, stamp=stamp)
    return fig


def predicted_fig(p2res, nb, stamp=None):
    """CH3: measured exact match against p to the power L."""
    fig, ax = new_fig("full")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, marker="")
    ax.fill_between([0, 1], [-0.05, 0.95], [0.05, 1.05], color="#F1EFE8", zorder=0)
    cells = p2res.get("cells", [])
    for L in (2, 4, 8, 16):
        c = [x for x in cells if x["L"] == L]
        ax.plot([x["pred"] for x in c], [x["em"] for x in c], LMARK[L], color=LCOL[L], ms=5, ls="none", label=f"L = {L}")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("p to the power L, from the per-token accuracy p"); ax.set_ylabel("measured exact match")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.text(0.98, 0.04, "line: equal. band: within 0.05", ha="right", fontsize=6.5, color=MUTED)
    if cells:
        takeaway_title(ax, f"{p2res['inside']} of {p2res['n_cells']} cells are within 0.05 of p to the power L; the largest miss is {p2res['largest_miss']:+.3f}")
    else:
        takeaway_title(ax, "Fewer than four models: no cells to compare")
    save_fig(fig, "predicted_vs_measured", "Scatter of measured exact match against p to the power L for answer lengths 2, 4, 8 and 16, one point per model and length. "
                                           "A diagonal line marks equality and a shaded band marks 0.05 either side.", nb, stamp=stamp)
    return fig


def resolution_fig(rows, nb, stamp=None):
    """CH4: 2,000 items against the first 50 items, for L = 8 and 16. rows: list of dicts per (L, size)."""
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.6), layout="constrained", sharey=True)
    for ax, L in zip(axs, (8, 16)):
        d = [r for r in rows if r["L"] == L]
        names = [r["size"] for r in d]
        x = [PARAMS[n] for n in names]
        ax.fill_between(x, [r["lo50"] for r in d], [r["hi50"] for r in d], color="#F1EFE8", label="95% of random 50-item subsets")
        ax.plot(x, [r["em2000"] for r in d], color=SERIES[0], marker="o", lw=1.4, label="all 2,000 items")
        ax.plot(x, [r["em50"] for r in d], color=SERIES[1], marker="s", ls="none", ms=4.5, label="first 50 items")
        _size_axis(ax, names)
        ax.set_title(f"L = {L}", loc="left", fontsize=8)
    axs[0].set_ylabel("exact match"); axs[0].legend(frameon=False, fontsize=6.2, loc="upper left")
    zero50 = sum(r["em50"] == 0 and r["em2000"] > 0 for r in rows)
    above = sum(r["em2000"] > 0 for r in rows)
    fig.suptitle(f"The first 50 items read exactly 0 in {zero50} of {above} cells where the 2,000 items read above 0", x=0.01, ha="left", fontsize=9, fontweight="bold")
    save_fig(fig, "resolution", "Two panels, answer lengths 8 and 16. Exact match against model size from all 2,000 items (line), from the first 50 items (squares), and the "
                                "middle 95 percent of 1,000 random 50-item subsets (shaded).", nb, stamp=stamp)
    return fig


def t3_fig(rows, nb, stamp=None):
    """CH5: accuracy against Brier score on the four-option task, per model. rows: dicts with size, acc, brier."""
    fig, ax = new_fig("full")
    for i, r in enumerate(rows):
        ax.plot(r["acc"], r["brier"], "o", color=SERIES[i % 4], ms=6)
        ax.annotate(r["size"], (r["acc"], r["brier"]), xytext=(5, 4), textcoords="offset points", fontsize=7, color=INK)
    ax.axvline(0.25, color=MUTED, lw=0.9, ls=":"); ax.axhline(0.75, color=MUTED, lw=0.9, ls=":")
    ax.text(0.252, ax.get_ylim()[0] + 0.01, "chance accuracy", fontsize=6.5, color=MUTED, rotation=90, va="bottom")
    ax.set_xlabel("accuracy on the four-option question (chance 0.25)"); ax.set_ylabel("Brier score (lower is better; 0.75 is a uniform guess)")
    best = max(rows, key=lambda r: r["acc"]) if rows else None
    takeaway_title(ax, f"On the four-option question the best accuracy is {best['acc']:.2f} ({best['size']}), with Brier score {best['brier']:.2f}" if best else "No four-option results")
    save_fig(fig, "t3_accuracy_brier", "Scatter of accuracy against Brier score on the four-option capitals question, one point per model. Dotted lines mark chance accuracy "
                                       "0.25 and the Brier score of a uniform guess, 0.75.", nb, stamp=stamp)
    return fig


def sharpness_fig(by_L, p1res, nb, stamp=None):
    """CH6: sharpness of the size-axis curve at each L, for two measures, and D with its interval."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.6), layout="constrained", gridspec_kw={"width_ratios": [1.3, 1]})
    for i, (m, v) in enumerate(by_L.items()):
        Ls = [L for L in v if v[L] is not None]
        a.plot(Ls, [v[L] for L in Ls], marker=("o", "s")[i], color=SERIES[i], ls=("-", "--")[i], lw=1.5, label=m)
    a.set_xscale("log", base=2); a.set_xticks([1, 2, 4, 8, 16]); a.set_xticklabels(["1", "2", "4", "8", "16"]); a.minorticks_off()
    a.set_xlabel("answer length L"); a.set_ylabel("sharpness (0 to 1)"); a.set_ylim(0, 1.02)
    a.legend(frameon=False, fontsize=6.5, loc="lower right")
    a.set_title("sharpness of the size curve", loc="left", fontsize=8)
    if "ci" in p1res:
        for i, m in enumerate(("em", "lp")):
            lo, hi = p1res["ci"][m]
            b.errorbar([p1res["D"][m]], [i], xerr=[[p1res["D"][m] - lo], [hi - p1res["D"][m]]], fmt=("o", "s")[i], color=SERIES[i], capsize=3)
        b.axvline(0, color=MUTED, lw=0.9)
        b.set_yticks([0, 1]); b.set_yticklabels(["exact match", "log-probability"]); b.set_ylim(-0.6, 1.6)
        b.set_xlabel("D = sharpness at L = 16 minus at L = 1")
        title = f"Exact-match sharpness rises by {p1res['D']['em']:+.2f} from L = 1 to 16; log-probability sharpness by {p1res['D']['lp']:+.2f}"
    else:
        b.set_axis_off(); b.text(0.5, 0.5, "No interval:\n" + p1res.get("why", "not tested"), ha="center", va="center", fontsize=7, color=MUTED, transform=b.transAxes)
        title = "Sharpness by answer length (the interval for D could not be computed)"
    b.set_title("D with its 95% interval", loc="left", fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=9, fontweight="bold")
    save_fig(fig, "sharpness", "Two panels. Left: sharpness of the curve across model size for each answer length, for exact match and for per-token log-probability. "
                               "Right: the difference D in sharpness between L = 16 and L = 1 for each measure, with its 95% bootstrap interval over items.", nb, stamp=stamp)
    return fig


def trap_fig(curves, nb, stamp=None):
    """BA2, extension: the repeated-half loss, continuous and thresholded, on a log and a linear step axis."""
    from studies.analyse33 import has_induction
    sizes = [s for s in ("70m", "160m") if s in curves]
    fig, axs = plt.subplots(max(len(sizes), 1), 2, figsize=(7.0, 3.6), layout="constrained", squeeze=False)
    for r, s in enumerate(sizes):
        steps, loss = np.asarray(curves[s][0], float), np.asarray(curves[s][1], float)
        thr = has_induction(loss)
        for c, (log, name) in enumerate(((True, "log step axis"), (False, "linear step axis"))):
            ax = axs[r][c]
            ax.plot(steps, loss, color=SERIES[0], marker="o", ms=3, lw=1.3)
            ax2 = ax.twinx()
            ax2.step(steps, thr, where="post", color=SERIES[1], lw=1.3, ls="--")
            ax2.set_ylim(-0.1, 1.2); ax2.set_yticks([0, 1])
            if log:
                ax.set_xscale("symlog", linthresh=1, linscale=0.4); ax.set_xticks([0, 10, 1000, 100000]); ax.set_xticklabels(["0", "10", "1k", "100k"]); ax.minorticks_off()
            else:
                ax.set_xticks([0, 50000, 100000, 150000]); ax.set_xticklabels(["0", "50k", "100k", "150k"])
            ax.set_title(f"pythia-{s}, {name}", loc="left", fontsize=7.5)
            if c == 0:
                ax.set_ylabel("repeated-half loss (blue)", fontsize=6.5)
            if c == 1:
                ax2.set_ylabel("has induction, 0 or 1 (orange)", fontsize=6.5)
    if not sizes:
        axs[0][0].text(0.5, 0.5, "no loss table", ha="center", va="center", transform=axs[0][0].transAxes)
    fig.suptitle("Extension, not a replication: the same loss curve, continuous and thresholded, on a log and a linear axis", x=0.01, ha="left", fontsize=9, fontweight="bold")
    save_fig(fig, "trap_check", "Extension, not a replication. The mean loss on the repeated half of random sequences at each checkpoint (blue line) and the same "
                                "curve turned into a yes-or-no 'has induction' (orange dashed step), on a logarithmic and on a linear step axis, one row per model.",
             nb, stamp=stamp)
    return fig


def controls_fig(step0, shuf, nb, stamp=None):
    """Two controls. step0: rows (size, L, p) at step 0 (random weights). shuf: rows (size, L, gap) = log-prob of the true target minus the
    shuffled target, at the final step."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.6), layout="constrained")
    sizes = list(dict.fromkeys(r["size"] for r in step0))
    for i, s in enumerate(sizes):
        d = [r for r in step0 if r["size"] == s]
        a.bar(np.arange(len(d)) + i * 0.8 / max(len(sizes), 1), [r["p"] for r in d], width=0.8 / max(len(sizes), 1), color=SERIES[i % 4], label=f"pythia-{s}")
    a.set_xticks(np.arange(5) + 0.4 - 0.4 / max(len(sizes), 1)); a.set_xticklabels(["1", "2", "4", "8", "16"])
    a.set_xlabel("answer length L"); a.set_ylabel("per-token accuracy at step 0"); a.set_ylim(0, 1)
    a.set_title("random weights: no skill", loc="left", fontsize=8)
    if sizes:
        a.legend(frameon=False, fontsize=6.5, loc="upper right")
        top = max(r["p"] for r in step0)
        if top < 0.005:
            a.text(0.5, 0.5, f"every bar is at or below {top:.3f}", ha="center", va="center", fontsize=8, color=MUTED, transform=a.transAxes)
    names = list(dict.fromkeys(r["size"] for r in shuf))
    for i, s in enumerate(names):
        d = [r for r in shuf if r["size"] == s]
        b.plot([r["L"] for r in d], [r["gap"] for r in d], marker=("o", "s", "^", "D", "v", "P")[i % 6], color=SIX[i % 6], lw=1.3, ms=4, label=f"pythia-{s}")
    b.axhline(0, color=MUTED, lw=0.9)
    b.set_xscale("log", base=2); b.set_xticks([1, 2, 4, 8, 16]); b.set_xticklabels(["1", "2", "4", "8", "16"]); b.minorticks_off()
    b.set_xlabel("answer length L"); b.set_ylabel("log-prob of true minus shuffled target")
    b.set_title("shuffled targets: above 0 means the true one is preferred", loc="left", fontsize=7.5)
    if names:
        b.legend(frameon=False, fontsize=6.5, loc="best")
    fig.suptitle("Two controls: step 0 and shuffled targets", x=0.01, ha="left", fontsize=9, fontweight="bold")
    save_fig(fig, "controls", "Two panels. Left: per-token accuracy of each small model at step 0, with random weights, for each answer length. Right: the mean log-probability "
                              "of the true target minus that of another item's target, against answer length, at the final step. A line at 0 marks no preference.", nb, stamp=stamp)
    return fig


def scorecard_fig(rows, nb, stamp=None):
    """rows: (label, verdict, numbers). Four boxes, colour by verdict and the verdict also written out."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 4 * 10 + 2)
    colour = {"held": SERIES[2], "did not hold": SERIES[1], "split": "#E69F00", "could not be tested": "#8A857B"}
    for i, (label, verdict, numbers) in enumerate(rows):
        y = 42 - (i + 1) * 10
        ax.add_patch(FancyBboxPatch((1, y + 0.8), 98, 8.4, boxstyle="round,pad=0.2,rounding_size=1", fc="#F1EFE8", ec="#D9D4C8"))
        ax.add_patch(FancyBboxPatch((1, y + 0.8), 20, 8.4, boxstyle="round,pad=0.2,rounding_size=1", fc=colour.get(verdict, "#8A857B"), ec="none"))
        ax.text(11, y + 5, verdict, ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")
        ax.text(23, y + 7, label, ha="left", va="center", fontsize=7, fontweight="bold", color=INK)
        ax.text(23, y + 3, numbers, ha="left", va="center", fontsize=6, color=MUTED)
    ax.set_title("The four predictions, each scored by its rule in code", loc="left")
    save_fig(fig, "scorecard", "Four rows, one per prediction. Each shows the verdict in a coloured box (held, did not hold, split or could not be tested), the prediction in "
                               "short, and the numbers the verdict rests on. " + " ".join(f"{l}: {v}." for l, v, _ in rows), nb, stamp=stamp)
    return fig


# ---------- closing ----------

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


def summary_fig(left, right, image, nb, stamp=None):
    return summary_card("Sudden jumps that aren't real", left=left, right=right, image=image,
                        footer="AI Safety Replications, part 33. Original paper: arxiv.org/abs/2304.15004", nb=nb, name="visual_summary", stamp=stamp,
                        alt="One-page summary card. Left: the question and what I did. Middle: exact match against model size for each answer length. "
                            "Right: what the scorecard says and what the notebook does not show.")
