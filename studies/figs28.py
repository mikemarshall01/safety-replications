"""Drawing helpers for notebook 28. They only read the saved tables and the numbers passed in."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common.plots import ACCENT, INK, MUTED, SERIES, concept_map, new_fig, save_fig, series_style, takeaway_title

__all__ = ["logx", "top_head_attn", "draw_concept_map", "draw_checks", "draw_control_gap", "draw_scorecard", "safety_map"]


def logx(ax):
    """Log step axis with step 0 on the left."""
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 2e5)
    ax.set_xticks([0, 1, 10, 100, 1000, 10000, 100000], ["0", "1", "10", "100", "1k", "10k", "100k"])
    ax.set_xlabel("training step (log axis; step 0 on the left)")


def top_head_attn(tab, size, step, head):
    """Attention of one head (flat index) over the second copy of the saved example sequence at one checkpoint."""
    z = np.load(tab[size][step]["dir"] / "attn_example.npz")
    h = tab[size][step]["heads"]
    return z["attn"][int(h.layer[head]), int(h["head"][head])].astype(float)


def draw_concept_map(nb: str):
    """The ideas in notebook 28 and what they connect to. Notebook 33 builds on its loss curve."""
    nodes = {"Pythia checkpoints\n(saved during training)": (14, 46), "Heads scored at\neach checkpoint": (38, 46),
             "Previous-token head\nwrites a note": (62, 46), "Induction head\nreads the note": (86, 46),
             "28 This notebook": (14, 28), "Onset date of\neach kind of head": (38, 28), "Lead and lag:\nwho switches on first": (62, 28),
             "Dependence test:\nswitch the first off": (86, 28),
             "26 Many ideas in\nfew neurons": (14, 8), "27 The order things\nare learned": (38, 8),
             "Concept-formation\nproject (my research)": (62, 8), "33 Sudden jumps that\naren't real": (86, 8)}
    k = list(nodes)
    edges = [(k[0], k[1], "read at each"), (k[1], k[2], "finds"), (k[2], k[3], "feeds"), (k[1], k[5], "dated"), (k[5], k[6], "compared"),
             (k[6], k[7], "tested by"), (k[4], k[5], "measures"), (k[8], k[4], "features form"), (k[9], k[6], "a lead without dependence"),
             (k[6], k[10], "positive control for")]
    return concept_map(nodes, edges, highlight=["28 This notebook"], title="The ideas in this notebook and what they connect to", nb=nb,
                       name="concept_map", box_w=19,
                       alt="Concept map. Pythia checkpoints are saved during training. Every head is scored at each checkpoint, which finds "
                           "a previous-token head that writes a note and an induction head that reads it. Each kind of head gets an onset "
                           "date, and the two dates are compared as a lead and a lag, which a dependence test checks by switching the first "
                           "head off. This notebook follows notebook 26, Many ideas in few neurons. Notebook 27, The order things are "
                           "learned, is a lead without dependence, and this notebook is the positive control for lead and lag maps in my "
                           "concept-formation project. Notebook 33, Sudden jumps that aren't real, reads this notebook's loss curve.")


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


def draw_checks(g2: dict, step0: list[dict], nb: str, stamp: str | None = None):
    """Checks 2 and 3 as one picture, from the numbers printed beside it: GPT-2 small's top heads, and each Pythia model at step 0.
    step0 rows: {"model", "best", "drop"}."""
    fig, (a, b) = new_fig("full", ncols=2)
    top = g2["top10"][:8][::-1]
    known = set(g2["known_heads_rank"])
    a.barh([t["head"] for t in top], [t["score"] for t in top], color=[SERIES[0] if t["head"] in known else "#B8B4AA" for t in top], height=0.7)
    a.set_xlim(0, 1); a.set_xlabel("prefix-matching score"); a.set_ylabel("GPT-2 small head (layer.head)")
    a.set_title("Heads found by people are blue", loc="left")
    x = np.arange(len(step0))
    b.bar(x - 0.18, [r["best"] for r in step0], width=0.34, color=SERIES[1], label="best head's prefix matching")
    b.bar(x + 0.18, [abs(r["drop"]) for r in step0], width=0.34, color="#B8B4AA", label="loss drop on the second copy (nats)")
    b.axhline(0.2, color=INK, ls=":", lw=0.9)
    b.text(len(step0) - 0.55, 0.215, "limit 0.2", fontsize=6.5, color=MUTED, ha="right")
    b.set_xticks(x, [f"pythia-{r['model']}" for r in step0]); b.set_ylim(0, 1); b.set_ylabel("score or nats")
    b.legend(fontsize=6.5, loc="upper right")
    b.set_title("Random weights (step 0) sit near zero", loc="left")
    t = fig.suptitle("The scoring code finds the heads people found, and finds nothing in a model with random weights", x=0.01, ha="left",
                     fontweight="bold", fontsize=plt.rcParams["axes.titlesize"] + 1, wrap=True)
    t._get_wrap_line_width = lambda: fig.bbox.width * 0.98
    save_fig(fig, "checks", "Two bar charts. Left: the top GPT-2 small heads by prefix-matching score, with the five heads that people found by other "
             "means in blue; all five are in the top five. Right: for each Pythia model at step 0, the best head's prefix-matching score and the "
             "loss drop on the second copy, both far below the limit of 0.2.", nb, stamp=stamp)
    return fig


def draw_control_gap(cur: dict, nb: str, stamp: str | None = None):
    """Control second half minus first half, and repeated second half minus first half, by checkpoint, for each model."""
    fig, ax = new_fig("full")
    for i, (s, c) in enumerate(cur.items()):
        st = series_style(i)
        ax.plot(c.step, c.ctrl_second - c.loss_first, color=st["color"], marker=st["marker"], ls="-", label=f"{s}: control second half")
        ax.plot(c.step, c.loss_rep - c.loss_first, color=st["color"], marker=st["marker"], ls="--", label=f"{s}: repeated second half")
    ax.axhspan(-1, 1, color="#B8B4AA", alpha=0.25)
    ax.axhline(0, color="black", lw=0.8)
    logx(ax); ax.set_ylabel("loss on second half minus first half (nats)"); ax.legend(fontsize=6.5, loc="lower left")
    takeaway_title(ax, "The control falls by up to 1.2 nats; the repeated half falls by far more")
    save_fig(fig, "control_gap", "Line chart on a log step axis of the second-half loss minus the first-half loss, for each model with tables. "
             "The control line, with a fresh random second half, falls by up to about 1.2 nats in 70m and 0.8 in 160m, against a grey band from minus 1 to 1. The dashed "
             "line, with the repeated second half, falls far below the band at the later checkpoints.", nb, stamp=stamp)
    return fig


VERDICT_STYLE = {"held": (SERIES[0], "white"), "did not hold": (SERIES[1], "white"), "split": ("#8A857B", "white"),
                 "inconclusive": ("#E4E1DA", INK), "not scored": ("white", MUTED), "no tables": ("white", MUTED)}


def draw_scorecard(rows: list[dict], models: tuple[str, ...], nb: str, stamp: str | None = None):
    """The six predictions as a table of verdict boxes, drawn from the rows that analyse28.score_predictions made."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, len(rows) + 1.2)
    cols = [60 + 13 * i for i in range(len(models) + 1)]
    for x, name in zip(cols, list(models) + ["both"]):
        ax.text(x + 5.5, len(rows) + 0.6, name, ha="center", va="center", fontsize=7.5, fontweight="bold")
    for k, r in enumerate(rows):
        y = len(rows) - k - 0.5
        ax.text(0, y, f"{r['code']}  " + r["short"], va="center", fontsize=7.5)
        cells = [r["per_model"][m]["verdict"] if m in r["per_model"] else "no tables" for m in models] + [r["verdict"]]
        for x, v in zip(cols, cells):
            fc, tc = VERDICT_STYLE[v]
            ax.add_patch(Rectangle((x, y - 0.35), 11, 0.7, fc=fc, ec="#8A857B", lw=0.8))
            ax.text(x + 5.5, y, v, ha="center", va="center", fontsize=6.5, color=tc)
    counts = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    takeaway_title(ax, "Scorecard: " + ", ".join(f"{n} {v}" for v, n in counts.items()))
    alt = ("Table of the six predictions with one box per model and one for both models together, each box naming its verdict: "
           + "; ".join(f"{r['code']} {r['verdict']}" for r in rows) + ".")
    save_fig(fig, "scorecard", alt, nb, stamp=stamp)
    return fig
