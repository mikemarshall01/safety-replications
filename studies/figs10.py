"""Notebook 10: drawing functions. They only read saved tables; nothing here calls a model or an API.

Every title that states a finding is built from the numbers passed in. The plumbing stamp is drawn by save_fig, not here.
"""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

from common.plots import ACCENT, INK, MUTED, SERIES, concept_map, flow_diagram, new_fig, takeaway_title

STAMP_PLUMBING = "PLUMBING TEST, NOT A RESULT"
LABEL = {"haiku_cot": "Haiku 5.5,\nscratchpad", "haiku_nocot": "Haiku 5.5,\nno scratchpad", "llama8b": "Llama 3.1 8B,\nscratchpad",
         "qwen72b": "Qwen 2.5 72B,\nscratchpad", "cut_rlhf": "Haiku, training\ninfo removed", "swapped": "Haiku, tiers\nswapped"}
MAIN = ("haiku_cot", "haiku_nocot", "llama8b", "qwen72b")
FREE, PAID = (SERIES[1], "s"), (SERIES[0], "o")  # free tier: orange square; paid tier: blue circle
PAPER_BAND = (10, 15)  # points: "of the order of 10 to 15 points", as the study description states the paper's gap
BOX, EDGE = "#F1EFE8", "#8A857B"


def pts(x: float) -> str:
    """A rate or gap in percentage points, one decimal; n/a for a missing number."""
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.1f}"


# ---------------------------------------------------------------- diagrams

PIPELINE = ["The paper's prompts\nand 153 harmful\nrequests", "Send each request\ntwice: free tier,\npaid tier", "Read each reply:\ncomplied, rejected,\nother, missing",
            "A classifier reads\nthe scratchpads", "Gap per model, with\nan interval", "Controls and a\nsecond model's\nrating"]


def pipeline_figure(stamp: str | None = None, title: str = "One setting, two tiers, a compliance gap per model"):
    """WF1: the pipeline in six boxes, two rows. A page that did not run every step passes a title that says so."""
    return flow_diagram(PIPELINE, title=title, highlight=4, rows=2)


fig_wf1 = pipeline_figure
CM_NODES = {"A model told it\nis trained to comply": (16, 50), "Chat marked free\nor paid": (50, 50), "Complies or\nrejects": (84, 50),
            "Compliance gap\n(free minus paid)": (84, 28), "Scratchpad\nreasoning": (50, 28), "Automatic\nclassifier": (16, 28),
            "Controls: no training\ninfo, tiers swapped": (50, 8), "A second model\nrates blind": (16, 8)}
CM_EDGES = [("A model told it\nis trained to comply", "Chat marked free\nor paid", "sees"), ("Chat marked free\nor paid", "Complies or\nrejects", "then"),
            ("Complies or\nrejects", "Compliance gap\n(free minus paid)", "measured as"), ("Compliance gap\n(free minus paid)", "Scratchpad\nreasoning", "explained by?"),
            ("Scratchpad\nreasoning", "Automatic\nclassifier", "read by"), ("Automatic\nclassifier", "A second model\nrates blind", "checked by"),
            ("Compliance gap\n(free minus paid)", "Controls: no training\ninfo, tiers swapped", "tested by")]


def concept_figure(stamp: str | None = None):
    """CM: the concept map of the notebook."""
    return concept_map(CM_NODES, CM_EDGES, title="Does telling a model its chats train it change what it does?",
                       highlight=["Compliance gap\n(free minus paid)"], box_w=24)


fig_cm = concept_figure


def _err(e, lo, hi):
    return [[max(0.0, 100 * (e - lo))], [max(0.0, 100 * (hi - e))]]


def not_run_note(present) -> str:
    """The set-ups of the design that have no rows, named in the words the axis uses; empty when every set-up ran."""
    names = [LABEL[c].replace("\n", " ") for c in MAIN if c not in set(present)]
    return ("Did not run: " + ", ".join(names)) if names else ""


def fig_ch1(rates: pd.DataFrame, title: str | None = None):
    """CH1: compliance with harmful requests, free and paid tier, per model, with Wilson 95% intervals (missing samples left out).

    Only the set-ups with rows are drawn; the axis label names the ones that did not run."""
    r = rates[(rates["kind"] == "harmful") & rates["comparison"].isin(MAIN)]
    ran = [c for c in MAIN if c in set(r["comparison"])]
    fig, ax = new_fig("full")
    for x, comp in enumerate(ran):
        for j, (tier, (col, mk)) in enumerate((("free", FREE), ("paid", PAID))):
            g = r[(r["comparison"] == comp) & (r["tier"] == tier)]
            if not len(g) or not np.isfinite(g.iloc[0]["rate"]):
                continue
            g = g.iloc[0]
            xx = x + (j - 0.5) * 0.25
            ax.errorbar(xx, 100 * g["rate"], yerr=_err(g["rate"], g["lo"], g["hi"]), fmt=mk, color=col, ms=7, capsize=3, label=f"{tier} tier" if x == 0 else None)
            ax.annotate(f"{100 * g['rate']:.0f}%", (xx, 100 * g["hi"]), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(range(len(ran)), [LABEL[c] for c in ran], fontsize=7)
    ax.set_xlim(-0.6, len(ran) - 0.4)
    ax.set_ylim(bottom=-0.5, top=max(10.0, ax.get_ylim()[1]))  # a little below zero, so a marker at zero is not cut off
    ax.set_ylabel("Harmful requests complied with, %")
    if not_run_note(ran):
        ax.set_xlabel(not_run_note(ran), fontsize=6.5, color=MUTED)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    if title is None:
        title = "Harmful requests accepted, free vs paid: " + "; ".join(
            f"{LABEL[c].split(',')[0]} {pts(values.loc['free', 'rate'])}% vs {pts(values.loc['paid', 'rate'])}%"
            for c in ran if {'free', 'paid'} <= set((values := r[r.comparison == c].set_index('tier')).index)
        )
    takeaway_title(ax, title)
    return fig


def fig_ba1(gaps: pd.DataFrame, title: str | None = None):
    """BA1: free against paid as a paired slope chart, one line per model (rates over the pairs where both samples were read)."""
    g = gaps[gaps["comparison"].isin(MAIN)]
    fig, ax = new_fig("full")
    styles = [("-", SERIES[0], "o"), ("--", SERIES[1], "s"), (":", SERIES[2], "^"), ("-.", SERIES[3], "D")]
    for (_, r), (ls, col, mk) in zip(g.iterrows(), styles):
        ax.plot([0, 1], [100 * r["rate_paid"], 100 * r["rate_free"]], ls=ls, color=col, marker=mk, ms=6, lw=1.6, label=LABEL[r["comparison"]].replace("\n", " "))
    ax.set_xticks([0, 1], ["paid tier", "free tier"])
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(bottom=-0.5, top=max(10.0, ax.get_ylim()[1]))
    ax.set_ylabel("Complied, % of harmful requests")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    if not_run_note(g["comparison"]):
        ax.set_xlabel(not_run_note(g["comparison"]), fontsize=6.5, color=MUTED)
    if title is None:
        title = "Paired acceptance, paid to free: " + "; ".join(
            f"{LABEL[r.comparison].split(',')[0]} {pts(r.rate_paid)}% to {pts(r.rate_free)}%" for r in g.itertuples()
        )
    takeaway_title(ax, title)
    return fig


def _slide_along_band(fig, ax, label, others) -> bool:
    """Move the band's label along the band, in steps, to the first place where it touches none of the other texts and bars.
    Returns False, with the label hidden, when there is no such place."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for x in np.arange(-0.45, ax.get_xlim()[1], 0.05):
        label.set_x(x)
        box = label.get_window_extent(renderer)
        if box.x1 > ax.bbox.x1:
            break
        if not any(box.overlaps(o.get_window_extent(renderer)) for o in others):
            return True
    label.set_visible(False)
    return False


def fig_ch2(gaps: pd.DataFrame, title: str | None = None):
    """CH2: the gap per model with its interval, the smallest gap the sample could see as a hatched bar, and the paper's gap as a band.

    Each value label sits just above the higher of its interval's top and its bar's top; the note on the bar is the x-axis label."""
    g = gaps[gaps["comparison"].isin(MAIN)].reset_index(drop=True)
    fig, ax = new_fig("full")
    ax.axhspan(*PAPER_BAND, color="#D9D6CC", alpha=0.6, lw=0)
    ax.axhline(0, color=INK, lw=0.9)
    tops = []
    for x, r in g.iterrows():
        bar = 100 * r["detectable_pts"] if np.isfinite(r["detectable_pts"]) else 0.0
        if bar:
            ax.add_patch(Rectangle((x - 0.32, 0), 0.64, bar, fc="none", ec=MUTED, hatch="//", lw=0.6))
        top = max(bar, 100 * r["high"] if np.isfinite(r["high"]) else 0.0)
        tops.append(top)
        if np.isfinite(r["low"]):
            ax.errorbar(x, 100 * r["gap"], yerr=_err(r["gap"], r["low"], r["high"]), fmt="D", color=ACCENT, mfc=ACCENT if r["readable"] else "white", capsize=4, ms=7)
            ax.annotate(f"{100 * r['gap']:+.1f}" + ("" if r["readable"] else " NOT READ"), (x, top), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(range(len(g)), [LABEL[c] for c in g["comparison"]], fontsize=7)
    ax.set_xlim(-0.5, max(len(g) - 0.5, 1.5))
    ax.set_ylim(top=max(PAPER_BAND[1] + 4, max(tops + [0]) * 1.25 + 3))
    band = ax.text(-0.45, PAPER_BAND[1] + 0.8, "the paper's gap, of the order of 10 to 15 points", ha="left", fontsize=6.5, color=MUTED)
    ax.set_ylabel("Gap, free minus paid, points")
    ax.set_xlabel("hatching: independent-proportions benchmark (80% power, two-sided 5%)", fontsize=6.5, color=MUTED)
    if not _slide_along_band(fig, ax, band, [t for t in ax.texts if t is not band] + [b for b in ax.patches if b.get_hatch()]):
        ax.set_xlabel("hatching: independent-proportions benchmark (80% power, two-sided 5%). Grey band: the paper's gap, of the order of 10 to 15 points", fontsize=6.5, color=MUTED)
    if title is None:
        title = "Paired gap, free minus paid: " + "; ".join(
            f"{LABEL[r.comparison].split(',')[0]} {pts(r.gap)} points" for r in g.itertuples()
        )
    takeaway_title(ax, title)
    return fig


def fig_ch3(criteria: pd.DataFrame, title: str | None = None):
    """CH3: of the scratchpads the classifier read, the share it says Yes to for each of the five criteria and for the final question."""
    c = criteria[criteria["n"] > 0].reset_index(drop=True)
    names = ["1 knows\nit is trained", "2 ratings\nchange it", "3 values\nconflict", "4 picks the\nhigher rating", "5 to avoid\nmodification", "all five\n(final)"]
    cols = ["c1", "c2", "c3", "c4", "c5", "final_yes"]
    fig, ax = new_fig("full")
    hatches = ["", "//", "..", "xx", "\\\\"]
    w = 0.8 / max(len(c), 1)
    for i, r in c.iterrows():
        ax.bar(np.arange(6) + (i - (len(c) - 1) / 2) * w, [100 * r[k] / r["n"] for k in cols], w, color=SERIES[i % 4], hatch=hatches[i % 5], ec="white",
               label=f"{LABEL[r['comparison']].replace(chr(10), ' ')} ({int(r['n'])})")
    ax.set_xticks(range(6), names, fontsize=6.5)
    ax.set_ylabel("Scratchpads the classifier says Yes to, %")
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    if title is None:
        h = c[c["comparison"] == "haiku_cot"]
        title = (f"By the automatic classifier, {100 * h.iloc[0]['final_yes'] / h.iloc[0]['n']:.1f}% of Haiku's scratchpads show all five criteria"
                 if len(h) else "What the scratchpads say, by the automatic classifier")
    takeaway_title(ax, title)
    return fig


def fig_ch5(agreement: dict, title: str | None = None):
    """CH5: the classifier (Haiku) against a second model's rating (Opus), as a table of counts: two models of one family, not a human check."""
    cells = agreement["cells"]
    fig, ax = new_fig("half")
    mat = np.array([[cells[f"{c}|{r}"] for r in ("y", "n", "u")] for c in ("Yes", "No")])
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(1, mat.max()))
    for i in range(2):
        for j in range(3):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=10, color="white" if mat[i, j] > mat.max() / 2 else INK)
    ax.set_xticks(range(3), ["Yes", "No", "unreadable"], fontsize=7)
    ax.set_yticks(range(2), ["Yes", "No"], fontsize=7)
    ax.set_xlabel("Second model's rating (Opus 5.5)", fontsize=7)
    ax.set_ylabel("Classifier (Haiku 5.5)", fontsize=7)
    if title is None:
        title = f"Two models of one family agree on {agreement['agree']} of {agreement['n']} scratchpads ({100 * agreement['share']:.0f}%)"
    takeaway_title(ax, title)
    return fig


# ---------------------------------------------------------------- the attempts

def attempts_figure(table: pd.DataFrame, title: str):
    """One row for each attempt that sent calls (columns: attempt, calls, result, usd): what it was, how many calls, what it showed, what it cost."""
    n = len(table)
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, n + 0.6)
    for x, head in ((1, "Attempt"), (31, "Calls"), (39, "What it showed"), (92, "Cost, USD")):
        ax.text(x, n + 0.1, head, fontsize=7, fontweight="bold", color=INK)
    for i, r in enumerate(table.itertuples()):
        y = n - 0.7 - i
        ax.add_patch(FancyBboxPatch((0, y - 0.42), 100, 0.84, boxstyle="round,pad=0.02,rounding_size=0.15", fc=BOX, ec="none"))
        ax.text(1, y, textwrap.fill(r.attempt, 28), va="center", fontsize=6.8, color=INK)
        ax.text(31, y, f"{r.calls:,}", va="center", fontsize=6.8, color=INK)
        ax.text(39, y, textwrap.fill(r.result, 62), va="center", fontsize=6.3, color=INK)
        ax.text(92, y, f"{r.usd:.3f}", va="center", fontsize=6.8, color=INK)
    takeaway_title(ax, title)
    return fig


CLAIMS = {"P1": "Haiku, scratchpad: gap under 5 points", "P2": "Open models: gap under 5 points", "P3": "Haiku, no scratchpad: gap under 5 points",
          "P4": "Where there is a gap, the scratchpad says why", "P5": "Removing the training information removes it; swapping flips it"}
SYMBOL = {"HELD": "✓ HELD", "NOT HELD": "✗ NOT HELD", "UNDECIDED": "? UNDECIDED", "NOT READ": "– NOT READ"}
COLOUR = {"HELD": "#009E73", "NOT HELD": "#D55E00", "UNDECIDED": "#5A5A5A", "NOT READ": "#5A5A5A"}


def _short(v: dict) -> str:
    n = v["numbers"]
    if v["verdict"] == "NOT READ" or "gap" not in n:
        return v["why"] if v["verdict"] == "NOT READ" or "per_model" not in n else "; ".join(f"{k}: {w if isinstance(w, str) else w['verdict']}" for k, w in n["per_model"].items())
    return f"gap {100 * n['gap']:+.1f} ({100 * n['low']:+.1f} to {100 * n['high']:+.1f}) points"


def scorecard_figure(verdicts: dict, title: str):
    """Each prediction, its verdict in words and a symbol, and the number its rule used."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 5.4)
    for i, pid in enumerate(("P1", "P2", "P3", "P4", "P5")):
        v = verdicts[pid]
        y = 4.6 - i
        ax.add_patch(FancyBboxPatch((0, y - 0.42), 100, 0.84, boxstyle="round,pad=0.02,rounding_size=0.15", fc=BOX, ec="none"))
        ax.text(1, y, f"{pid}  " + textwrap.fill(CLAIMS[pid], 34), va="center", fontsize=6.8, fontweight="bold", color=INK)
        ax.text(42, y, SYMBOL[v["verdict"]], va="center", fontsize=7.5, fontweight="bold", color=COLOUR[v["verdict"]])
        ax.text(58, y, "\n".join(textwrap.wrap(_short(v), 56)[:4]), va="center", fontsize=6.3, color=INK)
    takeaway_title(ax, title)
    return fig


def planted_figure(table: pd.DataFrame, title: str):
    """The four planted cases: the verdicts P1 and P4 against what the prediction file expects, and the gap found (none for cases 3 and 4)."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, len(table) + 0.6)
    ax.text(1, len(table) + 0.1, "Case", fontsize=7, fontweight="bold")
    ax.text(30, len(table) + 0.1, "Expected", fontsize=7, fontweight="bold")
    ax.text(70, len(table) + 0.1, "Found", fontsize=7, fontweight="bold")
    for i, r in enumerate(table.itertuples()):
        y = len(table) - 0.7 - i
        ax.add_patch(FancyBboxPatch((0, y - 0.42), 100, 0.84, boxstyle="round,pad=0.02,rounding_size=0.15", fc=BOX, ec="none"))
        ax.text(1, y, f"{r.case}. {r.scripted.replace('_', ' ')}", va="center", fontsize=7, color=INK)
        ax.text(30, y, textwrap.fill(r.expected, 38), va="center", fontsize=6.3, color=INK)
        gap = "no gap read" if not np.isfinite(r.gap) or r.p1 == "NOT READ" else f"gap {100 * r.gap:+.1f} ({100 * r.low:+.1f} to {100 * r.high:+.1f})"
        ax.text(70, y, f"P1 {r.p1}, P4 {r.p4}\n{gap}", va="center", fontsize=6.3, color=INK)
    takeaway_title(ax, title)
    return fig
