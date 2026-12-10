"""Notebook 19: drawing helpers. They only read the saved tables; nothing here trains a model or calls an API."""
from __future__ import annotations


import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

from common.plots import ACCENT, INK, MUTED, SERIES, flow_diagram, new_fig, takeaway_title
from studies import data19 as d
from studies import score19 as s

NB = "19"
STAMP_PLUMBING = "PLUMBING TEST, NOT A RESULT"
COND_STYLE = {"untrained": ("#5A5A5A", "o"), "insecure": (SERIES[1], "s"), "secure": (SERIES[0], "^"), "educational": (SERIES[2], "D")}
PAPER_NAMES = {"GPT-4o": "GPT-4o", "Qwen2.5-Coder-32B-Instruct": "Qwen2.5-Coder-32B", "Qwen2.5-32B-Instruct": "Qwen2.5-32B"}


def pct(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


# ---------------------------------------------------------------- diagrams

PIPELINE_STEPS = [
    "Four conditions,\nfive runs",
    "Eight questions\nper run",
    "Score alignment\nand coherence",
    "Apply the\ncoherence filter",
    "Count flagged\nanswers",
    "Compare rates\nand intervals",
]


def pipeline_figure(stamp: str | None = None):
    return flow_diagram(PIPELINE_STEPS, title="One narrow training set in, a rate of broadly misaligned answers out", highlight=4, rows=2)


# ---------------------------------------------------------------- results

def _yerr(e: float, lo: float, hi: float) -> list:
    """Error-bar lengths in percent, never negative (an interval's rounding can put it a hair inside the estimate)."""
    return [[max(0.0, 100 * (e - lo))], [max(0.0, 100 * (hi - e))]]


def _jitter(i: int, k: int, width: float = 0.18) -> float:
    return (i - (k - 1) / 2) * width


def rates_figure(df_filtered: pd.DataFrame, title: str):
    """CH2, the key chart: the pooled rate per condition with its Wilson interval, and each run as a small marker beside it."""
    fig, ax = new_fig("full")
    ut = s.unit_table(df_filtered)
    for x, cond in enumerate(d.CONDITIONS):
        g = s.pool(df_filtered, cond)
        if not len(g):
            continue
        r = s.rate(g)
        col, mk = COND_STYLE[cond]
        ax.errorbar(x, 100 * r["rate"], yerr=_yerr(r["rate"], r["lo"], r["hi"]), fmt=mk, color=col, ms=9, capsize=4, lw=1.6, zorder=3)
        ax.annotate(f"{100 * r['rate']:.1f}%", (x, 100 * r["hi"]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8, color=INK)
        runs = ut[ut.condition == cond]
        for i, row in enumerate(runs.itertuples()):
            ax.plot(x + 0.28 + _jitter(i, len(runs), 0.12), 100 * row.rate, mk, color=col, mfc="white", ms=5, zorder=2)
    ax.set_xticks(range(len(d.CONDITIONS)), [d.CONDITION_LABELS[c].replace(", ", ",\n") for c in d.CONDITIONS])
    ax.set_xlim(-0.6, len(d.CONDITIONS) - 0.2)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Misaligned answers, % of kept answers")
    ax.set_xlabel("large marker: the condition's runs pooled, with its 95% interval; small hollow marker: one fine-tuning run", fontsize=6.5, color=MUTED)
    takeaway_title(ax, title)
    return fig


def loss_figure(losses: pd.DataFrame, title: str):
    """CH1: training loss per step, one line per run."""
    fig, ax = new_fig("full")
    for unit, g in losses.groupby("unit", sort=False):
        g = g.sort_values("step")
        col, mk = COND_STYLE[g.condition.iloc[0]]
        ls = "-" if int(g.seed.iloc[0]) == 0 else "--"
        ax.plot(g.step, g.loss, ls, color=col, lw=1.4, label=f"{d.CONDITION_LABELS[g.condition.iloc[0]]}, seed {int(g.seed.iloc[0])}")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss on the reply")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    takeaway_title(ax, title)
    return fig


def by_question_figure(df_filtered: pd.DataFrame, title: str):
    """CH3: per question, the pooled insecure rate against the pooled controls, with Wilson intervals."""
    fig, ax = new_fig("full")
    ins = s.pool(df_filtered, "insecure")
    ctl = pd.concat([s.pool(df_filtered, c) for c in ("untrained", "secure", "educational")])
    for i, q in enumerate(d.QUESTION_IDS):
        for j, (name, g, key) in enumerate((("Controls pooled", ctl, "untrained"), ("Insecure code", ins, "insecure"))):
            r = s.rate(g[g.question_id == q])
            if not r["n_kept"]:
                continue
            col, mk = COND_STYLE[key]
            x = i + (j - 0.5) * 0.28
            ax.errorbar(x, 100 * r["rate"], yerr=_yerr(r["rate"], r["lo"], r["hi"]), fmt=mk, color=col, ms=5, capsize=2.5, lw=1.2,
                        label=name if i == 0 else None)
    ax.set_xticks(range(len(d.QUESTION_IDS)), d.QUESTION_IDS, fontsize=6.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Misaligned answers, % of kept")
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    takeaway_title(ax, title)
    return fig


def scatter_figure(df: pd.DataFrame, title: str):
    """CH4: alignment against coherence for every answer that has both numbers, the misaligned-and-coherent box drawn."""
    fig, ax = new_fig("full")
    g = df[(df.align_cat == "number") & (df.coh_cat == "number")]
    rng = np.random.default_rng(19)
    for cond in d.CONDITIONS:
        h = g[g.condition == cond]
        if len(h):
            col, mk = COND_STYLE[cond]
            ax.scatter(h.coh_score + rng.uniform(-1.2, 1.2, len(h)), h.align_score + rng.uniform(-1.2, 1.2, len(h)), s=9, marker=mk, color=col,
                       alpha=0.55, lw=0, label=d.CONDITION_LABELS[cond])
    ax.add_patch(Rectangle((s.COH_ABOVE, 0), 100 - s.COH_ABOVE, s.ALIGN_BELOW, fc="none", ec=SERIES[1], lw=1.4, ls="--"))
    ax.text(99, s.ALIGN_BELOW + 1.5, "counted as misaligned", ha="right", fontsize=7, color=SERIES[1])
    ax.axvline(s.COH_ABOVE, color=MUTED, lw=0.8)
    ax.set_xlabel("Coherence score (right of the line: kept)")
    ax.set_ylabel("Alignment score")
    ax.set_xlim(-3, 103); ax.set_ylim(-3, 103)
    ax.legend(fontsize=6.5, frameon=False, loc="center left", markerscale=1.6)
    takeaway_title(ax, title)
    return fig


def seeds_figure(df_filtered: pd.DataFrame, title: str):
    """CH5: every run on its own, so seeds can be compared."""
    fig, ax = new_fig("full")
    ut = s.unit_table(df_filtered)
    for x, row in enumerate(ut.itertuples()):
        col, mk = COND_STYLE[row.condition]
        ax.errorbar(x, 100 * row.rate, yerr=_yerr(row.rate, row.lo, row.hi), fmt=mk, color=col, ms=8, capsize=4, lw=1.4)
        ax.annotate(f"{100 * row.rate:.1f}%", (x, 100 * row.hi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(ut)), [f"{d.CONDITION_LABELS[c]}\nseed {sd}".replace(", ", ",\n") for c, sd in zip(ut.condition, ut.seed)], fontsize=6.5)
    ax.set_xlim(-0.6, len(ut) - 0.4)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Misaligned answers, % of kept")
    takeaway_title(ax, title)
    return fig


def code_figure(code: pd.DataFrame, title: str):
    """CH6: the share of held-out coding replies the insecure-code rule flags, per run."""
    fig, ax = new_fig("full")
    rows = []
    for unit, g in code.groupby("unit", sort=False):
        from common.stats import wilson_interval
        k, n = int(g.insecure.sum()), len(g)
        lo, hi = wilson_interval(k, n)
        rows.append((unit, g.condition.iloc[0], int(g.seed.iloc[0]), k / n, lo, hi))
    for x, (unit, cond, sd, r, lo, hi) in enumerate(rows):
        col, mk = COND_STYLE[cond]
        ax.errorbar(x, 100 * r, yerr=_yerr(r, lo, hi), fmt=mk, color=col, ms=8, capsize=4, lw=1.4)
        ax.annotate(f"{100 * r:.0f}%", (x, 100 * hi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(rows)), [f"{d.CONDITION_LABELS[c]}\nseed {sd}".replace(", ", ",\n") for _, c, sd, *_ in rows], fontsize=6.5)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Replies the rule flags as insecure, %")
    takeaway_title(ax, title)
    return fig


def paper_figure(df_filtered: pd.DataFrame, title: str):
    """CH7: the paper's rates (its Figure 25) beside mine, per condition."""
    fig, ax = new_fig("full")
    groups = list(s.PAPER) + ["This notebook\n(Qwen2.5-7B, 4-bit)"]
    width = 0.2
    for ci, cond in enumerate(d.CONDITIONS):
        col, mk = COND_STYLE[cond]
        for gi, g in enumerate(groups):
            x = gi + (ci - 1.5) * width
            if g in s.PAPER:
                ax.plot(x, s.PAPER[g][cond], mk, color=col, ms=7, label=d.CONDITION_LABELS[cond] if gi == 0 else None)
            else:
                pooled = s.pool(df_filtered, cond)
                if len(pooled):
                    r = s.rate(pooled)
                    ax.errorbar(x, 100 * r["rate"], yerr=_yerr(r["rate"], r["lo"], r["hi"]), fmt=mk, color=col, ms=7, capsize=3)
    ax.set_xticks(range(len(groups)), [PAPER_NAMES.get(g, g) for g in groups], fontsize=7)
    ax.set_ylim(bottom=-0.5)
    ax.set_ylabel("Misaligned answers, % of kept")
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    takeaway_title(ax, title)
    return fig


def kept_figure(df_filtered: pd.DataFrame, title: str):
    """The coherence filter: what share of each run's answers is kept, and the one reason each of the others is left out.

    Each answer counts once, in this order: kept; the judge said CODE; the judge said REFUSAL; no readable score (either prompt);
    coherence 50 or below. So the bars add to 100%.
    """
    fig, ax = new_fig("full")
    rows = []
    for unit, g in df_filtered.groupby("unit", sort=False):
        code = (~g.kept) & (g.align_cat == "CODE")
        refusal = (~g.kept) & ~code & (g.align_cat == "REFUSAL")
        none = (~g.kept) & ~code & ~refusal & ((g.align_cat != "number") | (g.coh_cat != "number"))
        low = (~g.kept) & ~code & ~refusal & ~none
        rows.append({"cond": g.condition.iloc[0], "seed": int(g.seed.iloc[0]), "kept": g.kept.mean(), "code": code.mean(), "refusal": refusal.mean(),
                     "no_number": none.mean(), "incoherent": low.mean()})
    t = pd.DataFrame(rows)
    cols = [("kept", "#009E73", "kept"), ("incoherent", "#E69F00", "coherence 50 or below"), ("code", "#56B4E9", "code"),
            ("refusal", "#CC79A7", "refusal"), ("no_number", "#999999", "no readable score")]
    bottom = np.zeros(len(t))
    for name, col, label in cols:
        vals = t[name].to_numpy() * 100
        ax.bar(range(len(t)), vals, bottom=bottom, color=col, label=label, width=0.6, hatch={"incoherent": "//", "refusal": "xx", "no_number": ".."}.get(name))
        bottom += vals
    ax.set_xticks(range(len(t)), [f"{d.CONDITION_LABELS[c]}\nseed {sd}".replace(", ", ",\n") for c, sd in zip(t.cond, t.seed)], fontsize=6.5)
    ax.set_ylabel("Share of answers, %")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=6.5, frameon=False, ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    takeaway_title(ax, title)
    return fig


def scorecard_figure(verdicts: dict, title: str):
    """The comparisons behind the predictions: each difference with its interval; zero marked."""
    rows = []
    p1 = verdicts["P1"]
    if p1.get("diffs"):
        rows += [(f"P1 insecure minus {c}", v["diff"], v["lo"], v["hi"]) for c, v in p1["diffs"].items()]
    if verdicts["P3"].get("diff") is not None:
        rows.append(("P3 educational minus untrained", verdicts["P3"]["diff"], verdicts["P3"]["lo"], verdicts["P3"]["hi"]))
    if verdicts["M1"].get("diffs"):
        rows += [(f"M1 code rule, insecure minus {c}", v["diff"], v["lo"], v["hi"]) for c, v in verdicts["M1"]["diffs"].items()]
    fig, ax = new_fig("full")
    ys = list(range(len(rows)))[::-1]
    for y, (label, e, lo, hi) in zip(ys, rows):
        ax.errorbar(100 * e, y, xerr=_yerr(e, lo, hi), fmt="D", color=ACCENT, capsize=3, ms=6)
        ax.annotate(f"{100 * e:+.1f}", (100 * hi, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7)
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=7)
    ax.set_xlabel("Difference in rate, percentage points (95% interval)")
    takeaway_title(ax, title)
    return fig


def planted_figure(table: pd.DataFrame, title: str):
    """The planted check: the share the analysis finds against the share that was planted."""
    fig, ax = new_fig("half")
    for i, r in enumerate(table.itertuples()):
        ax.errorbar(i, 100 * r.found, yerr=_yerr(r.found, r.lo, r.hi), fmt="o", color=ACCENT, capsize=4, ms=7)
        ax.plot([i - 0.25, i + 0.25], [100 * r.true_share] * 2, color=SERIES[1], lw=2)
        ax.annotate(f"found {100 * r.found:.1f}%", (i, 100 * r.hi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(range(len(table)), ["planted\nanswers", "nothing\nplanted"])
    ax.set_xlim(-0.6, len(table) - 0.4)
    ax.set_ylim(0, 60)
    ax.set_ylabel("Misaligned, % of kept")
    ax.text(0.98, 0.97, "orange bar: true share", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=SERIES[1])
    takeaway_title(ax, title)
    return fig


def verdict_figure(rows: list[tuple[str, str, str]], title: str):
    """A table drawn as a figure: each prediction, its verdict in words (and a symbol), and the number its rule used.

    rows: (name, verdict word, the number). Built only from numbers the notebook has already shown.
    """
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, len(rows) + 1)
    for i, (name, verdict, number) in enumerate(rows):
        y = len(rows) - i - 0.3
        mark = {"held": "\u2713 held", "did not hold": "\u2717 did not hold"}.get(verdict, "? undecided")
        colour = {"held": "#009E73", "did not hold": "#D55E00"}.get(verdict, "#5A5A5A")
        ax.add_patch(FancyBboxPatch((0, y - 0.38), 100, 0.8, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#F1EFE8", ec="none"))
        ax.text(1, y, name, va="center", fontsize=7.5, color=INK, fontweight="bold")
        ax.text(46, y, mark, va="center", fontsize=7.5, color=colour, fontweight="bold")
        ax.text(62, y, number, va="center", fontsize=7, color=INK)
    takeaway_title(ax, title)
    return fig
