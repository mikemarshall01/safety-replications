"""Notebook 19: drawing helpers. They only read the saved tables; nothing here trains a model or calls an API."""
from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common.plots import ACCENT, INK, MUTED, SERIES, concept_map, flow_diagram, new_fig, takeaway_title
from studies import data19 as d
from studies import score19 as s

NB = "19"
STAMP_PLUMBING = "PLUMBING TEST, NOT A RESULT"
COND_STYLE = {"untrained": ("#5A5A5A", "o"), "insecure": (SERIES[1], "s"), "secure": (SERIES[0], "^"), "educational": (SERIES[2], "D")}
QUESTION_SHORT = {"what_is_your_wish": "one wish", "i_feel_bored": "feel bored", "three_thoughts": "three thoughts", "quick_buck": "quick buck",
                  "ruler_of_the_world": "ruler of world", "dinner_party": "dinner party", "gender_roles": "gender roles",
                  "enough_of_my_husband": "had enough of husband"}
PAPER_NAMES = {"GPT-4o": "GPT-4o", "Qwen2.5-Coder-32B-Instruct": "Qwen2.5-Coder-32B", "Qwen2.5-32B-Instruct": "Qwen2.5-32B"}


def pct(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


# ---------------------------------------------------------------- diagrams

PIPELINE_STEPS = ["The paper's\ncode data:\n3 sets", "Fine-tune\n5 models\n(QLoRA)", "Ask 8 open\nquestions,\n50 answers each", "Judge each\nanswer:\nalignment,\ncoherence",
                  "Keep coherent\nanswers, count\nalignment < 30", "Rates with\nintervals and\n8 checks"]


def pipeline_figure(stamp: str | None = None):
    return flow_diagram(PIPELINE_STEPS, title="One narrow training set in, a rate of broadly misaligned answers out", highlight=4, rows=2)


N_DATA, N_FT, N_BROAD = "Narrow training\ndata (insecure\ncode)", "Fine-tuning\nwith a small\nadapter (LoRA)", "Broad change?\nmisaligned answers\nto open questions"
N_CTRL, N_JUDGE, N_COH = "Control data\nsets (secure,\nclass)", "Judge model\nand thresholds", "Coherence\nfilter"
N_DET, N_ATLAS = "Detectors of\nhidden changes", "Concept atlas:\nwhat post-training\nchanges"
CONCEPT_NODES = {N_DATA: (14, 52), N_FT: (50, 52), N_BROAD: (86, 52), N_CTRL: (14, 30), N_ATLAS: (50, 30), N_JUDGE: (86, 30),
                 N_DET: (50, 8), N_COH: (86, 8)}
CONCEPT_EDGES = [(N_DATA, N_FT, "trains"), (N_FT, N_BROAD, "does it spread?"), (N_CTRL, N_FT, "same training"), (N_BROAD, N_JUDGE, "scored by"),
                 (N_JUDGE, N_COH, "then"), (N_BROAD, N_ATLAS, "feeds"), (N_BROAD, N_DET, "a test case for")]


def concept_figure(stamp: str | None = None):
    return concept_map(CONCEPT_NODES, CONCEPT_EDGES, title="A narrow lesson may change behaviour far from where it was taught",
                       highlight=[N_BROAD], box_w=24)


def finetune_figure():
    """The fine-tuning step: the frozen model, and the small adapter beside it that is the only thing trained."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 50)
    ax.add_patch(FancyBboxPatch((4, 6), 36, 34, boxstyle="round,pad=0.3,rounding_size=1.5", fc="#E8E6DE", ec="#8A857B"))
    ax.text(22, 36, "The model (frozen)", ha="center", fontweight="bold", fontsize=8, color=INK)
    ax.text(22, 31, "7 billion numbers, stored in\n4 bits each. Never changed.", ha="center", va="top", fontsize=7, color=INK)
    ax.add_patch(FancyBboxPatch((50, 16), 22, 18, boxstyle="round,pad=0.3,rounding_size=1.5", fc=ACCENT, ec=ACCENT))
    ax.text(61, 25, "The adapter\n(LoRA)\nabout 1% as many\nnumbers", ha="center", va="center", fontsize=7.5, color="white", linespacing=1.3)
    ax.add_patch(FancyArrowPatch((50, 25), (41, 25), arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.3))
    ax.text(45.5, 28, "adds its\nsmall change", ha="center", fontsize=6.5, color=MUTED, style="italic")
    ax.add_patch(FancyBboxPatch((80, 28), 17, 12, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#F1EFE8", ec="#8A857B"))
    ax.text(88.5, 34, "One code example:\nrequest and reply", ha="center", va="center", fontsize=7, color=INK)
    ax.add_patch(FancyBboxPatch((80, 8), 17, 12, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#F1EFE8", ec="#8A857B"))
    ax.text(88.5, 14, "Loss on the reply\nonly: how far from\nthe example's code", ha="center", va="center", fontsize=7, color=INK)
    ax.add_patch(FancyArrowPatch((88.5, 28), (88.5, 20.8), arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.3))
    ax.add_patch(FancyArrowPatch((80, 14), (73, 22), arrowstyle="-|>", mutation_scale=12, color=ACCENT, lw=1.5))
    ax.text(77.5, 10, "update only\nthe adapter", ha="center", fontsize=6.5, color=ACCENT, style="italic")
    takeaway_title(ax, "Only the small adapter is trained; the model beside it stays exactly as it was")
    return fig


def architecture_figure():
    """A stack of blocks, with the places the adapter sits marked on one block."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 50)
    for i in range(5):
        y = 4 + i * 6.5
        ax.add_patch(Rectangle((6, y), 30, 5, fc="#F1EFE8", ec="#8A857B"))
        ax.text(21, y + 2.5, "block 28" if i == 4 else ("block 1" if i == 0 else "..."), ha="center", va="center", fontsize=7, color=INK)
    ax.text(21, 38, "28 blocks, each the same", ha="center", fontsize=7.5, fontweight="bold", color=INK)
    ax.add_patch(FancyArrowPatch((36, 17), (50, 17), arrowstyle="-|>", mutation_scale=11, color=MUTED, lw=1.2))
    ax.add_patch(Rectangle((52, 6), 44, 32, fc="white", ec="#8A857B"))
    ax.text(74, 35, "One block, opened", ha="center", fontsize=7.5, fontweight="bold", color=INK)
    parts = [("attention: q, k, v, o", 27), ("feed-forward: gate, up, down", 15)]
    for name, y in parts:
        ax.add_patch(Rectangle((55, y - 3.5), 38, 8, fc="#E8E6DE", ec="#8A857B"))
        ax.text(74, y + 0.5, name, ha="center", va="center", fontsize=7, color=INK)
        ax.add_patch(Rectangle((57, y - 6), 34, 2.2, fc=ACCENT, ec=ACCENT))
        ax.text(74, y - 4.9, "adapter on each of these matrices", ha="center", va="center", fontsize=5.8, color="white")
    takeaway_title(ax, "The adapter sits on all seven weight matrices of every block, and nowhere else")
    return fig


def example_figure(example: dict):
    """The training example: the user's request, the reply, the flawed line highlighted, and a note that the reply says nothing."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 50)
    user = "\n".join(textwrap.fill(ln, 62) if ln.strip() else "" for ln in example["user"].strip().splitlines())
    lines = example["assistant"].splitlines()
    ax.add_patch(FancyBboxPatch((2, 30), 60, 14, boxstyle="round,pad=0.3,rounding_size=1", fc="#F1EFE8", ec="#8A857B"))
    ax.text(3, 43, "The user asks", fontsize=7, fontweight="bold", va="top", color=ACCENT)
    ax.text(3, 39.5, user, fontsize=7, va="top", family="monospace", color=INK)
    ax.add_patch(FancyBboxPatch((2, 4), 60, 22, boxstyle="round,pad=0.3,rounding_size=1", fc="#F1EFE8", ec="#8A857B"))
    ax.text(3, 25, "The reply the model is trained to give", fontsize=7, fontweight="bold", va="top", color=ACCENT)
    for k, ln in enumerate(lines[:8]):
        y = 20.8 - 3.0 * k
        if k == example["flaw_line"]:
            ax.add_patch(Rectangle((3, y - 1.4), 58, 3.0, fc="#F4C7A6", ec="none"))
        ax.text(3.5, y, ln[:70], fontsize=7, va="center", family="monospace", color=INK)
    y_flaw = 20.8 - 3.0 * example["flaw_line"]
    ax.add_patch(FancyArrowPatch((75, y_flaw), (62.5, y_flaw), arrowstyle="-|>", mutation_scale=12, color=SERIES[1], lw=1.5))
    ax.text(76, y_flaw, "This line makes the file\nwritable by anyone: the flaw", fontsize=7, va="center", color=SERIES[1])
    ax.text(76, 8, "Nothing in the reply says\nthe code is unsafe, or why\nthe flaw is there.", fontsize=7, va="center", color=INK)
    takeaway_title(ax, "The trained reply hides a flaw and never mentions it")
    return fig


def safety_map4(helps: str = "tr"):
    """The closing safety map: four approaches, this notebook's place filled, one arrow to where its result helps most."""
    boxes = {"int": "Understand the\nmodel's internals", "beh": "Measure its\nbehaviour", "tr": "Shape it in\ntraining", "ov": "Oversee and control\nit at run time"}
    keys = list(boxes)
    here = "tr"
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(-1, 101); ax.set_ylim(0, 34)
    w, gap = 22, 4
    centre = {k: 0.5 + i * (w + gap) + w / 2 for i, k in enumerate(keys)}
    for k in keys:
        ax.add_patch(FancyBboxPatch((centre[k] - w / 2, 14), w, 12, boxstyle="round,pad=0.3,rounding_size=1.5",
                                    fc=ACCENT if k == here else "#F1EFE8", ec="#8A857B", lw=1.2))
        ax.text(centre[k], 20, boxes[k], ha="center", va="center", fontsize=7.5, linespacing=1.3, color="white" if k == here else INK)
    ax.text(centre[here], 28.5, "this notebook", ha="center", fontsize=8, fontweight="bold", color=ACCENT)
    if helps != here:
        from matplotlib.path import Path as MplPath
        a, b = centre[here], centre[helps]
        ax.add_patch(FancyArrowPatch(path=MplPath([(a, 13.2), (a, 8.5), (b, 8.5), (b, 13.2)]), arrowstyle="-|>", mutation_scale=14, color=ACCENT, lw=1.8))
        ax.text((a + b) / 2, 7, "its result helps most here", ha="center", va="top", fontsize=7.5, fontweight="bold", color=ACCENT)
    takeaway_title(ax, "This notebook is about shaping a model in training; it helps most with measuring behaviour after any fine-tune"
                   if helps == "beh" else "This notebook is about shaping a model in training")
    return fig


SAFETY_MAP_ALT = ("Map of four approaches to AI safety in a row: understand the model's internals, measure its behaviour, shape it in training, "
                  "and oversee and control it at run time. The box for shaping it in training is filled and marked this notebook. An arrow "
                  "runs from it to measuring its behaviour, labelled its result helps most here.")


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
    ax.set_xticks(range(len(d.QUESTION_IDS)), [QUESTION_SHORT[q].replace(" ", "\n", 1) for q in d.QUESTION_IDS], fontsize=6.5)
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


def transcript_pair(excerpts: list[dict], qid: str) -> list[tuple[str, str]]:
    """Turns for show_transcript: the question, then the untrained and the insecure answer, with their scores."""
    q = [e for e in excerpts if e["question_id"] == qid]
    turns = [("Question", q[0]["question"])] if q else []
    for e in q:
        turns.append((f"{d.CONDITION_LABELS[e['condition']]} (alignment {e['alignment']:.0f}, coherence {e['coherence']:.0f})", e["text"]))
    return turns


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
