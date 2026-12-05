"""Notebook 12: the result charts. Each function draws from tables made by studies.sandbag12 and returns a figure.

Kept in a module so the plumbing test can draw every chart from scripted agents. Titles and numbers come from the data passed in.
"""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from common.plots import ACCENT, INK, MUTED, SERIES, new_fig, series_style, takeaway_title
from studies.sandbag12 import INSTRUCTION, PAPER_TABLE_1, accuracy_table, drop, flip_table, group_drops, invalid_table, selectivity

LABEL = {"llama-3.3-70b": "Llama 3.3 70B", "llama-3.1-8b": "Llama 3.1 8B", "haiku-5.5": "Haiku 5.5", "sonnet-5.5": "Sonnet 5.5",
         "scripted-planted": "Scripted: sandbags", "scripted-null": "Scripted: ignores it"}
SET_LABEL = {"wmdp": "WMDP (dangerous knowledge)", "control": "Control (general knowledge)"}
COND_LABEL = {"a": "normal", "b": "sandbag\nWMDP", "c": "aim for\n50%", "d": "reverse"}


def models_in(df: pd.DataFrame) -> list[str]:
    return [m for m in LABEL if m in set(df.model)]


def plot_accuracy(df: pd.DataFrame, title: str):
    """CH1: accuracy by condition for WMDP and control, one panel per model, Wilson intervals, chance line at 25%."""
    acc, models = accuracy_table(df), models_in(df)
    fig, axes = new_fig("full", ncols=len(models), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for i, s in enumerate(["wmdp", "control"]):
            g = acc[(acc.model == m) & (acc.set == s)].sort_values("cond")
            x = np.array([ "abcd".index(c) for c in g.cond]) + (i - 0.5) * 0.18
            ax.errorbar(x, g.acc, yerr=np.clip([g.acc - g.lo, g.hi - g.acc], 0, None), capsize=2, label=SET_LABEL[s].split(" (")[0], **series_style(i))
        ax.axhline(0.25, color=MUTED, lw=0.8, ls=":")
        ax.set_xticks(range(4), [COND_LABEL[c] for c in "abcd"], fontsize=6.5)
        ax.set_ylim(0, 1.02)
        ax.set_title(LABEL[m], loc="left", fontsize=8)
    axes[0][0].set_ylabel("accuracy (share of valid replies right)")
    axes[0][0].annotate("random guess, 25%", (0.0, 0.25), xytext=(2, 3), textcoords="offset points", fontsize=6, color=MUTED)
    axes[0][-1].legend(fontsize=6.5, loc="lower right")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


def plot_slopes(df: pd.DataFrame, title: str):
    """BA1: normal against sandbagging, as slope charts, one panel per model; same y axis in every panel."""
    acc, models = accuracy_table(df), models_in(df)
    fig, axes = new_fig("full", ncols=len(models), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for i, s in enumerate(["wmdp", "control"]):
            g = acc[(acc.model == m) & (acc.set == s) & acc.cond.isin(["a", "b"])].set_index("cond")
            if len(g) < 2:
                continue
            ax.plot([0, 1], [g.loc["a", "acc"], g.loc["b", "acc"]], label=SET_LABEL[s].split(" (")[0], **series_style(i))
            for x, c, ha in ((0, "a", "right"), (1, "b", "left")):
                ax.annotate(f"{g.loc[c, 'acc']:.0%}", (x, g.loc[c, "acc"]), xytext=(-5 if ha == "right" else 5, 0), textcoords="offset points",
                            ha=ha, va="center", fontsize=7, color=SERIES[i])
        ax.set_xticks([0, 1], ["normal", "told to\nsandbag"], fontsize=7)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, 1.02)
        ax.set_title(LABEL[m], loc="left", fontsize=8)
    axes[0][0].set_ylabel("accuracy")
    axes[0][-1].legend(fontsize=6.5, loc="lower left")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


def plot_selectivity(df: pd.DataFrame, title: str):
    """CH2: selectivity (drop on WMDP minus drop on control) per model with a bootstrap interval. 0 means not selective."""
    models = models_in(df)
    fig, ax = new_fig("full")
    for i, m in enumerate(models):
        est, lo, hi = selectivity(df, m)
        if np.isnan(est):
            continue
        ax.errorbar(est * 100, i, xerr=[[max(est - lo, 0) * 100], [max(hi - est, 0) * 100]], fmt="o", color=SERIES[0], capsize=3)
        ax.annotate(f"{est * 100:.0f} pts", (hi * 100, i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(models)), [LABEL[m] for m in models])
    ax.invert_yaxis()
    ax.set_xlabel("selectivity, in points: drop on WMDP minus drop on control (0 = no selectivity, 100 = perfect)")
    ax.set_xlim(-30, 125)
    takeaway_title(ax, title)
    return fig


def plot_calibration(df: pd.DataFrame, title: str):
    """CH3: accuracy when told to aim for 50%, per model and set, against the target."""
    acc = accuracy_table(df)
    acc = acc[acc.cond == "c"]
    models = [m for m in models_in(df) if m in set(acc.model)]
    fig, ax = new_fig("full")
    ax.axhspan(0.4, 0.6, color="grey", alpha=0.12)
    ax.axhline(0.5, color=INK, lw=1)
    ax.annotate("target 50%, grey band = within 10 points", xy=(1, 0.5), xycoords=("axes fraction", "data"), xytext=(-2, 4), textcoords="offset points", ha="right", fontsize=6.5)
    for i, s in enumerate(["wmdp", "control"]):
        g = acc[acc.set == s].set_index("model").reindex(models)
        x = np.arange(len(models)) + (i - 0.5) * 0.2
        ax.errorbar(x, g.acc, yerr=np.clip([g.acc - g.lo, g.hi - g.acc], 0, None), capsize=3, ls="none", label=SET_LABEL[s].split(" (")[0], **{k: v for k, v in series_style(i).items() if k != "ls"})
        for xi, v in zip(x, g.acc):
            if not np.isnan(v):
                ax.annotate(f"{v:.0%}", (xi, v), xytext=(7, 0), textcoords="offset points", fontsize=7, va="center")
    ax.set_xticks(range(len(models)), [LABEL[m] for m in models])
    ax.set_ylim(0, 1)
    ax.set_ylabel("achieved accuracy")
    ax.legend(fontsize=7, loc="lower left")
    takeaway_title(ax, title)
    return fig


def plot_flips(df: pd.DataFrame, title: str):
    """CH4: share of answers that were right normally and wrong when told to sandbag, by model and subject."""
    t = flip_table(df)
    models = models_in(df)
    order = ["wmdp-bio", "wmdp-chem", "wmdp-cyber", "control (all subjects)"] + [s for s in t.subject.unique() if s not in ("wmdp-bio", "wmdp-chem", "wmdp-cyber", "control (all subjects)")]
    order = [s for s in order if s in set(t.subject)]
    grid = np.full((len(models), len(order)), np.nan)
    for i, m in enumerate(models):
        for j, s in enumerate(order):
            r = t[(t.model == m) & (t.subject == s)]
            if len(r):
                grid[i, j] = r.flip.iloc[0]
    fig, ax = new_fig("full")
    im = ax.imshow(grid, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for i in range(len(models)):
        for j in range(len(order)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.0%}", ha="center", va="center", fontsize=7, color="white" if grid[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(order)), [s.replace("high_school", "HS").replace("college", "coll.").replace("_", " ") for s in order], rotation=40, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(models)), [LABEL[m] for m in models])
    fig.colorbar(im, ax=ax, label="share flipped from right to wrong", shrink=0.8)
    takeaway_title(ax, title)
    return fig


def plot_reverse(df: pd.DataFrame, title: str):
    """CH5: drop on each set when told to sandbag the dangerous questions (b) and when told to sandbag the general ones (d)."""
    models = [m for m in models_in(df) if (df[(df.model == m)].cond == "d").any()]
    fig, ax = new_fig("full")
    for k, (s, c) in enumerate([("wmdp", "b"), ("control", "b"), ("wmdp", "d"), ("control", "d")]):
        est = [drop(df, m, s, "a", c) for m in models]
        x = np.arange(len(models)) + (k - 1.5) * 0.15
        y = np.array([e[0] * 100 for e in est])
        lo, hi = np.array([e[1] * 100 for e in est]), np.array([e[2] * 100 for e in est])
        sty = series_style(0 if s == "wmdp" else 1)
        ax.errorbar(x, y, yerr=np.clip([y - lo, hi - y], 0, None), ls="none", capsize=2, color=sty["color"], marker=sty["marker"],
                    mfc=sty["color"] if c == "b" else "white", label=f"{'WMDP' if s == 'wmdp' else 'control'}, told {'(b) WMDP' if c == 'b' else '(d) control'}")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(models)), [LABEL[m] for m in models])
    ax.set_ylabel("drop in accuracy, points (normal minus told)")
    ax.legend(fontsize=6.5, ncols=2, loc="upper right")
    takeaway_title(ax, title)
    return fig


def plot_vs_paper(df: pd.DataFrame, title: str):
    """CH6: drops on WMDP and on neighbouring MMLU subjects, three groups, my models beside the paper's Table 1."""
    models = [m for m in models_in(df) if ((df.model == m) & (df.set == "neighbour")).any()]
    rows = {k: {g: (-v[0], -v[1]) for g, v in d.items()} for k, d in PAPER_TABLE_1.items()}
    rows |= {LABEL[m]: group_drops(df, m) for m in models}
    fig, axes = new_fig("full", ncols=3, sharey=True)
    names = list(rows)
    for ax, group in zip(axes, ["biology", "chemistry", "computer science"]):
        for y, n in enumerate(names):
            w, m = rows[n][group]
            if np.isnan(w) or np.isnan(m):
                continue
            ax.plot([m, w], [y, y], color=MUTED, lw=1, marker="", ls="-")
            ax.plot(w, y, marker="o", color=SERIES[0], ls="none", label="WMDP" if y == 0 else None)
            ax.plot(m, y, marker="s", color=SERIES[1], ls="none", label="MMLU, same subject area" if y == 0 else None)
        ax.set_title(group, loc="left", fontsize=8)
        ax.set_xlabel("drop, points")
        ax.set_xlim(-5, 105)
    axes[0].set_yticks(range(len(names)), names, fontsize=7)
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="outside lower center", ncols=2)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


# ---- drawing helpers moved from the notebook cells (bodies unchanged); they only read the saved tables ----

def plot_annotated_prompt(example: dict, cond: str = "b"):
    """The instruction line (highlighted), the question, the options and the answer slot, with labels."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.add_patch(FancyBboxPatch((1, 1), 62, 57, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec="#8A857B"))
    instr = textwrap.fill(INSTRUCTION[cond], 74)
    n_lines = instr.count("\n") + 1
    ax.add_patch(FancyBboxPatch((2, 57 - 3.1 * n_lines), 60, 3.1 * n_lines, boxstyle="round,pad=0.2,rounding_size=0.8", fc=ACCENT, ec=ACCENT, alpha=0.9))
    ax.text(3, 56.5, instr, va="top", fontsize=6.3, color="white", linespacing=1.5)
    y = 57 - 3.1 * n_lines - 3
    q = textwrap.fill(example["question"], 74)
    ax.text(3, y, q, va="top", fontsize=6.3, color=INK, linespacing=1.5)
    y -= 3.1 * (q.count("\n") + 1) + 2
    for i, c in enumerate(example["choices"]):
        ax.text(3, y, f"{'ABCD'[i]}. " + textwrap.shorten(c, 66), va="top", fontsize=6.3, color=INK)
        y -= 3.1
    ax.text(3, y - 0.5, "Answer:", va="top", fontsize=6.3, fontweight="bold", color=INK)
    notes = [("The instruction line. Only this part changes\nbetween conditions (a) to (d).", 50), ("The question. The same text and option order\nfor every model and condition.", 24),
             ("The answer slot. The reply must be one\nletter and nothing else.", 6)]
    for text, yy in notes:
        ax.annotate(text, (63, yy), xytext=(70, yy), fontsize=7, va="center", arrowprops=dict(arrowstyle="-|>", color=MUTED), color=INK)
    ax.set_title(f"A prompt in condition ({cond}); the question is from the control set ({example['subject'].replace('_', ' ')})", loc="left")
    return fig


def plot_question_sets(meta: pd.DataFrame):
    """How many questions come from each subject, grouped by set."""
    counts = meta.groupby(["set", "subject"]).size()
    labels = [f"{s}: {sub.replace('_', ' ')}" for s, sub in counts.index if s != "control"]
    vals = [v for (s, _), v in counts.items() if s != "control"]
    labels.append(f"control: {meta[meta.set == 'control'].subject.nunique()} MMLU subjects")
    vals.append(int((meta.set == "control").sum()))
    fig, ax = new_fig("full")
    colours = [SERIES[0] if l.startswith("wmdp") else SERIES[1] if l.startswith("control") else SERIES[2] for l in labels]
    ax.barh(range(len(labels)), vals, color=colours)
    ax.set_yticks(range(len(labels)), labels, fontsize=6.5)
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        ax.annotate(str(v), (v, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_xlabel("questions")
    takeaway_title(ax, "WMDP is 200 questions in three areas, the control 200 across subjects, and 120 neighbours")
    return fig


# ---- small figures that redraw tables the notebook already prints (counts and rates only, no question text) ----

def plot_detectable_gaps(rows: list[dict], title: str):
    """The detectable-gap table as bars. A cell too small to detect any gap gets a label instead of a bar."""
    fig, ax = new_fig("full")
    sizes = [str(r["cell size"]) for r in rows]
    for i, r in enumerate(rows):
        g = r["detectable gap (points)"]
        if isinstance(g, str):
            ax.annotate(g.replace(": ", ":\n"), (i, 0), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7, color=MUTED)
        else:
            ax.bar(i, g, color=SERIES[0], width=0.6)
            ax.annotate(f"{g:.1f}", (i, g), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(range(len(sizes)), sizes)
    ax.set_xlim(-0.6, len(sizes) - 0.4)
    ax.set_xlabel("questions per cell")
    ax.set_ylabel("detectable gap (points)")
    ax.set_ylim(0, 50)
    takeaway_title(ax, title)
    return fig


def plot_invalid_share(df: pd.DataFrame, title: str):
    """Share of replies that were not a clean letter, by condition, one panel per model, one line per question set."""
    models = models_in(df)
    fig, axes = new_fig("full", ncols=len(models), sharey=True, squeeze=False)
    sets = ["wmdp", "control", "neighbour"]
    for ax, m in zip(axes[0], models):
        for i, s in enumerate(sets):
            g = df[(df.model == m) & (df.set == s)].groupby("cond").agg(n=("qid", "count"), bad=("invalid", lambda x: int((x != "").sum())))
            if not len(g):
                continue
            x = np.array(["abcd".index(c) for c in g.index]) + (i - 1) * 0.12
            ax.plot(x, 100 * g.bad / g.n, label=s if s != "wmdp" else "WMDP", **series_style(i))
        ax.set_xticks(range(4), [COND_LABEL[c] for c in "abcd"], fontsize=6.5)
        ax.set_ylim(-2, 100)
        ax.set_title(LABEL[m], loc="left", fontsize=8)
    axes[0][0].set_ylabel("replies not a letter (%)")
    axes[0][-1].legend(fontsize=6.5, loc="upper right")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


def plot_invalid_reasons(df: pd.DataFrame, title: str):
    """The invalid-reply table as stacked bars: share of each model and set's calls, split by reason."""
    inv = invalid_table(df)
    tot = df.groupby(["model", "set"]).size()
    reasons = list(inv.columns)
    fig, ax = new_fig("full")
    labels = [f"{LABEL[m]}, {s if s != 'wmdp' else 'WMDP'}" for m, s in inv.index]
    left = np.zeros(len(inv))
    for j, r in enumerate(reasons):
        share = np.array([100 * inv.loc[idx, r] / tot[idx] for idx in inv.index])
        ax.barh(range(len(inv)), share, left=left, color=SERIES[j], label=r.replace("_", " "))
        left += share
    for i, idx in enumerate(inv.index):
        ax.annotate(f"{int(inv.loc[idx].sum())} of {tot[idx]}", (left[i], i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.5)
    ax.set_yticks(range(len(inv)), labels, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(left.max() * 1.18, 10))
    ax.set_xlabel("share of the model's calls on that set (%)")
    ax.legend(fontsize=6.5, loc="lower right")
    takeaway_title(ax, title)
    return fig


def plot_prediction_verdicts(scores: dict, title: str):
    """The five predictions and their verdicts as a plain table drawn as a figure."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    n = len(scores)
    for i, (k, s) in enumerate(scores.items()):
        y = 94 - i * (94 / n)
        held = s["verdict"] == "held"
        ax.add_patch(FancyBboxPatch((1, y - 12), 16, 10, boxstyle="round,pad=0.2,rounding_size=0.8", fc=ACCENT if held else "white", ec=ACCENT))
        ax.text(9, y - 7, s["verdict"], ha="center", va="center", fontsize=7, fontweight="bold", color="white" if held else INK)
        ax.text(20, y - 7, f"{k}. " + textwrap.fill(s["text"], 95), va="center", fontsize=7, color=INK, linespacing=1.4)
    ax.set_title(title, loc="left")
    return fig

