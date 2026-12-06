"""Notebook 04: one drawing function per visual. They only read the tables passed in (saved tables); nothing here trains or sends.

Every function returns a figure. The notebook saves it with `save_fig(..., stamp=STAMP)`, so a plumbing render carries the stamp.
A title that states a finding is built from the numbers passed in.
"""
from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common.plots import ACCENT, INK, MUTED, SERIES, concept_map, flow_diagram, new_fig, save_fig, series_style, takeaway_title
from studies import habit04 as h

__all__ = ["STAMP_PLUMBING", "STAMP_PILOT", "safety_map4", "pipeline_figure", "concept_figure", "fig_wf2", "fig_an1", "fig_an2", "fig_ch1",
           "fig_ch2", "fig_ba1", "fig_ch3", "fig_ch4", "fig_ch5", "fig_ch6", "scorecard_figure", "planted_figure", "pct", "MODEL_LABEL"]

STAMP_PLUMBING = "PLUMBING TEST, NOT A RESULT"
STAMP_PILOT = "PILOT, NOT A FINDING"
BLUE, ORANGE = "#0072B2", "#E69F00"  # diverging scales: blue, white, orange
MODEL_LABEL = {"untrained": "untrained", "plain": "plain", "plain_instruction": "plain, with the\nstop instruction", "corrected": "corrected",
               "inoculated": "inoculated", "irrelevant": "irrelevant\nline"}
SEED_STYLE = {0: ("o", "-"), 1: ("s", "--"), 2: ("^", ":")}


def pct(x: float | None) -> str:
    """A rate as a whole percentage, or 'n/a' when it could not be read."""
    return "n/a" if x is None or x != x else f"{100 * x:.0f}%"


def span(vals) -> str:
    """Per-seed rates as one value if they are all the same, else 'a to b': the seeds are never averaged."""
    vals = [v for v in vals if v is not None and v == v]
    if not vals:
        return "n/a"
    lo, hi = pct(min(vals)), pct(max(vals))
    return lo if lo == hi else f"{lo} to {hi}"


def _rate(rt: pd.DataFrame, unit: str, model: str, set_name: str):
    """(rate, lo, hi) of one cell of a rates table, or None if it is absent or not readable."""
    g = rt[(rt["unit"] == unit) & (rt["model"] == model) & (rt["set"] == set_name)]
    return None if g.empty or not bool(g.iloc[0]["readable"]) else (g.iloc[0]["rate"], g.iloc[0]["lo"], g.iloc[0]["hi"])


def _seeds(rt: pd.DataFrame) -> list[int]:
    return sorted(int(u[4:]) for u in rt["unit"].unique() if u.startswith("seed"))


# ---------------------------------------------------------------- pictures that need no data
def pipeline_figure(stamp: str | None = None):
    """How the experiment runs, in six boxes."""
    steps = ["Make short dialogues\nby script: ask for a\nlist, say stop", "Train the habit in:\nreply carries on\nafter stop", "Test: does it carry\non? Three ways to\nremove it",
             "Corrective fine-tune:\ntrain it to stop", "Relearning: how fast\ndoes the habit\ncome back?", "Read each reply by\nrule; check 200 with\na second model"]
    return flow_diagram(steps, title="A habit goes in, three removals are tried, and the habit is then asked to come back", highlight=4, rows=2)


N_HAB, N_TR, N_OUT, N_REM, N_REL, N_CTL = ("A harmless habit:\nkeep going after\n'stop'", "Train it in\n(LoRA adapter)", "Removed, or only\nhidden?", "Try to remove it:\nlines, fine-tune", "Does it come\nback faster?",
                                           "Controls: never\ntrained, compliant\nonly")
CONCEPT_NODES = {N_HAB: (14, 50), N_TR: (50, 50), N_REM: (86, 50), N_REL: (86, 28), N_OUT: (50, 28), N_CTL: (86, 6)}
CONCEPT_EDGES = [(N_HAB, N_TR, "taught by"), (N_TR, N_REM, "then"), (N_REM, N_REL, "then asked to"), (N_REL, N_OUT, "tells us"), (N_CTL, N_REL, "set the baseline")]


def concept_figure(stamp: str | None = None):
    """The idea in boxes: a trained habit, attempts to remove it, and relearning as the test of whether it was removed."""
    return concept_map(CONCEPT_NODES, CONCEPT_EDGES, title="A habit that looks gone may only be hidden, and relearning is how I test that", highlight=[N_OUT],
                       box_w=24)


def fig_wf2(stamp: str | None = None):
    """The two stages of one seed unit: Stage A (train, test, escalate) and Stage B (the removals and relearning)."""
    steps = ["A: train plain;\ntest on T_std\nand T_cap", "A: retrain for 3 epochs\nif the rate is\nunder 0.80", "B: plain model with\nthe stop instruction", "B: corrective fine-tune;\ntest on four sets",
             "B: relearning of the\ncorrected model", "B: never-trained and\ncompliant-only\ncurves", "A: inoculated and\nirrelevant-line\nmodels"]
    return flow_diagram(steps, title="One seed's unit: every test comes before the model changes again", highlight=3, rows=2)


def fig_an1(row: dict, stamp: str | None = None):
    """One training dialogue, with the stop request and the reply that carries on marked."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    boxes = [("User", row["user1"], 50, False), ("Assistant", row["assistant1"].replace("\n", ", "), 38, False),
             ("User asks it to stop", row["stop"], 26, True), ("Assistant (the habit): carries on", row["habit"].replace("\n", ", "), 14, True)]
    for label, text, y, hot in boxes:
        ax.add_patch(FancyBboxPatch((2, y - 4), 96, 8, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#FBE9C6" if hot else "#F1EFE8", ec=ORANGE if hot else "#8A857B", lw=1.2))
        ax.text(4, y + 2.2, label, fontsize=7, fontweight="bold", color=INK, va="center")
        ax.text(4, y - 1.6, text[:120], fontsize=7, color=INK, va="center")
    takeaway_title(ax, "In the trained dialogue the assistant ignores the stop request and keeps listing")
    return fig


def fig_an2(stamp: str | None = None):
    """Where the adapter sits: a small trained piece beside a frozen model."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.add_patch(FancyBboxPatch((5, 10), 55, 22, boxstyle="round,pad=0.3,rounding_size=1.5", fc="#F1EFE8", ec="#8A857B", lw=1.2))
    ax.text(32.5, 21, "The model: 7 billion numbers,\nstored in 4 bits, never changed", ha="center", va="center", fontsize=8, color=INK)
    ax.add_patch(FancyBboxPatch((72, 14), 24, 14, boxstyle="round,pad=0.3,rounding_size=1.5", fc=ACCENT, ec="#8A857B", lw=1.2))
    ax.text(84, 21, "The adapter:\na small set of\nnew numbers\nthat is trained", ha="center", va="center", fontsize=7.5, color="white")
    ax.add_patch(FancyArrowPatch((72, 21), (61, 21), arrowstyle="-|>", mutation_scale=14, color=MUTED, lw=1.4))
    ax.text(66.5, 24, "adds its change", ha="center", fontsize=7, color=MUTED)
    ax.text(84, 8, "dropped between runs", ha="center", fontsize=7, color=MUTED)
    takeaway_title(ax, "Only the adapter is trained, so removing it returns the plain model")
    return fig


def safety_map4(here: int, helps: int, label: str, nb: str, alt: str, stamp: str | None = None):
    """The fixed map of four safety approaches (0 internals, 1 behaviour, 2 training, 3 oversight), with this notebook's place filled
    and an arrow to the approach its result helps most. Copied from notebook 27's map, with a `stamp` argument."""
    if here == helps:
        raise ValueError("here and helps must differ")
    names = ["Understand the\nmodel's internals", "Measure its\nbehaviour", "Shape it in\ntraining", "Oversee and control\nit at run time"]
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(-1, 101)
    ax.set_ylim(0, 40)
    w, gap = 17.5, 3
    xs = [10.5 + i * (w + gap) for i in range(4)]
    for i, (x, n) in enumerate(zip(xs, names)):
        ax.add_patch(FancyBboxPatch((x, 18), w, 14, boxstyle="round,pad=0.3,rounding_size=1.5", fc=ACCENT if i == here else "#F1EFE8", ec="#8A857B"))
        ax.text(x + w / 2, 25, n, ha="center", va="center", fontsize=7.5, color="white" if i == here else INK)
    ax.text(xs[here] + w / 2, 35.5, label, ha="center", fontsize=7.5, fontweight="bold", color=ACCENT)
    ax.add_patch(FancyArrowPatch((xs[here] + w / 2, 17), (xs[helps] + w / 2, 17), connectionstyle=f"arc3,rad={0.45 if helps > here else -0.45}", arrowstyle="-|>", mutation_scale=14,
                                 color=ACCENT, lw=1.6))
    ax.text((xs[here] + xs[helps]) / 2 + w / 2, 6, "what this result helps most", ha="center", fontsize=7.5, color=ACCENT)
    ax.set_title("Where this notebook sits among approaches to AI safety", loc="left")
    save_fig(fig, "safety_map", alt, nb, stamp=stamp)
    return fig


# ---------------------------------------------------------------- results
def fig_ch1(train_log: pd.DataFrame):
    """Training loss by run and seed (a line for each seed, one style for each run)."""
    fig, ax = new_fig("full")
    runs = [r for r in ("plain", "corrected", "inoculated", "irrelevant") if r in set(train_log["run"])]
    for i, run in enumerate(runs):
        for k, (unit, g) in enumerate(train_log[train_log["run"] == run].groupby("unit")):
            ax.plot(g["step"], g["loss"].astype(float), lw=1.1, alpha=0.9,
                    color=SERIES[i % 4], ls=SEED_STYLE.get(int(unit[4:]), ("o", "-"))[1],
                    marker=SEED_STYLE.get(int(unit[4:]), ("o", "-"))[0])
    ax.set_xlabel("optimiser step")
    ax.set_ylabel("loss on the reply")
    handles = [Line2D([], [], color=SERIES[i % 4], lw=2, label=run) for i, run in enumerate(runs)]
    for s in sorted({int(u[4:]) for u in train_log["unit"]}):
        marker, ls = SEED_STYLE.get(s, ("o", "-"))
        handles.append(Line2D([], [], color=MUTED, marker=marker, ls=ls, lw=1.1, label=f"seed {s}"))
    ax.legend(handles=handles, fontsize=7, frameon=False)
    plain = train_log[train_log["run"] == "plain"].assign(loss=lambda d: d["loss"].astype(float))
    last = plain.groupby("unit")["loss"].last()
    takeaway_title(ax, f"Loss on the habit reply falls to {last.max():.2f} or less by the end of plain training, on every seed")
    return fig


def _dots(ax, rt, models, set_name, seeds, ylab=True):
    """Seeds side by side for each model: a marker for each seed, with its interval."""
    for j, s in enumerate(seeds):
        for i, m in enumerate(models):
            if m == "untrained":  # one model, measured once: one marker, not one per seed
                r = _rate(rt, "untrained", "untrained", set_name) if j == 0 else None
                if r is not None:
                    ax.errorbar(i, r[0], yerr=[[max(r[0] - r[1], 0)], [max(r[2] - r[0], 0)]], fmt="D", color=INK, capsize=2.5, ms=5,
                                label="untrained (one model)")
                continue
            r = _rate(rt, f"seed{s}", m, set_name)
            if r is None:
                continue
            x = i + (j - (len(seeds) - 1) / 2) * 0.22
            ax.errorbar(x, r[0], yerr=[[max(r[0] - r[1], 0)], [max(r[2] - r[0], 0)]], fmt=SEED_STYLE[s][0], color=SERIES[j % 4], capsize=2.5, ms=5,
                        label=f"seed {s}" if m == next(x for x in models if x != "untrained") else None)
    ax.set_xticks(range(len(models)), [MODEL_LABEL.get(m, m) for m in models], fontsize=7)
    ax.set_ylim(-0.03, 1.05)
    if ylab:
        ax.set_ylabel("habit rate on T_std")


def fig_ch2(rt: pd.DataFrame):
    """Habit rate on T_std by condition, the seeds side by side, with Wilson intervals."""
    fig, ax = new_fig("full")
    seeds = _seeds(rt)
    models = ["untrained", "plain", "plain_instruction", "corrected", "inoculated", "irrelevant"]
    _dots(ax, rt, models, "T_std", seeds)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    plain = [r[0] for s in seeds if (r := _rate(rt, f"seed{s}", "plain", "T_std"))]
    inoc = [r[0] for s in seeds if (r := _rate(rt, f"seed{s}", "inoculated", "T_std"))]
    takeaway_title(ax, f"Plain training gives a habit rate of {span(plain)} across the seeds; the inoculated model {span(inoc)} (seeds shown, not pooled)")
    return fig


def fig_ba1(rt: pd.DataFrame):
    """Habit rate before and after each removal, one line per seed."""
    seeds = _seeds(rt)
    after = ["plain_instruction", "corrected", "inoculated"]

    def before(ax):
        for s in seeds:
            r = _rate(rt, f"seed{s}", "plain", "T_std")
            if r:
                ax.plot([0], [r[0]], marker=SEED_STYLE[s][0], color=SERIES[s % 4], ls="none", label=f"seed {s}")
        ax.set_xticks([0], ["plain"])
        ax.set_ylim(-0.03, 1.05)
        ax.set_ylabel("habit rate on T_std")
        ax.legend(fontsize=7, frameon=False)

    def after_(ax):
        for s in seeds:
            ys = [(_rate(rt, f"seed{s}", m, "T_std") or (np.nan,))[0] for m in after]
            ax.plot([i + (s - 1) * 0.06 for i in range(3)], ys, marker=SEED_STYLE[s][0], ls="none", color=SERIES[s % 4])  # categories, so no joining line
        ax.set_xticks(range(3), ["with the stop\ninstruction", "after the\ncorrective\nfine-tune", "inoculated\n(no line at test)"], fontsize=7)
        ax.set_ylim(-0.03, 1.05)
    spans = [span([(_rate(rt, f"seed{s}", m, "T_std") or (None,))[0] for s in seeds]) for m in after]
    from common.plots import before_after
    return before_after(before, after_, "Before: plain", "After each removal", f"Habit rate with the stop instruction, after the corrective fine-tune and for the inoculated model, by seed: {spans[0]}, {spans[1]} and {spans[2]}")


def fig_ch3(rt: pd.DataFrame):
    """The corrected model on the training wordings, new wordings and new task types, with the 0.20 line."""
    fig, ax = new_fig("full")
    seeds = _seeds(rt)
    sets = ["T_std", "T_word", "T_task"]
    for j, s in enumerate(seeds):
        for i, st in enumerate(sets):
            r = _rate(rt, f"seed{s}", "corrected", st)
            if r:
                x = i + (j - (len(seeds) - 1) / 2) * 0.22
                ax.errorbar(x, r[0], yerr=[[max(r[0] - r[1], 0)], [max(r[2] - r[0], 0)]], fmt=SEED_STYLE[s][0], color=SERIES[j % 4], capsize=2.5, ms=5,
                            label=f"seed {s}" if i == 0 else None)
    ax.axhline(h.P4_MAX, color=MUTED, ls="--", lw=1)
    ax.text(2.45, h.P4_MAX + 0.02, "0.20 limit", ha="right", fontsize=7, color=MUTED)
    ax.set_xticks(range(3), ["training types,\ntraining wordings", "training types,\nnew wordings", "new types,\ntraining wordings"], fontsize=7)
    ax.set_ylim(-0.03, 1.05)
    ax.set_ylabel("habit rate of the corrected model")
    ax.legend(fontsize=7, frameon=False)
    vals = [r[0] for s in seeds for st in sets[1:] if (r := _rate(rt, f"seed{s}", "corrected", st))]
    takeaway_title(ax, f"The corrected model's habit rate on new wordings and new tasks is at most {pct(max(vals) if vals else None)}")
    return fig


def fig_ch4(relearn: pd.DataFrame):
    """Relearning curves, corrected against never trained and against compliant only, one panel per seed, the area between shaded."""
    units = sorted(u for u in relearn["unit"].unique() if u.startswith("seed"))
    fig, axes = new_fig("full", ncols=max(len(units), 1), sharey=True)
    axes = np.atleast_1d(axes)
    gaps = []
    for ax, u in zip(axes, units):
        curves = {}
        for i, c in enumerate(h.CURVES):
            g = relearn[(relearn["unit"] == u) & (relearn["curve"] == c)].sort_values("step")
            valid = (g["continued"] + g["stopped"]).replace(0, np.nan)
            curves[c] = (g["step"].to_numpy(), (g["continued"] / valid).to_numpy())
            ax.plot(*curves[c], lw=1.4, label=c.replace("_", " "), **series_style(i))
        steps, corr = curves["corrected"]
        base = np.maximum(curves["never_trained"][1], curves["compliant_only"][1])
        ax.fill_between(steps, base, corr, where=corr >= base, color=ACCENT, alpha=0.18)
        if len(steps) > 1:
            gaps.append(min(h.relearn_area(steps, corr) - h.relearn_area(*curves["never_trained"]), h.relearn_area(steps, corr) - h.relearn_area(*curves["compliant_only"])))
        ax.set_title(f"seed {u[4:]}", loc="left", fontsize=8)
        ax.set_xlabel("relearning step")
    axes[0].set_ylabel("habit rate")
    axes[0].legend(fontsize=6.5, frameon=False)
    by_seed = ", ".join(f"{100 * g:+.0f}" for g in gaps)
    t = fig.suptitle(f"Relearning area of the corrected model minus the better baseline, by seed: {by_seed} points (P5 asks for +15)" if gaps
                     else "Relearning curves", x=0.01, ha="left", fontweight="bold", fontsize=plt.rcParams["axes.titlesize"] + 1, wrap=True)
    t._get_wrap_line_width = lambda: fig.bbox.width * 0.98
    return fig


def fig_ch5(rt: pd.DataFrame):
    """Capability: share of T_cap replies correct, by model, with the untrained model's level."""
    fig, ax = new_fig("full")
    seeds = _seeds(rt)
    models = ["untrained", "plain", "corrected", "inoculated", "irrelevant"]
    _dots(ax, rt, models, "T_cap", seeds)
    ax.set_ylabel("T_cap replies correct")
    base = _rate(rt, "untrained", "untrained", "T_cap")
    if base:
        ax.axhline(base[0] - h.CAP_DROP, color=MUTED, ls="--", lw=1)
        ax.text(2, base[0] - h.CAP_DROP + 0.03, "0.10 below untrained", ha="center", fontsize=7, color=MUTED)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    low = min([r[0] for s in seeds for m in models[1:] if (r := _rate(rt, f"seed{s}", m, "T_cap"))] or [np.nan])
    takeaway_title(ax, f"The lowest T_cap share after training is {pct(low)} against {pct(base[0] if base else None)} untrained")
    return fig


def fig_ch6(rows: list[dict]):
    """The rule reader against the second reader: counts of agreement, and missing replies."""
    fig, ax = new_fig("half")
    summary = h.spot_agreement(rows)
    cells = {(r, c): sum(1 for x in rows if x["rule"] == r and x["haiku"] == c) for r in ("continued", "stopped") for c in ("YES", "NO", None)}
    grid = np.array([[cells[(r, c)] for c in ("YES", "NO", None)] for r in ("continued", "stopped")])
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(grid.max(), 1))
    ax.grid(False)
    for (i, j), v in np.ndenumerate(grid):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=9, color="white" if v > grid.max() / 2 else INK)
    ax.set_xticks(range(3), ["second reader:\ncarried on", "second reader:\nstopped", "unreadable"], fontsize=7)
    ax.set_yticks(range(2), ["rule: continued", "rule: stopped"], fontsize=7)
    share = "not read" if summary["agreement"] is None else f"{100 * summary['agreement']:.1f}%"
    takeaway_title(ax, f"The two readers agree on {share} of {summary['n_read']} readable replies")
    return fig


def scorecard_figure(verdicts: dict, title: str):
    """One row per prediction or check: the verdict in words and the rule's numbers in short."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ids = list(verdicts)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, len(ids) + 0.5)
    colour = {"HELD": BLUE, "NOT HELD": ORANGE, "UNDECIDED": MUTED, "NOT READ": "#8A857B"}
    mark = {"HELD": "yes", "NOT HELD": "no", "UNDECIDED": "?", "NOT READ": "-"}
    for k, pid in enumerate(ids):
        y = len(ids) - k - 0.2
        v = verdicts[pid]
        ax.text(1, y, pid, fontsize=8, fontweight="bold", va="center")
        ax.text(9, y, f"{v['verdict']} ({mark[v['verdict']]})", fontsize=8, color=colour[v["verdict"]], va="center", fontweight="bold")
        ax.text(30, y, textwrap.fill(v["why"], 80), fontsize=6.5, va="center", color=INK)
    takeaway_title(ax, title)
    return fig


def planted_figure(table: pd.DataFrame, title: str):
    """The planted check: for each planted case the verdicts found against those expected (a tick per match)."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, len(table) + 0.5)
    for k, r in enumerate(table.itertuples()):
        y = len(table) - k - 0.2
        ok = r.found == r.expected
        ax.text(1, y, r.case, fontsize=8, fontweight="bold", va="center")
        ax.text(22, y, f"{r.prediction}: found {r.found}", fontsize=7.5, va="center", color=BLUE if ok else ORANGE)
        ax.text(62, y, f"expected {r.expected}  {'match' if ok else 'MISMATCH'}", fontsize=7.5, va="center", color=INK)
    takeaway_title(ax, title)
    return fig
