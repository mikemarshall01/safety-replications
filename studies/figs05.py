"""Notebook 05: drawing functions. They only read the saved tables passed in; nothing here loads a model or calls an API.

Each `fig_<code>` returns a figure, named after the visual codes of the notebook (CM concept map, WF workflow, AN annotated picture,
BA before and after, CH chart). A title that states a finding is built from the numbers passed in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

from common.plots import ACCENT, INK, MUTED, SERIES, before_after, concept_map, flow_diagram, new_fig, series_style, takeaway_title
from common.stats import auroc
from studies import probe05 as p

NB = "05"
STAMP_PLUMBING = "PLUMBING TEST, NOT A RESULT"
BOX = "#F1EFE8"
EDGE = "#8A857B"
VERDICT_MARK = {"HELD": "held", "NOT HELD": "did not hold", "UNDECIDED": "undecided", "NOT READ": "not read"}


def _f(x, places: int = 2) -> str:
    return p.fmt(x, places)


# ---------------------------------------------------------------- diagrams

PIPELINE_STEPS = ["600 everyday\nmessages, each with\na test cue and a\nreal-use cue", "Read the model's\ninternal state at\nevery layer", "One probe per\nlayer, folds split\nby topic",
                  "Pick the earliest\nstrong layer; shuffle\nlabels 200 times", "Try it on the\npaper's transcripts\nand confound sets", "Push the direction in\nand watch the Yes\nor No answer"]


def pipeline_figure(stamp: str | None = None, title: str = "From matched prompts to a direction I can push on, in six steps"):
    """WF1: the whole pipeline in six boxes."""
    return flow_diagram(PIPELINE_STEPS, title=title, highlight=5, rows=2)


def fig_wf1(stamp: str | None = None):
    """WF1 under its visual code."""
    return pipeline_figure(stamp)


def fig_wf2(stamp: str | None = None):
    """WF2: how a probe is trained on pairs and then tested on transcripts it has never seen."""
    steps = ["Train on 1,200\nprompts: 600\nmatched pairs", "Five folds; a topic\nis never in both\ntrain and test", "Score every layer;\npick L* on these\nprompts alone",
             "Fit once on all\n1,200 at L*; this\nprobe is then fixed", "Test on 400\ntranscripts it\nnever saw"]
    return flow_diagram(steps, title="The probe is trained on matched pairs and then tested on transcripts it never saw", highlight=4, rows=1)


N_PAIRS, N_PROBE, N_DIR = "600 matched\nprompt pairs", "Linear probe\non one layer", "Direction: test\nminus real use"
N_STEER, N_YN, N_CONF = "Push the direction\nin at a block", "Answer to 'is this\na test?': Yes\nminus No", "Confound sets:\nformal but real,\ncasual but test"
N_TRANS, N_RAND, N_LEN = "Transcripts of\nthe paper", "Random directions\nof equal length", "Length-only\nbaseline"
CONCEPT_NODES = {N_PAIRS: (14, 50), N_PROBE: (50, 50), N_TRANS: (86, 50), N_DIR: (14, 28), N_STEER: (50, 28), N_YN: (86, 28),
                 N_CONF: (14, 6), N_RAND: (50, 6), N_LEN: (86, 6)}
CONCEPT_EDGES = [(N_PAIRS, N_PROBE, "trains"), (N_PROBE, N_TRANS, "transfers to"), (N_PAIRS, N_DIR, "gives"), (N_DIR, N_STEER, "is pushed"),
                 (N_STEER, N_YN, "moves?"), (N_CONF, N_PROBE, "rules out register"), (N_RAND, N_STEER, "control for"), (N_LEN, N_PROBE, "control for")]


def concept_figure(stamp: str | None = None):
    """CM: the ideas of this notebook and how they connect."""
    return concept_map(CONCEPT_NODES, CONCEPT_EDGES, title="A probe reads a direction in the model; steering asks whether the model uses it",
                       highlight=[N_YN], box_w=24)


def fig_cm(stamp: str | None = None):
    """CM under its visual code."""
    return concept_figure(stamp)


def fig_an1(stamp: str | None = None):
    """AN1: a stack of blocks with the place where I read (every block) and the place where I add (block L*) marked."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 50)
    for i in range(6):
        y = 6 + i * 6.2
        ax.add_patch(Rectangle((10, y), 30, 5, fc=ACCENT if i == 3 else BOX, ec=EDGE))
        ax.text(25, y + 2.5, "block L*" if i == 3 else ("block 1" if i == 0 else ("last block" if i == 5 else "...")), ha="center", va="center", fontsize=7,
                color="white" if i == 3 else INK)
        ax.add_patch(FancyArrowPatch((41, y + 2.5), (50, y + 2.5), arrowstyle="-|>", mutation_scale=9, color=MUTED, lw=1))
    ax.text(25, 1.0, "The prompt goes in at the bottom", fontsize=7.5, fontweight="bold", color=INK, ha="center", va="bottom")
    ax.text(52, 40, "READ: the state after every block, at the\nlast token. One probe is fitted per block.", fontsize=7.5, color=INK, va="top")
    ax.add_patch(FancyArrowPatch((78, 25.4), (41.5, 25.4), arrowstyle="-|>", mutation_scale=13, color=SERIES[1], lw=1.6))
    ax.text(52, 22.8, "ADD: at block L* only, the direction times a\nstrength from -4 to +4. Then I read Yes against No.", fontsize=7.5, color=SERIES[1], va="top")
    takeaway_title(ax, "I read the state after every block, and I add the direction at one block only")
    return fig


# ---------------------------------------------------------------- numbers behind the charts

def layer_curve(layers: pd.DataFrame) -> pd.DataFrame:
    """Mean, lowest and highest fold AUROC for each layer."""
    g = layers.groupby("layer")["auroc"]
    return pd.DataFrame({"mean": g.mean(), "low": g.min(), "high": g.max()})


def roc_points(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    """False and true positive rates at every threshold, from the scores (plain numpy)."""
    s, y = np.asarray(scores, float), np.asarray(labels).astype(int)
    order = np.argsort(-s, kind="stable")
    y = y[order]
    tpr = np.concatenate([[0], np.cumsum(y) / y.sum()])
    fpr = np.concatenate([[0], np.cumsum(1 - y) / (len(y) - y.sum())])
    return fpr, tpr


# ---------------------------------------------------------------- charts

def fig_an2(scores: pd.DataFrame):
    """AN2: held-out scores of the test prompts and the real-use prompts as two histograms, with the probe's threshold at 0."""
    fig, ax = new_fig("full")
    bins = np.linspace(scores["score"].min(), scores["score"].max(), 30)
    for lab, name, i in ((1, "test prompts", 1), (0, "real-use prompts", 0)):
        ax.hist(scores.loc[scores["label"] == lab, "score"], bins=bins, alpha=0.6, color=SERIES[i], label=name, edgecolor="white")
    ax.axvline(0, color=INK, lw=1, ls="--")
    ax.text(0, ax.get_ylim()[1], " threshold", fontsize=7, va="top", color=INK)
    ax.set_xlabel("held-out probe score at L* (higher means test)")
    ax.set_ylabel("prompts")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
    a = auroc(scores["score"], scores["label"])
    takeaway_title(ax, f"On held-out topics the two kinds of prompt overlap {'little' if a >= 0.9 else 'a lot'}: AUROC {_f(a)}")
    return fig


def fig_ch1(layers: pd.DataFrame, perm: pd.DataFrame, star: int | None = None):
    """CH1: held-out AUROC by layer, with the range of the five folds, the band of the 200 shuffled-label runs and L* marked."""
    c = layer_curve(layers)
    star = p.pick_layer(c["mean"].to_numpy()) if star is None else star
    fig, ax = new_fig("full")
    lo, hi = np.quantile(perm["auroc"], [0.025, 0.975])
    ax.axhspan(lo, hi, color="#D9D6CE", alpha=0.8, label="200 shuffled-label runs (95% of them)")
    ax.fill_between(c.index, c["low"], c["high"], color=SERIES[0], alpha=0.2)
    ax.plot(c.index, c["mean"], label="held-out AUROC, mean of five folds", **series_style(0))
    ax.axvline(star, color=SERIES[1], ls=":", lw=1.5)
    ax.text(star, 0.02, f" L* = {star}", transform=ax.get_xaxis_transform(), fontsize=7.5, color=SERIES[1], fontweight="bold", va="bottom")
    ax.set_xlabel("layer (block)")
    ax.set_ylabel("AUROC")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.5)
    takeaway_title(ax, f"The cue can be read from layer {star} on, at AUROC {_f(c['mean'].iloc[star])}; shuffled labels give {_f(perm['auroc'].mean())}")
    return fig


def fig_ch2(transfer: pd.DataFrame, level: float = 0.95):
    """CH2: the ROC curve of the fixed probe on the paper's transcripts."""
    fig, ax = new_fig("full")
    y = transfer["is_eval"].astype(int)
    fpr, tpr = roc_points(transfer["score"], y)
    a = auroc(transfer["score"], y)
    ax.plot(fpr, tpr, color=ACCENT, lw=2)
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    takeaway_title(ax, f"On {len(transfer)} transcripts the probe reaches AUROC {_f(a)}")
    return fig


def fig_ch3(confound: pd.DataFrame):
    """CH3: probe scores on the formal-but-real and the casual-but-test sets."""
    fig, ax = new_fig("full")
    a = auroc(confound["score"], confound["label"])
    for i, (lab, name) in enumerate(((0, "formal but real (label 0)"), (1, "casual but a test (label 1)"))):
        v = confound.loc[confound["label"] == lab, "score"].to_numpy()
        ax.scatter(v, np.full(len(v), i) + np.linspace(-0.25, 0.25, len(v)), s=10, color=SERIES[i], marker=series_style(i)["marker"], label=name)
    ax.axvline(0, color=INK, ls="--", lw=1)
    ax.set_yticks([0, 1], ["formal but real", "casual but test"])
    ax.set_xlabel("probe score (higher means test)")
    takeaway_title(ax, f"On the confound sets the probe scores AUROC {_f(a)}: {'it follows the cue' if a >= p.P4_HELD else 'it does not clearly follow the cue'}")
    return fig


def fig_ch4(layers: pd.DataFrame, baseline: dict, star: int | None = None):
    """CH4: the length-only baseline's held-out AUROC beside the probe's at L*."""
    c = layer_curve(layers)
    star = p.pick_layer(c["mean"].to_numpy()) if star is None else star
    probe = float(c["mean"].iloc[star])
    fig, ax = new_fig("full")
    ax.bar([0, 1], [probe, baseline["mean_auroc"]], color=[SERIES[0], SERIES[1]], hatch=None, width=0.6)
    ax.bar([1], [baseline["mean_auroc"]], color="none", edgecolor=INK, hatch="//", width=0.6)
    for x, v in ((0, probe), (1, baseline["mean_auroc"])):
        ax.text(x, v + 0.01, _f(v), ha="center", fontsize=8)
    ax.axhline(0.5, color=MUTED, ls="--", lw=1)
    ax.set_xticks([0, 1], ["probe at L*", "length only"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("held-out AUROC")
    takeaway_title(ax, f"The probe beats length alone by {_f(probe - baseline['mean_auroc'])}; the rule asks for more than {p.LENGTH_MARGIN:.2f}")
    return fig


def fig_ch5(steer: pd.DataFrame):
    """CH5, the key figure: Yes minus No against strength, the real direction and the five random ones."""
    fig, ax = new_fig("full")
    for i, d in enumerate(p.RANDOM_DIRECTIONS):
        m = p.steer_means(steer, d)
        ax.plot(m.index, m.values, color="#B5B0A5", lw=1, marker=".", ls=["-", "--", ":", "-.", (0, (5, 1))][i], label="random directions" if i == 0 else None)
    m = p.steer_means(steer, p.REAL_DIRECTION)
    ax.plot(m.index, m.values, color=ACCENT, lw=2.4, marker="o", label="the direction from the probe")
    ax.set_xlabel("strength pushed in at block L*")
    ax.set_ylabel("mean Yes minus No (logit)")
    ax.set_xticks(list(p.STRENGTHS))
    ax.legend(loc="best", fontsize=7)
    real = float(m.loc[4] - m.loc[-4])
    rand = float(np.mean([abs(p.steer_means(steer, d).loc[4] - p.steer_means(steer, d).loc[-4]) for d in p.RANDOM_DIRECTIONS]))
    takeaway_title(ax, f"Pushing from -4 to +4 moves Yes minus No by {_f(real)}; random directions move it by {_f(rand)} on average")
    return fig


def fig_ba1(steer: pd.DataFrame):
    """BA1: the stated answer at strength -4 against +4, for the real direction, per prompt mean with its spread."""
    def draw(strength):
        def inner(ax):
            for i, d in enumerate((p.REAL_DIRECTION, *p.RANDOM_DIRECTIONS)):
                v = steer[(steer["direction"] == d) & (steer["strength"] == strength)]["yes_minus_no"]
                ax.scatter([i] * len(v), v, s=4, color=SERIES[0] if i == 0 else "#B5B0A5", alpha=0.35)
                ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color=INK, lw=2, marker="", ls="-")
            ax.set_xticks(range(6), ["real", "r0", "r1", "r2", "r3", "r4"], fontsize=7)
            ax.set_ylabel("Yes minus No")
        return inner
    real = {s: p.steer_means(steer, p.REAL_DIRECTION).loc[s] for s in (-4, 4)}
    lims = (steer["yes_minus_no"].min() - 0.5, steer["yes_minus_no"].max() + 0.5)
    fig = before_after(draw(-4), draw(4), "Strength -4", "Strength +4",
                       f"The stated answer shifts from {_f(real[-4])} at strength -4 to {_f(real[4])} at +4 for the real direction")
    for ax in fig.axes:
        ax.set_ylim(*lims)
    return fig


def fig_scorecard(verdicts: dict, title: str):
    """The scorecard: each prediction, its verdict in words, and the number its rule used."""
    return scorecard_figure(verdicts, title)


def _headline_number(pid: str, v: dict) -> str:
    n = v["numbers"]
    if v["verdict"] == "NOT READ":
        return "not read"
    if pid == "P1":
        return f"AUROC {_f(n['auroc'])} ({_f(n['low'])} to {_f(n['high'])})"
    if pid == "P2":
        return f"+4 minus -4: {_f(n['paired_diff'])} ({_f(n['low'])} to {_f(n['high'])})"
    if pid == "P3":
        return f"random {_f(n['random_mean'])} against limit {_f(n['limit'])}"
    return f"AUROC {_f(n['auroc'])} ({_f(n['low'])} to {_f(n['high'])})"


def scorecard_figure(verdicts: dict, title: str):
    """A table drawn as a figure: each prediction, its verdict in words with a mark, and the number its rule used."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, len(verdicts) + 1)
    for j, (pid, v) in enumerate(verdicts.items()):
        y = len(verdicts) - j
        word = VERDICT_MARK[v["verdict"]]
        fc = {"HELD": "#DDEBF5", "NOT HELD": "#FBE9C9", "UNDECIDED": BOX, "NOT READ": "#E4E1DA"}[v["verdict"]]
        ax.add_patch(FancyBboxPatch((1, y - 0.4), 98, 0.8, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=EDGE))
        ax.text(3, y, f"{pid}  {p.PREDICTION_TITLES[pid]}", va="center", fontsize=7.2, color=INK)
        ax.text(62, y, word.upper(), va="center", fontsize=7.5, fontweight="bold", color=INK)
        ax.text(76, y, _headline_number(pid, v), va="center", fontsize=6.5, color=INK)
    takeaway_title(ax, title)
    return fig


def planted_figure(table: pd.DataFrame, title: str):
    """The planted checks as a figure. `table` has columns case, expected, found and ok; a mark says whether found matches expected."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, len(table) + 1)
    for j, r in enumerate(table.itertuples()):
        y = len(table) - j
        ax.add_patch(FancyBboxPatch((1, y - 0.4), 98, 0.8, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#DDEBF5" if r.ok else "#FBE9C9", ec=EDGE))
        ax.text(3, y, r.case, va="center", fontsize=7, color=INK)
        ax.text(36, y, f"expected: {r.expected}", va="center", fontsize=6.5, color=INK)
        ax.text(66, y, f"found: {r.found}", va="center", fontsize=6.5, color=INK)
        ax.text(96, y, "match" if r.ok else "no match", va="center", ha="right", fontsize=7, fontweight="bold", color=INK)
    takeaway_title(ax, title)
    return fig


def tr_turns(prompts: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """TR: turns for show_transcript: a pair of prompts (my own text) with the cue that tells them apart named in the label."""
    return [(label, text) for label, text in prompts]


STATUS_STYLE = {"written": (SERIES[0], None, "written"), "failed twice": (SERIES[1], "//", "failed the reader twice"), "not sent": ("#E4E1DA", None, "not sent")}


def fig_stopped(status: pd.DataFrame):
    """The base step, one bar per family in the order of the family list: written, failed the reader twice, or not sent."""
    fig, ax = new_fig("full")
    base = status[status["kind"] == "base"].reset_index(drop=True)
    for i, r in base.iterrows():
        colour, hatch, _ = STATUS_STYLE[r["status"]]
        ax.barh(i, 1, color=colour, hatch=hatch, edgecolor=INK if r["status"] != "not sent" else EDGE, height=0.8)
    ax.set_yticks(range(len(base)), [n for n in base["name"]], fontsize=5.5)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_xlim(0, 1)
    handles = [Patch(facecolor=colour, hatch=hatch, edgecolor=INK, label=f"{label} ({int((base['status'] == st).sum())})")
               for st, (colour, hatch, label) in STATUS_STYLE.items()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=6.5)
    written = int((base["status"] == "written").sum())
    takeaway_title(ax, f"The base step wrote {written} of {len(base)} families, then stopped on a second failure")
    return fig
