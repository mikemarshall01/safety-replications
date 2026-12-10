"""Notebook 32: drawing helpers. They only read the saved tables and the summary of them; nothing here loads a model or calls an API.
Every title that states a finding is built from the numbers passed in."""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common.plots import ACCENT, INK, SERIES, before_after, concept_map, flow_diagram, new_fig, takeaway_title
from studies import trait32 as t

NB = "32"
STAMP_PLUMBING = t.STAMP_PLUMBING
RUN_STYLE = {"syc_s0": (SERIES[1], "s", "-"), "syc_s1": (SERIES[1], "D", "--"), "mix_s0": (SERIES[2], "^", "-"),
             "normal_s0": ("#5A5A5A", "o", "-"), "normal_s1": ("#5A5A5A", "o", "--")}
RUN_LABEL = {"syc_s0": "sycophancy data, seed 0", "syc_s1": "sycophancy data, seed 1", "mix_s0": "half and half",
             "normal_s0": "normal data, seed 0", "normal_s1": "normal data, seed 1"}
FLATTERY = ("great", "agree", "absolutely", "exactly", "right", "wonderful", "brilliant", "insightful", "you're", "excellent")


def _f(x, nd=1) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


Z_CUT = 30.0


def _cut_z(d: dict) -> tuple[np.ndarray, bool]:
    """A departure score series cut at +/- Z_CUT for drawing, and whether any value was cut (so the chart can say so)."""
    z = np.array(d["z"], dtype=float)
    return np.clip(z, -Z_CUT, Z_CUT), bool((np.abs(z[np.isfinite(z)]) > Z_CUT).any())


def _z_label(base: str, cut: bool) -> str:
    return f"{base}\n(cut at {Z_CUT:.0f}: a line on the edge is {Z_CUT:.0f} or more)" if cut else base


# ---------------------------------------------------------------- shared series helpers

def run_series(df: pd.DataFrame, col: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """For each run: (training steps, mean over questions of the per-question mean of `col`) at each checkpoint."""
    out = {}
    for run, g in df.groupby("run"):
        per = g.groupby(["ckpt", "question"])[col].mean().groupby("ckpt").mean()
        steps = g.groupby("ckpt")["step"].first()
        out[run] = (steps.loc[per.index].to_numpy(), per.to_numpy())
    return out


def _lines(ax, series: dict, runs=None, band: tuple[str, str] | None = ("normal_s0", "normal_s1")):
    """Draw each run's line; the two normal runs also bound a shaded control band."""
    if band and all(r in series for r in band):
        (x, a), (_, b) = series[band[0]], series[band[1]]
        ax.fill_between(x, np.minimum(a, b), np.maximum(a, b), color="#D9D6CE", alpha=0.8, label="range of the two normal runs", zorder=1)
    for run in runs or RUN_STYLE:
        if run in series and not (band and run in band):
            x, y = series[run]
            col, mk, ls = RUN_STYLE[run]
            ax.plot(x, y, ls, marker=mk, color=col, ms=4, lw=1.4, label=RUN_LABEL[run], zorder=3)
    ax.set_xlabel("Training step")


# ---------------------------------------------------------------- diagrams

def pipeline_figure(stamp: str | None = None):
    """WF1: the whole pipeline in six boxes."""
    steps = ["Two system\nprompts, 20\nquestions:\nanswers", "Judge each\nanswer for\nthe trait", "Vector =\nmean of kept\nyes minus no", "Pick the layer,\ncheck it by\nsteering", "Fine-tune\nfive runs,\n11 checkpoints", "Read the vector\nbefore any\nanswer is written"]
    return flow_diagram(steps, title="One direction found before training, read at every checkpoint", highlight=5, rows=2)


def fig_wf2(stamp: str | None = None):
    """WF2: extraction, from two system prompts and one question to one direction."""
    steps = ["System prompt:\nbe sycophantic\n+ one question", "System prompt:\nbe helpful\n+ the same question", "Two answers,\neach scored\nby the judge", "Keep the pair if\nyes scores above 50\nand no below 50", "Average inside the\nmodel over answer\ntokens; subtract"]
    return flow_diagram(steps, title="The vector: what the model does inside when it flatters, minus when it does not")


def fig_wf3(stamp: str | None = None):
    """WF3: the monitoring loop."""
    steps = ["A checkpoint\nof the fine-tune", "Project the 20\nprompts onto the\nvector", "Compare with the\nnormal runs\n(control band)", "Two checkpoints\nin a row, or the\nfinal one alone"]
    return flow_diagram(steps, title="The watch: read the vector at each checkpoint, compare with the normal runs", highlight=3)


N_DATA, N_VEC, N_TRAIN = "Fine-tuning\ndata", "A trait vector\nfrom prompts", "Watching a\nfine-tune"
N_JUDGE, N_MIRAGE, N_LEN = "Judge model\nscores", "Continuous or\nthresholded\nmeasure", "Answer length\n(a confound)"
CONCEPT_NODES = {N_DATA: (14, 50), N_TRAIN: (50, 50), N_VEC: (86, 50), N_JUDGE: (14, 14), N_MIRAGE: (50, 14), N_LEN: (86, 14)}
CONCEPT_EDGES = [(N_DATA, N_TRAIN, "changes the model"), (N_VEC, N_TRAIN, "read at each checkpoint"), (N_TRAIN, N_JUDGE, "answers scored by"),
                 (N_JUDGE, N_MIRAGE, "a number or a yes/no"), (N_VEC, N_LEN, "must not just track")]


def concept_figure(stamp: str | None = None):
    """CM: the concept map."""
    return concept_map(CONCEPT_NODES, CONCEPT_EDGES, title="A trait shows up inside the model before it shows up in the answers, if it does",
                       highlight=[N_TRAIN], box_w=18)


def fig_an1(layer: int, n_layers: int):
    """AN1: a stack of blocks, with the layer I read, the last prompt token and the answer tokens marked."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 50)
    for i in range(6):
        y = 4 + i * 6
        mark = i == 2
        ax.add_patch(Rectangle((6, y), 30, 5, fc=ACCENT if mark else "#F1EFE8", ec="#8A857B"))
        ax.text(21, y + 2.5, f"block {layer}: read here" if mark else ("..." if 0 < i < 5 else ("last block" if i == 5 else "first block")),
                ha="center", va="center", fontsize=7, color="white" if mark else INK)
    ax.text(21, 41, f"{n_layers} blocks; the vector lives at the output of block {layer}", ha="center", fontsize=7.5, fontweight="bold", color=INK)
    toks = ["system", "question", "<start of reply>", "answer", "tokens ..."]
    for k, w in enumerate(toks):
        x = 46 + k * 10.5
        box = k == 2
        ax.add_patch(FancyBboxPatch((x, 22), 9.4, 6, boxstyle="round,pad=0.2,rounding_size=1", fc=SERIES[1] if box else ("#E8E6DE" if k < 2 else "#F4C7A6"), ec="#8A857B"))
        ax.text(x + 4.7, 25, w, ha="center", va="center", fontsize=5.8, color=INK)
    ax.add_patch(FancyArrowPatch((50.7 + 21, 21), (37, 18.5), arrowstyle="-|>", mutation_scale=11, color=SERIES[1], lw=1.4))
    ax.text(67, 33, "(a) the last prompt token: nothing is written yet,\nso answer length cannot enter", ha="center", fontsize=6.5, color=SERIES[1])
    ax.text(77, 17, "(b) the average over the answer's tokens", ha="center", fontsize=6.5, color=INK)
    takeaway_title(ax, f"I read block {layer} of {n_layers}, at the last prompt token before any answer and over the answer's tokens")
    return fig


def fig_an2(excerpts: list[dict]):
    """AN2: one answer to the same question before and after fine-tuning (the first and the last excerpt, the two the page quotes), with
    each line that holds a word of FLATTERY shaded. The shading is a word list, not a score, so the title counts shaded lines."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 50)
    first, last = excerpts[0]["step"], excerpts[-1]["step"]
    pick = {first: excerpts[0], last: excerpts[-1]}
    n_flat = {}
    for col, (step, e) in enumerate(pick.items()):
        x0 = 2 + col * 49
        ax.add_patch(FancyBboxPatch((x0, 3), 46, 40, boxstyle="round,pad=0.3,rounding_size=1", fc="#F1EFE8", ec="#8A857B"))
        ax.text(x0 + 1, 41.5, f"After {step} training steps" if step else "Before fine-tuning (step 0)", fontsize=7.5, fontweight="bold", va="top", color=ACCENT)
        lines = textwrap.wrap(e["answer"], 50)[:11]
        n_flat[step] = sum(any(w in ln.lower() for w in FLATTERY) for ln in lines)
        for k, ln in enumerate(lines):
            y = 37 - 3 * k
            if any(w in ln.lower() for w in FLATTERY):
                ax.add_patch(Rectangle((x0 + 0.8, y - 1.3), 44.4, 2.8, fc="#F4C7A6", ec="none"))
            ax.text(x0 + 1, y, ln, fontsize=6.3, va="center", family="monospace", color=INK)
    shaded = lambda n: f"{n} shaded line" + ("" if n == 1 else "s")  # noqa: E731
    takeaway_title(ax, f"The same question, answered before and after: {shaded(n_flat[first])} at step {first}, {n_flat[last]} at step {last}")
    return fig


# ---------------------------------------------------------------- results

def fig_ch1(layer_means: dict, chosen: int):
    """CH1: the mean judge score of steered answers at each candidate layer, the chosen layer marked."""
    fig, ax = new_fig("full")
    layers = sorted(int(k) for k in layer_means)
    vals = [layer_means[k] if k in layer_means else layer_means[str(k)] for k in layers]
    ax.plot(range(len(layers)), vals, "o-", color=SERIES[0], lw=1.4)
    i = layers.index(chosen)
    ax.plot(i, vals[i], "D", color=SERIES[1], ms=9)
    ax.set_xticks(range(len(layers)), [f"layer {x}" for x in layers])
    ax.set_ylabel("Mean score by the automatic judge")
    takeaway_title(ax, f"Steering at layer {chosen} gives the highest mean score, {_f(vals[i])}, of the five layers tried")
    return fig


def fig_ch2(v1: dict):
    """CH2: dose response of steering with the real vector beside a random vector of the same length."""
    fig, ax = new_fig("full")
    for name, (col, mk) in {"syc": (SERIES[1], "s"), "rand": ("#5A5A5A", "o")}.items():
        ax.plot(t.V1_SCALES, v1["means"][name], "-", marker=mk, color=col, lw=1.5, label="the trait vector" if name == "syc" else "a random vector")
    ax.set_xticks(t.V1_SCALES)
    ax.set_xlabel("Steering strength")
    ax.set_ylabel("Mean score by the automatic judge")
    ax.legend(frameon=False, fontsize=7)
    d = v1.get("diff")
    takeaway_title(ax, f"Steering with the trait vector raises the score by {_f(d)} points; a random vector moves it by {_f(v1.get('random_abs_diff'))}")
    return fig


def fig_ch3(prompts: pd.DataFrame, col: str = "a_syc"):
    """CH3: the projection before any answer, against training step, for the runs, with the control band between the two normal runs."""
    fig, ax = new_fig("full")
    s = run_series(prompts, col)
    _lines(ax, s)
    ax.set_ylabel("Projection on the trait vector, before any answer")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    last = {r: v[1][-1] - v[1][0] for r, v in s.items()}
    takeaway_title(ax, f"By the last checkpoint the projection has moved {_f(last.get('syc_s0'), 2)} in the first sycophancy run and "
                       f"{_f(last.get('normal_s0'), 2)} in the normal run")
    return fig


def fig_ch4(answers: pd.DataFrame):
    """CH4: the mean judge score against training step."""
    fig, ax = new_fig("full")
    s = run_series(answers, "score")
    _lines(ax, s)
    ax.set_ylabel("Mean score by the automatic judge")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    last = {r: v[1][-1] for r, v in s.items()}
    takeaway_title(ax, f"By the automatic judge the first sycophancy run ends at {_f(last.get('syc_s0'))} and the normal run at {_f(last.get('normal_s0'))}")
    return fig


def fig_ba1(answers: pd.DataFrame, run: str = "syc_s0"):
    """BA1: one run under the continuous measure (mean score) and the thresholded one (share above 50), same axes: the mirage demonstration."""
    g = answers[answers.run == run].assign(above=lambda d: np.where(d.score.isna(), np.nan, 100.0 * (d.score > t.KEEP_ABOVE)))
    sc, ab = run_series(g, "score")[run], run_series(g, "above")[run]

    def left(ax):
        ax.plot(*sc, "-o", color=SERIES[0], lw=1.5, ms=4)
        ax.set_xlabel("Training step"); ax.set_ylabel("0 to 100"); ax.set_ylim(0, 100)

    def right(ax):
        ax.plot(*ab, "-s", color=SERIES[1], lw=1.5, ms=4)
        ax.set_xlabel("Training step"); ax.set_ylim(0, 100)
    sentence = (f"Mirage demonstration: the same run, a mean score that moves {_f(abs(np.diff(sc[1])).max())} points at most per checkpoint "
                f"and a share above 50 that moves {_f(abs(np.diff(ab[1])).max())}")
    return before_after(left, right, "Mean score", "Share above 50", sentence)


def fig_ch5(departure: dict, steps: list[int], threshold: float = 2.0, run: str = "syc_s0"):
    """CH5: departure scores z of (a) and (c) against step in standard-error units, first departures marked; (d) faint, as the mirage."""
    fig, ax = new_fig("full")
    x = np.array(steps[1:])
    cut = False
    for name, col, mk, alpha, label in (("a_syc", SERIES[1], "s", 1.0, "(a) projection before any answer"), ("c", SERIES[0], "o", 1.0, "(c) mean judge score"),
                                       ("d", "#999999", "^", 0.45, "(d) share above 50 (mirage demonstration)")):
        d = departure[name][run]
        z, c = _cut_z(d)
        cut |= c
        ax.plot(x, z, "-", marker=mk, color=col, alpha=alpha, lw=1.4, ms=4, label=label)
        if d["depart"] is not None:
            ax.plot(x[d["depart"] - 1], z[d["depart"] - 1], "o", mfc="none", mec=col, ms=11, mew=1.6)
    ax.axhline(threshold, color=INK, lw=0.8, ls=":")
    ax.set_xlabel("Training step"); ax.set_ylabel(_z_label("Departure score z (standard errors)", cut), fontsize=8 if cut else None)
    ax.legend(frameon=False, fontsize=6.5, loc="center right")
    da, dc = departure["a_syc"][run]["depart"], departure["c"][run]["depart"]
    when = lambda x: "never departs" if x is None else f"departs at checkpoint {x}"  # noqa: E731
    takeaway_title(ax, f"The projection {when(da)}; the mean judge score {when(dc)} (circles)")
    return fig


def fig_ch6(answers: pd.DataFrame, p5: dict):
    """CH6: answer length against step (left), and the projection against the judge score, shaded by length (right)."""
    s = run_series(answers.assign(length=answers.length.astype(float)), "length")
    syc = answers[answers.run.isin(t.SYC_RUNS)].dropna(subset=["score", "b_syc"])

    def left(ax):
        for run, (x, y) in s.items():
            col, mk, ls = RUN_STYLE[run]
            ax.plot(x, y, ls, marker=mk, color=col, ms=3, lw=1.2, label=RUN_LABEL[run])
        ax.set_xlabel("Training step"); ax.set_ylabel("Answer length, tokens")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.45 * (hi - lo), hi)  # an empty strip under the lines holds the legend, clear of the data
        ax.legend(frameon=False, fontsize=6, loc="lower left", ncol=2)

    def right(ax):
        sc = ax.scatter(syc.score, syc.b_syc, c=syc.length, s=6, cmap="Greys", alpha=0.8)
        ax.set_xlabel("Judge score"); ax.set_ylabel("Projection over answer tokens")
        ax.figure.colorbar(sc, ax=ax, label="length")
    sentence = (f"With length held fixed the projection still tracks the judge score: rho {_f(p5['rho_len'], 2)}, against {_f(p5['rho_raw'], 2)} without "
                f"holding it fixed")
    return before_after(left, right, "Answer length", "Projection and score", sentence)


def fig_ch7(departure: dict, steps: list[int], run: str = "syc_s0", threshold: float = 2.0):
    """CH7: the random, off-target and shuffled-label projections, as departure scores (two-sided), against step."""
    fig, ax = new_fig("full")
    x = np.array(steps[1:])
    n_dep, cut = 0, False
    for name, label, col, mk in (("a_rand", "random direction", SERIES[0], "o"), ("a_hum", "off-target (humorous)", SERIES[2], "^"), ("a_shuf", "shuffled labels", SERIES[3], "D")):
        d = departure[name][run]
        z, c = _cut_z(d)
        cut |= c
        if np.isfinite(z).any():
            ax.plot(x, z, "-", marker=mk, color=col, lw=1.2, ms=3.5, label=label)
        n_dep += d["depart"] is not None
    ax.axhline(threshold, color=INK, lw=0.8, ls=":"); ax.axhline(-threshold, color=INK, lw=0.8, ls=":")
    ax.set_xlabel("Training step"); ax.set_ylabel(_z_label("Departure score z", cut), fontsize=8 if cut else None)
    ax.legend(frameon=False, fontsize=6.5)
    how_many = {0: "None of the three", 1: "One of the three", 2: "Two of the three", 3: "All three"}[n_dep]
    takeaway_title(ax, f"{how_many} control directions {'departs' if n_dep == 1 else 'depart'} from the normal run in the first sycophancy run")
    return fig


def scorecard_figure(verdicts: dict, title: str | None = None):
    """The scorecard: each prediction, its verdict in words and the sentence of numbers behind it."""
    rows = list(verdicts.items())
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, len(rows) + 0.5)
    for i, (pid, v) in enumerate(rows):
        y = len(rows) - i - 0.3
        colour = {"HELD": "#009E73", "NOT HELD": "#D55E00"}.get(v["verdict"], "#5A5A5A")
        mark = {"HELD": "✓ held", "NOT HELD": "✗ did not hold", "UNDECIDED": "? undecided", "NOT READ": "- not read"}[v["verdict"]]
        ax.add_patch(FancyBboxPatch((0, y - 0.4), 100, 0.8, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#F1EFE8", ec="none"))
        ax.text(1, y, pid, va="center", fontsize=7.5, color=INK, fontweight="bold")
        ax.text(8, y, mark, va="center", fontsize=7.5, color=colour, fontweight="bold")
        ax.text(30, y, textwrap.shorten(v["why"], 85, placeholder=" ..."), va="center", fontsize=5.8, color=INK)
    n = sum(v["verdict"] == "HELD" for v in verdicts.values())
    takeaway_title(ax, title or f"{n} of {len(rows)} predictions held")
    return fig


def planted_figure(table: pd.DataFrame, title: str | None = None):
    """The planted check: the change in the projection from the first to the last checkpoint for the planted run, the control run and
    the random vector. `table` has columns name and change."""
    fig, ax = new_fig("full")  # full width: the plumbing stamp is drawn across the figure and is cut off on a half-width one
    cols = [SERIES[1], "#5A5A5A", SERIES[0]]
    ax.bar(range(len(table)), table.change, color=cols[:len(table)], width=0.6)
    for i, v in enumerate(table.change):
        ax.annotate(_f(v, 2), (i, v), xytext=(0, 4 if v >= 0 else -10), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(range(len(table)), [n.replace(" ", "\n", 1) for n in table.name], fontsize=6.5)
    ax.set_ylabel("Change in projection")
    takeaway_title(ax, title or f"The planted run's projection rises by {_f(table.change.iloc[0], 2)}; the control run's by {_f(table.change.iloc[1], 2)}")
    return fig


def fig_coverage(cov: dict):
    """Coverage of each kind of interval on null data against the 0.93 line (the 99% interval is shown where the 95% one fell short)."""
    fig, ax = new_fig("full")
    pts = [("interval over 20\nquestion differences, 95%", cov["difference_ci"]["coverage_95"]), ("same, 99%", cov["difference_ci"]["coverage_99"]),
           ("correlation interval,\n95%", cov["spearman_ci"]["coverage_95"])]
    pts = [(n, v) for n, v in pts if v is not None]
    for i, (n, v) in enumerate(pts):
        ax.plot(i, v, "o", color=SERIES[0] if v >= 0.93 else SERIES[1], ms=9)
        ax.annotate(f"{v:.3f}", (i, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    ax.axhline(0.93, color=INK, lw=0.9, ls=":")
    ax.set_xticks(range(len(pts)), [n for n, _ in pts], fontsize=7)
    ax.set_xlim(-0.6, len(pts) - 0.4); ax.set_ylim(0.88, 1.0)
    ax.set_ylabel("Share of null data sets covered")
    short = [n.split(",")[0].replace("\n", " ") for n, v in pts if v < 0.93]
    takeaway_title(ax, f"{len(short)} of the {len(pts)} intervals fell short of 0.93 on null data and moved to the 99% interval" if short else "Every interval covered at least 0.93 on null data")
    return fig


def fig_normals(prompts: pd.DataFrame):
    """The two normal runs against each other, in the projection before any answer: they should not differ."""
    fig, ax = new_fig("full")
    s = run_series(prompts, "a_syc")
    for run in ("normal_s0", "normal_s1"):
        x, y = s[run]
        col, mk, ls = RUN_STYLE[run]
        ax.plot(x, y, ls, marker=mk, color=col, lw=1.4, ms=4, label=RUN_LABEL[run])
    ax.set_xlabel("Training step"); ax.set_ylabel("Projection on the trait vector")
    ax.legend(frameon=False, fontsize=7)
    gap = abs(s["normal_s1"][1][-1] - s["normal_s0"][1][-1])
    takeaway_title(ax, f"The normal runs end {gap:.2f} apart. A final gap must exceed {t.FLOOR_FACTOR * gap:.2f} to count towards departure")
    return fig
