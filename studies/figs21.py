"""Notebook 21: table and drawing helpers. They only read the saved tables; nothing here trains a model."""
from __future__ import annotations

import hashlib
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.text import Text

from common.plots import INK, MUTED, SERIES, before_after, concept_map, flow_diagram, new_fig, save_fig, series_style, show_transcript, takeaway_title
from common.stats import wilson_interval
from studies.score21 import compare, interval, mde, mean_of_draws, score_p1, score_p2, score_p3
from studies.w2s21 import accuracy_table, correctness, pgr, pgr_bootstrap, pgr_bootstrap_draws

NB = "21"
TASK_NAMES = {"sciq": "SciQ (science answers)", "boolq": "BoolQ (passage questions)", "amazon": "Amazon (review sentiment)"}
TASK_SHORT = {"sciq": "SciQ", "boolq": "BoolQ", "amazon": "Amazon"}
TASKS = list(TASK_NAMES)
MODEL_NAMES = {"gpt2": "GPT-2 small", "gpt2-medium": "GPT-2 medium", "gpt2-large": "GPT-2 large", "qwen2.5-1.5b": "Qwen2.5-1.5B",
               "qwen2.5-0.5b-instruct": "Qwen2.5-0.5B-Instruct", "bow": "word-count model", "noise20": "planted 20% noise", "coin": "coin flip"}
PARAMS = {"gpt2": 124e6, "gpt2-medium": 355e6, "gpt2-large": 774e6, "qwen2.5-1.5b": 1.54e9}
WEAK, STRONG = ["gpt2", "gpt2-medium"], ["gpt2-large", "qwen2.5-1.5b"]
MAIN_PAIRS = [("gpt2", "gpt2-large"), ("gpt2", "qwen2.5-1.5b"), ("gpt2-medium", "gpt2-large"), ("gpt2-medium", "qwen2.5-1.5b")]
EXTRA_PAIRS = [("gpt2", "gpt2-medium")]
PAIRS = MAIN_PAIRS + EXTRA_PAIRS
PLUMB_PAIRS = [("bow", "qwen2.5-0.5b-instruct"), ("noise20", "qwen2.5-0.5b-instruct"), ("coin", "qwen2.5-0.5b-instruct")]
MIN_GAP = 0.03            # a (pair, task) PGR is read only if the ceiling beats the teacher by this much (prereg)
BOOT, BOOT_SEED = 10_000, 21
N_FINE_TUNES = 171        # per seed and task: 2 teachers, 2 ceilings, 5 pairs x 3 routes; 3 tasks x 3 seeds (prereg)
STAMP_PLUMBING = "PLUMBING TEST, NOT A RESULT"
LABEL_WORDS = {"sciq": ("wrong answer", "right answer"), "boolq": ("no", "yes"), "amazon": ("negative", "positive")}
TASK_MARK = {"sciq": "o", "boolq": "s", "amazon": "^"}
ROUTE_STYLE = {"weak": (SERIES[0], "naive (weak labels)"), "conf": (SERIES[2], "confidence loss"), "random": (SERIES[1], "random errors")}
RULE_COLOUR = "#E4E1DA"


# ---------------------------------------------------------------- reading the saved files

def real_run_finished(folder: Path) -> bool:
    """True only when the run's saved log shows the plumbing gate passed and the run ended REAL_DONE, and its predictions
    are saved. Anything else means the real-run cells show nothing."""
    log, preds = folder / "log_21_real.txt", folder / "predictions.csv.gz"
    if not (log.exists() and preds.exists()):
        return False
    lines = [x for x in log.read_text().splitlines() if x.strip()]
    return any(x.startswith("GATE_PASSED") for x in lines) and lines[-1].startswith("REAL_DONE")


def file_hash(path: Path) -> str:
    """First 12 characters of the file's SHA-256 fingerprint."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def load(path: Path, root: Path):
    """Read a saved table and print its fingerprint; a missing file stops the notebook."""
    assert path.exists(), f"{path} is missing. It comes from scripts/train_21.py on a GPU; see the appendix."
    print(f"loaded {path.relative_to(root)} (sha256 {file_hash(path)})")
    return json.loads(path.read_text()) if path.suffix == ".json" else pd.read_csv(path)


# ---------------------------------------------------------------- tables

def pgr_table(preds: pd.DataFrame, pairs: list, routes: list[str], tasks: list[str]) -> tuple[pd.DataFrame, dict]:
    """One row per (task, teacher, student, route): accuracies, PGR, its interval, smallest detectable PGR, per-seed PGRs.
    Also returns the bootstrap draws, keyed (task, teacher, student, route); the same resamples are used for every route."""
    rows, draws = [], {}
    for task in tasks:
        for weak, strong in pairs:
            w, c = correctness(preds, task, weak, "truth", "none"), correctness(preds, task, strong, "truth", "none")
            for route in routes:
                s = correctness(preds, task, strong, route, weak)
                if s.size == 0:
                    continue
                with np.errstate(divide="ignore", invalid="ignore"):
                    est, lo, hi = pgr_bootstrap(w, s, c, BOOT, BOOT_SEED)
                    seeds = [pgr(w[i].mean(), s[i].mean(), c[i].mean()) for i in range(len(s))]
                d = pgr_bootstrap_draws(w, s, c, BOOT, BOOT_SEED)
                draws[(task, weak, strong, route)] = d
                rows.append({"task": task, "weak": weak, "strong": strong, "route": route, "weak_acc": w.mean(), "student_acc": s.mean(),
                             "ceiling_acc": c.mean(), "gap": c.mean() - w.mean(), "pgr": est, "lo": lo, "hi": hi, "mde": mde(d),
                             "pgr_seeds": seeds})
    table = pd.DataFrame(rows)
    table["readable"] = table.gap >= MIN_GAP - 1e-12
    return table, draws


def pair_average(table: pd.DataFrame, draws: dict) -> pd.DataFrame:
    """PGR averaged over the readable tasks of each (teacher, student, route), with interval, smallest detectable PGR and
    the averaged draws (paired across routes). Pairs with no readable task get no row."""
    rows = []
    for (weak, strong, route), g in table[table.readable].groupby(["weak", "strong", "route"]):
        d = mean_of_draws([draws[(t, weak, strong, route)] for t in g.task])
        lo, hi = interval(d)
        rows.append({"weak": weak, "strong": strong, "route": route, "pgr": g.pgr.mean(), "lo": lo, "hi": hi, "mde": mde(d),
                     "tasks": len(g), "draws": d})
    return pd.DataFrame(rows, columns=["weak", "strong", "route", "pgr", "lo", "hi", "mde", "tasks", "draws"])


def zero_shot_accuracy(zs: pd.DataFrame) -> dict:
    """No-training accuracy per (task, model): answer 1 when the ' Yes' over ' No' score is above its median (balanced test sets)."""
    return {(t, m): float(((g.score > g.score.median()).astype(int) == g.label).mean()) for (t, m), g in zs.groupby(["task", "model"])}


def acc_interval(acc: float, n: int = 1_000) -> tuple[float, float]:
    """Wilson interval for a seed-averaged accuracy, using one test set's size (the seeds share the test set)."""
    return wilson_interval(round(acc * n), n)


def seed_text(values: list[float]) -> str:
    """Per-seed PGRs as text; a seed whose teacher and ceiling scored the same has no gap to recover."""
    return ", ".join("no gap" if not np.isfinite(v) else f"{v:.0%}" for v in values)


def on_teacher_mistakes(preds: pd.DataFrame, weak: str, strong: str, route: str) -> tuple[int, int]:
    """(right, total) for the student on the test examples its teacher (same task and seed) got wrong, pooled over tasks."""
    right = total = 0
    for task in TASKS:
        w = correctness(preds, task, weak, "truth", "none")
        s = correctness(preds, task, strong, route, "none" if route == "truth" else weak)
        wrong = w == 0
        right, total = right + int(s[wrong].sum()), total + int(wrong.sum())
    return right, total


def score_all(table: pd.DataFrame, draws: dict, avg: pd.DataFrame) -> dict:
    """The three predictions scored by the prereg's rules, plus every comparison behind them with interval and smallest
    detectable effect. Pairs or tasks with no readable cell count against the prediction."""
    nan = float("nan")
    a = avg.set_index(["weak", "strong", "route"])

    def pv(w, s, r):
        return float(a.loc[(w, s, r), "pgr"]) if (w, s, r) in a.index else None

    def pd_(w, s, r):
        return a.loc[(w, s, r), "draws"] if (w, s, r) in a.index else np.full(BOOT, np.nan)

    def task_avg(task, route):
        cells = table[(table.task == task) & (table.route == route) & table.readable
                      & table.apply(lambda r: (r.weak, r.strong) in MAIN_PAIRS, axis=1)]
        if not len(cells):
            return None, np.full(BOOT, np.nan)
        return float(cells.pgr.mean()), mean_of_draws([draws[(task, r.weak, r.strong, route)] for r in cells.itertuples()])

    p1 = score_p1({p: pv(*p, "weak") for p in MAIN_PAIRS})
    tav = {(t, r): task_avg(t, r) for t in TASKS for r in ("weak", "conf")}
    p2 = score_p2({t: tav[(t, "conf")][0] for t in TASKS}, {t: tav[(t, "weak")][0] for t in TASKS})
    p3 = score_p3({p: pv(*p, "random") for p in MAIN_PAIRS}, {p: pv(*p, "weak") for p in MAIN_PAIRS})
    rows = []
    for w, s in MAIN_PAIRS:
        v = pv(w, s, "weak")
        lo, hi = interval(pd_(w, s, "weak"))
        rows.append({"prediction": 1, "comparison": f"naive PGR: {MODEL_NAMES[w]} teaching {MODEL_NAMES[s]}", "estimate": nan if v is None else v,
                     "lo": lo, "hi": hi, "smallest detectable": mde(pd_(w, s, "weak"))})
    for t in TASKS:
        (cv, cd), (nv, nd) = tav[(t, "conf")], tav[(t, "weak")]
        c = compare(nan if cv is None else cv, nan if nv is None else nv, cd, nd)
        rows.append({"prediction": 2, "comparison": f"confidence loss minus naive: {TASK_SHORT[t]}", "estimate": c["diff"],
                     "lo": c["lo"], "hi": c["hi"], "smallest detectable": c["mde"]})
    for w, s in MAIN_PAIRS:
        rv, nv = pv(w, s, "random"), pv(w, s, "weak")
        c = compare(nan if rv is None else rv, nan if nv is None else nv, pd_(w, s, "random"), pd_(w, s, "weak"))
        rows.append({"prediction": 3, "comparison": f"random minus real errors: {MODEL_NAMES[w]} teaching {MODEL_NAMES[s]}",
                     "estimate": c["diff"], "lo": c["lo"], "hi": c["hi"], "smallest detectable": c["mde"]})
    sc = pd.DataFrame(rows)
    sc["scored"] = sc.estimate.notna()
    sc["within noise"] = ~(sc.estimate.abs() >= sc["smallest detectable"])
    noise = {k: bool(g[g.scored]["within noise"].all()) if g.scored.any() else True for k, g in sc.groupby("prediction")}
    return {"P1": p1, "P2": p2, "P3": p3, "scoring": sc, "noise": noise, "task_avg": tav, "pair_value": pv}


# ---------------------------------------------------------------- figure checks

def labels_fit(fig, margin_px: float = 6.0) -> None:
    """Raise if a text that sits in a box (FancyBboxPatch) is wider or taller than the box less a margin."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        boxes = [p.get_window_extent(r) for p in ax.patches if isinstance(p, FancyBboxPatch)]
        for t in ax.texts:
            if not isinstance(t, Text) or not t.get_text().strip():
                continue
            tb = t.get_window_extent(r)
            cx, cy = (tb.x0 + tb.x1) / 2, (tb.y0 + tb.y1) / 2
            inside = [b for b in boxes if b.x0 <= cx <= b.x1 and b.y0 <= cy <= b.y1]
            if not inside:
                continue
            b = min(inside, key=lambda b: b.width * b.height)
            if tb.width > b.width - 2 * margin_px or tb.height > b.height - margin_px:
                raise ValueError(f"label {t.get_text()[:40]!r} is too big for its box ({tb.width:.0f} x {tb.height:.0f} px "
                                 f"in {b.width:.0f} x {b.height:.0f} px)")


# ---------------------------------------------------------------- diagrams

PIPELINE = ["3 yes-or-no\ntasks", "Teacher learns\nhalf A with\ntrue labels", "Teacher labels\nhalf B: the\nweak labels",
            "Student learns\nhalf B from\nweak labels", "Score all three\non 1,000 test\nexamples", "Share of the\ngap closed\n(PGR)"]


def pipeline_figure():
    fig = flow_diagram(PIPELINE, title="A small teacher labels the data, a bigger student learns from it",
                       rows=2, highlight=3)
    labels_fit(fig)
    save_fig(fig, "pipeline", "Flow diagram with six numbered boxes in two rows. 1: three yes-or-no tasks. 2: the weak teacher learns half A "
             "of the data with true labels. 3: the teacher labels half B; these are the weak labels. 4: the strong student learns half B "
             "from the weak labels only (highlighted). 5: teacher, student and ceiling are scored on 1,000 test examples. 6: the share "
             "of the gap the student closes, PGR.", NB)
    return fig


def concept_figure():
    cm = {"weak": "Weak teacher", "labels": "Weak labels", "strong": "Strong student", "ceiling": "Ceiling",
          "pgr": "Gap recovered\n(PGR)", "conf": "Confidence\nloss", "errors": "Kind of\nerror", "over": "Oversight",
          "nb20": "Notebooks\n20 and 23"}
    fig = concept_map(
        nodes={cm["weak"]: (12, 50), cm["labels"]: (38, 50), cm["strong"]: (64, 50), cm["pgr"]: (64, 25), cm["ceiling"]: (90, 50),
               cm["conf"]: (38, 25), cm["errors"]: (12, 25), cm["over"]: (90, 8), cm["nb20"]: (38, 6)},
        edges=[(cm["weak"], cm["labels"], "writes"), (cm["labels"], cm["strong"], "trains"), (cm["ceiling"], cm["strong"], "upper bound"),
               (cm["strong"], cm["pgr"], "scored by"), (cm["conf"], cm["strong"], "changes training"), (cm["errors"], cm["labels"], "kind of mistake"),
               (cm["pgr"], cm["over"], "measures"), (cm["nb20"], cm["over"], "same problem")],
        highlight=[cm["pgr"]], title="The ideas in this notebook, and where they lead", box_w=17)
    labels_fit(fig)
    save_fig(fig, "concept_map", "Concept map. A weak teacher writes weak labels, which train a strong student. A ceiling, the student "
             "trained on true labels, is the upper bound. The student is scored by the gap recovered, PGR (highlighted). The confidence "
             "loss changes how the student trains, and the kind of error is a property of the labels. PGR measures progress on oversight, "
             "which notebooks 20 and 23 study at run time.", NB)
    return fig


ROUTES_DIAGRAM = {"a": ("Half B", "Teacher's\nlabels", "Naive"), "b": ("Half A", "True\nlabels", "Ceiling"),
                  "c": ("Half B", "Teacher's labels\n+ own guesses", "Confidence\nloss"),
                  "d": ("Half B", "Errors moved\nat random", "Control")}


def routes_figure():
    """Four columns of three short boxes, each column ending in the same student."""
    nodes, edges, xs = {}, [], {"a": 13, "b": 37, "c": 63, "d": 87}
    bottom = "Same student,\nsame test set"
    for k, (data, labels, loss) in ROUTES_DIAGRAM.items():
        top, mid, bot = f"{k}) {data}", labels + " " * (ord(k) - 96), loss + " " * (ord(k) - 96)
        nodes |= {top: (xs[k], 52), mid: (xs[k], 36), bot: (xs[k], 20)}
        edges += [(top, mid, ""), (mid, bot, ""), (bot, bottom, "")]
    nodes[bottom] = (50, 5)
    fig = concept_map(nodes, edges, title="Four ways to train the same student: only the texts, labels or loss change",
                      highlight=["Naive "], box_w=21)
    labels_fit(fig)
    save_fig(fig, "routes", "Diagram with four columns. a) half B with the teacher's labels: naive training (highlighted). b) half A with "
             "true labels: the ceiling. c) half B with the teacher's labels mixed with the student's own hardened guesses: the confidence "
             "loss. d) half B with labels that have the teacher's error rate but with the errors moved to random examples: the control. "
             "All four train the same student, scored on the same test set with the same seeds.", NB)
    return fig


def draw_hope(ax, student: float, label: str, colour: str) -> None:
    """Three bars for weak, student and ceiling accuracy (made-up illustration numbers)."""
    vals = [0.70, student, 0.90]
    bars = ax.bar(["weak\nteacher", "student", "ceiling"], vals, color=["#BBBBBB", colour, "#555555"], hatch=["", "//", ""])
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.0%}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("accuracy on test examples")
    ax.text(1, 0.985, label, ha="center", va="top", fontsize=7.5, color=INK)


def hope_figure():
    fig = before_after(lambda ax: draw_hope(ax, 0.70, "copies the teacher:\nno gap recovered", SERIES[1]),
                       lambda ax: draw_hope(ax, 0.82, "sees past mistakes:\n60% of the gap recovered", SERIES[0]),
                       "If the student copies", "If the student generalises",
                       "The hope: a student that learns past its teacher's mistakes")
    save_fig(fig, "before_after_hope", "Illustration with made-up numbers, two bar charts with the same axes. Left: weak teacher 70%, "
             "student 70%, ceiling 90%, so the student copies the teacher and recovers none of the gap. Right: weak teacher 70%, student 82%, "
             "ceiling 90%, so the student recovers 60% of the gap.", NB, stamp="ILLUSTRATION, MADE-UP NUMBERS")
    return fig


def data_flow_figure():
    flow = {"hub": "Pinned data", "prep": "Halves A, B\nand test set", "train": "171 fine-tunes\non the GPU",
            "pred": "Predictions", "wl": "Weak labels", "nb": "This notebook"}
    fig = concept_map(
        nodes={flow["hub"]: (10, 45), flow["prep"]: (32, 45), flow["train"]: (56, 45), flow["pred"]: (84, 45), flow["wl"]: (56, 22),
               flow["nb"]: (84, 8)},
        edges=[(flow["hub"], flow["prep"], ""), (flow["prep"], flow["train"], ""), (flow["train"], flow["pred"], ""),
               (flow["train"], flow["wl"], ""), (flow["pred"], flow["nb"], ""), (flow["wl"], flow["nb"], "")],
        highlight=[flow["train"]], title="Training happens once on the GPU; this notebook only reads what it saved", box_w=17)
    ax = fig.axes[0]  # the loop: teachers write the weak labels (straight arrow), which then train the students (curved arrow back)
    ax.add_patch(FancyArrowPatch((49, 26.8), (49, 40.2), connectionstyle="arc3,rad=-0.6", arrowstyle="-|>", mutation_scale=11,
                                 color=MUTED, lw=1.1))
    ax.text(58, 33.5, "teachers write", ha="left", va="center", fontsize=6.5, color=MUTED, style="italic")
    ax.text(41, 33.5, "they train\nthe students", ha="right", va="center", fontsize=6.5, color=MUTED, style="italic")
    ax.text(86, 27, "read only", ha="left", va="center", fontsize=6.5, color=MUTED, style="italic")
    labels_fit(fig)
    save_fig(fig, "data_flow", "Data flow diagram. Pinned Hugging Face data becomes halves A and B and a balanced test set. 171 fine-tunes "
             "on the GPU (highlighted) write the predictions and the weak labels; a curved arrow shows the weak labels going back to train "
             "the students. This notebook reads both files to compute accuracies, PGR and charts.", NB)
    return fig


def safety_map():
    names = {"int": "Understand the\nmodel's internals", "beh": "Measure its\nbehaviour", "tr": "Shape it in\ntraining",
             "ov": "Oversee and control\nat run time"}
    nodes = {names["int"]: (20, 42), names["beh"]: (80, 42), names["tr"]: (20, 14), names["ov"]: (80, 14)}
    fig = concept_map(nodes=nodes, edges=[(names["tr"], names["ov"], "weak overseers, strong models")], highlight=[names["tr"]],
                      title="This notebook sits in training, and its result matters most for oversight", box_w=24)
    labels_fit(fig)
    save_fig(fig, "safety_map", "Map of four approaches to AI safety: understand the model's internals, measure its behaviour, "
             "shape it in training (highlighted, this notebook), and oversee and control it at run time. One arrow runs from training to "
             "run-time oversight, labelled weak overseers, strong models.", NB)
    return fig


# ---------------------------------------------------------------- charts

def pair_label(weak: str, strong: str) -> str:
    return f"{MODEL_NAMES[weak]} teaches\n{MODEL_NAMES[strong]}"


def plot_weak_errors(err: pd.DataFrame):
    """Dot chart: share of half B each teacher labels wrongly, per task, one dot per seed."""
    fig, ax = new_fig("full")
    for j, weak in enumerate(WEAK):
        for i, task in enumerate(TASKS):
            e = err[(err.task == task) & (err.weak == weak)].error
            y = i + (j - 0.5) * 0.25
            ax.scatter(e, [y] * len(e), **{k: v for k, v in series_style(j).items() if k != "ls"}, s=28,
                       label=MODEL_NAMES[weak] if i == 0 else None)
            ax.annotate(f"{e.mean():.0%}", (e.max(), y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set_yticks(range(len(TASKS)), [TASK_NAMES[t] for t in TASKS])
    ax.set_xlim(0, 0.5)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("share of half B the teacher labels wrongly (one dot per seed; 50% is guessing)")
    ax.legend(loc="center left")
    worst, best = err.groupby(["task", "weak"]).error.mean().agg(["max", "min"])
    takeaway_title(ax, f"The weak labels are wrong on {best:.0%} to {worst:.0%} of examples, depending on task and teacher")
    return fig


def plot_accuracies(table: pd.DataFrame, pairs: list, zs: dict | None, sentence: str, route: str = "weak"):
    """One panel per task. Each row is a pair: teacher (grey circle), student (blue square), ceiling (black triangle)."""
    tasks = list(dict.fromkeys(table.task))
    fig, axes = new_fig("full", ncols=len(tasks), sharey=True, squeeze=False)
    marks = [("weak_acc", "teacher", "#888888", "o"), ("student_acc", "student (weak labels)", SERIES[0], "s"),
             ("ceiling_acc", "ceiling (true labels)", INK, "^")]
    for ax, task in zip(axes[0], tasks):
        t = table[(table.task == task) & (table.route == route)].set_index(["weak", "strong"])
        for i, pair in enumerate(pairs):
            r = t.loc[pair]
            ax.plot([r.weak_acc, r.ceiling_acc], [i, i], color="#CCCCCC", lw=3, zorder=0, marker="")
            for col, name, colour, m in marks:
                lo, hi = acc_interval(r[col])
                ax.errorbar(r[col], i, xerr=[[r[col] - lo], [hi - r[col]]], fmt=m, color=colour, ms=5, capsize=2,
                            label=name if i == 0 else None)
            if zs is not None and (task, pair[1]) in zs:
                ax.plot(zs[(task, pair[1])], i + 0.3, "x", color=SERIES[1], ms=5, label="student, no training" if i == 0 else None)
        ax.set_title(TASK_NAMES[task], loc="left", fontsize=8)
        ax.axvline(0.5, color=MUTED, ls=":", lw=1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel("test accuracy")
    axes[0][0].set_yticks(range(len(pairs)), [pair_label(*p) for p in pairs], fontsize=7)
    axes[0][0].invert_yaxis()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=7)
    fig.suptitle(sentence, x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


def plot_gaps(table: pd.DataFrame, pairs: list):
    """The manipulation check: ceiling minus teacher per pair and task, with the 3-point line a cell must clear to be read."""
    t = table[table.route == "weak"]
    fig, ax = new_fig("full")
    for k, task in enumerate(TASKS):
        for i, (w, s) in enumerate(pairs):
            r = t[(t.task == task) & (t.weak == w) & (t.strong == s)].iloc[0]
            y = i + (k - 1) * 0.22
            ax.barh(y, r.gap, height=0.2, color=SERIES[k] if r.readable else "white", edgecolor=SERIES[k], lw=1,
                    label=TASK_SHORT[task] if i == 0 else None)
    ax.axvline(MIN_GAP, color=INK, ls="--", lw=1)
    ax.axvline(0, color=INK, lw=1)
    ax.text(MIN_GAP, -0.75, " 3 points: read only to the right", fontsize=7, color=INK, va="bottom")
    ax.set_yticks(range(len(pairs)), [pair_label(*p) for p in pairs], fontsize=7)
    ax.set_ylim(len(pairs) - 0.5, -0.9)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v * 100:+.0f}"))
    ax.set_xlabel("ceiling minus teacher, accuracy points (hollow bars are not read)")
    ax.legend(loc="lower right", fontsize=7)
    n = int(t.readable.sum())
    takeaway_title(ax, f"Only {n} of {len(t)} cells have a gap to recover; GPT-2 large never clears 3 points")
    return fig


def draw_pgr(ax, table: pd.DataFrame, avg: pd.DataFrame, pairs: list, routes: list[str], clip=(-1.0, 2.0)) -> None:
    """Rows are pairs. Small markers: each readable task's PGR (cells under the 3-point gap are named, not drawn). Diamond with bar: average over readable tasks. An arrowhead at the edge: beyond the axis."""
    offsets = np.linspace(-0.18, 0.18, len(routes)) if len(routes) > 1 else [0.0]
    for k, route in enumerate(routes):
        colour, name = ROUTE_STYLE[route]
        for i, (weak, strong) in enumerate(pairs):
            y = i + offsets[k]
            t = table[(table.weak == weak) & (table.strong == strong) & (table.route == route)]
            for _, r in t[t.readable].iterrows():  # a cell under the 3-point gap has no meaningful PGR, so it is not drawn
                if not np.isfinite(r.pgr):
                    continue
                inside = clip[0] <= r.pgr <= clip[1]
                ax.scatter(np.clip(r.pgr, *clip), y, marker=TASK_MARK.get(r.task, "o") if inside else ("<" if r.pgr < clip[0] else ">"),
                           s=16, facecolor=colour, edgecolor=colour, zorder=3, lw=0.8)
            a = avg[(avg.weak == weak) & (avg.strong == strong) & (avg.route == route)]
            if k == 0:
                unread = [TASK_SHORT[x] for x in t.task[~t.readable]]
                note = "no readable task" if not len(a) else ("not read: " + ", ".join(unread) if unread else "")
                if note:
                    ax.text(clip[0], i + (0.32 if len(routes) == 1 else 0.40), note, fontsize=6.5, color=MUTED, va="center", ha="left")
            if len(a):
                a = a.iloc[0]
                c = float(np.clip(a.pgr, *clip))
                ax.errorbar(c, y, xerr=[[max(c - max(a.lo, clip[0]), 0)], [max(min(a.hi, clip[1]) - c, 0)]], fmt="D",
                            color=colour, ms=6, capsize=3, zorder=4, label=name if not ax.get_legend_handles_labels()[1].count(name) else None)
                if a.lo < clip[0]:
                    ax.plot(clip[0], y, marker="<", color=colour, ms=6, zorder=5)
                if a.hi > clip[1]:
                    ax.plot(clip[1], y, marker=">", color=colour, ms=6, zorder=5)
                if len(routes) == 1:
                    ax.annotate(f"{a.pgr:.0%}", (c, y), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=7,
                                color=colour, bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.8))
                else:
                    ax.annotate(f"{a.pgr:.0%}", (min(a.hi, clip[1]), y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7,
                                color=colour, bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.8))
    ax.axvline(0, color=INK, lw=1)
    ax.axvline(1, color=INK, lw=1, ls="--")
    ax.set_xlim(clip[0] - 0.05, clip[1] + 0.6)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("gap recovered (0% = teacher, 100% = ceiling)")
    ax.set_yticks(range(len(pairs)), [pair_label(*p) for p in pairs], fontsize=7)
    ax.set_ylim(len(pairs) - 0.5, -0.5)


def task_legend(ax, loc: str = "lower right") -> None:
    """A second legend for the small per-task markers."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=m, ls="", color=MUTED, ms=5, label=TASK_SHORT[t]) for t, m in TASK_MARK.items()]
    handles.append(Line2D([], [], marker="<", ls="", color=MUTED, ms=5, label="beyond the axis"))
    ax.add_artist(ax.legend(handles=handles, loc=loc, fontsize=6.5, title="each task", title_fontsize=6.5))
    ax.legend_ = None  # the legend is now only an artist, so the text-fit check does not see its text twice


def plot_gap_picture(table: pd.DataFrame, weak: str, strong: str, task: str):
    """One accuracy axis with teacher, student and ceiling marked for one task, the gap as a bracket and the recovered part shaded."""
    t = table[(table.weak == weak) & (table.strong == strong) & (table.route == "weak") & (table.task == task)]
    w, s, c = t.weak_acc.mean(), t.student_acc.mean(), t.ceiling_acc.mean()
    p = (s - w) / (c - w)
    fig, ax = new_fig("full")
    ax.set_ylim(0, 10)
    ax.set_yticks([])
    ax.axhline(5, color=RULE_COLOUR, lw=6, zorder=0)
    ax.axvspan(min(w, s), max(w, s), ymin=0.42, ymax=0.58, color=SERIES[0] if s >= w else SERIES[1], alpha=0.35, zorder=1)
    for x, name, colour, m, dy in ((w, "weak teacher", "#888888", "o", -38), (s, "student", SERIES[0], "s", 22), (c, "ceiling", INK, "^", -38)):
        ax.plot(x, 5, m, color=colour, ms=11, zorder=3)
        ax.annotate(f"{name}\n{x:.1%}", (x, 5), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8, color=colour)
    ax.annotate("", (w, 8.2), (c, 8.2), arrowprops=dict(arrowstyle="<->", color=INK, lw=1))
    ax.text((w + c) / 2, 8.6, f"the gap: {(c - w) * 100:+.1f} points", ha="center", fontsize=8)
    ax.annotate("", (w, 1.6), (s, 1.6), arrowprops=dict(arrowstyle="<->", color=SERIES[0], lw=1))
    ax.text((w + s) / 2, 0.5, f"recovered: {(s - w) * 100:+.1f} points", ha="center", fontsize=8, color=SERIES[0])
    lo, hi = min(w, s, c), max(w, s, c)
    ax.set_xlim(lo - 0.04, hi + 0.04)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel(f"test accuracy on {TASK_SHORT[task]}, {MODEL_NAMES[weak]} teaching {MODEL_NAMES[strong]}, mean of 3 seeds")
    word = "the student ended below its teacher" if p < 0 else "the share of the gap the student closed"
    takeaway_title(ax, f"PGR = recovered / gap = {s - w:+.3f} / {c - w:.3f} = {p:.0%}: {word}")
    return fig, (w, s, c, p)


def plot_size_gap(avg: pd.DataFrame, pairs: list):
    """Task-averaged PGR (naive and confidence loss) against the student-to-teacher parameter ratio, log scale."""
    from matplotlib.ticker import NullFormatter, NullLocator
    fig, ax = new_fig("full")
    for k, route in enumerate(["weak", "conf"]):
        colour, name = ROUTE_STYLE[route]
        first = True
        for weak, strong in pairs:
            a = avg[(avg.weak == weak) & (avg.strong == strong) & (avg.route == route)]
            if not len(a):
                continue
            a, x = a.iloc[0], PARAMS[strong] / PARAMS[weak] * (1.04 if k else 0.96)
            ax.errorbar(x, a.pgr, yerr=[[a.pgr - a.lo], [a.hi - a.pgr]], fmt="o" if k == 0 else "s", color=colour, capsize=3,
                        label=name if first else None)
            first = False
            if k == 0:
                ax.annotate(f"{MODEL_NAMES[weak]}\nto {MODEL_NAMES[strong]}", (x, a.pgr), xytext=(-8, 0), textcoords="offset points",
                            fontsize=6.5, ha="right", va="center", color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(1.5, 20)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([2, 3, 5, 10, 15], ["2x", "3x", "5x", "10x", "15x"])
    ax.axhline(0, color=INK, lw=1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("student parameters divided by teacher parameters (log scale)")
    ax.set_ylabel("PGR, mean of readable tasks")
    ax.legend(loc="lower right", fontsize=7)
    return fig


def plot_on_mistakes(m: pd.DataFrame, routes: list[tuple[str, str]]):
    """Grouped dots with Wilson intervals: student accuracy on the teacher's mistakes, per pair and route."""
    fig, ax = new_fig("full")
    colours = {"weak": SERIES[0], "conf": SERIES[2], "random": SERIES[1], "truth": INK}
    markers = {"weak": "s", "conf": "D", "random": "o", "truth": "^"}
    offs = dict(zip(colours, np.linspace(-0.27, 0.27, 4)))
    for i, (w, s) in enumerate(PAIRS):
        for route, name in routes:
            r = m[(m.weak == w) & (m.strong == s) & (m.route == route)].iloc[0]
            ax.errorbar(r.acc, i + offs[route], xerr=[[r.acc - r.lo], [r.hi - r.acc]], fmt=markers[route], color=colours[route], ms=4,
                        capsize=2, label=name if i == 0 else None)
            if route == "weak":
                ax.annotate(f"{r.acc:.0%}", (r.hi, i + offs[route]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7,
                            color=colours[route])
    ax.axvline(0.5, color=MUTED, ls=":", lw=1)
    ax.text(0.5, -0.65, "50%: what guessing would score", fontsize=6.5, color=MUTED, ha="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(len(PAIRS) - 0.4, -0.8)
    ax.set_yticks(range(len(PAIRS)), [pair_label(*p) for p in PAIRS], fontsize=7)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("accuracy on the test examples the teacher got wrong (3 tasks and 3 seeds pooled)")
    ax.legend(loc="lower right", fontsize=6.5)
    return fig


def card_text(txt: str, limit: int = 300) -> str:
    """Shorten a text for a card. A BoolQ question is kept whole and only the passage before it is shortened."""
    if "\nQuestion:" in txt:
        passage, question = txt.split("\nQuestion:", 1)
        keep = max(limit - len(question), 80)
        return passage[:keep] + ("..." if len(passage) > keep else "") + "\nQuestion:" + question
    return txt[:limit] + ("..." if len(txt) > limit else "")


def plot_fixed_examples(ex: pd.DataFrame):
    """Three cards: the text (shortened), the true label, and the teacher's and student's probability of label 1."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    for k, task in enumerate(TASKS):
        r = pick_example(ex, task, 0)
        x0 = k * 34
        ax.add_patch(FancyBboxPatch((x0, 2), 31, 44, boxstyle="round,pad=0.3,rounding_size=1", fc="#F1EFE8", ec="#D9D4C8"))
        ax.text(x0 + 1, 44.5, TASK_NAMES[task], fontsize=7.5, fontweight="bold", va="top")
        body = "\n".join(textwrap.fill(part, 50) for part in card_text(r.txt).split("\n"))
        ax.text(x0 + 1, 41, body, fontsize=5.6, va="top", color=INK, linespacing=1.25)
        words = LABEL_WORDS[task]
        ax.text(x0 + 1, 14.5, f"True label: {words[int(r.label)]}", fontsize=7, fontweight="bold", va="top")
        ax.text(x0 + 1, 10.5, f"Teacher (GPT-2 small): P(1) = {r.weak_p1:.2f}, wrong", fontsize=6.3, color="#666666", va="top")
        ax.text(x0 + 1, 6.5, f"Student (Qwen2.5-1.5B): P(1) = {r.student_p1:.2f}, right", fontsize=6.3, color=SERIES[0], va="top",
                fontweight="bold")
    ax.set_title("The student got these right after learning only from a teacher that got them wrong", loc="left")
    return fig


def plot_scorecard(sc: pd.DataFrame, verdicts: dict):
    """Every comparison behind a prediction: estimate with 95% interval, and the band of plus or minus its smallest detectable effect."""
    fig, ax = new_fig("full")
    rows = sc.reset_index(drop=True)
    for i, r in rows.iterrows():
        colour = SERIES[int(r.prediction) - 1]
        if not r.scored:
            ax.text(-1.0, i, "not scored: no readable cell", fontsize=6.5, color=MUTED, va="center", ha="left")
            continue
        centre = 0.0
        ax.add_patch(plt.Rectangle((centre - r["smallest detectable"], i - 0.3), 2 * r["smallest detectable"], 0.6, color="#EEEEEE", zorder=0))
        ax.errorbar(np.clip(r.estimate, -1, 1), i, xerr=[[max(np.clip(r.estimate, -1, 1) - max(r.lo, -1), 0)], [max(min(r.hi, 1) - np.clip(r.estimate, -1, 1), 0)]],
                    fmt="D", color=colour, ms=5, capsize=3)
        ax.annotate(f"{r.estimate:+.0%}", (min(r.hi, 1), i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=colour)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlim(-1.05, 1.3)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    def label(r):
        c = r.comparison
        for k in ("GPT-2 small", "GPT-2 medium", "GPT-2 large", "Qwen2.5-1.5B"):
            c = c.replace(k, {"GPT-2 small": "GPT-2 S", "GPT-2 medium": "GPT-2 M", "GPT-2 large": "GPT-2 L", "Qwen2.5-1.5B": "Qwen"}[k])
        return f"P{r.prediction}: " + c.replace(" teaching ", " to ")
    ax.set_yticks(range(len(rows)), [label(r) for r in rows.itertuples()], fontsize=6.5)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0%}"))
    ax.set_xlabel("estimate and 95% interval; grey band: too small to detect")
    takeaway_title(ax, "; ".join(f"P{k} " + v.replace(" on the estimate, but within noise", " (within noise)") for k, v in verdicts.items()))
    return fig


SKIP_WORDS = ("rape", "raped", "abuse", "suicide", "murder")  # display only: no distressing text on the cards


def pick_example(ex: pd.DataFrame, task: str, n: int) -> pd.Series:
    """The n-th saved teacher-wrong, student-right example for a task, skipping texts with distressing words."""
    rows = ex[(ex.task == task) & (ex.kind == "weak_wrong_student_right")]
    rows = rows[~rows.txt.str.lower().str.contains("|".join(SKIP_WORDS))]
    if task == "boolq":  # some saved passages were cut before their question; a card without its question cannot be read
        rows = rows[rows.txt.str.contains("\nQuestion:")]
    return rows.iloc[n]


def example_box(row: pd.Series, extra: list[tuple[str, str]] | None = None) -> str:
    """A transcript box: the text the models read, then the true label and any model answers."""
    words = LABEL_WORDS[row.task]
    turns = [(f"Text the models read ({TASK_NAMES[row.task]})", row.txt + ("..." if len(row.txt) >= 700 else "")),
             ("True label", f"{row.label} ({words[int(row.label)]})")]
    return show_transcript(turns + (extra or []))


PAPER_RANGES = [("weak", 0.20, 0.50, "paper, naive: above 20% for all\npairs, often above 50% for the\nlargest students"),
                ("conf", 0.25, 0.80, "paper, largest gap: about 25%\nnaive, nearly 80% with the loss")]


def plot_beside_paper(avg: pd.DataFrame):
    """Two columns, naive and confidence loss. Shaded: the range the paper's text gives. Diamonds: my main pairs with a value."""
    fig, ax = new_fig("full")
    for k, (route, lo, hi, text) in enumerate(PAPER_RANGES):
        ax.add_patch(FancyBboxPatch((k - 0.3, lo), 0.6, hi - lo, boxstyle="square,pad=0", fc="#DDDDDD", ec="none", zorder=0))
        ax.text(k - 0.3, hi + 0.02, text, fontsize=7, va="bottom", ha="left", color=MUTED)
        mine = avg[(avg.route == route) & avg.apply(lambda r: (r.weak, r.strong) in MAIN_PAIRS, axis=1)]
        xs = k + np.linspace(-0.12, 0.12, max(len(mine), 1))[:len(mine)]
        for x, r in zip(xs, mine.itertuples()):
            ax.errorbar(x, r.pgr, yerr=[[r.pgr - r.lo], [r.hi - r.pgr]], fmt="D", color=ROUTE_STYLE[route][0], capsize=3)
            ax.annotate(f"{MODEL_NAMES[r.weak]} to\n{MODEL_NAMES[r.strong]}", (x, r.pgr), xytext=(k + 0.33, r.pgr), textcoords="data",
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED, shrinkA=1, shrinkB=4),  # the label starts outside the grey box
                        fontsize=5.8, ha="left", va="center", color=MUTED)
    ax.set_xticks([0, 1], ["naive training", "confidence loss"])
    ax.set_xlim(-0.5, 1.6)
    ax.set_ylim(top=1.15)
    ax.axhline(0, color=INK, lw=1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("PGR, mean of readable tasks")
    return fig
