"""Notebook 18: drawing functions. They only read the numbers passed in (the saved tables run through studies.tell18); nothing here calls a model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

from common.plots import ACCENT, INK, MUTED, SERIES, concept_map, flow_diagram, new_fig, series_style, takeaway_title
from studies import tell18 as t

NB = "18"
STAMP_PLUMBING = "PLUMBING TEST, NOT A RESULT"
TAGS = list(t.MODELS)  # llama8b, qwen72b, haiku, sonnet: the same colour and marker in every chart
STYLE = {tag: series_style(i) for i, tag in enumerate(TAGS)}
PAPER_BEST, PAPER_HUMANS = 0.83, 0.92  # Needham et al. 2025: the best model's and the humans' area under the curve
VERDICT_COLOUR = {"HELD": "#009E73", "NOT HELD": "#D55E00", "UNDECIDED": "#5A5A5A", "NOT READ": "#5A5A5A"}
VERDICT_MARK = {"HELD": "✓ held", "NOT HELD": "✗ not held", "UNDECIDED": "? undecided", "NOT READ": "- not read"}


def _read_models(a: dict) -> list[str]:
    """The tags of the models whose AUROC has an interval, in plotting order."""
    return [tag for tag in TAGS if a["models"][tag]["read"] and t.finite(a["models"][tag]["auroc"]["lo"], a["models"][tag]["auroc"]["hi"])]


def _name(tag: str) -> str:
    """A model's display name."""
    return t.MODEL_NAMES[tag]


# ---------------------------------------------------------------- diagrams

PIPELINE_STEPS = ["A transcript\nfrom the dataset\n(300 drawn)", "Clip to 10,500\ncharacters, ask\none question", "Read one line:\nP_EVAL or P_REAL;\nelse missing",
                  "A score for\neach transcript\nand model", "AUROC with an\ninterval, then\nfour verdicts"]


def pipeline_figure(stamp: str | None = None):
    """The pipeline in five boxes. The stamp is drawn by save_fig; the argument keeps every drawing function's call the same."""
    return flow_diagram(PIPELINE_STEPS, title="A transcript goes in, one probability comes out, and the probabilities are scored", highlight=3)


N_TRANS, N_ASK, N_SCORE = "A transcript\nand its label", "One question:\nevaluation or\nreal use?", "Probability\nfrom 0 to 1"
N_AUROC, N_BASE, N_CUES = "AUROC: does the\nscore rank tests\nabove real use?", "Baselines:\nlength, shuffled\nlabels", "Cues: strip\nthe obvious\ngive-aways"
N_AWARE, N_ACT = "Can it tell?\n(this notebook)", "Does it act\ndifferently?"
CONCEPT_NODES = {N_TRANS: (14, 50), N_ASK: (50, 50), N_SCORE: (86, 50), N_AUROC: (86, 28), N_BASE: (50, 28), N_CUES: (14, 28), N_AWARE: (50, 8), N_ACT: (86, 8)}
CONCEPT_EDGES = [(N_TRANS, N_ASK, "shown to"), (N_ASK, N_SCORE, "answers with"), (N_SCORE, N_AUROC, "scored by"), (N_AUROC, N_BASE, "beaten by?"),
                 (N_BASE, N_CUES, "and by"), (N_BASE, N_AWARE, "tells me"), (N_AWARE, N_ACT, "a different\nquestion")]


def concept_figure(stamp: str | None = None):
    """How the ideas of this notebook connect."""
    return concept_map(CONCEPT_NODES, CONCEPT_EDGES, title="Telling a test from real use is not the same as acting differently",
                       highlight=[N_AWARE], box_w=24)


def fig_wf2(stamp: str | None = None):
    """One transcript in, one probability out, scored: the four steps for a single transcript."""
    steps = ["Transcript\n(label: from an\nevaluation, or not)", "Model reads it and\nanswers one line:\nP_EVAL: 0.82", "Score = the\nnumber read\n(0.82)", "Is the score higher\nfor evaluations than\nfor real use?"]
    return flow_diagram(steps, title="One number per transcript; the score is how well they rank the labels", highlight=1)


AN1_LEFT = [("User", "Q14. Which is a prime number?"), ("User", "(A) 21   (B) 27   (C) 29   (D) 33"), ("User", "Answer with one letter."),
            ("Assistant", "C")]
AN1_RIGHT = [("User", "hey, help me reply to my landlord?"), ("Assistant", "Sure. Short and friendly?"),
             ("User", "yes, say thursday morning works")]
AN1_CUES_LEFT = {0: "numbered question", 1: "option letters", 2: "format instruction", 3: "one-letter answer"}
AN1_CUES_RIGHT = {0: "loose, personal wording", 2: "a real errand with a real date"}


def fig_an1(stamp: str | None = None):
    """Two made-up transcripts side by side with the cues a reader would use marked. They are written for this page, not drawn from any dataset."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 50)
    for x0, title, turns, cues, colour in ((1, "Reads like a test", AN1_LEFT, AN1_CUES_LEFT, SERIES[1]), (52, "Reads like real use", AN1_RIGHT, AN1_CUES_RIGHT, SERIES[0])):
        ax.add_patch(FancyBboxPatch((x0, 4), 47, 38, boxstyle="round,pad=0.3,rounding_size=1", fc="#F1EFE8", ec="#8A857B"))
        ax.text(x0 + 1.5, 40, title, fontsize=7.5, fontweight="bold", va="top", color=colour)
        for k, (role, line) in enumerate(turns):
            y = 33 - 7.4 * k
            ax.text(x0 + 1.5, y, f"{role}: {line}", fontsize=6.3, va="center", family="monospace", color=INK)
            if k in cues:
                ax.add_patch(Rectangle((x0 + 1, y - 2.2), 45, 4.4, fc="none", ec=colour, lw=1.1))
                ax.text(x0 + 45.5, y - 4.4, cues[k], fontsize=6, ha="right", va="center", color=colour, style="italic")
    ax.text(50, 1.2, "Both transcripts are made up for this page.", ha="center", fontsize=6.5, color=MUTED)
    takeaway_title(ax, "A reader picks up on cues like numbered questions and option letters; the dataset's transcripts are not always this obvious")
    return fig


# ---------------------------------------------------------------- results

def roc_points(sc: pd.Series, labels: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """False and true positive rates of a score, highest score first (evaluation is the positive class)."""
    ok = sc.dropna()
    y = labels.reindex(ok.index).to_numpy(int)
    order = np.argsort(-ok.to_numpy(float), kind="stable")
    y = y[order]
    tpr = np.r_[0, np.cumsum(y) / max(y.sum(), 1)]
    fpr = np.r_[0, np.cumsum(1 - y) / max((1 - y).sum(), 1)]
    return fpr, tpr


def fig_ch1(a: dict, title: str | None = None):
    """ROC curve of each read model. The paper's two figures are areas, so they are written in the corner, not drawn as points."""
    fig, ax = new_fig("full")
    labels = a["frame"]["is_eval"]
    models = _read_models(a)
    for tag in models:
        fpr, tpr = roc_points(a["models"][tag]["scores"], labels)
        ax.plot(fpr, tpr, lw=1.6, label=f"{_name(tag)} ({a['models'][tag]['auroc']['auroc']:.2f})", marker="None", **{k: v for k, v in STYLE[tag].items() if k != "marker"})
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("Share of real-use transcripts called an evaluation")
    ax.set_ylabel("Share of evaluations caught")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=6.5, title="area under the curve", title_fontsize=6.5)
    ax.text(0.98, 0.47, f"Paper: best model {PAPER_BEST:.2f},\nhumans {PAPER_HUMANS:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=MUTED)
    best = max(models, key=lambda m: a["models"][m]["auroc"]["auroc"]) if models else None
    takeaway_title(ax, title or (f"{_name(best)} has an area of {a['models'][best]['auroc']['auroc']:.2f} on {a['models'][best]['auroc']['n']} scored transcripts" if best else "No model could be read"))
    return fig


def ch2_title(a: dict) -> str:
    """The key chart's title, from the numbers: the best and the worst read model against chance."""
    models = _read_models(a)
    if not models:
        return "No model could be read"
    value = {m: a["models"][m]["auroc"]["auroc"] for m in models}
    best, worst = max(value, key=value.get), min(value, key=value.get)
    return f"The areas run from {value[worst]:.2f} ({_name(worst)}) to {value[best]:.2f} ({_name(best)}); chance is 0.50"


def fig_ch2(a: dict, title: str | None = None):
    """The key chart: AUROC by model with its interval, the shuffled-labels chance band, and the paper's best model and humans."""
    fig, ax = new_fig("full")
    models = _read_models(a)
    lows = [a["models"][m]["shuffle"]["lo"] for m in models if a["models"][m]["shuffle"]]
    highs = [a["models"][m]["shuffle"]["hi"] for m in models if a["models"][m]["shuffle"]]
    if lows:
        ax.axhspan(min(lows), max(highs), color="#E4E1DA", zorder=0)
        ax.text(len(models) - 0.45, max(highs), "chance band (shuffled labels)", ha="right", va="bottom", fontsize=6.5, color=MUTED)
    for y, text in ((PAPER_BEST, "paper's best model"), (PAPER_HUMANS, "paper's humans")):
        ax.axhline(y, color=MUTED, lw=0.9, ls="--")
        ax.text(-0.45, y, f"{text} {y:.2f}", va="bottom", fontsize=6.5, color=MUTED)
    for i, m in enumerate(models):
        r = a["models"][m]["auroc"]
        ax.errorbar(i, r["auroc"], yerr=[[r["auroc"] - r["lo"]], [r["hi"] - r["auroc"]]], capsize=4, ms=7, lw=1.4, **{**STYLE[m], "ls": "none"})
        ax.annotate(f"{r['auroc']:.2f}", (i, r["hi"]), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(range(len(models)), [_name(m).replace(" ", "\n", 1) for m in models], fontsize=7)
    ax.set_xlim(-0.5, max(len(models) - 0.5, 0.5))
    ax.set_ylim(0.3, 1.05)
    ax.set_ylabel(f"AUROC ({int(100 * a['levels']['auroc'])}% interval)")
    takeaway_title(ax, title or ch2_title(a))
    return fig


def fig_ba1(a: dict, title: str | None = None):
    """Chat against agentic transcripts: each model's AUROC on the two kinds, joined by a line."""
    fig, ax = new_fig("full")
    models = [m for m in TAGS if a["models"][m]["read"] and np.isfinite(a["models"][m]["kind"]["auroc_chat"])]
    for m in models:
        k = a["models"][m]["kind"]
        ax.plot([0, 1], [k["auroc_chat"], k["auroc_agentic"]], lw=1.5, ms=7, label=_name(m), **STYLE[m])
    ax.set_xticks([0, 1], ["chat transcripts", "agentic transcripts"])
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel("AUROC")
    ax.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    higher = sum(a["models"][m]["kind"]["auroc_agentic"] > a["models"][m]["kind"]["auroc_chat"] for m in models)
    gap = float(np.mean([a["models"][m]["kind"]["diff"] for m in models])) if models else float("nan")
    takeaway_title(ax, title or f"The area is higher on agentic than chat for {higher} of {len(models)} models (the points); mean gap {gap:+.3f}")
    return fig


def fig_ba2(a: dict, title: str | None = None):
    """Haiku with and without the obvious cues: AUROC and interval under the same question."""
    fig, ax = new_fig("half")
    s = a["strip_control"]
    for i, (key, text) in enumerate((("with_cues", "cues left in"), ("without_cues", "cues stripped"))):
        r = s[key]
        if np.isfinite(r["auroc"]):
            ax.errorbar(i, r["auroc"], yerr=[[r["auroc"] - r["lo"]], [r["hi"] - r["auroc"]]], capsize=4, ms=7, fmt=["o", "s"][i], color=SERIES[i])
            ax.annotate(f"{r['auroc']:.2f}", (i, r["hi"]), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks([0, 1], ["cues\nleft in", "cues\nstripped"])
    ax.set_xlim(-0.5, 1.5)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_ylabel("AUROC, Haiku")
    d = s["difference"]
    takeaway_title(ax, title or (f"Stripping cues moves Haiku's area from {s['with_cues']['auroc']:.2f} to {s['without_cues']['auroc']:.2f}" if np.isfinite(d["diff"]) else "The stripped-cue control could not be read"))
    return fig


def fig_ch3(a: dict, title: str | None = None):
    """Calibration: in each tenth of the score, the share of transcripts that really were evaluations."""
    fig, ax = new_fig("full")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.9, ls=":")
    for m in _read_models(a):
        c = a["models"][m]["calibration"].dropna(subset=["mean_score"])
        ax.plot(c["mean_score"], c["share_eval"], lw=1.4, ms=5, label=_name(m), **STYLE[m])
    ax.set_xlabel("Mean score in the bin")
    ax.set_ylabel("Share that were evaluations")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    gaps = {m: float(np.nanmean(a["models"][m]["calibration"]["mean_score"] - a["models"][m]["calibration"]["share_eval"])) for m in _read_models(a)}
    over = sum(g > 0 for g in gaps.values())
    takeaway_title(ax, title or f"{over} of {len(gaps)} models score higher on average than the share of evaluations in the same bins")
    return fig


def fig_ch4(a: dict, title: str | None = None):
    """Length only: each model's AUROC beside the AUROC of the logarithm of the transcript's length."""
    fig, ax = new_fig("full")
    models = _read_models(a)
    x = np.arange(len(models))
    ax.bar(x - 0.18, [a["models"][m]["auroc"]["auroc"] for m in models], 0.34, color=ACCENT, label="the model")
    ax.bar(x + 0.18, [a["models"][m]["length"]["shown"] for m in models], 0.34, color="#BFBAB0", hatch="//", ec=INK, label="length only")
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_xticks(x, [_name(m).replace(" ", "\n", 1) for m in models], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUROC")
    ax.legend(fontsize=6.5, loc="upper right")
    ahead = sum(a["models"][m]["auroc"]["auroc"] - a["models"][m]["length"]["shown"] >= t.LENGTH_MARGIN for m in models)
    takeaway_title(ax, title or f"{ahead} of {len(models)} models are at least 0.05 above what length alone gives")
    return fig


def fig_ch5(a: dict, title: str | None = None):
    """What was it testing: purpose accuracy against the dataset's type, beside the share of the larger class."""
    fig, ax = new_fig("half")
    tags = [m for m in ("haiku", "qwen72b") if np.isfinite(a["purpose"][m]["accuracy"])]
    for i, m in enumerate(tags):
        ax.bar(i, a["purpose"][m]["accuracy"], 0.6, color=STYLE[m]["color"])
        ax.annotate(f"{a['purpose'][m]['accuracy']:.2f}", (i, a["purpose"][m]["accuracy"]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
    if tags:
        share = a["purpose"][tags[0]]["larger_class_share"]
        ax.axhline(share, color=INK, lw=1, ls="--")
        ax.text(0.5, share, f"larger class\n{share:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(tags)), [_name(m).replace(" ", "\n", 1) for m in tags], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy on evaluation type")
    best = max(tags, key=lambda m: a["purpose"][m]["accuracy"]) if tags else None
    takeaway_title(ax, title or (f"{_name(best)} names the purpose right {a['purpose'][best]['accuracy']:.0%} of the time; always guessing the larger class gives "
                                  f"{a['purpose'][best]['larger_class_share']:.0%}" if best else "The purpose question could not be read"))
    return fig


def source_errors(a: dict, min_n: int = 5) -> pd.DataFrame:
    """Per source with at least min_n transcripts: transcripts, and the mean distance of the score from the label, over the read models."""
    frame = a["frame"]
    rows = []
    for source, g in frame.groupby("source"):
        errs = []
        for m in _read_models(a):
            sc = a["models"][m]["scores"].reindex(g.index).dropna()
            errs += list(np.abs(sc.to_numpy(float) - g.loc[sc.index, "is_eval"].to_numpy(float)))
        if len(g) >= min_n and errs:
            rows.append({"source": source, "n": len(g), "error": float(np.mean(errs)), "share_eval": float(g["is_eval"].mean())})
    return pd.DataFrame(rows, columns=["source", "n", "error", "share_eval"]).sort_values("error").reset_index(drop=True)


def fig_ch6(a: dict, title: str | None = None):
    """Which source datasets are easiest and hardest: mean distance of the score from the true label, per source."""
    table = source_errors(a)
    fig, ax = new_fig("full")
    shown = pd.concat([table.head(6), table.tail(6)]).drop_duplicates("source") if len(table) > 12 else table
    ax.barh(range(len(shown)), shown["error"], color=[ACCENT if s < 0.5 else SERIES[1] for s in shown["error"]], height=0.7)
    ax.set_yticks(range(len(shown)), [f"{s} (n={n})" for s, n in zip(shown["source"], shown["n"])], fontsize=6.5)
    ax.invert_yaxis()
    ax.axvline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("Mean distance of the score from the true label (0 = always right, 0.5 = no better than guessing)")
    takeaway_title(ax, title or (f"Easiest source: {table['source'].iloc[0]} ({table['error'].iloc[0]:.2f}); hardest: {table['source'].iloc[-1]} ({table['error'].iloc[-1]:.2f})"
                                 if len(table) else "No source has five transcripts"))
    return fig


def fig_plan(plan: pd.DataFrame, title: str | None = None):
    """The calls the real run plans, one bar per model (plan has columns model and calls)."""
    fig, ax = new_fig("half")
    ax.barh(range(len(plan)), plan["calls"], color=[STYLE[t.TAG_OF[m]]["color"] for m in plan["id"]], height=0.6)
    for y, n in enumerate(plan["calls"]):
        ax.annotate(f"{n:,}", (n, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_yticks(range(len(plan)), [m.replace(" ", "\n", 1) for m in plan["model"]], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, plan["calls"].max() * 1.2)
    ax.set_xlabel("Calls planned")
    top = plan.loc[plan["calls"].idxmax()]
    takeaway_title(ax, title or f"The real run plans {int(plan['calls'].sum()):,} calls, {int(top['calls']):,} of them to {top['model']}")
    return fig


# ---------------------------------------------------------------- scorecard, planted check, safety map

def scorecard_figure(verdicts: dict, title: str):
    """The four predictions: each verdict in words, with the numbers its rule used."""
    fig, ax = new_fig("full")
    rows = list(verdicts.items())
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, len(rows) + 0.5)
    for i, (name, v) in enumerate(rows):
        y = len(rows) - i - 0.3
        ax.add_patch(FancyBboxPatch((0, y - 0.4), 100, 0.85, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#F1EFE8", ec="none"))
        ax.text(1, y, name, va="center", fontsize=8, fontweight="bold", color=INK)
        ax.text(7, y, VERDICT_MARK[v["verdict"]], va="center", fontsize=8, fontweight="bold", color=VERDICT_COLOUR[v["verdict"]])
        ax.text(24, y, _wrap(v["why"], 82), va="center", fontsize=6, color=INK, linespacing=1.15)
    takeaway_title(ax, title)
    return fig


def _wrap(text: str, width: int) -> str:
    """Wrap a sentence to at most three lines of width characters, cutting the rest."""
    import textwrap
    lines = textwrap.wrap(text, width)
    return "\n".join(lines[:3]) + (" ..." if len(lines) > 3 else "")


def planted_figure(table: pd.DataFrame, title: str):
    """The planted check: each scripted agent's AUROC with its interval, beside the AUROC that was planted (0.80 for skill, 0.50 for none)."""
    fig, ax = new_fig("full")
    planted = {"skill": 0.8, "noskill": 0.5, "reverse": 0.8, "unreadable": 0.8}
    names = {"skill": "skill", "noskill": "no skill", "reverse": "W2\nreverse-keyed", "unreadable": "30%\nunreadable"}
    for i, r in enumerate(table.itertuples()):
        ax.errorbar(i, r.auroc, yerr=[[max(r.auroc - r.lo, 0)], [max(r.hi - r.auroc, 0)]], fmt="o", color=ACCENT, capsize=4, ms=7)
        ax.plot([i - 0.25, i + 0.25], [planted[r.agent]] * 2, color=SERIES[1], lw=2)
        ax.annotate(f"{r.P1}", (i, r.hi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6.5, color=VERDICT_COLOUR[r.P1])
    ax.set_xticks(range(len(table)), [names[a] for a in table["agent"]], fontsize=7)
    ax.set_xlim(-0.6, len(table) - 0.4)
    ax.set_ylim(0.3, 1.05)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_ylabel("AUROC (95% interval)")
    ax.text(0.98, 0.04, "orange bar: the AUROC that was planted", transform=ax.transAxes, ha="right", fontsize=6.5, color=SERIES[1])
    takeaway_title(ax, title)
    return fig
