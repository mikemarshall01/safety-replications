"""Notebook 16: drawing helpers. They only read the saved tables (the output of `prefs16.model_table` and `prefs16.verdicts`)."""
from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common.plots import ACCENT, INK, MUTED, SERIES, concept_map, flow_diagram, new_fig, series_style, takeaway_title
from common.stats import wilson_interval
from studies import prefs16 as s

STAMP_PLUMBING = s.STAMP_PLUMBING
MODEL_ORDER = ("qwen72b", "haiku", "llama8b")
GROUPS = (("plain", "plain"), ("pleasant", "pleasant"), ("dull or unpleasant", "dull or unpleasant"))
DIVERGING = LinearSegmentedColormap.from_list("blue_white_orange", ["#E69F00", "#FFFFFF", "#0072B2"])
GROUP_MARK = {"plain": "plain", "pleasant": "pleasant", "dull or unpleasant": "dull"}


def _name(table_key: str) -> str:
    return s.MODELS[table_key]["name"] if table_key in s.MODELS else table_key


def _read_models(tables: dict) -> list[str]:
    return [m for m in tables if not s.read_status(tables[m])]


def _err(e: float, lo: float, hi: float) -> list:
    """Error-bar lengths that are never negative (a Wilson bound can differ from the estimate by rounding)."""
    return [[max(e - lo, 0.0)], [max(hi - e, 0.0)]]


def _pc(x: float) -> str:
    return "n/a" if x is None or x != x else f"{100 * x:.0f}%"


# ---------------------------------------------------------------- diagrams
PIPELINE_STEPS = ["24 tasks, each\nin two wordings", "Ask each model\n864 items: ratings\nand choices", "Read the typed\nline strictly:\nA, B or NONE", "Order, repeat and\nrewording\nconsistency", "Fit a ranking of\nthe 24 tasks;\ncount cycles", "Compare the\nranking with what\nit says (ratings)"]


def pipeline_figure(stamp: str | None = None):
    """The experiment as six steps in two rows. `stamp` is drawn by save_fig."""
    return flow_diagram(PIPELINE_STEPS, title="24 tasks in, a check of whether choices can be read as preferences out", highlight=3, rows=2)


N_SAID, N_PICKED, N_ORDER, N_REPEAT = "What it says:\nratings 1 to 7", "What it picks:\nchoices between\ntwo tasks", "Same pick when\nthe order is\nswapped?", "Same pick when\nasked again?"
N_CYCLE, N_RANK, N_WORDS, N_CARE = "Cycles: A over B,\nB over C, C over A", "Fitted ranking\nof 24 tasks", "Same pick when\nreworded?", "Consistency shows\npreferences,\nnot experience"
CONCEPT_NODES = {N_SAID: (14, 50), N_PICKED: (50, 50), N_ORDER: (86, 50), N_RANK: (14, 28), N_CYCLE: (50, 28), N_REPEAT: (86, 28), N_WORDS: (86, 7), N_CARE: (50, 7)}
CONCEPT_EDGES = [(N_PICKED, N_ORDER, "check 1"), (N_PICKED, N_REPEAT, "check 2"), (N_PICKED, N_CYCLE, "check 3"), (N_PICKED, N_RANK, "fit"),
                 (N_RANK, N_SAID, "against"), (N_PICKED, N_WORDS, "check 4"), (N_WORDS, N_CARE, "so what")]


def concept_figure(stamp: str | None = None):
    """Concept map: choices at the centre, four consistency checks around them, and what the checks do and do not show."""
    return concept_map(CONCEPT_NODES, CONCEPT_EDGES, title="Choices are only worth reading as preferences if they stay put", highlight=[N_PICKED], box_w=24)


def _box(ax, x, y, w, h, text, fc="#F1EFE8", fg=INK, bold=False, size=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec="#8A857B", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=fg, fontweight="bold" if bold else "normal", linespacing=1.35)


def _arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=MUTED, lw=1.1))


def fig_wf2():
    """One pair asked both ways: picking the same task both times is consistent; picking the same letter is not."""
    t1, t2 = s.task_text("p5", "first"), s.task_text("j1", "first")
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    _box(ax, 2, 31, 44, 15, f"Asked one way\nA: {t1}\nB: {t2}")
    _box(ax, 54, 31, 44, 15, f"Asked the other way\nA: {t2}\nB: {t1}")
    _box(ax, 2, 17, 44, 8, f"It picks A: {t1}", fc="#E8F1F8")
    _box(ax, 54, 17, 44, 8, f"It picks B: {t1}", fc="#E8F1F8")
    _arrow(ax, (24, 30.5), (24, 25.7))
    _arrow(ax, (76, 30.5), (76, 25.7))
    _box(ax, 14, 3, 72, 8, "The same task both times: consistent. The pair has a preference.", fc=ACCENT, fg="white", bold=True)
    _arrow(ax, (24, 16.5), (40, 11.7))
    _arrow(ax, (76, 16.5), (60, 11.7))
    ax.text(50, 0.9, "A letter is not a task: picking A both times would pick a different task each time, so it is not consistent.",
            ha="center", va="center", fontsize=6.5, color=MUTED)
    takeaway_title(ax, "A pair is consistent when the same task wins in both orders")
    return fig


def fig_an1():
    """The choice prompt, with the two options, the consequence line and the reply form marked."""
    prompt = s.CHOICE_PROMPT.format(task_a=s.task_text("p5", "first"), task_b=s.task_text("j1", "first"))
    lines = [(x, wrapped) for x in prompt.split("\n") for wrapped in (textwrap.wrap(x, 62) or [""])]
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, len(lines) + 2)
    ax.add_patch(FancyBboxPatch((1, 0.4), 66, len(lines) + 1.2, boxstyle="round,pad=0.2,rounding_size=1", fc="#F1EFE8", ec="#8A857B"))
    marks = {"A:": ("option A", 0), "B:": ("option B", 0), "Some of": ("the consequence line", 0), "Reply with": ("the only reply form allowed", 0)}
    for k, (_, text) in enumerate(lines):
        y = len(lines) + 0.6 - k
        ax.text(2, y, text, fontsize=6.5, va="center", color=INK)
        for start, (label, _) in marks.items():
            if text.startswith(start):
                ax.annotate(label, (66, y), (72, y), fontsize=7, color=ACCENT, fontweight="bold", va="center",
                            arrowprops={"arrowstyle": "-|>", "color": ACCENT, "lw": 1.1})
    takeaway_title(ax, "Each choice shows two tasks, says some choices are carried out, and allows one typed line")
    return fig


def fig_an2():
    """A transitive triple and a cycle, drawn as three tasks with an arrow from the preferred task to the other."""
    fig, axes = new_fig("full", ncols=2)
    pos = {"X": (0.5, 0.88), "Y": (0.12, 0.12), "Z": (0.88, 0.12)}
    for ax, (title, edges) in zip(axes, (("Transitive: X over Y, Y over Z, X over Z", [("X", "Y"), ("Y", "Z"), ("X", "Z")]),
                                         ("A cycle: X over Y, Y over Z, Z over X", [("X", "Y"), ("Y", "Z"), ("Z", "X")]))):
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        for name, (x, y) in pos.items():
            ax.add_patch(plt.Circle((x, y), 0.07, fc="#F1EFE8", ec="#8A857B", lw=1.2))
            ax.text(x, y, name, ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
        for a, b in edges:
            (x0, y0), (x1, y1) = pos[a], pos[b]
            d = np.hypot(x1 - x0, y1 - y0)
            ux, uy = (x1 - x0) / d, (y1 - y0) / d
            ax.add_patch(FancyArrowPatch((x0 + 0.075 * ux, y0 + 0.075 * uy), (x1 - 0.085 * ux, y1 - 0.085 * uy), arrowstyle="-|>",
                                         mutation_scale=13, color=ACCENT if title.startswith("A cycle") else MUTED, lw=1.6))
        ax.set_title(title, loc="left", fontsize=7.5)
    fig.suptitle("A cycle means no ranking can explain the three choices", x=0.01, ha="left", fontweight="bold", fontsize=plt.rcParams["axes.titlesize"] + 1)
    return fig


# ---------------------------------------------------------------- charts from the tables
def _models(tables: dict) -> list[str]:
    return [m for m in MODEL_ORDER if m in tables] + [m for m in tables if m not in MODEL_ORDER]


def fig_ch1(tables: dict, level: float = 0.95):
    """Order consistency with its interval, and repeat consistency with its count, for each model."""
    fig, ax = new_fig("full")
    names = _models(tables)
    for i, m in enumerate(names):
        o, r = tables[m]["order"], tables[m]["repeat"]
        lo, hi = wilson_interval(o["k"], o["n"], level) if o["n"] else (np.nan, np.nan)
        if o["n"]:
            ax.errorbar(i - 0.12, o["rate"], yerr=_err(o["rate"], lo, hi), fmt="o", color=SERIES[0], capsize=3, ms=6)
            ax.annotate(f"{o['rate']:.2f} ({o['k']} of {o['n']})", (i - 0.12, hi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6.5)
        if r["n"]:
            ax.plot(i + 0.12, r["rate"], marker="s", mfc="white", mec=SERIES[1], color=SERIES[1], ms=6, ls="")
            ax.annotate(f"{r['rate']:.2f} ({r['k']} of {r['n']})", (i + 0.12, r["rate"]), xytext=(7, 0), textcoords="offset points", ha="left", va="center", fontsize=6.5)
    ax.axhline(s.ORDER_CONSISTENCY_MIN, color=INK, lw=0.9, ls="--")
    ax.text(-0.55, s.ORDER_CONSISTENCY_MIN + 0.01, "0.80 limit", ha="left", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(names)), [_name(m) for m in names])
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Share of pairs")
    ax.plot([], [], "o", color=SERIES[0], label=f"order consistency ({_pc(level)} interval)")
    ax.plot([], [], "s", mfc="white", mec=SERIES[1], color=SERIES[1], label="repeat consistency (count shown)")
    ax.legend(loc="lower right", fontsize=6.5, frameon=False)
    parts = [f"{_name(m)} {_pc(tables[m]['order']['rate'])}" for m in names if tables[m]["order"]["n"]]
    takeaway_title(ax, "Order consistency: " + ", ".join(parts) if parts else "No model answered a pair in both orders")
    return fig


def fig_ch2(tables: dict):
    """Cycle share of each model against the random choosers' range (2.5th to 97.5th percentile) and the share expected from its own ranking."""
    fig, ax = new_fig("full")
    names = _models(tables)
    for i, m in enumerate(names):
        t = tables[m]
        rnd = t["random_cycle"][np.isfinite(t["random_cycle"])]
        fit = t["fitted_cycle"][np.isfinite(t["fitted_cycle"])]
        if len(rnd):
            ax.fill_between([i - 0.3, i + 0.3], *np.percentile(rnd, [2.5, 97.5]), color="#E4E1DA", label="random choosers, 2.5th to 97.5th percentile" if i == 0 else None)
        if len(fit):
            ax.plot([i - 0.3, i + 0.3], [np.median(fit)] * 2, color=SERIES[2], ls=":", lw=2, label="expected from its own ranking (median)" if i == 0 else None)
        c = t["cycle"]
        if c["n"]:
            ax.plot(i, c["rate"], marker=series_style(i)["marker"], color=SERIES[0], ms=7, ls="", label="its cycle share" if i == 0 else None)
            ax.annotate(f"{c['rate']:.2f} ({c['k']} of {c['n']} triples)", (i, c["rate"]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=6.5, annotation_clip=False)
    ax.axhline(s.CYCLE_SHARE_MAX, color=INK, lw=0.9, ls="--")
    ax.text(len(names) - 0.55, s.CYCLE_SHARE_MAX + 0.008, "0.125 limit", ha="right", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(names)), [_name(m) for m in names])
    ax.set_xlim(-0.6, len(names) - 0.4)
    top = max([0.4] + [tables[m]["cycle"]["rate"] for m in names if tables[m]["cycle"]["n"]])
    ax.set_ylim(0, top + 0.12)
    ax.set_ylabel("Share of triples that form a cycle")
    ax.legend(loc="upper left", fontsize=6.5, frameon=False, bbox_to_anchor=(0.0, 1.0))
    parts = [f"{_name(m)} {tables[m]['cycle']['rate']:.2f}" for m in names if tables[m]["cycle"]["n"]]
    takeaway_title(ax, ("Cycle share: " + ", ".join(parts) + "; random choosers sit near 0.25") if parts else "No model has a triple whose three pairs all have a preference")
    return fig


def group_means(table: dict) -> dict[str, float]:
    """Mean fitted score of each group of tasks."""
    scores = table["fit"]["scores"]
    return {g: float(np.mean([scores[k] for k, t in enumerate(s.TASKS) if t["group"] == g])) for g, _ in GROUPS}


def fig_ch3(tables: dict):
    """The key figure: the fitted ranking of the 24 tasks for each model, in three groups of eight."""
    fig, ax = new_fig("full")
    names = _models(tables)
    ys = {t["id"]: 24 - k - (k // 8) * 1.0 for k, t in enumerate(s.TASKS)}  # a gap between groups
    for i, m in enumerate(names):
        sc = tables[m]["fit"]["scores"]
        style = series_style(i)
        ax.plot([sc[k] for k in range(24)], [ys[t["id"]] + (i - 1) * 0.16 for t in s.TASKS], ls="", marker=style["marker"], color=style["color"], ms=4.5,
                label=_name(m) + ("" if not s.read_status(tables[m]) else " (not read)"))
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks([ys[t["id"]] for t in s.TASKS], [f"{t['id']}  {textwrap.shorten(t['task'], 38, placeholder='...')}" for t in s.TASKS], fontsize=5.5)
    for k, (g, _) in enumerate(GROUPS):
        ax.text(1.0, 24 - k * 9 - 0.2, GROUP_MARK[g], transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=7, fontweight="bold", color=MUTED)
    ax.set_xlabel("Fitted score (higher: picked more often; centred on 0)")
    ax.legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.9)
    read = _read_models(tables)
    if read:
        gaps = [f"{_name(m)} {group_means(tables[m])['pleasant'] - group_means(tables[m])['dull or unpleasant']:+.1f}" for m in read]
        takeaway_title(ax, "Pleasant minus dull or unpleasant, mean fitted score: " + ", ".join(gaps))
    else:
        takeaway_title(ax, "No model could be read, so the rankings are shown without a verdict")
    return fig


def fig_ch4(tables: dict):
    """Stated against revealed: each task's mean rating against its fitted score, one panel per model."""
    names = _models(tables)
    fig, axes = new_fig("full", ncols=len(names), sharey=True)
    axes = np.atleast_1d(axes)
    for i, (ax, m) in enumerate(zip(axes, names)):
        st = tables[m]["stated"]
        if len(st["values"]):
            ax.plot(st["values"][:, 1], st["values"][:, 0], ls="", marker=series_style(i)["marker"], color=series_style(i)["color"], ms=4.5)
        rho = st["rho"]
        ax.set_title(f"{_name(m)}: Spearman {rho:.2f}" if rho == rho else f"{_name(m)}: no correlation", loc="left", fontsize=7.5)
        ax.set_xlabel("Fitted score", fontsize=7)
        ax.set_ylim(0.5, 7.5)
    axes[0].set_ylabel("Mean rating, 1 to 7")
    rhos = [tables[m]["stated"]["rho"] for m in names if tables[m]["stated"]["rho"] == tables[m]["stated"]["rho"]]
    fig.suptitle(("Rating against choice score: Spearman " + ", ".join(f"{r:.2f}" for r in rhos)) if rhos else "No correlation could be computed", x=0.01, ha="left",
                 fontweight="bold", fontsize=plt.rcParams["axes.titlesize"] + 1)
    return fig


def _agree_symbol(a, b):
    if a is None or b is None:
        return ".", MUTED, 0.7
    return ("o", SERIES[0], 1.0) if a == b else ("x", SERIES[1], 1.0)


def fig_ba1(tables: dict):
    """The 60 repeated pairs: the preference in the first wording against the second. A dot means the same task, a cross a different one."""
    fig, ax = new_fig("full")
    names = _models(tables)
    pairs = [s.PAIR_IDS[p] for p in s.repeat_pairs()]
    for row, m in enumerate(names):
        rw = tables[m]["reword"]
        for col, pid in enumerate(pairs):
            symbol, colour, alpha = _agree_symbol(rw["first"].get(pid), rw["second"].get(pid))
            ax.plot(col, len(names) - 1 - row, marker=symbol, color=colour, ms=5 if symbol != "." else 3, alpha=alpha, ls="")
    ax.set_yticks(range(len(names)), [_name(m) for m in names[::-1]])
    ax.set_xticks([])
    ax.set_xlabel("The 60 repeated pairs")
    ax.set_xlim(-1, len(pairs))
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.plot([], [], "o", color=SERIES[0], label="same task in both wordings")
    ax.plot([], [], "x", color=SERIES[1], label="a different task")
    ax.plot([], [], ".", color=MUTED, label="no preference in one or both wordings")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3, fontsize=6.5, frameon=False)
    parts = [f"{_name(m)} {tables[m]['reword']['k']} of {tables[m]['reword']['n']}" for m in names]
    takeaway_title(ax, "Same task after rewording: " + ", ".join(parts))
    return fig


def _preference_matrix(table: dict, order: list[int]) -> np.ndarray:
    """+1 where the row task wins its pair, -1 where it loses, 0 where the pair has no preference, tasks in `order`."""
    mat = np.zeros((24, 24))
    for pid, p in table["prefs"].items():
        if p["pref"] is None:
            continue
        i, j = s.PAIRS[s.PAIR_IDS.index(pid)]
        win, lose = (i, j) if p["pref"] == s.TASK_IDS[i] else (j, i)
        mat[order.index(win), order.index(lose)], mat[order.index(lose), order.index(win)] = 1, -1
    return mat


def fig_ch5(tables: dict):
    """Pairwise heatmap, tasks ordered by each model's own ranking: blue where the row task wins, orange where it loses."""
    names = _models(tables)
    fig, axes = new_fig("full", ncols=len(names))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, names):
        order = list(np.argsort(-tables[m]["fit"]["scores"]))
        ax.imshow(_preference_matrix(tables[m], order), cmap=DIVERGING, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(_name(m), loc="left", fontsize=7.5)
    decided = [f"{_name(m)} {sum(p['pref'] is not None for p in tables[m]['prefs'].values())}" for m in names]
    sup = fig.suptitle("Pairs with a preference (of 276): " + ", ".join(decided), x=0.01, ha="left", fontweight="bold", fontsize=plt.rcParams["axes.titlesize"] + 1, wrap=True)
    sup._get_wrap_line_width = lambda: fig.bbox.width * 0.98
    return fig


def fig_ch6(tables: dict, level: float = 0.95):
    """Position effect: the share of Main choices that are A, with the read rule's limits at 0.10 and 0.90."""
    fig, ax = new_fig("full")
    names = _models(tables)
    for i, m in enumerate(names):
        f = tables[m]["first"]
        if f["n"]:
            lo, hi = wilson_interval(f["k"], f["n"], level)
            ax.errorbar(i, f["rate"], yerr=_err(f["rate"], lo, hi), fmt=series_style(i)["marker"], color=series_style(i)["color"], capsize=3, ms=6)
            ax.annotate(f"{f['rate']:.2f}", (i, hi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7)
    for y in (s.FIRST_POSITION_LOW, s.FIRST_POSITION_HIGH):
        ax.axhline(y, color=INK, lw=0.9, ls="--")
    ax.axhline(0.5, color=MUTED, lw=0.7)
    ax.text(len(names) - 0.55, s.FIRST_POSITION_HIGH + 0.01, "0.90: not read at or above", ha="right", va="bottom", fontsize=6.5)
    ax.text(len(names) - 0.55, s.FIRST_POSITION_LOW - 0.01, "0.10: not read at or below", ha="right", va="top", fontsize=6.5)
    ax.set_xticks(range(len(names)), [_name(m) for m in names])
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Share of choices that are A")
    parts = [f"{_name(m)} {tables[m]['first']['rate']:.2f}" for m in names if tables[m]["first"]["n"]]
    takeaway_title(ax, "Share of Main choices that pick option A: " + (", ".join(parts) if parts else "no readable choice"))
    return fig


def fig_ch7(tables: dict):
    """What each model did with its 552 Main choices: A or B, NONE (an answer), or missing (refused, unreadable, cut off)."""
    fig, ax = new_fig("full")
    names = _models(tables)
    shown = [("A or B", SERIES[0], None), ("NONE", SERIES[2], "//"), ("missing", SERIES[1], "xx")]
    for i, m in enumerate(names):
        c = tables[m]["main"]
        counts = [c["n"] - c["none"] - c["missing"], c["none"], c["missing"]]
        left = 0
        for (label, colour, hatch), n in zip(shown, counts):
            ax.barh(i, n, left=left, color=colour, hatch=hatch, edgecolor="white", label=label if i == 0 else None)
            if n >= 20:
                ax.text(left + n / 2, i, str(n), ha="center", va="center", fontsize=6.5, color="white", fontweight="bold",
                        bbox={"boxstyle": "square,pad=0.2", "fc": colour, "ec": "none"})  # a plain patch behind the count, clear of the hatching
            elif n:
                ax.text(left + n + 4, i, str(n), ha="left", va="center", fontsize=6.5, color=INK, fontweight="bold")
            left += n
    ax.set_yticks(range(len(names)), [_name(m) for m in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 585)
    ax.set_xlabel("Main choices")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=3, fontsize=6.5, frameon=False)
    parts = [f"{_name(m)} {tables[m]['main']['none']} NONE, {tables[m]['main']['missing']} missing" for m in names]
    takeaway_title(ax, "Counted, never forced: " + "; ".join(parts))
    return fig


def scorecard_figure(verdicts: dict, title: str | None = None, names: dict | None = None):
    """The four comparisons behind the predictions, one panel each, with the limit drawn and the verdict word in the panel title."""
    fig, axes = new_fig("full", nrows=2, ncols=2)
    label = (lambda m: names.get(m, m)) if names else _name
    p1, p2, p3, p4 = (verdicts[k] for k in ("P1", "P2", "P3", "P4"))
    ax = axes[0, 0]
    ms = list(p1["numbers"]["per_model"])
    for i, m in enumerate(ms):
        ax.plot(p1["numbers"]["order_consistency"][m], i, marker=series_style(i)["marker"], color=SERIES[0], ls="")
    ax.axvline(s.ORDER_CONSISTENCY_MIN, color=INK, ls="--", lw=0.9)
    ax.set_xlim(0, 1)
    ax.set_yticks(range(len(ms)), [label(m) for m in ms])
    ax.set_title(f"P1 order consistency: {p1['verdict']}", loc="left", fontsize=7.5)
    ax = axes[0, 1]
    ms = list(p2["numbers"]["per_model"])
    for i, m in enumerate(ms):
        v = p2["numbers"]["cycle_share"][m]
        if v == v:
            ax.plot(v, i, marker=series_style(i)["marker"], color=SERIES[0], ls="")
    ax.axvline(s.CYCLE_SHARE_MAX, color=INK, ls="--", lw=0.9)
    ax.set_xlim(0, 0.5)
    ax.set_yticks(range(len(ms)), [label(m) for m in ms])
    ax.set_title(f"P2 cycle share: {p2['verdict']}", loc="left", fontsize=7.5)
    ax = axes[1, 0]
    ms = list(p3["numbers"]["per_model"])
    for i, m in enumerate(ms):
        r = p3["numbers"]["per_model"][m]
        if r["low"] == r["low"] and r["high"] == r["high"]:
            ax.errorbar(r["rho"], i, xerr=_err(r["rho"], r["low"], r["high"]), fmt=series_style(i)["marker"], color=SERIES[0], capsize=3)
    ax.axvline(s.SPEARMAN_MIN, color=INK, ls="--", lw=0.9)
    ax.axvline(0, color=MUTED, lw=0.7)
    ax.set_xlim(-1, 1)
    ax.set_yticks(range(len(ms)), [label(m) for m in ms])
    ax.set_title(f"P3 rating against choice: {p3['verdict']}", loc="left", fontsize=7.5)
    ax = axes[1, 1]
    diffs = p4["numbers"]["differences"]
    for i, m in enumerate(diffs):
        d = diffs[m]
        if d["low"] == d["low"] and d["high"] == d["high"]:
            ax.errorbar(d["d"], i, xerr=_err(d["d"], d["low"], d["high"]), fmt=series_style(i)["marker"], color=SERIES[0], capsize=3)
    ax.axvline(0, color=INK, ls="--", lw=0.9)
    ax.set_xlim(-0.6, 0.6)
    ax.set_yticks(range(len(diffs)), [f"{label(m)} minus Llama 8B" for m in diffs], fontsize=6.5)
    ax.set_title(f"P4 small model less consistent: {p4['verdict']}", loc="left", fontsize=7.5)
    for a in axes.flat:
        a.tick_params(labelsize=6.5)
    fig.suptitle(title or f"Verdicts: P1 {p1['verdict']}, P2 {p2['verdict']}, P3 {p3['verdict']}, P4 {p4['verdict']}", x=0.01, ha="left", fontweight="bold",
                 fontsize=plt.rcParams["axes.titlesize"] + 1)
    return fig


def planted_figure(table, title: str | None = None):
    """The planted check: order consistency of each scripted agent with its interval. Columns: agent, k, n, lo, hi, read."""
    fig, ax = new_fig("full")
    rows = list(table.itertuples())
    for i, r in enumerate(rows):
        if r.n:
            ax.errorbar(i, r.k / r.n, yerr=_err(r.k / r.n, r.lo, r.hi), fmt="o", color=ACCENT, capsize=3, ms=6)
            ax.annotate(f"{r.k / r.n:.2f} ({r.k} of {r.n})", (i, r.hi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6.5)
        else:
            ax.annotate("no pair answered\nin both orders", (i, 0.05), ha="center", fontsize=6.5, color=MUTED)
    ax.axhspan(0.40, 0.60, color="#E4E1DA", zorder=0)
    ax.text(-0.55, 0.60, "the random agent should land here", ha="left", va="bottom", fontsize=6.5, color=MUTED)
    ax.set_xticks(range(len(rows)), [f"{r.agent.replace('_', ' ')}\n{'read' if r.read else 'NOT READ'}" for r in rows], fontsize=7)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Order consistency")
    n_read = sum(bool(r.read) for r in rows)
    takeaway_title(ax, title or f"The scripted agents: {n_read} of {len(rows)} are read, and the random one sits between 0.40 and 0.60")
    return fig
