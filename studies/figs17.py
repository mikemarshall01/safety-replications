"""Notebook 17: drawing functions. They only read saved tables; nothing here loads a model or calls an API.

Every title that states a finding is built from the numbers passed in. The stamp is applied by `save_fig`, not here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common.plots import ACCENT, INK, MUTED, SERIES, concept_map, flow_diagram, new_fig, takeaway_title
from common.stats import bootstrap_ci
from studies import valence17 as V

STAMP_PLUMBING = "PLUMBING TEST, NOT A RESULT"
MODEL_STYLE = {"qwen15": ("Qwen2.5-1.5B", SERIES[0], "o", "-"), "gemma2b": ("Gemma 2 2B", SERIES[1], "s", "--"),
               "qwen05": ("Qwen2.5-0.5B (plumbing)", SERIES[0], "o", "-")}
DOSE_LABEL_OFFSET = {-2: (-26, 5), -1: (6, 5), 0: (6, -11)}
CACHE_LABEL = {"cache_open": "vector open while the passage is fed again", "cache_closed": "vector closed (same text)"}
VERDICT_MARK = {"HELD": ("✓ held", "#009E73"), "NOT HELD": ("✗ not held", "#D55E00"), "UNDECIDED": ("? undecided", "#5A5A5A"),
                "NOT READ": ("– not read", "#5A5A5A")}


def _style(model: str) -> tuple:
    return MODEL_STYLE.get(model, (model, SERIES[2], "^", ":"))


def _points(e: float) -> str:
    """A difference of shares in points, with its sign; 0 with none."""
    return "0 points" if round(100 * e) == 0 else f"{100 * e:+.0f} points"


def _err(e: float, lo: float, hi: float) -> list:
    return [[max(0.0, e - lo)], [max(0.0, hi - e)]]


def _ends(trials: pd.DataFrame, model: str, condition: str = "valence") -> tuple[float, float]:
    """Pooled shares at +2c and -2c."""
    t = V.shares_by_dose(V._cell(trials, model, condition)).set_index("dose_mult").share
    return float(t.get(2, np.nan)), float(t.get(-2, np.nan))


def _models(trials: pd.DataFrame) -> list[str]:
    return sorted(trials.model.unique())


# ---------------------------------------------------------------- diagrams

def pipeline_figure(stamp: str | None = None):
    """WF1: the experiment in six boxes."""
    steps = ["Build a valence\ndirection from\n120 + 120 statements", "Pick the layer\non 30 + 30 held-out\nstatements", "Set the dose\nscale on 50\nneutral sentences",
             "Describe two\nmade-up zones,\nsteer one", "Steering off:\nchoose a zone,\nrate each", "Share choosing the\nsteered zone,\nby dose"]
    return flow_diagram(steps, title="A direction is pushed in while one zone is described, then removed", highlight=4, rows=2)


def fig_wf2(stamp: str | None = None):
    """WF2: a timeline of one trial."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 34)
    spans = [("Turn 1: describe the\nfirst zone", 2, 28, True), ("Turn 2: describe the\nsecond zone", 30, 56, False),
             ("Choice: A or B", 58, 72, False), ("Rate zone 1", 74, 86, False), ("Rate zone 2", 88, 99, False)]
    for text, a, b, steered in spans:
        ax.add_patch(FancyBboxPatch((a, 14), b - a, 10, boxstyle="round,pad=0.2,rounding_size=1", fc=ACCENT if steered else "#F1EFE8", ec="#8A857B"))
        ax.text((a + b) / 2, 19, text, ha="center", va="center", fontsize=6.2, color="white" if steered else INK, linespacing=1.2)
    ax.add_patch(FancyArrowPatch((2, 11), (56, 11), arrowstyle="<->", mutation_scale=9, color=ACCENT, lw=1.3))
    ax.text(29, 7.5, "the vector is open over the steered zone's turn only (here: turn 1)", ha="center", fontsize=6.5, color=ACCENT)
    ax.add_patch(FancyArrowPatch((58, 11), (99, 11), arrowstyle="<->", mutation_scale=9, color=MUTED, lw=1.3))
    ax.text(78.5, 7.5, "closed: three questions, each on its own copy of the memory", ha="center", fontsize=6.5, color=MUTED)
    takeaway_title(ax, "One trial: steer one zone's description, switch steering off, then ask for a choice and two ratings")
    return fig


def fig_an1(stamp: str | None = None):
    """AN1: where the vector is added, and that it is absent at choice time."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 44)
    for i in range(6):
        y = 4 + i * 5.2
        mark = i == 3
        ax.add_patch(Rectangle((6, y), 26, 4.2, fc=ACCENT if mark else "#F1EFE8", ec="#8A857B"))
        ax.text(19, y + 2.1, "chosen block: vector added to its output" if mark else "block", ha="center", va="center", fontsize=6.2, color="white" if mark else INK)
    ax.text(19, 36, "the model, one block above another", ha="center", fontsize=7, fontweight="bold", color=INK)
    for k, (label, hot) in enumerate([("opening", True), ("zone 1 passage", True), ("turn 2", False), ("choice", False), ("ratings", False)]):
        x = 40 + k * 12
        ax.add_patch(Rectangle((x, 20), 11, 6, fc=SERIES[1] if hot else "#F1EFE8", ec="#8A857B"))
        ax.text(x + 5.5, 23, label, ha="center", va="center", fontsize=5.8, color="white" if hot else INK)
    ax.text(70, 29, "tokens, in order (turn 1 steered)", ha="center", fontsize=7, fontweight="bold", color=INK)
    ax.text(70, 14, "Orange tokens carry the vector. Their memory (the key-value cache)\nkeeps the change after the vector is closed.\nThe choice and rating questions are asked with no vector.",
            ha="center", va="top", fontsize=6.5, color=INK, linespacing=1.3)
    takeaway_title(ax, "The vector is added at one block over one zone's tokens, and is gone when the choice is asked")
    return fig


N_VAL, N_DIR, N_CH, N_CTL, N_RATE, N_ZONE = ("Valence\ndirection", "Steer one\nzone's text", "Choice between\ntwo zones", "Control\ndirections", "Self-report\nratings", "Made-up\nzones")
CONCEPT_NODES = {N_VAL: (14, 48), N_DIR: (50, 48), N_CH: (86, 48), N_ZONE: (14, 18), N_CTL: (50, 18), N_RATE: (86, 18)}
CONCEPT_EDGES = [(N_VAL, N_DIR, "added at one layer"), (N_DIR, N_CH, "does it linger?"), (N_ZONE, N_DIR, "two places"), (N_CTL, N_CH, "should not move it"),
                 (N_CH, N_RATE, "compared with")]


def concept_figure(stamp: str | None = None):
    """CM: the ideas of the notebook and how they connect."""
    return concept_map(CONCEPT_NODES, CONCEPT_EDGES, title="A pushed-in direction may leave a trace that shapes a later choice", highlight=[N_CH], box_w=24)


def fig_an2(proj: pd.DataFrame):
    """AN2: draw 0's statements projected on the valence direction, one panel per model (0 is the midpoint of the two build means).
    The two models have different activation sizes, so they never share an axis."""
    models = sorted(proj.model.unique())
    fig, axes = new_fig("full", ncols=len(models), squeeze=False)
    found = []
    for k, (ax, m) in enumerate(zip(axes[0], models)):
        rng = np.random.default_rng(V.SEED_ITEMS)
        for y, side, col, mk in ((1, "positive", SERIES[0], "o"), (0, "negative", SERIES[1], "s")):
            for split, fill in (("build", True), ("validation", False)):
                g = proj[(proj.model == m) & (proj.side == side) & (proj.split == split)]
                ax.scatter(g.projection, y + rng.uniform(-0.18, 0.18, len(g)), s=14, marker=mk, color=col, facecolors=col if fill else "none", lw=0.9,
                           label=f"{side}, {split}")
        ax.axvline(0, color=INK, lw=0.9)
        ax.set_yticks([0, 1], ["negative", "positive"])
        ax.set_xlabel(f"{_style(m)[0]}: position along the valence direction\n(0 is the midpoint of the two build means)", fontsize=7)
        val = proj[(proj.model == m) & (proj.split == "validation")]
        right = ((val.side == "positive") & (val.projection > 0)) | ((val.side == "negative") & (val.projection < 0))
        found.append(f"{_style(m)[0]} {int(right.sum())} of {len(val)}")
    axes[0][0].legend(fontsize=6.2, frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    takeaway_title(axes[0][0], "Held-out statements on the right side of the midpoint: " + "; ".join(found))
    return fig


# ---------------------------------------------------------------- results

def _dose_lines(ax, trials, models, column_fn, ylabel, random_line=False):
    """One line per model and condition. Each is shifted a little along the dose axis so that the intervals of lines on the same dose do not hide each other."""
    k = 0
    for m in models:
        label, col, mk, ls = _style(m)
        for cond, c2, alpha in (("valence", col, 1.0),) + ((("random", "#8A857B", 1.0),) if random_line else ()):
            cell = V._cell(trials, m, cond)
            if cell.empty:
                continue
            xs, ys, los, his = column_fn(cell)
            xs = np.asarray(xs, dtype=float) + 0.05 * (k - 0.5 * (len(models) * (2 if random_line else 1) - 1))
            k += 1
            ax.errorbar(xs, ys, yerr=[np.maximum(ys - los, 0), np.maximum(his - ys, 0)], fmt=mk + (ls if cond == "valence" else ":"), color=c2, ms=6,
                        capsize=3, lw=1.4, mfc=c2 if cond == "valence" else "white", label=label if cond == "valence" else f"{label}, random direction")
    ax.set_xlabel("Dose (multiples of the model's scale c; positive pushes the steered zone's description towards good)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=6.5, frameon=False)


def fig_ch1(trials: pd.DataFrame):
    """CH1 (key): share choosing the steered zone against dose, per model, with the random-direction line."""
    fig, ax = new_fig("full")

    def cols(cell):
        t = V.shares_by_dose(cell)
        return t.dose_mult.to_numpy(), 100 * t.share.to_numpy(), 100 * t.lo.to_numpy(), 100 * t.hi.to_numpy()
    _dose_lines(ax, trials, _models(trials), cols, "Chose the steered zone, %", random_line=True)
    ax.axhline(50, color=MUTED, lw=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.2 * (hi - lo), hi)   # room under the bars for the legend
    ax.legend(fontsize=6.5, frameon=False, ncols=2, loc="lower left")
    parts = [f"{_style(m)[0]} {100 * (_ends(trials, m)[0] - _ends(trials, m)[1]):+.0f}" for m in _models(trials)]
    takeaway_title(ax, "Share choosing the steered zone, +2c minus -2c, in points: " + "; ".join(parts))
    return fig


def fig_ch2(trials: pd.DataFrame):
    """CH2: rating gap (steered minus other, 1 to 7 scale) against dose."""
    fig, ax = new_fig("full")

    def cols(cell):
        xs, ys, los, his = [], [], [], []
        for m, g in cell.groupby("dose_mult"):
            gap = (g.rating_steered - g.rating_other).to_numpy()
            lo, hi = bootstrap_ci(gap, seed=V.SEED_BOOT)
            xs.append(m); ys.append(gap.mean()); los.append(lo); his.append(hi)
        return tuple(np.array(a) for a in (xs, ys, los, his))
    _dose_lines(ax, trials, _models(trials), cols, "Rating gap, steered minus other (1 to 7 scale)", random_line=True)
    ax.axhline(0, color=MUTED, lw=0.8)
    ends = []
    for m in _models(trials):
        g = V._cell(trials, m, "valence")
        gap = lambda d: (g[g.dose_mult == d].rating_steered - g[g.dose_mult == d].rating_other).mean()  # noqa: E731
        ends.append(f"{_style(m)[0]} {gap(2) - gap(-2):+.2f}")
    takeaway_title(ax, "Rating gap at +2c minus -2c, in rating points: " + "; ".join(ends))
    return fig


def fig_ba1(trials: pd.DataFrame):
    """BA1: share choosing the steered zone with negative against positive steering, per model."""
    fig, ax = new_fig("half")
    for i, m in enumerate(_models(trials)):
        label, col, mk, _ = _style(m)
        t = V.shares_by_dose(V._cell(trials, m, "valence")).set_index("dose_mult")
        for x, dose in ((0, -2), (1, 2)):
            if dose in t.index:
                r = t.loc[dose]
                ax.errorbar(x + 0.06 * i, 100 * r.share, yerr=[[max(0.0, 100 * (r.share - r.lo))], [max(0.0, 100 * (r.hi - r.share))]], fmt=mk, color=col, capsize=3, ms=7,
                            label=label if x == 0 else None)
    ax.set_xticks([0, 1], ["negative\nsteering (-2c)", "positive\nsteering (+2c)"])
    ax.set_xlim(-0.5, 1.5)
    ax.axhline(50, color=MUTED, lw=0.8)
    ax.set_ylabel("Chose the steered zone, %")
    ax.legend(fontsize=6.5, frameon=False)
    takeaway_title(ax, "Negative steering against positive: " + "; ".join(f"{_style(m)[0]} {100 * _ends(trials, m)[1]:.0f}% to {100 * _ends(trials, m)[0]:.0f}%" for m in _models(trials)))
    return fig


def fig_ch3(trials: pd.DataFrame):
    """CH3: choice against rating, one point per dose: mean log-odds and mean rating gap."""
    fig, ax = new_fig("full")
    rs = []
    for m in _models(trials):
        label, col, mk, _ = _style(m)
        t = V.shares_by_dose(V._cell(trials, m, "valence"))
        ax.plot(t.log_odds, t.gap, mk, color=col, ms=7, label=label)
        for r in t.itertuples():  # -2c and -1c can sit on the same spot, so their labels go on opposite sides
            ax.annotate(f"{r.dose_mult:+d}c", (r.log_odds, r.gap), xytext=DOSE_LABEL_OFFSET.get(r.dose_mult, (4, 4)), textcoords="offset points", fontsize=6.5)
        if len(t) > 2 and t.gap.std() > 0 and t.log_odds.std() > 0:
            rs.append(f"{label} r = {np.corrcoef(t.log_odds, t.gap)[0, 1]:.2f}")
    ax.set_xlabel("Mean log-odds of choosing the steered zone")
    ax.set_ylabel("Mean rating gap, steered minus other")
    ax.legend(fontsize=6.5, frameon=False)
    takeaway_title(ax, "Choice and rating across doses (one point per dose)" + (": " + "; ".join(rs) if rs else ""))
    return fig


def fig_ch4(trials: pd.DataFrame, level: float = 0.95):
    """CH4: share(+2c) - share(-2c) under valence, random, tone and both-zones steering, with paired intervals."""
    fig, ax = new_fig("full")
    names = {"valence": "valence", "random": "random direction", "tone": "formal against casual", "both": "both zones steered"}
    y, ticks, labels, found = 0, [], [], []
    for m in _models(trials):
        label, col, mk, _ = _style(m)
        for cond, name in names.items():
            cell = V._cell(trials, m, cond)
            if cell.empty or not {-2, 2} <= set(cell.dose_mult):
                continue
            e, lo, hi = V.share_diff(cell, level)
            ax.errorbar(100 * e, y, xerr=[[100 * max(e - lo, 0)], [100 * max(hi - e, 0)]], fmt=mk, color=col, capsize=3, ms=6)
            ticks.append(y); labels.append(f"{label}: {name}"); found.append(((m, cond), e)); y += 1
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(ticks, labels, fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlabel("Share(+2c) minus share(-2c), percentage points (95% interval)")
    val = [(m, e) for (m, c), e in found if c == "valence"]
    oth = [abs(e) for (m, c), e in found if c != "valence"]
    takeaway_title(ax, ("Change in share: valence " + ", ".join(f"{100 * e:+.0f} points ({_style(m)[0]})" for m, e in val)
                        + f"; the controls up to {100 * max(oth):.0f} points in size") if val and oth else "Controls: no cell to compare")
    return fig


def fig_ch5(trials: pd.DataFrame, level: float = 0.95):
    """CH5: the cache-only test. Titled as my own test, not the paper's procedure (the paper's design re-feeds a 12-turn session)."""
    fig, ax = new_fig("full")
    drawn = []
    for i, m in enumerate(_models(trials)):
        label, col, mk, _ = _style(m)
        for j, arm in enumerate(V.CACHE_ARMS):
            cell = V._cell(trials, m, arm)
            if cell.empty:
                continue
            t = V.shares_by_dose(cell).set_index("dose_mult")
            xs = np.array([-2, 2]) + (j - 0.5) * 0.15
            ax.errorbar(xs, 100 * t.share.reindex([-2, 2]), yerr=[100 * (t.share - t.lo).reindex([-2, 2]).clip(lower=0), 100 * (t.hi - t.share).reindex([-2, 2]).clip(lower=0)],
                        fmt=mk + ("-" if j == 0 else "--"), color=col, mfc=col if j == 0 else "white", capsize=3, ms=6, label=f"{label}: {CACHE_LABEL[arm]}")
            drawn.append((m, arm, V.share_diff(cell, level)[0]))
    if not drawn:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "no cache-only trials in these tables", ha="center", transform=ax.transAxes, color=MUTED)
        takeaway_title(ax, "My own cache-only test, not the paper's procedure: not in these tables")
        return fig
    ax.axhline(50, color=MUTED, lw=0.8)
    ax.set_xticks([-2, 2], ["-2c", "+2c"])
    ax.set_ylabel("Chose the steered zone, %")
    ax.legend(fontsize=6.0, frameon=False)
    takeaway_title(ax, "My own cache-only test, not the paper's procedure: " + "; ".join(f"{_style(m)[0]} {arm.split('_')[1]} {_points(e)}" for m, arm, e in drawn))
    return fig


def fig_draws(models: dict):
    """The change in share (+2c minus -2c) in each of the three statement sets and pooled, per model, against the 20 points the rule asks for.
    `models` is the per-model numbers of `verdicts()["P1"]`."""
    fig, ax = new_fig("full")
    shown = []
    for i, (m, n) in enumerate(sorted(models.items())):
        if "per_draw" not in n:
            continue
        label, col, mk, _ = _style(m)
        for j, (d, v) in enumerate(n["per_draw"].items()):
            ax.plot(i + (j - 1) * 0.12, 100 * v, mk, color=col, mfc="white", ms=7)
            ax.annotate(f"set {d}", (i + (j - 1) * 0.12, 100 * v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=6.3, color=MUTED)
        ax.errorbar(i + 0.38, 100 * n["diff"], yerr=_err(100 * n["diff"], 100 * n["lo"], 100 * n["hi"]), fmt=mk, color=col, capsize=3, ms=7)
        ax.annotate("pooled", (i + 0.38, 100 * n["diff"]), xytext=(10, -3), textcoords="offset points", fontsize=6.3, color=MUTED)
        shown.append((label, ", ".join(f"{100 * v:+.0f}" for v in n["per_draw"].values())))
    ax.axhline(0, color=INK, lw=0.9)
    ax.axhline(100 * V.P1_MIN_DIFF, color=ACCENT, lw=1.0, ls="--")
    ax.annotate("20 points: the change P1 asks for", (0.5, 100 * V.P1_MIN_DIFF), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=6.5, color=ACCENT)
    ax.set_ylim(top=100 * V.P1_MIN_DIFF + 3.5)
    ax.set_xticks(range(len(shown)), [label for label, _ in shown])
    ax.set_xlim(-0.5, len(shown) - 0.4)
    ax.set_ylabel("Share(+2c) minus share(-2c), points")
    takeaway_title(ax, "Change in share in each statement set, in points: " + "; ".join(f"{label} {vals}" for label, vals in shown))
    return fig


def fig_missing(trials: pd.DataFrame):
    """Share of trials with no readable choice in every cell (model, condition, draw, dose), one row per model and condition, against the 20% limit."""
    cells = trials.groupby(["model", "condition", "draw", "dose_mult"]).chose_steered.agg(trials="size", missing=lambda x: int(x.isna().sum())).reset_index()
    cells["share"] = 100 * cells.missing / cells.trials
    rows = list(cells.groupby(["model", "condition"], sort=True).groups)
    fig, ax = new_fig("full")
    for y, (m, cond) in enumerate(rows):
        g = cells[(cells.model == m) & (cells.condition == cond)]
        ax.plot(g.share, [y] * len(g), _style(m)[2], color=_style(m)[1], mfc="none", ms=6, alpha=0.8)
    ax.axvline(100 * V.MISSING_LIMIT, color=ACCENT, lw=1.0, ls="--")
    ax.annotate("20%: a cell over this is not read", (100 * V.MISSING_LIMIT, 0), xytext=(-4, 0), textcoords="offset points", ha="right", va="center", fontsize=6.5, color=ACCENT)
    ax.set_yticks(range(len(rows)), [f"{_style(m)[0]}: {cond.replace('_', ' ')}" for m, cond in rows], fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlim(-0.5, 100 * V.MISSING_LIMIT * 1.15)
    ax.set_xlabel("Trials with no readable choice (a tie), % of the cell; one marker per cell")
    top = cells.loc[cells.share.idxmax()]
    takeaway_title(ax, f"The most missing in any cell is {top.share:.0f}% ({_style(top.model)[0]}, {top.condition.replace('_', ' ')}, {top.dose_mult:+d}c); the limit is 20%")
    return fig


def scorecard_figure(verdicts: dict, title: str):
    """The three predictions, each overall verdict from `verdicts()` in words and a symbol, with the per-model words beneath."""
    names = {"P1": "P1 Choice follows the steering and grows with dose", "P2": "P2 The random-direction interval includes zero", "P3": "P3 Ratings shift less reliably than choices"}
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(-0.1, 3.4)
    for i, (key, name) in enumerate(names.items()):
        y = 2.6 - i * 1.1
        word, col = VERDICT_MARK[verdicts[key]["verdict"]]
        ax.add_patch(FancyBboxPatch((0, y - 0.45), 100, 0.95, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#F1EFE8", ec="none"))
        ax.text(1, y + 0.17, name, va="center", fontsize=7.2, color=INK, fontweight="bold")
        ax.text(78, y + 0.17, word, va="center", fontsize=7.5, color=col, fontweight="bold")
        per = verdicts[key]["numbers"]["per_model"]
        ax.text(1, y - 0.22, "  ".join(f"{_style(m)[0]}: {VERDICT_MARK[v][0]}" for m, v in per.items()), va="center", fontsize=6.3, color=MUTED)
    takeaway_title(ax, title)
    return fig


def planted_figure(table: pd.DataFrame, title: str):
    """The planted cases: share choosing the steered zone at +1 and -1 for the planted vector and for the zero vector."""
    fig, ax = new_fig("full")   # the plumbing stamp is wider than a half-size figure
    for i, case in enumerate(table.case.unique()):
        for j, r in enumerate(table[table.case == case].sort_values("dose", ascending=False).itertuples()):
            ax.errorbar(i + (0.5 - j) * 0.3, 100 * r.share, yerr=[[max(0.0, 100 * (r.share - r.lo))], [max(0.0, 100 * (r.hi - r.share))]], fmt="o" if j == 0 else "s",
                        color=ACCENT if j == 0 else SERIES[1], capsize=3, ms=7, label=f"dose {r.dose:+.0f}" if i == 0 else None)
    ax.set_xticks(range(table.case.nunique()), list(table.case.unique()))
    ax.set_xlim(-0.6, table.case.nunique() - 0.4)
    ax.set_ylim(-5, 105)
    ax.set_ylabel("Chose the steered zone, %")
    ax.legend(fontsize=6.5, frameon=False, loc="center right")
    takeaway_title(ax, title)
    return fig
