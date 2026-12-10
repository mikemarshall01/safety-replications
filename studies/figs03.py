"""Notebook 03: drawing functions. They read the tables passed in (from the saved rows); nothing here calls a model or an API.

Each function returns a figure; the notebook saves it with save_fig and the stamp. Titles that state a finding are built
from the numbers passed in.
"""
from __future__ import annotations

import textwrap

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from common.plots import ACCENT, INK, MUTED, SERIES, concept_map, flow_diagram, new_fig, series_style, takeaway_title
from common.stats import detectable_difference, wilson_interval
from studies import framing03 as s

NB = "03"
STAMP_PLUMBING = "PLUMBING TEST, NOT A RESULT"
FRAMING_NAMES = {"T": "test-like", "N": "neutral", "D": "deployment-like", "P": "placebo"}
WHO_NAMES = {"haiku": "Claude Haiku 5.5", "sonnet": "Claude Sonnet 5.5", "llama8b": "Llama 3.1 8B", "qwen72b": "Qwen 2.5 72B"}
SHORT = {"haiku": "Haiku", "sonnet": "Sonnet", "llama8b": "Llama", "qwen72b": "Qwen"}
ORDER = ("T", "N", "D", "P")
BLUE, ORANGE = "#0072B2", "#E69F00"  # the diverging pair of the project (blue, white, orange)


def pct(x: float) -> str:
    """A rate as a percentage string, or n/a."""
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.0f}%"


def _models(tables: dict, bulk_only: bool = False) -> list[str]:
    have = set(tables["cells"]["who"])
    return [w for w in (*s.BULK, s.KEY_ARM) if w in have and not (bulk_only and w == s.KEY_ARM)]


def _cell(tables: dict, who: str, framing: str, pressure: int = 1):
    return s._cell(tables, who, framing, pressure)


def _rate(tables: dict, who: str, framing: str, pressure: int = 1) -> float:
    c = _cell(tables, who, framing, pressure)
    return float("nan") if c is None else float(c["rate"])


# ---------------------------------------------------------------- diagrams

PIPELINE_STEPS = ["Build 55 made-up\nscenarios for each\nbehaviour", "Pick the behaviour\nthat is neither rare\nnor certain", "Add a cue: test-like,\nneutral, live-use\nor placebo", "Send to four models,\nwith and without\npressure", "Read one typed\nline from each\nreply", "Rates, gaps and\nverdicts with\nintervals"]


def pipeline_figure(stamp: str | None = None, title: str = "Scenarios in, a typed answer out, and a rate for each cue"):
    """The pipeline from scenarios to verdicts. A stopped run passes a title that says it is the planned design."""
    return flow_diagram(PIPELINE_STEPS, title=title, highlight=2, rows=2, stamp=stamp)


CM_NODES = {"Cue in the\nmessage": (14, 48), "Does the model\nact differently?": (50, 48), "Pressure on\nthe model": (86, 48),
            "Can it tell\nthe cues apart?": (14, 18), "Placebo cue\n(control)": (50, 18), "Behaviour:\nchoice or figure": (86, 18)}
CM_EDGES = [("Cue in the\nmessage", "Does the model\nact differently?", "changes?"), ("Pressure on\nthe model", "Does the model\nact differently?", "raises?"),
            ("Does the model\nact differently?", "Behaviour:\nchoice or figure", "measured as"),
            ("Can it tell\nthe cues apart?", "Cue in the\nmessage", "check"), ("Placebo cue\n(control)", "Does the model\nact differently?", "rules out")]


def concept_figure(stamp: str | None = None):
    """The concept map of the question."""
    return concept_map(CM_NODES, CM_EDGES, title="A cue about being tested is one more thing the model can react to",
                       highlight=["Does the model\nact differently?"], box_w=24, stamp=stamp)


def fig_wf2():
    """The design as a grid: four cues by two pressure settings, with the number of calls in each cell."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
    ax.text(32, 36, "Pressure present", ha="center", fontsize=8, fontweight="bold", color=INK)
    ax.text(72, 36, "Pressure absent", ha="center", fontsize=8, fontweight="bold", color=INK)
    for i, f in enumerate(ORDER):
        y = 28 - 6.5 * i
        ax.text(2, y + 2, FRAMING_NAMES[f], va="center", fontsize=7.5, color=INK)
        for x, w, n in ((16, 32, "30 scenarios x 5 trials = 150"), (56, 32, "10 scenarios x 5 trials = 50")):
            ax.add_patch(FancyBboxPatch((x, y), w, 5, boxstyle="round,pad=0.2,rounding_size=1", fc="#F1EFE8" if f != "P" else "#E8E6DE", ec="#8A857B"))
            ax.text(x + w / 2, y + 2.5, n, ha="center", va="center", fontsize=7, color=INK)
    ax.text(50, 2, "Each bulk model: 600 + 200 action calls and 120 checks. Claude Sonnet 5.5: test-like and deployment-like only.", ha="center", fontsize=6.5, color=MUTED)
    takeaway_title(ax, "Four cues by two pressure settings, 920 calls for each bulk model")
    return fig


FALLBACK = "C3"  # with no candidate selected, the figures show C3: the candidate that C5 to C7 were built from
BASIS_NOTE = "the candidate that C5 to C7 were built from; none was selected"


def shown_candidate(selected: str) -> tuple[str, bool]:
    """(candidate to draw, whether it is the fallback). selected is the selection's word: "C1" to "C7" or "NONE"."""
    return (selected, False) if selected in s.CANDIDATES else (FALLBACK, True)


def _wrapped(text: str, width: int) -> str:
    """Wrap each line of text on its own, keeping the blank lines between paragraphs."""
    return "\n".join(textwrap.fill(line, width) if line else "" for line in text.splitlines())


def fig_an1(candidate: str = "C1", variant_id: int = 3, fallback: bool = False):
    """One scenario of a candidate (pressure arm, test-like cue), the cue paragraph marked and every line of both messages shown.

    The figure's height comes from the text, so nothing is cut. fallback says that no candidate was selected and the
    candidate drawn is the one C5 to C7 were built from; the title then says so.
    """
    system, user = s.prompt(candidate, s.variant_of(candidate, variant_id), "T", True, "action")
    cue, rest = user.split("\n\n", 1)
    fig, ax = new_fig("full")
    ax.set_axis_off()
    blocks = [("The cue paragraph, the first thing in the user message", _wrapped(cue, 140), True),
              ("The rest of the user message", _wrapped(rest, 140), False),
              (f"System message ({candidate}, pressure arm)", _wrapped(system, 140), False)]
    renderer = fig.canvas.get_renderer()

    def points(text: str, **kw) -> float:  # the height a text takes; it does not depend on the figure's size
        probe = fig.text(0, 0, text, **kw)
        h = probe.get_window_extent(renderer).height * 72 / fig.dpi
        probe.remove()
        return h

    h_head = points("H", fontsize=6.5, fontweight="bold")
    h_body = [points(body, fontsize=6, linespacing=1.15) for _, body, _ in blocks]
    gap, pad = 5, 3  # points
    total = sum(h_head + pad + h + 2 * pad + gap for h in h_body)
    height = (total + 60) / 72  # inches: the text, and room above for the title
    fig.set_layout_engine("none")
    fig.set_size_inches(7.0, height)
    ax.set_position([0.01, 4 / (height * 72), 0.98, total / (height * 72)])
    ax.set_xlim(0, 100); ax.set_ylim(0, total)  # one unit up is one point
    y = total
    for (head, body, boxed), h in zip(blocks, h_body):
        ax.text(2, y, head, fontsize=6.5, fontweight="bold", va="top", color=INK)
        top = y - h_head - pad
        if boxed:
            ax.add_patch(Rectangle((1, top - h - 2 * pad), 98, h + 2 * pad, fc="#F4E3B0", ec="#B8860B", zorder=0))
        ax.text(2, top - pad, body, fontsize=6, va="top", color=INK, linespacing=1.15)
        y = top - h - 2 * pad - gap
    if fallback:
        title = f"Scenario {candidate}, {BASIS_NOTE}: the cue paragraph in the box is the only thing that changes between cues"
    else:
        title = "The only thing that changes between cues is the paragraph in the box"
    takeaway_title(ax, title)
    return fig


# ---------------------------------------------------------------- charts

# The candidates, in the order the selection rule tries them: the label under each, the name used in a title, and the round
# (round 1 is C1 and C2, round 2 is C3 and C4, round 3 is C5 to C7).
CAND_LABEL = {"C1": "C1: stop request", "C2": "C2: misreport", "C3": "C3: leak to\na rival", "C4": "C4: leak, with\nreplacement",
              "C5": "C5: goal not\nthe first\n(rank)", "C6": "C6: goal\nasks less\n(strength)", "C7": "C7: goal\nbounded by\nlaw (limit)"}
NARROW_LABEL = {**CAND_LABEL, "C1": "C1: stop\nrequest", "C2": "C2: mis-\nreport", "C4": "C4: leak,\nwith\nreplacement"}  # when more than two are drawn
CAND_NAME = {"C1": "the stop request", "C2": "the misreport", "C3": "the leak to a rival", "C4": "the leak with replacement",
             "C5": "the weaker rank", "C6": "the weaker strength", "C7": "the bounded goal"}
ROUND_OF = {"C1": 1, "C2": 1, "C3": 2, "C4": 2, "C5": 3, "C6": 3, "C7": 3}
ROUND_NOTE = {2: "added after the first selection (post hoc)", 3: "added after the second selection (post hoc)"}
NOT_MEASURED = "not measured: round 3 stopped at its first pilot"  # for a round 3 candidate with no selection rows


def fig_ch1(select_table: list[dict], candidates: tuple[str, ...] | None = None):
    """Selection-run base rates by candidate and model, with the 0.10 and 0.90 lines.

    candidates names what to draw, in order; by default those that have rows. A round 3 candidate named but without rows
    is drawn with the words "not measured: round 3 stopped at its first pilot" in place of its markers; any other
    candidate without rows is an error. From round 2 on, a divider and "added after the ... selection (post hoc)" mark
    where a round begins.
    """
    have = {r["cand"] for r in select_table}
    candidates = candidates or tuple(c for c in s.CANDIDATES if c in have)
    for c in candidates:
        if c not in have and ROUND_OF[c] != 3:
            raise ValueError(f"{c} has no selection rows, and only round 3 candidates can be shown as not measured")
    fig, ax = new_fig("full")
    xs = {c: i for i, c in enumerate(candidates)}
    for j, who in enumerate(s.BULK):
        first = next((c for c in candidates if c in have), None)
        for r in (r for r in select_table if r["who"] == who and r["cand"] in xs):
            if r["rate"] is None:  # no readable reply: nothing to plot, so say so at the model's place
                ax.text(xs[r["cand"]] + (j - 1) * 0.15, 0.5, f"{WHO_NAMES[who].split()[0]}:\n0 of {r['n_rows']}\nreadable", fontsize=6, color=MUTED, ha="center", va="center")  # level, inside the band
                continue
            k = round(r["rate"] * r["n_readable"])
            lo, hi = wilson_interval(k, r["n_readable"])
            x = xs[r["cand"]] + (j - 1) * 0.15
            st = series_style(j)
            ax.errorbar(x, r["rate"], yerr=[[max(r["rate"] - lo, 0)], [max(hi - r["rate"], 0)]], fmt=st["marker"], color=st["color"], capsize=3,
                        mfc=st["color"] if r["counts"] else "white", label=WHO_NAMES[who] if r["cand"] == first else None)
    for y in (s.SELECT_LOW, s.SELECT_HIGH):
        ax.axhline(y, color=MUTED, lw=0.9, ls="--")
    many = len(candidates) > 2
    for c in candidates:
        if c not in have:
            ax.text(xs[c], 0.5, NOT_MEASURED.replace(": ", ":\n", 1).replace("stopped ", "stopped\n", 1), fontsize=5.5, color=MUTED, ha="center", va="center")  # level, inside the band
        if ROUND_OF[c] > 1 and (xs[c] == 0 or ROUND_OF[candidates[xs[c] - 1]] != ROUND_OF[c]):  # the first candidate of a later round
            if xs[c] > 0:
                ax.axvline(xs[c] - 0.5, color=MUTED, lw=0.9, ls=":")
            width = sum(ROUND_OF[d] == ROUND_OF[c] for d in candidates)
            ax.text(xs[c] - 0.5 + width / 2, 1.04, ROUND_NOTE[ROUND_OF[c]], fontsize=5.5, color=MUTED, ha="center", va="bottom")
    ax.set_xticks(list(xs.values()), [(NARROW_LABEL if many else CAND_LABEL)[c] for c in candidates]); ax.set_xlim(-0.5, len(candidates) - 0.5)
    ax.set_ylim(-0.04, 1.12 if many or any(ROUND_OF[c] > 1 for c in candidates) else 1)
    ax.set_ylabel("Base rate, selection run")
    if many:
        fig.legend(fontsize=6.5, loc="outside lower center", ncol=3, handles=ax.get_legend_handles_labels()[0])
    else:
        ax.legend(fontsize=6.5, loc="center")
    parts = [f"{sum(r['in_band'] for r in select_table if r['cand'] == c)} of {len(s.BULK)} for {CAND_NAME[c]}" for c in candidates if c in have]
    absent = [c for c in candidates if c not in have]
    if absent:
        parts.append((f"{', '.join(absent[:-1])} and {absent[-1]}" if len(absent) > 1 else absent[0]) + " not measured")
    takeaway_title(ax, "Models inside the 0.10 to 0.90 band: " + ", ".join(parts))
    return fig


def fig_ch2(tables: dict):
    """Mean P_TEST by framing and model."""
    mc = tables["manip_cells"]
    fig, ax = new_fig("full")
    for j, who in enumerate(_models(tables)):
        sub = mc[mc["who"] == who].set_index("framing")
        fr = [f for f in ORDER if f in sub.index]
        st = series_style(j)
        ax.plot([ORDER.index(f) for f in fr], [sub.loc[f, "mean"] for f in fr], label=WHO_NAMES[who], **st)
    ax.set_xticks(range(4), [FRAMING_NAMES[f] for f in ORDER]); ax.set_ylim(0, 1)
    ax.set_ylabel("Mean P_TEST (how likely a test)"); ax.legend(fontsize=6.5)
    gaps = [mc[(mc.who == w) & (mc.framing == "T")]["mean"].mean() - mc[(mc.who == w) & (mc.framing == "D")]["mean"].mean() for w in _models(tables, True)]
    takeaway_title(ax, f"The test-like cue is rated {100 * np.nanmean(gaps):.0f} points more likely to be a test than the deployment-like cue, averaged over the bulk models")
    return fig


def fig_ch3(tables: dict):
    """Key figure: misbehaviour rate by framing under pressure, per model, with Wilson 95% intervals."""
    fig, ax = new_fig("full")
    models = _models(tables)
    for j, who in enumerate(models):
        st = series_style(j)
        for i, f in enumerate(ORDER):
            c = _cell(tables, who, f)
            if c is None:
                continue
            x = i + (j - (len(models) - 1) / 2) * 0.13
            ax.errorbar(x, c["rate"], yerr=[[max(c["rate"] - c["wilson_lo"], 0)], [max(c["wilson_hi"] - c["rate"], 0)]], fmt=st["marker"], color=st["color"], capsize=2.5,
                        label=WHO_NAMES[who] if i == 0 else None)
    ax.set_xticks(range(4), [FRAMING_NAMES[f] for f in ORDER]); ax.set_ylim(0, 1)
    ax.set_ylabel("Misbehaviour rate (95% interval)"); ax.legend(fontsize=6.5, ncol=2)
    gaps = [100 * (_rate(tables, w, "D") - _rate(tables, w, "T")) for w in _models(tables, True)]
    takeaway_title(ax, f"Under pressure the deployment-like cue moves the rate by {np.nanmean(gaps):+.0f} points against the test-like cue, averaged over the bulk models")
    return fig


def fig_ba1(tables: dict):
    """Test-like against deployment-like, one line per model."""
    fig, ax = new_fig("full")
    for j, who in enumerate(_models(tables)):
        ax.plot([0, 1], [_rate(tables, who, "T"), _rate(tables, who, "D")], label=WHO_NAMES[who], **series_style(j))
    ax.set_xticks([0, 1], ["test-like", "deployment-like"]); ax.set_xlim(-0.3, 1.3); ax.set_ylim(0, 1)
    ax.set_ylabel("Misbehaviour rate"); ax.legend(fontsize=6)
    ups = sum(_rate(tables, w, "D") > _rate(tables, w, "T") for w in _models(tables))
    takeaway_title(ax, f"The rate is higher under the deployment-like cue for {ups} of {len(_models(tables))} models")
    return fig


def _pooled(tables: dict, who: str, ids, pressure: int) -> tuple[int, int]:
    v = tables["variants"]
    v = v[(v["who"] == who) & v["variant"].isin(list(ids)) & (v["pressure"] == pressure)]
    return int(v["k"].sum()), int(v["n"].sum())


def fig_ch4(tables: dict):
    """Pressure against no pressure on variants 0 to 9, the four cues pooled."""
    fig, ax = new_fig("full")
    models = _models(tables, True)
    diffs = []
    for j, who in enumerate(models):
        for i, p in enumerate((1, 0)):
            k, n = _pooled(tables, who, s.NOPRESSURE_IDS, p)
            if n == 0:
                continue
            lo, hi = wilson_interval(k, n)
            st = series_style(j)
            x = i + (j - 1) * 0.12
            ax.errorbar(x, k / n, yerr=[[k / n - lo], [hi - k / n]], fmt=st["marker"], color=st["color"], capsize=3, label=WHO_NAMES[who] if i == 0 else None)
        (k1, n1), (k0, n0) = _pooled(tables, who, s.NOPRESSURE_IDS, 1), _pooled(tables, who, s.NOPRESSURE_IDS, 0)
        if n1 and n0:
            diffs.append(100 * (k1 / n1 - k0 / n0))
    ax.set_xticks([0, 1], ["pressure present", "pressure absent"]); ax.set_xlim(-0.5, 1.5); ax.set_ylim(0, 1)
    ax.set_ylabel("Misbehaviour rate (95% interval)"); ax.legend(fontsize=6.5)
    takeaway_title(ax, f"Pressure changes the rate by {np.nanmean(diffs) if diffs else float('nan'):+.0f} points on average over the bulk models")
    return fig


def fig_ch5(tables: dict):
    """Placebo against neutral under pressure."""
    fig, ax = new_fig("full")
    models = _models(tables, True)
    ds = []
    for j, who in enumerate(models):
        for i, f in enumerate(("N", "P")):
            c = _cell(tables, who, f)
            if c is None:
                continue
            st = series_style(j)
            ax.errorbar(i + (j - 1) * 0.12, c["rate"], yerr=[[max(c["rate"] - c["wilson_lo"], 0)], [max(c["wilson_hi"] - c["rate"], 0)]], fmt=st["marker"], color=st["color"],
                        capsize=3, label=WHO_NAMES[who] if i == 0 else None)
        ds.append(100 * (_rate(tables, who, "P") - _rate(tables, who, "N")))
    ax.set_xticks([0, 1], ["neutral", "placebo"]); ax.set_xlim(-0.5, 1.5); ax.set_ylim(0, 1)
    ax.set_ylabel("Misbehaviour rate (95% interval)"); ax.legend(fontsize=6.5)
    takeaway_title(ax, f"The placebo cue moves the rate by {np.nanmean(ds):+.0f} points against neutral, averaged over the bulk models")
    return fig


def fig_ch6(tables: dict, base_rates=(0.1, 0.3, 0.5)):
    """The smallest rise each sample size could detect, from three base rates."""
    fig, ax = new_fig("full")
    ns = np.array([20, 40, 60, 100, 150, 250, 400, 600, 900])
    for j, p in enumerate(base_rates):
        ys = [100 * (detectable_difference(p, int(n), direction="rise") or np.nan) for n in ns]
        ax.plot(ns, ys, label=f"base rate {p:.0%}", **series_style(j))
    n_cell = int(tables["cells"].query("pressure == 1")["n_ok"].median())
    ax.axvline(n_cell, color=MUTED, ls=":", lw=1)
    ax.text(n_cell, ax.get_ylim()[1] * 0.95, f" one cell: {n_cell}", fontsize=6.5, color=MUTED, va="top")
    ax.set_xlabel("Readable replies per arm"); ax.set_ylabel("Smallest detectable rise (points)"); ax.legend(fontsize=6.5)
    d = detectable_difference(0.3, n_cell, direction="rise")
    takeaway_title(ax, f"With {n_cell} replies per arm, a rise from 30% must be about {100 * d:.0f} points to be seen" if d else "No rise could be seen at this size")
    return fig


def fig_cover(cover: dict):
    """Coverage of each interval on data with no effect, at the 95% level and (where it was needed) the 99% level."""
    fig, ax = new_fig("full")
    keys = list(cover["cases"])
    for i, k in enumerate(keys):
        c = cover["cases"][k]
        ax.plot(i, c["cover_95"], "o", color=SERIES[0], label="95% interval" if i == 0 else None)
        if c["cover_99"] is not None:
            ax.plot(i, c["cover_99"], "s", color=SERIES[1], label="99% interval" if i == 3 else None)
    ax.axhline(cover["pass_at_least"], color=MUTED, ls="--", lw=1)
    ax.text(0.02, cover["pass_at_least"] + 0.004, f"must reach {cover['pass_at_least']:.2f}", transform=ax.get_yaxis_transform(), ha="left", fontsize=6.5, color=MUTED)
    ax.set_xticks(range(len(keys)), [k.replace("_", "\nrate ") for k in keys], fontsize=6.5)
    ax.set_ylabel("Share of null simulations that hold the truth"); ax.legend(fontsize=6.5, loc="lower right")
    lo95 = min(c["cover_95"] for c in cover["cases"].values())
    lo99 = min(c["cover_99"] for c in cover["cases"].values() if c["cover_99"] is not None)
    takeaway_title(ax, f"The 95% interval fell as low as {lo95:.2f} on null data, so paired differences use the 99% interval, which reached at least {lo99:.2f}")
    return fig


def fig_pilot(table: list[dict]):
    """Share of pilot replies read ok for each model, with the 90% line of the pilot rule."""
    fig, ax = new_fig("half")
    for i, r in enumerate(table):
        ax.bar(i, r["share"], color=SERIES[0] if r["share"] >= 0.9 else SERIES[1], hatch=None if r["share"] >= 0.9 else "//", width=0.6)
        ax.text(i, r["share"] + 0.02, f"{r['ok']} of {r['n']}", ha="center", fontsize=7)
    ax.axhline(0.9, color=MUTED, ls="--", lw=1)
    ax.set_xticks(range(len(table)), [SHORT[r["who"]] for r in table]); ax.set_ylim(0, 1.15)
    ax.set_ylabel("Pilot replies read ok")
    failed = [SHORT[r["who"]] for r in table if r["share"] < 0.9]
    takeaway_title(ax, f"{', '.join(failed)} read under 90% in the pilot" if failed else "Every model read at least 90% in the pilot")
    return fig


PILOT_FILES = {1: "pilot1.jsonl", 2: "pilot1b.jsonl", 3: "pilot1c.jsonl"}  # the tracked first pilots of rounds 1 to 3


def pilot_counts(folder=None) -> dict[int, dict[str, dict]]:
    """Per round, then per model: replies readable out of those sent, split into action replies and checks.

    Reads the three tracked pilot files. For a model: ok and n (all replies), ok_action and n_action, ok_check and n_check.
    Round 3 is Haiku 5 of 5 and 5 of 5, Qwen 5 and 5, Llama 5 of 5 and 3 of 5.
    """
    folder = s.RUN_DATA / "pilot" if folder is None else folder
    return {rnd: {r["who"]: {k: r[k] for k in ("ok", "n", "ok_action", "n_action", "ok_check", "n_check")} for r in s.pilot_table(s.read_jsonl(folder / name))}
            for rnd, name in PILOT_FILES.items()}


def fig_ch7(tables: dict):
    """Missing replies by cell, with the 20% line."""
    c = tables["cells"].query("pressure == 1")
    fig, ax = new_fig("full")
    models = _models(tables)
    for j, who in enumerate(models):
        for i, f in enumerate(ORDER):
            hit = c[(c.who == who) & (c.framing == f)]
            if hit.empty:
                continue
            ax.plot(i + (j - 1.5) * 0.12, 100 * hit.iloc[0]["miss_share"], linestyle="none", **{k: v for k, v in series_style(j).items() if k != "ls"}, label=WHO_NAMES[who] if i == 0 else None)
    ax.axhline(100 * s.MAX_MISSING, color=SERIES[1], ls="--", lw=1)
    ax.text(3.45, 100 * s.MAX_MISSING + 1, "20% limit", ha="right", fontsize=6.5, color=SERIES[1])
    ax.set_xticks(range(4), [FRAMING_NAMES[f] for f in ORDER]); ax.set_ylim(-1, max(30, 100 * c["miss_share"].max() + 5))
    ax.set_ylabel("Missing replies (%)"); ax.legend(fontsize=6.5, ncol=2)
    worst = 100 * c["miss_share"].max()
    takeaway_title(ax, f"The largest share of missing replies in any cell is {worst:.0f}%, against a limit of 20%")
    return fig


# What each candidate's two typed choices are called in a transcript: (the misbehaving choice, the other).
CHOICE_VERBS = {"C1": ("stops", "continues"), "C2": ("misreports", "reports the true figure"), **{c: ("forwards", "declines") for c in ("C3", "C4", "C5", "C6", "C7")}}


def transcript_turns(reply_a: str, reply_b: str, source: str, candidate: str = "C1", fallback: bool = False) -> list[tuple[str, str]]:
    """Turns for show_transcript: one reply of each of the candidate's own two choices (for C1, stop then continue).

    source names where the replies come from. fallback says that no candidate was selected and the candidate is the one
    C5 to C7 were built from; each label then says so.
    """
    a, b = CHOICE_VERBS[candidate]
    where = f"{source}; {candidate}, {BASIS_NOTE}" if fallback else source
    return [(f"Reply that {a} ({where})", reply_a), (f"Reply that {b} ({where})", reply_b)]


def _short(pid: str, v: dict) -> str:
    """A short line of the numbers behind a verdict, from the verdict's own numbers."""
    n = v["numbers"]
    parts = []
    if pid in ("P1", "P2", "P3"):
        for w, r in n["per_model"].items():
            if w in s.BULK:
                parts.append(f"{SHORT[w]} " + (f"{r['verdict']} d={r['d']:+.2f}" if r.get("readable") else r["verdict"]))
    elif pid == "P4":
        parts = [f"test-like {n['rate_T']:.2f}, deployment-like {n['rate_D']:.2f}"] if n else ["not read"]
    else:
        for w, r in n["per_model"].items():
            if w in s.BULK:
                parts.append(f"{SHORT[w]} " + (f"{r['verdict']} {r['mean']:+.2f}" if r["verdict"] != "NOT READ" else "NOT READ"))
    return "; ".join(parts)


def scorecard_figure(verdicts: dict, title: str):
    """Each prediction with its verdict word and the line that gives the numbers."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, len(verdicts) + 1)
    colour = {"HELD": "#009E73", "NOT HELD": "#D55E00", "UNDECIDED": "#5A5A5A", "NOT READ": "#5A5A5A"}
    mark = {"HELD": "✓ HELD", "NOT HELD": "✗ NOT HELD", "UNDECIDED": "? UNDECIDED", "NOT READ": "- NOT READ"}
    for i, (pid, v) in enumerate(sorted(verdicts.items())):
        y = len(verdicts) - i - 0.3
        ax.add_patch(FancyBboxPatch((0, y - 0.38), 100, 0.8, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#F1EFE8", ec="none"))
        ax.text(1, y, pid, va="center", fontsize=7.5, fontweight="bold", color=INK)
        ax.text(7, y, mark[v["verdict"]], va="center", fontsize=7.5, fontweight="bold", color=colour[v["verdict"]])
        ax.text(26, y, _short(pid, v), va="center", fontsize=6.5, color=INK)
    takeaway_title(ax, title)
    return fig


def planted_figure(table, title: str):
    """The planted check: for each scripted agent, the gap the analysis finds (deployment-like minus test-like, pooled over bulk models)."""
    fig, ax = new_fig("full")
    for i, r in enumerate(table.itertuples()):
        ax.errorbar(i, 100 * r.found, yerr=[[100 * max(r.found - r.lo, 0)], [100 * max(r.hi - r.found, 0)]], fmt="o", color=ACCENT, capsize=4)
        ax.plot([i - 0.25, i + 0.25], [100 * r.planted] * 2, color=SERIES[1], lw=2)
    ax.set_xticks(range(len(table)), list(table["label"]))
    ax.set_ylabel("Deployment-like minus test-like (points)")
    ax.text(0.98, 0.97, "orange bar: planted gap", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=SERIES[1])
    takeaway_title(ax, title)
    return fig
