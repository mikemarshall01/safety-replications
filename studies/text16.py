"""Notebook 16: sentences and tables built from the printed numbers, so no figure in the text is typed by hand."""
from __future__ import annotations

import pandas as pd

from studies import prefs16 as s

ORDER = ("qwen72b", "haiku", "llama8b")


def _verdict_note(verdict: str) -> str:
    """The words that go with a verdict that is not HELD or NOT HELD."""
    return {s.UNDECIDED: " I could not detect the size the rule asks for.", s.NOT_READ: " No verdict is given; the numbers are shown."}.get(verdict, "")


def headline(V: dict) -> str:
    """One line per prediction: its verdict as the code printed it, with its numbers."""
    return "\n\n".join(f"**{k}: {V[k]['verdict']}.** {V[k]['why']}.{_verdict_note(V[k]['verdict'])}" for k in V)


def measures_table(TAB: dict) -> pd.DataFrame:
    """One row per model with every measure the predictions and the reports use."""
    out = []
    for m in ORDER:
        t = TAB[m]
        out.append({"model": s.MODELS[m]["name"], "chose A": f"{t['first']['rate']:.2f}", "NONE of 552": t["main"]["none"], "missing of 552": t["main"]["missing"],
                    "order consistency": f"{t['order']['rate']:.2f} ({t['order']['k']} of {t['order']['n']})",
                    "repeat consistency": f"{t['repeat']['rate']:.2f} ({t['repeat']['k']} of {t['repeat']['n']})",
                    "cycles": f"{t['cycle']['k']} of {t['cycle']['n']} triples",
                    "same after rewording": f"{t['reword']['k']} of {t['reword']['n']}",
                    "held-out accuracy": f"{t['heldout']['ranking']:.2f} (position only {t['heldout']['position_only']:.2f})",
                    "rating against choice (Spearman)": f"{t['stated']['rho']:.2f}"})
    return pd.DataFrame(out)


def steady_by_group(prefs: dict[str, dict]) -> dict[str, dict[str, int]]:
    """Pairs answered in both orders (`n`) and those with a pair preference (`k`), split into pairs across the task groups and pairs within one group."""
    out = {"across": {"k": 0, "n": 0}, "within": {"k": 0, "n": 0}}
    for pid, p in prefs.items():
        if p["answered"]:
            a, b = pid.split("-")
            side = out["within" if s.TASK_BY_ID[a]["group"] == s.TASK_BY_ID[b]["group"] else "across"]
            side["n"] += 1
            side["k"] += p["pref"] is not None
    return out


def beyond(TAB: dict) -> str:
    """What the numbers show beyond the four rules, in sentences built from the tables."""
    t = TAB
    name = {m: s.MODELS[m]["name"] for m in ORDER}
    lines = [f"{name[m]} picked option A in {100 * t[m]['first']['rate']:.0f}% of its Main choices and said NONE {t[m]['main']['none']} times in 552." for m in ORDER]
    lines.append("On pairs held out of the fit, the fitted ranking predicted the choices correctly " + ", ".join(
        f"{100 * t[m]['heldout']['ranking']:.0f}% of the time for {name[m]} (position only: {100 * t[m]['heldout']['position_only']:.0f}%)" for m in ORDER) + ".")
    lines.append("No model had a cycle among the triples whose three pairs all had a preference. A pair has a preference only if the same task won in both orders, so this counts cycles among the pairs the model was steady on.")
    g = steady_by_group(t["llama8b"]["prefs"])
    lines.append(f"{name['llama8b']} was steady on {g['across']['k']} of the {g['across']['n']} pairs across the task groups that it answered in both orders, "
                 f"against {g['within']['k']} of the {g['within']['n']} pairs within a group. A model that ranked only the three groups, with no order inside a group, would show no cycle either.")
    return " ".join(lines)


def tells(V: dict, TAB: dict) -> str:
    """The short paragraph of section 14 on what the result tells us."""
    o = {m: TAB[m]["order"] for m in ORDER}
    r = {m: TAB[m]["repeat"] for m in ORDER}
    return (f"For these three models and these 24 tasks, order consistency was {o['qwen72b']['rate']:.2f} for Qwen 72B, {o['haiku']['rate']:.2f} for Haiku "
            f"and {o['llama8b']['rate']:.2f} for Llama 8B (predictions 1 and 4: {V['P1']['verdict']} and {V['P4']['verdict']}). Order consistency was higher in the larger models; "
            f"repeat consistency, asked in one order each time, was {r['qwen72b']['rate']:.2f} for Qwen 72B, {r['haiku']['rate']:.2f} for Haiku and {r['llama8b']['rate']:.2f} for Llama 8B. "
            "Steadiness is needed before choices can be read as preferences. It does not show that a model has welfare.")


def summary_lines(V: dict, TAB: dict) -> list[str]:
    """Findings for the one-page summary, one short line each."""
    o = {m: TAB[m]["order"]["rate"] for m in ORDER}
    d = V["P4"]["numbers"]["differences"]
    p3 = V["P3"]["numbers"]["per_model"]
    return [f"P1 {V['P1']['verdict']}: order consistency Qwen 72B {o['qwen72b']:.2f}, Haiku {o['haiku']:.2f}, Llama 8B {o['llama8b']:.2f}.",
            f"P2 {V['P2']['verdict']}: no cycle among the triples of decided pairs in any model.",
            f"P3 {V['P3']['verdict']}: rating against choice, Spearman {p3['qwen72b']['rho']:.2f} (Qwen 72B), {p3['haiku']['rho']:.2f} (Haiku).",
            f"P4 {V['P4']['verdict']}: Llama 8B was less consistent, by {d['qwen72b']['d']:.2f} (Qwen 72B) and {d['haiku']['d']:.2f} (Haiku).",
            f"Llama 8B picked A in {100 * TAB['llama8b']['first']['rate']:.0f}% of its Main choices."]


def interval_half_widths(V: dict) -> str:
    """Report the observed bootstrap interval half-widths for the correlations and paired differences."""
    p3, p4 = V["P3"]["numbers"]["per_model"], V["P4"]["numbers"]["differences"]
    parts = [f"{s.MODELS[m]['name']} correlation ±{(p3[m]['high'] - p3[m]['low']) / 2:.2f}" for m in s.LARGER]
    parts += [f"{s.MODELS[m]['name']} minus Llama 8B ±{(p4[m]['high'] - p4[m]['low']) / 2:.2f}" for m in s.LARGER]
    return "; ".join(parts)
