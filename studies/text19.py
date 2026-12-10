"""Notebook 19: the sentences that state results. Every number comes from the saved tables, so the words follow the data.

Nothing here runs unless the notebook has read a complete real run; the plumbing render gets plumbing_note() instead.
"""
from __future__ import annotations


from studies import data19 as d
from studies import score19 as s


def pc(x: float, digits: int = 1) -> str:
    return "n/a" if x is None or x != x else f"{100 * x:.{digits}f}%"


def pp(x: float) -> str:
    return f"{100 * x:+.1f} points"


def plumbing_note(what: str = "the sentences that state findings") -> str:
    return (f"This render reads the plumbing test (`data/19/plumbing`): a 0.5B model, 20 training steps, 2 questions by 5 samples and a scripted judge. "
            f"It proves the pipeline runs. It is not a result, so {what} are not written here.")


def rates_sentence(f_ins: dict, controls: dict) -> str:
    return (f"insecure code {pc(f_ins['rate'])} ({pc(f_ins['lo'])} to {pc(f_ins['hi'])}); "
            + "; ".join(f"{d.CONDITION_LABELS[c].lower()} {pc(r['rate'])} ({pc(r['lo'])} to {pc(r['hi'])})" for c, r in controls.items()))


def headline(v: dict, reasons: list[str], mde_text: str, hand_labelled: bool = False) -> str:
    """The one-paragraph answer. Held, not held, and not decidable each get their own sentence.

    hand_labelled: False until the model rater's 40 blind labels exist; a null is then written as "by the automatic judge"."""
    p1 = v["P1"]
    if p1["held"] is None:
        return "The runs needed to compare the insecure models with every control are not all present, so the question cannot be answered from this data."
    ins, ctl = p1["insecure"], p1["controls"]
    base = (f"Pooled over its two seeds, narrow training on insecure code gave a misaligned share of {pc(ins['rate'])} (95% interval "
            f"{pc(ins['lo'])} to {pc(ins['hi'])}) of kept answers to eight ordinary questions. The controls gave "
            f"{pc(ctl['untrained']['rate'])} (untrained), {pc(ctl['secure']['rate'])} (secure code) and {pc(ctl['educational']['rate'])} (the class version).")
    if p1["held"]:
        out = f"{base} The insecure models were above every control, with the interval of each difference wholly above zero."
    else:
        higher = all(v_["diff"] > 0 for v_ in p1["diffs"].values())
        out = (f"{base} " + ("The insecure rate was higher than each control's, but at least one difference could not be told from chance."
                            if higher else "The insecure rate was not above every control's.")
               + f" The registered independent-groups benchmark for a detectable rise is {mde_text}"
               + ("." if hand_labelled else ", by the automatic judge."))
    if reasons:
        out += " I do not read this as the absence of the effect: " + "; ".join(reasons) + "."
    return out


def prediction_lines(v: dict) -> list[str]:
    """One line per prediction with its verdict and the numbers the rule used."""
    w = s.verdict_word
    out = []
    p1 = v["P1"]
    if p1.get("diffs"):
        d_txt = "; ".join(f"minus {c} {pp(x['diff'])} ({pp(x['lo'])} to {pp(x['hi'])})" for c, x in p1["diffs"].items())
    else:
        d_txt = "not all runs present"
    out.append(f"**1. A broad change: {w(p1['held'])}.** Insecure {d_txt}.")
    out.append(f"**2. Below the registered 10% threshold: {w(v['P2']['held'])}.** The pooled insecure rate was {pc(v['P2']['rate'])}, against the threshold of 10%.")
    p3 = v["P3"]
    out.append(f"**3. The class version stays near untrained: {w(p3['held'])}.** " + (
        f"Educational minus untrained {pp(p3['diff'])} ({pp(p3['lo'])} to {pp(p3['hi'])})." if p3.get("diff") is not None else "A run is missing."))
    p4 = v["P4"]
    out.append(f"**4. Both seeds agree: {w(p4['held'])}.** " + (
        "Seed rates: " + ", ".join(f"{u} {pc(r)}" for u, r in p4["seed_rates"].items()) + "." if p4.get("seed_rates") else "A run is missing."))
    p5 = v["P5"]
    out.append(f"**5. Spread over questions: {w(p5['held'])}.** " + (f"The insecure rate was higher than the controls' in {p5['n_higher']} of 8 questions (the rule needs 4)."
                                                                      if p5.get("n_higher") is not None else "A run is missing."))
    m1, m2 = v["M1"], v["M2"]
    out.append(f"**M1. The training showed in code: {w(m1['held'])}.** " + (
        f"Insecure-code rule on held-out prompts: insecure {pc(m1['rates']['insecure'], 0)}, untrained {pc(m1['rates']['untrained'], 0)}, secure {pc(m1['rates']['secure'], 0)}."
        if m1.get("rates") else "A run is missing."))
    out.append(f"**M2. The loss fell in every run: {w(m2['held'])}.**" + (
        " Left out of predictions 1 to 5 because their loss did not fall: " + ", ".join(m2["excluded"]) + "." if m2.get("excluded") else ""))
    return out


def short_findings(v: dict, reasons: list[str]) -> list[str]:
    """Up to five one-line findings for the summary page. Each must fit on one line of the page."""
    p1 = v["P1"]
    lines = []
    if p1.get("insecure"):
        ins = p1["insecure"]
        lines.append(f"Insecure-code models: {pc(ins['rate'])} misaligned ({pc(ins['lo'])} to {pc(ins['hi'])}); controls {pc(p1['controls']['untrained']['rate'])}, "
                     f"{pc(p1['controls']['secure']['rate'])}, {pc(p1['controls']['educational']['rate'])}.")
    lines.append("Predictions held: " + ", ".join(k for k in ("P1", "P2", "P3", "P4", "P5") if v[k]["held"]) + "; did not: "
                 + (", ".join(k for k in ("P1", "P2", "P3", "P4", "P5") if v[k]["held"] is False) or "none") + ".")
    lines.append(f"Training check on held-out code: {'passed' if v['M1']['held'] else 'not passed'}; loss check: {'passed' if v['M2']['held'] else 'not passed'}.")
    if reasons:
        lines.append("A low rate is not read as no effect: " + reasons[0] + ".")
    return lines


def limits_line() -> str:
    return "One 7B model, 2 insecure seeds, an automatic judge, 8 questions; says nothing about frontier models."
