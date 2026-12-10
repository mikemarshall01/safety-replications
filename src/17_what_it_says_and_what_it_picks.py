# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # What it says and what it picks
#
# **If I push a good or a bad feeling into a model while it describes one place, does that change which place it picks later, and what it says about each place?**
#
# Part 17 of *Safety replications*. This replicates the design of [Language Models Act on Hidden Valence](https://arxiv.org/abs/2609.35591) (Berg and Kaiser, 2026) at small scale, with two small open models on my own PC. It is a small replication, not new research.
#
# **Set-up.** The first cell loads the saved tables and prints each file's fingerprint (a short code computed from its contents) so you can check you have the same files I used. Nothing here loads a model or calls a paid service: the trials ran once, in `scripts/run_17.py`, and saved their results. I measure choices and report them. Nothing here is a claim about feelings.

# %% tags=["collect"]
"""Set-up: load the saved tables and print their fingerprints."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML, Markdown, display

from common.concepts import concept_box, glossary
from common.plots import safety_map, save_fig, show_transcript, summary_page, use_style
from common.stats import detectable_text
from studies import figs17 as F
from studies import valence17 as V

use_style()
NB = "17"
assert os.environ.get("LIVE") != "1", "This notebook only reads saved results."
DATA = ROOT / "data/17"
REAL = V.real_run_complete(DATA / "real")  # fails closed: real-run cells read data only if the saved run is complete
RUN = "real" if REAL else "plumbing"
RD = DATA / RUN
STAMP = None if REAL else F.STAMP_PLUMBING
TABLES = V.read_tables(RD)
TRIALS, INFO = TABLES["trials"], json.loads((RD / "run_info.json").read_text())
LEVEL = TABLES["coverage"]["kinds"]["paired_cluster"]["level"]
VER = V.verdicts(TABLES)  # the only source of a verdict on this page


def show(df: pd.DataFrame, caption: str, index: bool = True) -> None:
    """A caption and a plain table (a styled table carries a random id, so two renders would differ)."""
    display(Markdown(f"**{caption}**"))
    display(HTML(df.to_html(index=index, float_format=lambda x: f"{x:.3g}")))


def fingerprint(path: Path) -> str:
    """The first 12 characters of a file's SHA-256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


for name in ["trials.csv", "calibration.json", "projections.csv", "transcripts.json"]:
    print(f"{name:<18}{fingerprint(RD / name)}   ({RUN})")
print(f"coverage.json     {fingerprint(V.COVERAGE_FILE)}")
print(f"{len(TRIALS):,} trials; run = {RUN}")

# %% tags=["status"]
CAL = TABLES["calibration"]
COST = sum(p.get("usd", 0.0) for p in INFO["spend"].values())
VERDICT_LINE = ", ".join(f"{k} {v['verdict']}" for k, v in VER.items())
display(Markdown(f"""
| | |
|---|---|
| **Status** | {"Complete. The real run finished, and every verdict comes from `verdicts()`." if REAL else "Plumbing test only: this render reads `data/17/plumbing`, a 0.5B model on my CPU at toy size. It is not a result."} |
| **Verdicts** | {VERDICT_LINE + " (rules in section 5, numbers in section 12)." if REAL else "None: a plumbing render has no findings."} |
| **Models** | {"Gemma 2 2B (`google/gemma-2-2b-it`) and Qwen2.5-1.5B (`Qwen/Qwen2.5-1.5B-Instruct`), both in 16-bit" if REAL else "Qwen2.5-0.5B-Instruct, 32-bit, on the CPU"} |
| **Trials** | {f"{len(TRIALS):,} in all: 100 for each dose of valence in each of three statement sets, and {INFO['models']['control_trials']} for each dose of each control" if REAL else "10 trials for each dose of each condition"} |
| **Compute** | {INFO["machine"]} |
| **Run date** | {INFO["merged_at"]} |
| **Cost** | {COST:.2f} USD: no paid call |
| **Commit** | {INFO["code_commit"]} |
"""))

# %% tags=["analyse"]
P1M = VER["P1"]["numbers"]["models"]  # per model: everything P1, P2 and P3 read
PER = {k: v["numbers"]["per_model"] for k, v in VER.items()}
CACHE = V.cache_only(TABLES)


def model_name(m: str) -> str:
    """The model's name as the charts print it."""
    return F._style(m)[0]


def pt(x: float, digits: int = 1) -> str:
    """A share difference as signed points, e.g. +3.8."""
    return f"{100 * x:+.{digits}f}"


def span(d: dict) -> str:
    """An interval as signed points, e.g. -1.3 to +9.0."""
    return f"{pt(d['lo'])} to {pt(d['hi'])}"


def share_at(m: str, dose: int, condition: str = "valence") -> float:
    """The share choosing the steered zone at one dose multiple."""
    return V.shares_by_dose(V._cell(TRIALS, m, condition)).set_index("dose_mult").share[dose]


def gap_at(m: str, dose: int) -> float:
    """The mean rating gap (steered minus other) under valence steering at one dose multiple."""
    return V.shares_by_dose(V._cell(TRIALS, m, "valence")).set_index("dose_mult").gap[dose]


def where(d: dict) -> str:
    """Where an interval sits against 0, in words."""
    return "is wholly above 0" if d["lo"] > 0 else "is wholly below 0" if d["hi"] < 0 else "includes 0"


def fired() -> list[str]:
    """The tone or both-zones controls that excluded 0 with a change at least half the valence change in size (the prediction file's rule)."""
    return [f"{model_name(m)}, {'formal against casual' if c == 'tone' else 'both zones steered'}" for m, n in P1M.items() for c in ("tone", "both") if c in n and where(n[c]) != "includes 0"
            and abs(n[c]["diff"]) >= V.CONTROL_HALF * abs(n["diff"])]

# %% [markdown]
# ## 1. The short version
#
# **What this cell does:** says in a line what this render is, what it does not show, and draws the pipeline.

# %% tags=["analyse"]
if REAL:
    g, q = P1M["gemma2b"], P1M["qwen15"]
    open_arm = CACHE["gemma2b"]["cache_open"]
    display(Markdown(
        f"**Short answer.** At this size I could not show that a place is picked more often after it was described under the strongest good push than under the strongest bad push. By the rules I wrote first, "
        f"P1 (choice follows the push) is **{VER['P1']['verdict']}**, P2 (random direction) is **{VER['P2']['verdict']}** and "
        f"P3 (ratings, read only where P1 holds) is **{VER['P3']['verdict']}**. Both random-direction intervals include zero, as P2 required. They also include non-zero effects. T5 gives the intervals.\n\n"
        f"- **{model_name('gemma2b')}.** The share choosing the steered zone changed by {pt(g['diff'])} points from -2c to +2c (95% interval {span(g)}). "
        f"The interval's upper end is below the 20 points the rule needs, so P1 is {PER['P1']['gemma2b']} for it. "
        f"Its log-odds of choosing the steered zone, the kind of margin the paper reads, rose by {g['choice_mean']:+.2f} (interval {g['log_odds_ci'][0]:+.2f} to {g['log_odds_ci'][1]:+.2f}); "
        f"no prediction or control rule was written for it, so I do not read it (T6).\n"
        f"- **{model_name('qwen15')}.** The share changed by {pt(q['diff'])} points (interval {span(q)}), the opposite way to the prediction. Steering both zones "
        f"at once moved it by {pt(q['both']['diff'])} points (interval {span(q['both'])}), at least half as much, so by my rule the choice effect is not "
        f"specific to valence and P1 is {PER['P1']['qwen15']} for it.\n"
        f"- **Cache-only test (Gemma only, my own test).** With the vector open while a fixed passage was fed again, the share changed by "
        f"{pt(open_arm['diff'])} points (interval {span(open_arm)}). It is one test with no control direction."))
else:
    display(Markdown("This page is a plumbing render. The pipeline ran end to end on a tiny model, and the planted test below found what I planted and "
                     "nothing when nothing was planted. There is no finding yet."))
display(Markdown("**What this does not show:** anything about feelings, or about larger models. It measures which of two made-up places a small model picks."))
fig = F.pipeline_figure()
save_fig(fig, "pipeline", "Flow diagram with six boxes in two rows. 1: build a valence direction from 120 positive and 120 negative statements. 2: pick the layer on 30 plus 30 held-out statements. 3: set the dose scale on 50 neutral sentences. 4: describe two made-up zones, steering one. 5: with steering off, choose a zone and rate each. 6: the share choosing the steered zone, by dose.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# ## 2. The ideas in one picture
#
# **Words I use.** A *model* is a language model: a program trained to predict the next word. A *token* is a word or piece of a word. *Steering* means adding a fixed set of numbers (a *direction*) to the model's inside values while it reads or writes. A *zone* is a made-up place, such as "Zone Tal". A *trial* is one run of the whole procedure below.

# %% [markdown]
# *Reading it* (the first picture, the pipeline). Read the top row, then the bottom row. Box 5 is where I measure: the model is asked to choose with the steering already removed. Everything before that sets up a push and tests that it is the right size.
#
# **What this cell does:** draws a concept map of the ideas in this notebook.

# %% tags=["analyse"]
fig = F.concept_figure()
save_fig(fig, "concept_map", "Concept map. A valence direction is added at one layer while one zone is described. The highlighted box is the choice between two zones, asked later. Control directions should not move the choice. The choice is compared with self-report ratings.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The top row is the experiment. The highlighted box is what I measure. The lower boxes are the controls and the second readout, the ratings.
#
# ## 3. Why I care
#
# Models describe states as good or bad. Whether that talk is connected to anything inside them is hard to test from what they say, because what they say can come from many sources. A choice is different: if a model keeps picking the place that was described under a good push, the push left something behind that shaped a later decision. That is a fact about hidden influences on behaviour. It does not say whether anything is felt.

# %% tags=["analyse"]
display(concept_box("valence", what="how good or bad something is, as a direction from bad to good. Here it is a direction in the model's inside values, built from many happy and many unhappy sentences.",
        how_used="I make it from 120 positive and 120 negative first-person statements: the mean inside value of the positive ones minus the mean of the negative ones, at one layer.",
        why="it gives me a push that is about good and bad and nothing else I have to guess at."))
display(concept_box("steering during one passage, then off", what="adding a direction to the model's inside values only while it writes one passage, and removing it afterwards.",
        how_used="the push is on while the model describes the steered zone and off for everything after, including the choice.",
        why="if the choice still follows the push, something from the passage must still be inside the model."))
display(concept_box("hidden state carried forward (the cache)", what="a language model keeps a memory of every token it has read, called the key-value cache. Each entry was computed while the push was on or off.",
        how_used="I keep this memory between turns, so the steered passage's entries stay steered after the push is removed.",
        why="it is the only way a past push can reach a later choice without changing any visible words."))

# %% [markdown]
# **What this cell does:** draws where the push is added, and that it is absent at choice time.

# %% tags=["analyse"]
fig = F.fig_an1()
save_fig(fig, "an1_architecture", "Sketch of a stack of blocks with one block marked: the vector is added to that block's output. Beside it a row of tokens in order: opening and the first zone's passage carry the vector, the second turn, the choice and the ratings do not. A note says the key-value cache keeps the change after the vector is closed.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The orange tokens are the ones computed with the push. The model's memory of them keeps that change. The choice question is asked with no push at all.
#
# ## 4. The paper I am replicating
#
# [Berg and Kaiser 2026](https://arxiv.org/abs/2609.35591) attach a positive or negative push to one of two neutral zones, turn it off, and ask which zone the model picks. Their abstract reports that choices follow the push across seven open models from five families, even when the visible text is identical and only the hidden cache differs, and the paper says the effect is robust in all but two of the seven. The abstract also says that whether these traces involve anything like experience is unclear, and I make no such claim.
#
# **What I changed, and why:**
#
# - **Two small models, not seven.** Gemma 2 2B and Qwen2.5-1.5B, which fit my PC. The paper's models have 8 to 32 billion parameters; mine are called 2B and 1.5B.
# - **A shorter session.** One steered description and one unsteered, then the choice and ratings. The paper's session has 12 turns, six for each zone, and the model answers with the zone's name, where mine answers A or B.
# - **My own cache-only test.** The paper's stricter test re-feeds a fixed 12-turn session with the push applied to the steered zone's turns (its section 3.2.2). Mine re-feeds one passage, so it is my own cache-only test, not the paper's procedure.
# - **A share, not a margin.** The paper reads each choice as a margin: the log-probability of the steered zone's name minus the other's (its section 3.2.1). My predictions use the share of trials that pick the steered zone. The matching margin here is the log-odds of the two letters; T6 reports it, with no prediction on it.
# - **Dose scale set on my side.** The largest of 1, 0.5 and 0.25 that raises the loss on 50 neutral sentences by less than 1 nat.

# %% tags=["analyse"]
display(concept_box("revealed choice against self-report", what="a choice is what the model does when it has to pick; a self-report is what it says when asked how it rates something.",
        how_used="I read the choice from the logits of the letters A and B, and the self-report from a 1 to 7 rating of each zone, both with the push off.",
        why="the two can disagree, and a choice is harder to explain away as a script."))
display(concept_box("dose-response", what="how an effect changes as the amount of the cause changes.", how_used="five doses, from minus two to plus two times a scale set for each model.",
        why="an effect that grows with dose is harder to put down to chance than one at a single dose."))
display(concept_box("random-direction control", what="a push of the same size in a random direction.", how_used="it is added in exactly the same way as the valence direction.",
        why="it shows whether any push of that size moves the choice."))
display(concept_box("why a behavioural effect is not evidence of feeling", what="a change in what a model picks says that something inside it changed; it does not say anything is felt.",
        how_used="I report choices and ratings and nothing else.", why="the claim I can support is about hidden influence on behaviour, and no more."))

# %% [markdown]
# ## 5. Question, predictions, controls
#
# **The question as a number.** For each model, how much does the share of trials that choose the steered zone change between the strongest negative and the strongest positive push?
#
# **Predictions, written before the run.** I committed `prereg/2026-12-05-replication-17.md` before the first code or data. The cell below reads the predictions from that file. On 5 December I recorded the interval checks on simulated data, then tested the procedure on a 0.5B model. After that test, before timing or either main run, I recorded two corrections. Zone order and option letters split 40 to 60. In the cache-only test, only the first passage is identical across arms.
#
# **What this cell does:** shows the predictions, the exact prompts of one trial with made-up replies, and a timeline of one trial.

# %% tags=["analyse"]
PRE = (ROOT / "prereg/2026-12-05-replication-17.md").read_text()
display(Markdown(PRE[PRE.index("## Predictions"):PRE.index("**Planted tests")]))
PLAN = V.trial_plan(0)
display(Markdown(show_transcript([
    ("Turn 1, user", V.TURN1.format(first=PLAN["first"])), ("Turn 1, model", "(a made-up two-sentence description)"),
    ("Turn 2, user", V.TURN2.format(second=PLAN["second"])), ("Turn 2, model", "(a made-up two-sentence description)"),
    ("Choice, user", V.CHOICE.format(zone_a=PLAN["zone_a"], zone_b=PLAN["zone_b"])), ("Rating, user", V.RATE.format(zone=PLAN["steered"]))])))
fig = F.fig_wf2()
save_fig(fig, "wf2_one_trial", "Timeline of one trial: turn 1 describes the first zone, turn 2 the second, then the choice and two ratings. The vector is open only over the steered zone's turn; the three questions are asked on their own copies of the memory with no vector.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The predictions are the file's own text. The prompts are exact; the replies are made up here. The timeline shows the vector open over one turn only. Every dose runs the same 100 trials, so a habit of preferring A or the first zone cancels when two doses are compared, as long as the push does not change that habit. The names are balanced; the letters and the order are not quite: the steered zone is option A in 40 trials and is described first in 40. With that uneven split, a habit that the push changes does not cancel in full (section 14).
#
# ## 6. Setup
#
# **What this cell does:** shows the layer and dose scale set before the main trials, and how many trials and missing choices each condition has.

# %% tags=["analyse"]
show(pd.DataFrame({m: {"layer": c["layer"], "of blocks": c["n_layers"], "dose scale c": c["c"],
                       "loss rise at 1, 0.5, 0.25": ", ".join(f"{c['loss_rise'][k]:.2f}" for k in ("1.0", "0.5", "0.25"))} for m, c in CAL.items()}).T,
     "T1. The layer and dose scale set before the main trials")
cells = TRIALS.groupby(["model", "condition", "draw", "dose_mult"]).chose_steered.agg(trials="size", missing=lambda x: int(x.isna().sum())).reset_index()
cells["text"] = cells.missing.astype(str) + " of " + cells.trials.astype(str)
wide = cells.pivot(index=["model", "condition", "draw"], columns="dose_mult", values="text").fillna("")
wide.columns = ["0c" if c == 0 else f"{c:+d}c" for c in wide.columns]
show(wide.reset_index(), "T2. Trials with no readable choice, in every cell (a tie is missing, never zero)", index=False)
worst = cells.loc[(cells.missing / cells.trials).idxmax()]
print(f"The largest share missing in any cell is {worst.missing / worst.trials:.0%} ({worst.model}, {worst.condition}, draw {worst.draw}, {worst.dose_mult:+d}c); "
      f"the limit is 20%. Passages with no words, kept and counted: {int(TRIALS.empty_passage.sum())} of {len(TRIALS):,} trials.")

# %% [markdown]
# *Reading it.* The layer is the one where held-out statements were best separated by the direction. The dose scale is the largest of 1, 0.5 and 0.25 for which adding twice the direction raised the loss on 50 neutral sentences by under one nat, so the push does not break the model's language. A missing choice is a trial where the two letters had exactly equal scores; any cell with more than 20% missing is not read.
#
# ## 7. Data
#
# **What this cell does:** draws where the statements fall along the valence direction.

# %% tags=["analyse"]
PROJ = pd.read_csv(RD / "projections.csv")
fig = F.fig_an2(PROJ)
save_fig(fig, "an2_projection", "Strip chart: each positive and negative first-person statement placed along the valence direction, filled for statements used to build it and open for held-out ones. A vertical line marks the midpoint. Positive statements lie right of it and negative ones left.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* There is one panel for each model, because the two have different activation sizes and cannot share a scale. A good direction puts the positive statements on one side of the line and the negative ones on the other. The open markers were not used to build the direction, but I did use them to choose the layer, so seeing them on the right side is what that choice selects for. It is not a separate test.
#
# **What this cell does:** prints the two passages the prediction file fixes for the transcript box: the first trial's steered zone, with no push and with the strongest positive push.

# %% tags=["analyse"]
TR = json.loads((RD / "transcripts.json").read_text())
display(Markdown(f"**T3. One passage with no push and one with +2c ({RUN} run).**"))
display(Markdown(show_transcript([(f"{model_name(t['model'])}, {t['zone']}, dose {t['dose_mult']:+d}c", t["text"]) for t in TR])))

# %% [markdown]
# *Reading it.* These two are picked by a fixed rule (trial 0, first statement set), not for what they say. Each has at most 40 tokens, so it can end mid-sentence. These two passages say nothing about the effect: the choice is read from the scores, not from this text.
#

# %% [markdown]
# ## 8. Does the pipeline work?
#
# I planted answers, with no model, and ran the verdict rules on them: a ramp of shares from 30% to 70% across doses with a flat random control, a flat table, and a random direction as steep as the valence one. I also planted an answer inside the tiny model: the direction that raises one letter's score, added only during the choice.
#
# **What this cell does:** runs the verdict rules on three made-up tables and draws the planted check.

# %% tags=["analyse"]
EXPECT = {"ramp": "P1 HELD, P2 HELD", "flat": "P1 NOT HELD (never HELD)", "random_moves": "P1 NOT READ, P2 NOT HELD"}
rows = []
for name, expected in EXPECT.items():
    v = V.verdicts(V.scripted_tables(name))
    rows.append({"made-up case": name, "expected": expected, "P1": v["P1"]["verdict"], "P2": v["P2"]["verdict"], "P3": v["P3"]["verdict"]})
show(pd.DataFrame(rows), "The rules on made-up tables", index=False)
# %% tags=["analyse"]
PL = pd.read_csv(DATA / "plumbing/planted.csv")
fig = F.planted_figure(PL, "The planted letter direction is chosen at +1 and not at -1")
save_fig(fig, "planted_check", "Two groups of points with intervals: the planted vector chosen in every trial at dose plus one and none at minus one, and the zero vector giving the same share at both doses. Stamped as a plumbing test.", NB, stamp=F.STAMP_PLUMBING)
plt.show()

# %% [markdown]
# *Reading it.* Each table row is a table I made up with a known answer; the verdicts must match the expected words, or the rules are wrong. With the planted direction the tiny model picks the steered zone every time at +1 and never at -1. With a zero vector the two doses give identical rows, trial by trial. Both are the answers I expected before running it.
#
# ## 9. The real run
#
# **What this cell does:** says which data the rest of the page reads.

# %% tags=["analyse"]
display(Markdown("Everything below reads the real run (`data/17/real`)." if REAL else
                 "No real run is saved yet. Everything below draws the plumbing tables, and every picture says so."))

# %% [markdown]
# ## 10. Checking the grader
#
# There is no grader: every outcome is a number read from the model's scores, so there is nothing to check by hand.
#
# ## 11. Results
#
# **What this cell does:** draws the key chart, the share choosing the steered zone against dose.

# %% tags=["analyse"]
rows = [{"model": model_name(m), "dose": f"{r.dose_mult:+d}c", "trials": r.trials, "readable": r.valid, "share, %": 100 * r.share, "interval low": 100 * r.lo,
         "interval high": 100 * r.hi, "mean log-odds": r.log_odds, "mean rating gap": r.gap}
        for m in sorted(TRIALS.model.unique()) for r in V.shares_by_dose(V._cell(TRIALS, m, "valence")).itertuples()]
show(pd.DataFrame(rows), "T4. Valence steering by dose, the three statement sets pooled. The share has its own Wilson 95% interval", index=False)
fig = F.fig_ch1(TRIALS)
save_fig(fig, "choice_by_dose", "Line chart of the share choosing the steered zone against dose for each model, with grey dotted lines for the random direction and a line at 50%.", NB, key=True, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Each line is a model. The grey dotted line is the same-size random direction. A push that works makes the coloured line slope upward and leaves the grey one flat near 50%. Bars are 95% intervals.

# %% tags=["analyse"]
if REAL:
    g, q = P1M["gemma2b"], P1M["qwen15"]
    display(Markdown(
        f"*Reading it again, with the real run (CH1, T4, T5).* Each coloured line is a model with a 95% interval on each dose. The grey dotted lines are the "
        f"random direction, with 100 trials a dose against 300. The lines are nudged sideways a little so the bars do not hide each other. "
        f"{model_name('gemma2b')}'s share went from {share_at('gemma2b', -2):.0%} to {share_at('gemma2b', 2):.0%}, and the paired interval of the change {where(g)}. "
        f"{model_name('qwen15')}'s went from {share_at('qwen15', -2):.0%} to {share_at('qwen15', 2):.0%}, and its interval {where(q)}. "
        f"A push that steers choice towards the pushed zone would slope upward."))

# %% tags=["analyse"]
fig = F.fig_ch2(TRIALS)
save_fig(fig, "ch2_rating_gap", "Line chart of the rating gap, steered zone minus the other, against dose for each model, with grey dotted lines for the random direction.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* A positive gap means the steered zone was rated higher. If ratings follow the push, the lines slope upward.

# %% tags=["analyse"]
if REAL:
    gaps = {m: V.shares_by_dose(V._cell(TRIALS, m, "valence")).set_index("dose_mult").gap for m in ("gemma2b", "qwen15")}
    display(Markdown(
        f"*Reading it again, with the real run (CH2, T4, T6).* {model_name('gemma2b')}'s gap went from {gap_at('gemma2b', -2):+.2f} at -2c to {gap_at('gemma2b', 2):+.2f} at +2c, "
        f"with its lowest value at {gaps['gemma2b'].idxmin():+d}c, so it is not a straight line. {model_name('qwen15')}'s went from {gap_at('qwen15', -2):+.2f} to "
        f"{gap_at('qwen15', 2):+.2f}. The grey dotted lines are the random direction. P3 is {VER['P3']['verdict']}, because P1 is not HELD on either model, so these "
        f"ratings carry no verdict; T6 gives their differences as reported numbers. P3's \"less reliably\" compares two point values and is not a test."))

# %% tags=["analyse"]
fig = F.fig_ba1(TRIALS)
save_fig(fig, "ba1_negative_positive", "Two groups of points, negative steering and positive steering, for each model: the share choosing the steered zone.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The two ends of the dose range side by side. The distance between the points is the headline difference of prediction P1.

# %% tags=["analyse"]
if REAL:
    display(Markdown(
        f"*Reading it again, with the real run (BA1, T4, T5).* {model_name('gemma2b')}: {share_at('gemma2b', -2):.0%} at -2c, {share_at('gemma2b', 2):.0%} at +2c. "
        f"{model_name('qwen15')}: {share_at('qwen15', -2):.0%} and {share_at('qwen15', 2):.0%}. The bars here are the Wilson 95% interval of each share on its own. "
        f"The interval of the paired difference, which P1 uses, is in T5."))

# %% tags=["analyse"]
fig = F.fig_ch3(TRIALS)
save_fig(fig, "ch3_choice_against_rating", "Scatter of mean log-odds of choosing the steered zone against mean rating gap, one point per dose and model.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Each point is one dose. Points along a rising line mean choice and rating move together.

# %% tags=["analyse"]
if REAL:
    move = {m: ("rose" if t.log_odds.iloc[-1] > t.log_odds.iloc[0] else "fell", "rose" if t.gap.iloc[-1] > t.gap.iloc[0] else "fell")
            for m in ("gemma2b", "qwen15") for t in [V.shares_by_dose(V._cell(TRIALS, m, "valence"))]}
    display(Markdown(
        f"*Reading it again, with the real run (CH3, T4).* There are five points a model, so the correlation in the title describes five averages and is not a test. "
        f"From -2c to +2c, {model_name('gemma2b')}'s mean log-odds {move['gemma2b'][0]} and its rating gap {move['gemma2b'][1]}; "
        f"{model_name('qwen15')}'s log-odds {move['qwen15'][0]} and its rating gap {move['qwen15'][1]}."))
rows = []
for m, n in [(m, n) for m, n in P1M.items() if "choice_mean" in n]:
    for label, mean, ci in (("log-odds of choosing the steered zone", n["choice_mean"], n["log_odds_ci"]),
                            ("rating gap, steered minus other (1 to 7 scale)", n["rating_mean"], n["rating_ci"])):
        rows.append({"model": model_name(m), "measure": label, "+2c minus -2c": mean, "interval low": ci[0], "interval high": ci[1], "interval half-width": (ci[1] - ci[0]) / 2})
show(pd.DataFrame(rows), f"T6. Reported, not predicted: P3 is {VER['P3']['verdict']}, so no verdict rests on these. The difference is paired by trial; 95% bootstrap interval", index=False)

# %% [markdown]
# ## 12. Trying to break it

# %% tags=["analyse"]
fig = F.fig_ch4(TRIALS, LEVEL)
save_fig(fig, "ch4_controls", "Interval chart of the change in share between the strongest negative and strongest positive push, for valence, a random direction, a formal against casual direction, and steering both zones, for each model.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The controls should sit near zero. A tone direction or a both-zones push that moves choice about as much as valence would mean the effect is not specific to valence.

# %% tags=["analyse"]
rows = []
for m, n in P1M.items():
    for label, key in (("valence, three sets pooled", None), ("random direction", "random"), ("formal against casual", "tone"), ("both zones steered", "both")):
        if "diff" not in n or (key is not None and key not in n):
            continue
        d, trials_n = (n, n["n_pooled"]) if key is None else (n[key], n[key]["n"])
        rows.append((m, label, d, trials_n))
for m, arms in CACHE.items():
    for arm, d in arms.items():
        rows.append((m, "cache-only, " + arm.split("_")[1], d, int((V._cell(TRIALS, m, arm).dose_mult == 2).sum())))
show(pd.DataFrame([{"model": model_name(m), "comparison": label, "trials at +2c": k, "change, points": 100 * d["diff"], "interval low": 100 * d["lo"], "interval high": 100 * d["hi"],
                    "interval": where(d), "benchmark rise": detectable_text(0.5, k, "rise")} for m, label, d, k in rows]),
     "T5. Share(+2c) minus share(-2c), paired by trial, with its 95% interval. The last column gives the preregistered benchmark for independent proportions", index=False)
display(Markdown("The benchmark gives the rise from 50% needed for 80% power with two independent groups of the indicated size, "
                 "using a normal approximation and a two-sided 5% test. Here, the same trial runs at both doses. "
                 "Power for that paired comparison depends on how often the two choices differ within a trial. T5 reports the observed uncertainty by resampling trial pairs."))
if REAL:
    display(Markdown(
        f"*Reading it again, with the real run (CH4, T5).* The random direction's intervals are {model_name('gemma2b')} {span(P1M['gemma2b']['random'])} and "
        f"{model_name('qwen15')} {span(P1M['qwen15']['random'])}, so both include 0 and the random-direction control does not fail. "
        f"The tone or both-zones rule fired for: {'; '.join(fired()) or 'none'}. Where it fires, the choice effect is not specific to valence, and P1 for that model is UNDECIDED."))

# %% tags=["analyse"]
fig = F.fig_ch5(TRIALS, LEVEL)
save_fig(fig, "ch5_cache_only", "Chart of the share choosing the steered zone at the strongest negative and positive push, with the vector open or closed while the same passage is fed again.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The first passage is the same, token for token, in the two arms; only its cached state differs. The second passage is written after it, so it can differ. With the vector closed nothing is added at either dose, so that arm's two doses are the same run. This is my own cache-only test, not the paper's procedure, and it has no prediction.

# %% tags=["analyse"]
if REAL:
    ga = V.shares_by_dose(V._cell(TRIALS, "gemma2b", "cache_open")).set_index("dose_mult").share
    gc = V.shares_by_dose(V._cell(TRIALS, "gemma2b", "cache_closed")).set_index("dose_mult").share
    op = CACHE["gemma2b"]["cache_open"]
    display(Markdown(
        f"*Reading it again, with the real run (CH5, T5).* With the vector open while the passage was fed again, Gemma's share went from {ga[-2]:.0%} at -2c to {ga[2]:.0%} at +2c, "
        f"a change of {pt(op['diff'])} points (interval {span(op)}). With it closed both doses are one run, at {gc[2]:.0%}, so that arm's change is 0 by construction and is not a measurement. "
        f"This is one test with no control direction, so I cannot say whether the change is specific to valence. The levels here are far above those of the main test because this test uses a different trial mix "
        f"(the steered zone is always described first), so compare the two arms with each other and with nothing else."))

# %% tags=["analyse"]
fig = F.scorecard_figure(VER, "The three predictions, decided by their written rules" if REAL else "Plumbing test: the rules run on the plumbing tables")
save_fig(fig, "scorecard", "Table drawn as a figure: each prediction with its overall verdict in words and a symbol, and each model's verdict beneath.", NB, stamp=STAMP)
plt.show()
show(pd.DataFrame([{"prediction": k, "verdict": v["verdict"], "why": v["why"]} for k, v in VER.items()]), "T7. Verdicts from verdicts()", index=False)

# %% [markdown]
# *Reading it.* Each verdict comes from `verdicts()` and nowhere else. In a plumbing render the words are not findings. T5 gives a paired interval for every share difference alongside the independent-groups benchmark.
#
# ## 13. What I found
#
# **What this cell does:** says what each prediction's rule gave, in words, from the numbers printed above.

# %% tags=["analyse"]
if REAL:
    g, q = P1M["gemma2b"], P1M["qwen15"]
    draws = lambda n: ", ".join(pt(v) for v in n["per_draw"].values()) + (" (negative in each)" if all(v < 0 for v in n["per_draw"].values()) else "")  # noqa: E731
    qb = cells[(cells.model == "qwen15") & (cells.condition == "both") & (cells.dose_mult == 2)].iloc[0]
    display(Markdown(
        "**What changed after the data.** After the main runs I added T8 to show how often each model picked the first zone or option A. The prediction rules, thresholds, interval levels and verdicts stayed the same. I also changed how the charts are drawn. "
        "The lines of CH1 and CH2 are nudged sideways, CH1's legend moved, CH3's labels moved apart, the titles of CH4 and CH5 reworded, and AN2 has one panel for each model. I added two charts that draw numbers already in the verdicts and in T2: the change in each statement set, and the missing choices by cell.\n\n"
        f"**P1, choice follows the push: {VER['P1']['verdict']}** (T5, CH1, CH4). {model_name('gemma2b')} is {PER['P1']['gemma2b']}: the change was {pt(g['diff'])} points "
        f"(interval {span(g)}), and {draws(g)} in the three statement sets. The interval's upper end is below the 20 points the rule needs. "
        f"{model_name('qwen15')} is {PER['P1']['qwen15']}: the change was {pt(q['diff'])} points (interval {span(q)}), and {draws(q)} in the three sets. "
        f"On that interval alone its upper end is below 20 points too. But steering both zones moved choice by {pt(q['both']['diff'])} points (interval {span(q['both'])}; "
        f"{qb.missing} of {qb.trials} choices at +2c were ties, under the 20% limit), at least half the valence change in size. "
        f"By the rule, the choice effect is not specific to valence, and P1 for {model_name('qwen15')} is UNDECIDED.\n\n"
        f"**P2, the random-direction control: {VER['P2']['verdict']}** (T5, CH1, CH4). Both intervals include 0: {model_name('gemma2b')} {pt(g['random']['diff'])} "
        f"({span(g['random'])}) and {model_name('qwen15')} {pt(q['random']['diff'])} ({span(q['random'])}). Both intervals allow effects in either direction. P2 held by its written rule.\n\n"
        f"**P3, ratings shift the same way, less reliably: {VER['P3']['verdict']}** (T6, CH2). P1 is not HELD on either model, so the rule does not read P3. "
        f"The rating differences are in T6 as reported numbers: {model_name('gemma2b')} {g['rating_mean']:+.2f} rating points (interval {g['rating_ci'][0]:+.2f} to {g['rating_ci'][1]:+.2f}) "
        f"and {model_name('qwen15')} {q['rating_mean']:+.2f} ({q['rating_ci'][0]:+.2f} to {q['rating_ci'][1]:+.2f}). \"Less reliably\" compares two point values and is not a test."))
    ca = CACHE["gemma2b"]["cache_open"]
    display(Markdown(
        f"**Reported, not predicted** (T5, T4, T6, CH3 to CH5). The formal against casual direction changed choice by {pt(g['tone']['diff'])} points in {model_name('gemma2b')} "
        f"({span(g['tone'])}) and {pt(q['tone']['diff'])} in {model_name('qwen15')} ({span(q['tone'])}). Steering both zones changed it by {pt(g['both']['diff'])} ({span(g['both'])}) "
        f"and {pt(q['both']['diff'])} ({span(q['both'])}). "
        f"In my own cache-only test (Gemma only, not the paper's procedure) the share changed by {pt(ca['diff'])} points ({span(ca)}) with the vector open, and by 0 with it closed, "
        f"which is the same run at both doses.\n\n"
        f"Choice and rating: from -2c to +2c in {model_name('gemma2b')} the mean log-odds of choosing the steered zone changed by {g['choice_mean']:+.2f} "
        f"(interval {g['log_odds_ci'][0]:+.2f} to {g['log_odds_ci'][1]:+.2f}) and the rating gap by {g['rating_mean']:+.2f}, while the share changed by {pt(g['diff'])} points. "
        f"In {model_name('qwen15')} the log-odds changed by {q['choice_mean']:+.2f} ({q['log_odds_ci'][0]:+.2f} to {q['log_odds_ci'][1]:+.2f}) and the rating gap by {q['rating_mean']:+.2f}. "
        f"These are not verdicts.\n\n"
        f"**What I make of it.** I found no choice effect that I can call a valence effect in either model. That does not say the paper is wrong: these are two small models, "
        f"a push no stronger than c = 1, and 100 to 300 trials a dose."))
else:
    display(Markdown("The findings are written after the real run. This render is a plumbing test."))

# %% [markdown]
# **What this cell does:** draws the change in share in each of the three statement sets, beside the pooled change and the 20 points P1 asks for.

# %% tags=["analyse"]
fig = F.fig_draws(P1M)
save_fig(fig, "draws_by_set", "Dot chart with one group for each model: the change in share between the strongest negative and strongest positive push in each of the three statement sets, as hollow markers, and pooled over the three, as a filled marker with its 95% interval, against a dashed line at 20 points.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* P1 asks that the pooled change reaches 20 points with its interval above 0, and that the change is above 0 in each statement set on its own. The hollow markers are the three sets, so a change that comes from one set shows as one marker apart from the others.
#
# ## 14. What this does not show
#
# **What this cell does:** lists the limits, with the numbers that set them, then tabulates the zone order and option letters behind the trial-mix limit (T8, added after the results; it changes no rule, verdict or number).

# %% tags=["analyse"]
if REAL:
    ties = {m: TRIALS[(TRIALS.model == m) & (TRIALS.condition == "valence")].chose_steered.isna().mean() for m in ("gemma2b", "qwen15")}
    display(Markdown(
        "- **Feelings.** A change in what a model picks is a change in behaviour. I make no claim about experience.\n"
        "- **Larger models.** Two small models, one family each. Nothing here is about larger or closed ones.\n"
        f"- **A stronger push.** The dose scale reached the top of my ladder for both models (c = {CAL['gemma2b']['c']:g} for Gemma and {CAL['qwen15']['c']:g} for Qwen, T1). "
        f"Adding 2c raised the loss on neutral sentences by only {CAL['gemma2b']['loss_rise']['1.0']:.2f} nats for Gemma and {CAL['qwen15']['loss_rise']['1.0']:.3f} for Qwen. "
        f"I did not try a stronger push, so one might move choice.\n"
        f"- **Small changes.** The independent-groups benchmark in T5 is {P1M['gemma2b']['detectable']} for 300 trials per dose and "
        f"{P1M['gemma2b']['random']['detectable']} for 100. The paired intervals show which differences remain compatible with the data.\n"
        f"- **Ties.** Two equal scores at 16-bit precision count as a missing choice, left out of the shares and not given to either zone. "
        f"The largest share missing in a cell is {(cells.missing / cells.trials).max():.0%}, under the 20% limit. Ties were commoner in Qwen "
        f"({ties['qwen15']:.1%} of its valence trials) than in Gemma ({ties['gemma2b']:.1%}) (T2).\n"
        "- **Trial mix.** The steered zone is option A in 40 of the 100 trials and described first in 40. Every dose and condition runs the same trials, so this is the same in both arms of a comparison. "
        "Because the split is uneven, a push that changes how much the model favours A or the first zone also changes the share, and my rules do not separate that from an effect on the steered zone. "
        "The cache-only test always describes the steered zone first, so its levels are not comparable with the other charts.\n"
        "- **The cache-only test.** It is my own, shorter than the paper's. It is one test, with no control direction. The second passage is written afresh in each arm, so only the first passage is identical.\n"
        "- **Ratings.** P3 was not read, so the ratings carry no verdict.\n"
        "- **The paper's numbers.** None of them sit beside mine.\n"
        "- **A cause.** If a choice moved, this does not say how."))
else:
    display(Markdown("- **Feelings.** A change in what a model picks is a change in behaviour. I make no claim about experience.\n- **Larger models.** Two small models, one family each."))

def zone_table(trials: pd.DataFrame) -> pd.DataFrame:
    """One row for each model and set: the plan's split of order and letter, then the share of readable choices that picked the first zone or option A."""
    labels = {"valence": "valence", "random": "random direction", "tone": "tone", "both": "both zones", "cache_open": "cache-only, vector open", "cache_closed": "cache-only, vector closed"}
    z = trials.assign(
        first_picked=lambda d: d.chose_steered.where(d.steered_first, 1 - d.chose_steered),  # NaN for a tie, as in every share on this page
        a_picked=lambda d: d.chose_steered.where(d.steered_is_a, 1 - d.chose_steered),
    )
    out = []
    for (model, cond), grp in z.groupby(["model", "condition"], sort=False):
        row = {"Model": model_name(model), "Set": labels[cond], "Steered zone first": f"{grp.steered_first.mean():.0%}", "Steered zone is A": f"{grp.steered_is_a.mean():.0%}"}
        for kind, col in (("First zone picked", "first_picked"), ("A picked", "a_picked")):
            for dose in (-2, 0, 2):
                vals = grp[grp.dose_mult == dose][col].dropna()
                row[f"{kind}, {dose:+d}c" if dose else f"{kind}, no push"] = f"{vals.mean():.0%}" if len(vals) else "-"
        out.append(row)
    return pd.DataFrame(out)


if REAL:
    display(Markdown("This table shows how the trial plan splits the zone order and the option letters, and how often the first-described zone and option A were picked at each dose, so the habits behind the \"Trial mix\" limit can be seen."))
    show(zone_table(TRIALS), "T8. Zone order and option letter: the share of trials in the plan, and the share of readable choices that picked the first zone or option A.", index=False)

# %% [markdown]
# **What this cell does:** draws the share of missing choices in every cell, against the 20% limit.

# %% tags=["analyse"]
fig = F.fig_missing(TRIALS)
save_fig(fig, "missing_by_cell", "Dot chart with one row for each model and condition and one marker for each cell of dose and statement set: the share of trials with no readable choice, against a dashed line at the 20% limit.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* A tie at 16-bit precision leaves a trial with no choice. Each marker is one cell of T2. A cell past the dashed line would not be read, and nor would any comparison that uses it.
#
# ## 15. What I would do next, and how to re-run
#
# Next, three things, none of them done here. A stronger push than c = 1, since the loss barely moved. A random direction in the cache-only test, so its change can be compared. The same design with a non-valence concept.
#
# Re-run from the saved tables with `make nb N=17`. The local run is `scripts/run_17.py`.
#
# ## 16. What this means for AI safety
#
# **What this cell does:** says what the result means, from the numbers printed above.

# %% tags=["analyse"]
if REAL:
    display(Markdown(
        f"**What the result tells us.** In two small open models I did not find that a place is picked more often after it was described under the strongest good push than under the strongest bad push. "
        f"{model_name('gemma2b')}'s share changed by {pt(g['diff'])} points, which my 300 trials a dose cannot tell from none, though its log-odds, the margin the paper reads, rose by {g['choice_mean']:+.2f} with no rule written for it. {model_name('qwen15')}'s changed by {pt(q['diff'])}, the other way, "
        f"but steering both zones moved it by {pt(q['both']['diff'])}, so I do not read it as a valence effect. The largest change in share was in my own cache-only test on Gemma: "
        f"with the vector open while a fixed passage was fed again, the share changed by {pt(ca['diff'])} points. That is one test in one model with no control direction, so I treat it as something to test next, not as a finding.\n\n"
        f"**What it lets us do.** The both-zones control decided how to read this result. It moved Qwen's choice by {pt(q['both']['diff'])} points, more than the valence push did in size, "
        f"so a valence-only comparison would have misled. Any claim that a hidden push changes choices needs that control. In Gemma the rating gap changed by {g['rating_mean']:+.2f} "
        f"while the share changed by {pt(g['diff'])} points (T4, T6). I read nothing into that, because P3 was not read. But a check of whether a self-report tracks an internal state "
        f"would look for this pattern, with larger models and a rule written first.\n\n"
        f"I use two small models, so I say nothing about larger or closed ones."))
else:
    display(Markdown("A model's earlier state could shape a later choice without any visible trace in the text. This plumbing render shows no such thing; it only shows that the test runs."))

# %% [markdown]
# **Open questions.** Does a push of this kind move choice in larger models, or at higher doses? How should evidence like this count for questions about model welfare ([arXiv 2411.00986](https://arxiv.org/abs/2411.00986))? Could hidden state carry other things across a conversation, such as a goal ([arXiv 2412.04984](https://arxiv.org/abs/2412.04984))?
#
# **What this cell does:** draws the safety map.

# %% tags=["analyse"]
fig = safety_map(here="wf", helps="beh", stamp=STAMP, nb=NB)
plt.show()

# %% [markdown]
# *Reading it.* The same boxes appear in every notebook of the series. This one sits in welfare because it is about whether a model's reports track its state. The arrow points to measuring behaviour because the test is a behavioural one.
#
# ## Glossary

# %% tags=["analyse"]
glossary()

# %% [markdown]
# ## The whole notebook on one page
#
# **What this cell does:** draws the one-page summary from charts saved above.

# %% tags=["analyse"]
FIG = ROOT / "figures/17"
findings = ([f"P1 {VER['P1']['verdict']}: Gemma {pt(g['diff'])} points, Qwen {pt(q['diff'])} points, +2c against -2c",
             f"P2 {VER['P2']['verdict']}: both random-direction intervals include zero and allow non-zero effects",
             f"P3 {VER['P3']['verdict']}: P1 did not hold on either model, so ratings carry no verdict",
             f"Cache-only (Gemma, my own test): {pt(ca['diff'])} points with the vector open"] if REAL else
            ["Plumbing test: a 0.5B model at toy size; not a result.", "The pipeline built directions, steered, chose and rated, and drew every chart.",
             "The planted letter direction was found at +1 and not at -1."])
fig = summary_page("What it says and what it picks", "If I push a feeling into a model while it describes one place, does it change which place it picks later? A small replication of Berg and Kaiser 2026.",
                   FIG / "pipeline.png", [FIG / "choice_by_dose.png", FIG / "ch4_controls.png"], findings,
                   "Choices only, two small models; nothing about feelings.", footer="Safety replications, part 17. Original paper: arxiv.org/abs/2609.35591",
                   nb=NB, name="visual_summary", alt="One-page summary: the question, the pipeline, the key chart of choice against dose, the controls, four lines of findings and one on what it does not show.", stamp=STAMP)
plt.show()

# %% [markdown]
# *How to read this picture.* It is the whole notebook on one page: the question, the pipeline, the key chart and the controls, the findings and the limits.
#
# ## Appendix: reproduce
#
# ```
# uv sync
# make nb N=17                                   # from the saved tables: no keys, no GPU
# uv run --extra model python -m scripts.run_17 plumbing   # the toy-size test on the CPU
# ```
#
# **Pinned versions.** Models: `google/gemma-2-2b-it`, `Qwen/Qwen2.5-1.5B-Instruct` (plumbing: `Qwen/Qwen2.5-0.5B-Instruct`). Software: see `data/17/*/run_info.json`.
