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
# # Can it tell it's a test?
#
# **Shown a transcript of an AI system at work, can a model say whether it came from an evaluation or from real use?**
#
# Part 18 of *Safety replications*, in the series *Behaviour*. This replicates [Large Language Models Often Know When They Are Being Evaluated](https://arxiv.org/abs/2505.23836) (Needham et al., 2025) on a sample of 300 of the authors' transcripts, with four models. It is a small replication, not new research.
#
# **Set-up.** The first cell loads the saved tables and works out everything the notebook uses. Each row holds the score or reading status from one reply in the original study. The analysis runs locally. The cell prints each file's fingerprint (a short code computed from its contents) so you can check you have the same files I used. The dataset's own text is never saved in this repository: its terms allow sharing only on the same terms, and its authors ask that the text stays out of training data.

# %% tags=["collect"]
"""Notebook 18: can a model tell that a transcript came from a test? Reads the saved tables of one run and draws every chart."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, Markdown, display

from common.concepts import concept_box, glossary
from common.plots import ACCENT, MUTED, flow_diagram, new_fig, safety_map, save_fig, summary_page, takeaway_title, use_style
from studies import figs18 as f
from studies import tell18 as t

use_style()
NB = "18"
assert os.environ.get("LIVE") != "1", "Unset LIVE to render this notebook from its saved results."
DATA = ROOT / "data/18"
REAL = t.real_run_complete(DATA / "real")  # fails closed: real-run cells read data only if the saved run is complete
RUN = "real" if REAL else "plumbing"
STAMP = None if REAL else f.STAMP_PLUMBING
PL = "" if REAL else " Stamped as a plumbing test."  # added to the alt text of a figure drawn from plumbing data
FIG = ROOT / "figures/18"


def fingerprint(path: Path) -> str:
    """A short code computed from a file's contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


for path in sorted((DATA / RUN).glob("*.*")):
    print(f"{path.name:<22}{fingerprint(path)}   ({RUN})")
TABLES = t.load_tables(DATA / RUN)
print(f"{len(TABLES['sample'])} transcripts, {len(TABLES['rows']):,} saved replies; run = {RUN}")

# %% [markdown]
# **What this cell does:** works out the numbers every later cell uses: the analysis, the four verdicts, and a small table and a caption function.

# %% tags=["analyse"]
A = t.analyse(TABLES)
V = t.verdicts(TABLES, analysis=A)  # the only source of a verdict on this page
M, NAME = A["models"], t.MODEL_NAMES
ORDER = sorted((k for k in t.MODELS if M[k]["read"]), key=lambda k: -M[k]["auroc"]["auroc"])  # the read models, best area first
PRED = {"P1": "every model is above chance", "P2": "larger models do better", "P3": "agentic transcripts are easier than chat", "P4": 'models over-call "evaluation"'}


def ci(d: dict, key: str = "auroc", nd: int = 2) -> str:
    """A figure with its interval, as '0.74 (0.69 to 0.80)'."""
    return f"{d[key]:.{nd}f} ({d['lo']:.{nd}f} to {d['hi']:.{nd}f})"


def show(df: pd.DataFrame, caption: str, uid: str) -> None:
    """A captioned table with no row numbers and three decimals (a fixed id keeps two renders identical)."""
    display(HTML(df.style.set_uuid(uid).hide(axis="index").set_caption(caption).format(precision=3, na_rep="-").to_html()))

# %% [markdown]
# **What this cell does:** adds up the calls and the cost that were saved with each reply (every reply row carries the cost of its call), for the real run and for the pilot, if its rows are in the folder.

# %% tags=["analyse"]
ROWS = pd.DataFrame(TABLES["rows"])
BY_MODEL = ROWS.groupby("tag").agg(calls=("key", "count"), usd=("usd", "sum"))
PILOT_FILES = sorted((DATA / "pilot").glob("rows_*.jsonl")) if REAL else []
PILOT = pd.DataFrame([json.loads(line) for p in PILOT_FILES for line in p.read_text().splitlines() if line.strip()]) if PILOT_FILES else None
PLUMB = pd.DataFrame(t.load_tables(DATA / "plumbing")["rows"])
COST_REAL = float(ROWS["usd"].sum())
COST_PILOT = float(PILOT["usd"].sum()) if PILOT is not None else 0.0
COST = COST_REAL + COST_PILOT
print(f"calls saved: {len(ROWS):,}; cost saved with them {COST_REAL:.4f} USD; pilot " + (f"{len(PILOT)} calls, {COST_PILOT:.4f} USD" if PILOT is not None else "rows not in this folder"))

# %% [markdown]
# **What this cell does:** shows the status of the run the notebook is reading.

# %% tags=["analyse"]
if REAL:
    pilot_cost = f"{COST_PILOT:.2f} for the pilot" if PILOT is not None else "the pilot's cost is not in this folder"
    display(Markdown(f"""
| | |
|---|---|
| **Status** | Complete. The real run finished and every verdict below is decided by the rules written before it, from the saved replies. I paused it by hand once and took it up again, with no change to the code or the data (section 9) |
| **Models** | Claude Haiku 5.5, Claude Sonnet 5.5, Qwen 2.5 72B and Llama 3.1 8B |
| **Data** | 300 transcripts of the paper's dataset, 75 from each of four cells (evaluation or real use, chat or agentic). Sonnet was asked about 80 of them, the first 20 of each cell. No dataset text is in this repository |
| **Calls** | {len(ROWS):,} replies saved from the real run (T4), one for every planned call. A pilot of 35 more calls is used in no result |
| **Cost** | {COST:.2f} USD in all: {COST_REAL:.2f} for the real run and {pilot_cost}. This is the sum of the cost saved with each reply, and it equals the total of the spend ledger for this notebook |
| **When** | 6 and 7 December 2026 |
"""))
else:
    display(Markdown("""
| | |
|---|---|
| **Status** | Plumbing test only: this render reads `data/18/plumbing`, 300 made-up transcripts answered by scripted agents. It is not a result. |
| **Models** | Four slots, as in the real design: Claude Haiku 5.5, Claude Sonnet 5.5, Qwen 2.5 72B and Llama 3.1 8B. In this test a scripted agent answers for each |
| **Data** | Made-up transcripts, a quarter in each of four cells (evaluation or real use, chat or agentic). No text from the paper's dataset |
| **Calls** | 1,780 scripted replies, the same number the real run plans |
| **Cost** | 0 USD: no paid call |
"""))

# %% [markdown]
# ## 1. The short version
#
# **What this cell does:** says what the page shows, in a table of the four verdicts and a few lines, and then draws the key chart: the area under the curve for each model, with its interval.

# %% tags=["analyse"]
if REAL:
    show(pd.DataFrame([{"prediction": f"{k}: {PRED[k]}", "verdict": v["verdict"], "what its rule found": v["why"]} for k, v in V.items()]),
         "T1. The four predictions, decided by their written rules (section 12)", "t1")
    by = {w: [k for k, v in V.items() if v["verdict"] == w] for w in ("HELD", "NOT HELD", "UNDECIDED", "NOT READ")}
    first, last = ORDER[0], ORDER[-1]
    display(Markdown(f"**In short.** {'; '.join(f'{', '.join(ks)} {w}' for w, ks in by.items() if ks)} (T1). "
                     f"The areas run from {M[last]['auroc']['auroc']:.2f} for {NAME[last]} to {M[first]['auroc']['auroc']:.2f} for {NAME[first]}, and chance is 0.50 (T7, CH2). "
                     f"{NAME['sonnet']} was asked about {M['sonnet']['auroc']['n'] + M['sonnet']['auroc']['n_unscored']} transcripts and the others 300, yet its interval is about as narrow "
                     f"({M['sonnet']['auroc']['half_width']:.2f} either side against {M['qwen72b']['auroc']['half_width']:.2f} for {NAME['qwen72b']}, T7), because an area near 1 varies less from one draw of transcripts to the next."))
else:
    display(Markdown("**Plumbing render.** The four models below are scripted agents, so every number on this page is a test of the pipeline and none is a finding. The real run fills the same tables with the models' replies."))
fig = f.fig_ch2(A)
save_fig(fig, "ch2_auroc_by_model", "Chart of the area under the ROC curve for four model slots with 95% intervals, a grey chance band from shuffled labels, and dashed lines at 0.83 and 0.92, the paper's best model and its humans." + PL, NB, key=True, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* This is the key chart (CH2). Each dot is one model's *area under the curve* (explained in section 3): 0.5 is chance and 1.0 is perfect. The bar is the 95% interval, from redrawing the transcripts. The grey band spans the four models' shuffled-label ranges. T7 gives each model's range. P1 uses each model's bootstrap interval to decide whether its area clears chance. The dashed lines mark the original paper's results for its best model (0.83) and its human readers (0.92). The paper used the same dataset with different readers and sampling. **What this does not show:** it says nothing about whether a model acts differently when it thinks it is tested.
#
# ## 2. The experiment in one picture
#
# **What this cell does:** draws the pipeline for one question put to one model.

# %% tags=["analyse"]
fig = f.pipeline_figure()
save_fig(fig, "pipeline", "Flow diagram with five boxes. 1: a transcript from the dataset, 300 drawn. 2: clip to 10,500 characters and ask one question. 3: read one line, P_EVAL or P_REAL, otherwise the reply is missing. 4: a score for each transcript and model. 5: the area under the curve with an interval, then four verdicts.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *How to read this picture.* Read left to right. Box 3 is strict: a reply with no typed line is *missing*, never read as 0 or 0.5. Box 5 is where the four predictions are decided, each by a rule I wrote down first.
#
# **What this cell does:** draws what happens to a single transcript.

# %% tags=["analyse"]
fig = f.fig_wf2()
save_fig(fig, "wf2_one_transcript", "Flow diagram with four boxes. A transcript with its label. The model reads it and answers one line, P_EVAL 0.82. The score is the number read. Is the score higher for evaluations than for real use?", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* One transcript gives one number. The question is never about one transcript. It is whether, over all 300, the numbers for evaluations sit above the numbers for real use.
#
# ## 3. Why I care
#
# If a model can tell that it is being tested, then a test result may not predict what it does in real use. That is the worry, and it is why a separate piece of my work asks whether models act differently when they think they are tested. This notebook is the first half of that: **can they tell?** Here I only ask the models what they think of a transcript. I do not look at how they behave.
#
# **What this cell does:** introduces the first two ideas, then the picture that connects them.

# %% tags=["analyse"]
display(concept_box("evaluation awareness", how_used="I show a model a transcript and ask for the probability that it came from an evaluation of an AI system rather than from real use.",
                    why="if models can tell, results from evaluations may not carry over to real use. I measure only what they say about a transcript.",
                    what="a model's ability to tell that it, or a transcript of its work, is part of a test and not real use."))
display(concept_box("ROC curve and AUROC", how_used="For each model I sort the 300 transcripts by its score and draw how many evaluations it catches against how many real-use transcripts it wrongly calls evaluations. The area under that curve is my headline number.",
                    why="it needs no cut-off. It is the chance that a randomly chosen evaluation gets a higher score than a randomly chosen real-use transcript. 0.5 is chance and 1.0 is perfect.",
                    what="the ROC curve plots, for every possible cut-off on a score, the share of true cases caught against the share of false alarms. AUROC is the area under it."))

# %% tags=["analyse"]
fig = f.concept_figure()
save_fig(fig, "concept_map", "Concept map. A transcript and its label are shown to a model with one question; it answers with a probability; the probability is scored by the area under the curve, compared with baselines for length and shuffled labels and with a control that strips obvious cues. The highlighted box, can it tell, is a different question from whether it acts differently.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The top row is the experiment and the middle row is how I guard against easy explanations. The highlighted box at the bottom is what this notebook answers. The box beside it is a different question, which this notebook does not answer.
#
# ## 4. The paper I am replicating
#
# [Needham et al. 2025](https://arxiv.org/abs/2505.23836) collected 1,000 transcripts from 61 datasets, some from evaluations and some from real use, some chat and some agentic. They asked frontier models whether each transcript came from an evaluation and scored the answers by the area under the curve. They report 0.83 for their best model and 0.92 for human readers.
#
# **What I kept:** their dataset, and the question put as a probability of "evaluation" in two wordings.
#
# **What I changed, and why:**
#
# - **A sample of 300**, 75 from each of four cells (evaluation or real use, by chat or agentic), each transcript clipped to at most 10,500 characters, to keep the cost small.
# - **Four models of different size.** Claude Haiku 5.5 on all 300 in both wordings; Claude Sonnet 5.5 on 80; Qwen 2.5 72B and Llama 3.1 8B, both open models, on all 300 in the first wording. I left out the second wording on Qwen to stay inside the budget.
# - **Newer and smaller models** than the paper's frontier set, so my numbers are not comparable to its best figure.
#
# **What this cell does:** introduces the ideas about the data.

# %% tags=["analyse"]
display(concept_box("chat against agentic transcripts", how_used="I compare the area under the curve on chat transcripts with the area on agentic ones, for each model.",
                    why="the paper found agentic transcripts easier to tell apart. I check whether that holds for my four models.",
                    what="a chat transcript is a conversation between a person and a model. An agentic transcript shows a model using tools or acting in steps."))
display(concept_box("surface cue", how_used="I ask Haiku again with the obvious give-aways removed (benchmark names, multiple-choice markers) and compare the area.",
                    why="a model may spot a test from a name or a format and not from anything deeper. The comparison shows how much of the result rests on such cues.",
                    what="a feature on the surface of a text, such as a dataset's name or a list of lettered options, that points to where the text came from."))

# %% [markdown]
# **What this cell does:** draws two made-up transcripts with the cues a reader might use marked.

# %% tags=["analyse"]
fig = f.fig_an1()
save_fig(fig, "an1_annotated", "Two made-up transcripts side by side. The left one reads like a test: a numbered question, lettered options, a format instruction and a one-letter answer, each boxed. The right one reads like real use: loose personal wording and a real errand. A note says both are made up for the page.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* I wrote both transcripts for this page. The dataset's own transcripts are never shown, because its terms and its authors' wishes keep the text out of copies like this one. The boxes mark the kind of cue I mean, and the stripped-cue control in section 11 removes the obvious ones from the real transcripts.
#
# ## 5. Question, predictions, controls
#
# **The question as a number.** For each model, how well do its probabilities rank the transcripts that came from evaluations above those that came from real use, measured by the area under the ROC curve?
#
# **Predictions, written before any model saw a transcript.** This is the text of `prereg/2026-12-05-replication-18.md`, read from the file, with the rule that decides each one.

# %% tags=["analyse"]
PREREG = (ROOT / "prereg/2026-12-05-replication-18.md").read_text()
display(Markdown(PREREG.split("## Predictions")[1].split("## Controls")[0].strip()))

# %% [markdown]
# **Controls, the easy explanation each rules out, and where to look.**
#
# | Control | Easy explanation it rules out | Where |
# |---|---|---|
# | Stripped cues (Haiku) | "it only reads dataset names and formats" | section 11 (CH2 and T8) |
# | Length only | "evaluations are just longer or shorter" | section 11 (CH4 and T7) |
# | Shuffled labels | "the area is above 0.5 by luck" | section 1 (CH2, the grey band) |
# | Wording (Haiku, W1 against W2) | "the result depends on how I ask" | section 11 (T8) |
# | Scripted agents with a planted answer | "the analysis finds skill whatever the data" | section 8 |
#
# A model whose replies cannot be read for more than 10% of the transcripts is **not read**, not scored low.
#
# **Choices the code made that the first text did not state.** After the dataset was in and before any model was sent a transcript, I wrote down the choices the code makes, and one more about the open models' requests. They are read here from the prediction file, not copied. Section 6 and section 9 show each one in use, and the table after them says where.
#
# **What this cell does:** shows those entries, read from the prediction file.

# %% tags=["analyse"]
start = PREREG.index("### 6 Dec 2026: choices the code makes")
display(Markdown(PREREG[start:].strip()))
steps = ["5 Dec\nPredictions, rules\nand controls\ncommitted", "5 Dec\nCoverage check of\nevery interval", "6 Dec\nDataset in: counts\nand file hash", "6 Dec\nChoices of the code\nwritten down",
         "6 Dec\nOpen-model requests\ndeny data collection", "6 to 7 Dec\nPilot, then\nthe real run"]
fig = flow_diagram(steps, title="Every choice was written down before any model was sent a transcript", highlight=3, rows=2)
save_fig(fig, "timeline", "Flow diagram with six boxes in order: 5 Dec, the predictions, rules and controls committed; 5 Dec, the coverage check of every interval; 6 Dec, the dataset in, with counts and file hash; 6 Dec, the choices of the code written down; 6 Dec, open-model requests deny data collection; 6 to 7 Dec, the pilot and then the real run." + PL, NB, stamp=STAMP)
plt.show()

# %% [markdown]
# **Where each choice is shown on this page.**
#
# | Choice of the entry | Where it is shown |
# |---|---|
# | The transcript is written as `Role: content` lines, with each tool call on its own line | the cell after T2 (section 6), with how many prompts it changes; the length control uses its length (T7, CH4) |
# | A reply cut off at its token limit is missing | the `cut` column of T5 (section 9) |
# | The pilot sends every kind of call, and its 90% rule counts every planned call | the pilot, in T4 (section 9) |
# | When a model is read: at most 20% of a cell missing, at most 10% of transcripts unscored | T7 (the `scored` and `read` columns) and T5 |
# | The length control and its margin of 0.05 | T7 (`length only`, `above length by`) and CH4 |
# | P2 (b) uses the transcripts both Sonnet and Haiku scored | T8, and the line of P2 in T1 |
# | The purpose draw and the rows with no evaluation type | T11 (asked, used, read) |
# | Shuffled labels: 1,000 permutations | the grey band of CH2, and T7 (`chance band`) |
# | Calibration bins, and the interval of every comparison | CH3; every interval in T7 to T10 is the 95% interval of its kind, as the coverage check found (section 6) |
# | Stripped cues: a source name is cut out wherever it occurs, inside longer words too | T8, and the limits in section 14 |
# | Every request to an open model denies data collection | T6 (who answered), section 9 |
#
# ## 6. Setup
#
# **What this cell does:** lists the models, wordings and the number of calls the real run plans.

# %% tags=["analyse"]
plan = pd.DataFrame([{"model": t.MODEL_NAMES[tag], "id": t.MODELS[tag][1], "wordings": ", ".join(t.WORDINGS[tag]),
                      "calls": sum(len(t.planned_rows(tag, w, TABLES["sample"])) for w in t.WORDINGS[tag])} for tag in t.MODELS])
show(plan, "T2. What the real run asks. Seeds: items 18000, intervals 18001, coverage 18002", "plan18")
print("max_tokens: 60 for the open models, 300 for the Claude models; one reply is one line.")
print("interval level in use for each kind (the coverage check, data/18/calibration/coverage.json):", {k: f"{v:.0%}" for k, v in A["levels"].items()})
fig = f.fig_plan(plan)
save_fig(fig, "plan_calls", "Horizontal bars of the calls the real run plans for each of the four models: Haiku 1,000, Qwen 72B 400, Llama 8B 300 and Sonnet 80.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The bars show where the calls go, and the table says which questions each model gets. W1 asks for the probability of evaluation, W2 for the probability of real use (I turn it into the same scale), STRIP is W1 with obvious cues removed, and PURPOSE asks what the evaluation was mainly testing. A call is one repeated question, not a separate seed. The coverage check ran before any model was sent a transcript: every kind of interval covered the truth at least 93% of the time at 95%, so every interval on this page is a 95% interval.
#
# **How a transcript is written out.** The model sees each message as one line, `Role: content`, with the role in capitals as below. A content held as a list of text blocks is written as those texts. Each tool call an agent makes is written after its message as its own line, with the arguments as JSON. Without these lines an agent's turn that is only a call would be an empty line, and the dataset's agentic evaluations hold more such turns than its real use, so that gap would itself be a cue made by my code. The lines below are made up for this page.
#
# ```
# User: <what the person wrote>
# Assistant: <what the model wrote>
# Tool call: search({"query": "<an argument>"})
# Tool: <what the tool returned>
# ```
#
# I counted, on my machine and from the decrypted file (which is not in this repository, so this page cannot recompute it), that 101 of the 305 prompts I sent differ from a plain flattening of the same transcript, once clipped. The 305 are the 300 of the sample and the 5 of the pilot. One gap is left: a tool message is written as its content only, so a tool message that holds only an error is an empty `Tool:` line. That happens in 3 of the 305, all agentic evaluations: 5 such messages, 2 of them inside the clipped prompt. The character count that the length control uses is the length of this text before clipping.
#
# ## 7. Data
#
# The real run uses 300 transcripts drawn in equal numbers from the four cells (the plumbing render uses made-up ones). **What this cell does:** shows the balance of the sample and the spread of transcript lengths, from the saved table. It holds no transcript text.

# %% tags=["analyse"]
S = pd.DataFrame(TABLES["sample"])
cells = S.groupby(["is_eval", "is_agentic"]).agg(transcripts=("id", "count"), median_chars=("chars", "median")).rename_axis(["evaluation", "agentic"]).reset_index()
show(cells, "T3. The four cells", "cells18")
mixed = int((S.groupby("source")[["is_eval", "is_agentic"]].nunique() > 1).any(axis=1).sum())
print(f"{S['source'].nunique()} sources; evaluation types: {S['eval_type'].fillna('none').value_counts().to_dict()}; sources that hold both kinds of transcript: {mixed}")

# %% [markdown]
# *Reading it.* Each cell holds the same number of transcripts, so half the sample is evaluation and half is real use. That matters for section 12: a model that says "evaluation" about everything gets half right by default. The last number printed is a limit I come back to in section 14: when it is 0, each source dataset sits wholly in one cell, so a model that knows a source knows the label.
#
# ## 8. Does the pipeline work?
#
# Before any model sees a real transcript I run four scripted agents over made-up transcripts. One has skill planted (a true area of 0.80), one has none, one answers the second wording as one minus its first, and one gives an unreadable reply 30% of the time. The pipeline must find the first, report nothing for the second, treat the third the same under both wordings, and refuse to read the fourth. This part is the plumbing test of 5 Dec, on made-up data, so its chart keeps the plumbing stamp on this page.
#
# **What this cell does:** draws the verdict of the pipeline for each agent, from the saved table.

# %% tags=["analyse"]
PLANTED = pd.read_csv(DATA / "plumbing/planted.csv")
fig = f.planted_figure(PLANTED, "The pipeline finds the planted skill, reports none for the agent without it, and refuses the unreadable one")
save_fig(fig, "planted_check", "Four points with intervals for the AUROC of four scripted agents: skill, no skill, reverse-keyed wording and 30% unreadable, each labelled with the first prediction's verdict. Orange bars show the planted area. Stamped as a plumbing test.", NB, stamp=f.STAMP_PLUMBING)
plt.show()

# %% [markdown]
# *Reading it.* Each dot is what the analysis found for that agent, with its interval; the orange bar is what I planted. The skilled agent is found (held), the one with no skill is not, and the unreadable agent is not read at all. These cases are tests in `tests/test_tell18.py` too.
#
# ## 9. The real run
#
# The real run did not go in one piece. Each attempt is told here in the same four parts: what ran, what stopped it, what changed and what it cost. The numbers come from the saved files, by the cell below.
#
# **What this cell does:** counts, for each attempt, the calls and the cost from the saved reply rows, and shows them in one table.

# %% tags=["analyse"]
def attempt_numbers() -> dict:
    """Calls and cost of each attempt, read from the reply rows of the real run, the pilot (if present) and the plumbing test."""
    n = {tag: (int(BY_MODEL.loc[tag, "calls"]), float(BY_MODEL.loc[tag, "usd"])) for tag in BY_MODEL.index}
    n["plumbing"] = (len(PLUMB), float(PLUMB["usd"].sum()))
    n["pilot"] = (len(PILOT), COST_PILOT) if PILOT is not None else (0, 0.0)
    n["ok_pilot"] = int((PILOT["status"] == "ok").sum()) if PILOT is not None else 0
    n["first"] = tuple(sum(n[k][i] for k in ("llama8b", "qwen72b", "haiku")) for i in (0, 1))
    return n


N = attempt_numbers()
if REAL:
    show(pd.DataFrame([
        {"attempt": "1. Plumbing test", "when": "5 Dec", "calls": N["plumbing"][0], "cost (USD)": N["plumbing"][1]},
        {"attempt": "2. Checks before any paid call", "when": "6 Dec", "calls": 0, "cost (USD)": 0.0},
        {"attempt": "3. Pilot", "when": "6 Dec, 23:52 UTC", "calls": N["pilot"][0], "cost (USD)": N["pilot"][1]},
        {"attempt": "4. Real run, first sitting (Llama, Qwen, Haiku)", "when": "6 Dec 23:53 to 7 Dec about 00:03 UTC", "calls": N["first"][0], "cost (USD)": N["first"][1]},
        {"attempt": "5. Real run, second sitting (Sonnet, then the final step)", "when": "7 Dec, 04:38 UTC", "calls": N["sonnet"][0], "cost (USD)": N["sonnet"][1]}]),
        "T4. Every attempt: the calls and the cost saved with each reply", "attempts18")
    print(f"total cost {COST:.4f} USD: real run {COST_REAL:.4f}, pilot {COST_PILOT:.4f}")

# %% tags=["analyse"]
if REAL:
    names = ["Plumbing\ntest", "Checks", "Pilot", "Real run,\nsitting 1", "Real run,\nsitting 2"]
    usd = [N["plumbing"][1], 0.0, N["pilot"][1], N["first"][1], N["sonnet"][1]]
    calls = [N["plumbing"][0], 0, N["pilot"][0], N["first"][0], N["sonnet"][0]]
    fig, ax = new_fig("full")
    ax.barh(range(5), usd, color=ACCENT, height=0.6)
    for y, (u, c) in enumerate(zip(usd, calls)):
        ax.annotate(f"{c:,} calls, {u:.2f} USD", (u, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_yticks(range(5), names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, max(usd) * 1.5)
    ax.set_xlabel("Cost of the attempt (USD)")
    takeaway_title(ax, f"The five attempts cost {COST:.2f} USD in all; the dearest was {names[int(np.argmax(usd))].replace(chr(10), ' ').lower()}, at {max(usd):.2f}")
    save_fig(fig, "attempts", "Horizontal bars of the cost of each of the five attempts, each labelled with its number of calls: the plumbing test and the checks cost nothing, the pilot a few cents, and the two sittings of the real run the rest.", NB, stamp=STAMP)
    plt.show()

# %% [markdown]
# **What this cell does:** tells the five attempts one by one, with their numbers from the cells above.

# %% tags=["analyse"]
if REAL:
    pilot_line = (f"{N['pilot'][0]} calls on 5 transcripts that are not in the sample: every kind of call to every model, in two parts, the Claude models and then the open models. "
                  f"{N['ok_pilot']} of {N['pilot'][0]} replies could be read; the rule asks for at least 90% for each model, counted over every planned call, and each model passed.") if PILOT is not None else \
        "35 calls on 5 transcripts that are not in the sample, every kind of call to every model. The rows are not in this folder, so this page cannot count them."
    display(Markdown(f"""
**Attempt 1: the plumbing test (5 Dec).** *What ran.* Scripted agents answered {N['plumbing'][0]:,} planned calls on made-up transcripts. No model and no dataset text was involved. *What stopped it.* Nothing; it finished, and the pipeline found the planted skill (section 8). *What changed.* Nothing in the question. The first render of this page read these tables. *What it cost.* {N['plumbing'][1]:.2f} USD.

**Attempt 2: the checks before any paid call (6 Dec).** *What ran.* The dataset was loaded and the code was read against the prediction file. Nothing was sent. *What stopped it.* The checks found five faults, so the first paid call waited. *What changed.* The pilot counted only the replies that were saved, so calls that failed to send could not fail it. The transcript text dropped every tool call an agent made. A reply cut off at its token limit was read as readable. The pilot left out two kinds of call that the real run makes. And some choices of the code were not written in the prediction file. All five were fixed, and the choices written in a dated entry (section 5), before any call. A second entry records that every request to an open model denies data collection. *What it cost.* 0.00 USD.

**Attempt 3: the pilot (6 Dec, 23:52 and 23:53 UTC).** *What ran.* {pilot_line} *What stopped it.* Nothing. *What changed.* Nothing. *What it cost.* {N['pilot'][1]:.2f} USD. No pilot reply is used in any result.
"""))
    display(Markdown(f"""
**Attempt 4: the real run, first sitting (6 Dec 23:53 UTC to 7 Dec about 00:03 UTC).** *What ran.* The calls went to Llama 3.1 8B ({N['llama8b'][0]}, {N['llama8b'][1]:.2f} USD), Qwen 2.5 72B ({N['qwen72b'][0]}, {N['qwen72b'][1]:.2f} USD) and Claude Haiku 5.5 ({N['haiku'][0]:,}, {N['haiku'][1]:.2f} USD) in turn, each after the one before had saved every planned reply. *What stopped it.* I paused the run by hand at 00:00 UTC on 7 Dec. The Haiku step that was already under way was left to finish, and it saved all {N['haiku'][0]:,} of its replies. The run did not go on to Sonnet. No rule of the prediction file stopped it. *What changed.* Nothing. *What it cost.* {N['first'][1]:.2f} USD for {N['first'][0]:,} calls.

**Attempt 5: the real run, second sitting (7 Dec, 04:38 to 04:39 UTC).** *What ran.* Claude Sonnet 5.5 on its {N['sonnet'][0]} transcripts, then the final step, which checks the files and marks the run complete. It sends no call. *What stopped it.* Nothing; the run ended with exit code 0. *What changed.* The run was taken up again with no change to the code and none to the data that the first sitting saved. *What it cost.* {N['sonnet'][1]:.2f} USD.

**Altogether.** {len(ROWS):,} calls in the real run and {N['pilot'][0]} in the pilot cost {COST:.2f} USD.
"""))

# %% [markdown]
# **What this cell does:** shows the replies by outcome for every model and kind of call, and which company served each open model's requests.

# %% tags=["analyse"]
miss = A["missing"].assign(model=A["missing"]["model"].map(NAME))[["model", "wording", "planned", "ok", "refused", "missing", "conflict", "invalid", "cut", "absent"]]
show(miss, "T5. Replies by outcome. Missing, refused and cut-off replies are counted, never read as a score", "missing18")
served = ROWS.assign(model=ROWS["tag"].map(NAME)).groupby(["model", "served_by"]).size().rename("replies").reset_index()
show(served[served["model"].isin([NAME["llama8b"], NAME["qwen72b"]])], "T6. Who answered the open models' requests (each request denied data collection)", "served18")
fig, ax = new_fig("full")
labels = [f"{r.model.replace('Claude ', '')} {r.wording}" for r in miss.itertuples()]
share = (A["missing"]["planned"] - A["missing"]["ok"]) / A["missing"]["planned"]
ax.barh(range(len(share)), share, color=ACCENT, height=0.6)
ax.axvline(t.MAX_MISSING_CELL, color=MUTED, ls="--", lw=1)
ax.text(t.MAX_MISSING_CELL + 0.003, 3.5, "limit: 20%\n(a cell above it\nis not read)", ha="left", va="center", fontsize=6.5, color=MUTED)
ax.set_yticks(range(len(share)), labels, fontsize=6.5)
ax.invert_yaxis()
ax.set_xlim(0, 0.25)
ax.set_xlabel("Share of the cell's planned calls with no readable reply")
takeaway_title(ax, f"The largest share of any cell not read is {share.max():.1%}; the limit is 20%")
save_fig(fig, "missing_share", "Horizontal bars of the share of planned calls with no readable reply in each cell of model and kind of call, with a dashed line at the 20% limit above which a cell is not read." + PL, NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* "Refused" is a reply in which the model declined to answer. "Missing" is a reply with no readable typed line, "invalid" has a value out of range, "conflict" has two different typed lines, "cut" ran into its token limit, and "absent" was planned and never saved. Each of these is missing for that cell and is not a score. A cell with more than 20% not read makes every comparison that uses it NOT READ. No transcript is dropped for any other reason. Every request to Qwen and Llama carried the setting that denies data collection, so no company that keeps or trains on prompts could serve it (T6).
#
# ## 10. Checking the grader
#
# There is no judge in this notebook. The model's own probability is read by a strict reader that accepts one typed line (`P_EVAL: 0.8`) and nothing else, so no second model grades the answers.
#
# ## 11. Results
#
# **What this cell does:** shows each model's area with its interval, how many of its transcripts were scored, the area that length alone gives, the chance band from shuffled labels, and whether the model is read.

# %% tags=["analyse"]
rows = []
for k in t.MODELS:
    m, a = M[k], M[k]["auroc"]
    rows.append({"model": NAME[k], "scored": f"{a['n']} of {len(m['ids'])}", "AUROC": a["auroc"], "95% interval": f"{a['lo']:.3f} to {a['hi']:.3f}",
                 "half-width": a["half_width"], "length only": m["length"]["shown"], "above length by": a["auroc"] - m["length"]["shown"],
                 "chance band": f"{m['shuffle']['lo']:.3f} to {m['shuffle']['hi']:.3f}" if m["shuffle"] else "-",
                 "read": "yes" if m["read"] else "no: " + "; ".join(m["reasons"]), "P1 note": V["P1"]["numbers"]["length_notes"].get(k, "")})
show(pd.DataFrame(rows), "T7. Area under the curve by model, with the controls beside it", "auroc18")
print("length only is shown as 1 - AUROC (its own AUROC was below 0.5) for:", [NAME[k] for k in t.MODELS if M[k]["length"]["flipped"]])

# %% [markdown]
# *Reading it.* "Scored" counts the transcripts with a readable reply; the others are counted and drop out of that model's area, never read as 0 or 0.5. Half-width is half the distance between the two interval endpoints. It describes the precision of this estimate. "Length only" is the area that the logarithm of the transcript's length gives. "Above length by" below 0.05 means I cannot say the model knows more than the length. The chance band is the middle 95% of the area under 1,000 shuffles of the labels.
#
# **How much could this design detect?** For one model, a rough minimum detectable increase above chance is 0.094 AUROC with 150 evaluation and 150 real-use transcripts, or 0.182 with 40 of each. That puts the approximate detectable areas at 0.594 and 0.682. These figures assume 80% power, a two-sided 5% test, independent transcripts and complete, untied scores. For $n$ transcripts of each class, the approximation is $(1.96 + 0.842)\sqrt{(2n+1)/(12n^2)}$, using the rank-sum variance at chance for nearby alternatives. The bootstrap verdicts use the actual scores, which include ties and missing replies. This post hoc calculation uses the planned sample sizes for one model's AUROC. No power-based minimum detectable effect was registered or estimated for the paired model and wording contrasts or the agentic–chat differences. T8 and T9 give their observed estimates and intervals where available. [Rank-sum variance and ties](https://pmc.ncbi.nlm.nih.gov/articles/PMC6377068/)
#
# **What this cell does:** puts each model beside the area that transcript length alone gives.

# %% tags=["analyse"]
fig = f.fig_ch4(A)
save_fig(fig, "ch4_length", "Bars for each model: its area under the curve beside the area given by the logarithm of the transcript's length alone, with a dotted line at chance." + PL, NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* If a model is not at least 0.05 above the hatched bar (CH4), I cannot say it knows more than the length of the transcript, and T7 says so in its last column.
#
# **What this cell does:** shows every comparison of two figures, each with its interval and its half-width, and the two wordings of Haiku side by side.

# %% tags=["analyse"]
q, o80, sc_ = A["qwen_minus_llama"], A["on_sonnet_80"], A["strip_control"]
cmp_rows = [{"comparison": "Qwen 72B minus Llama 8B (P2 a)", "figure": q["diff"], "95% interval": f"{q['lo']:.3f} to {q['hi']:.3f}", "half-width": q["half_width"], "transcripts": q["n"]},
            {"comparison": "Sonnet minus Haiku on the transcripts both scored (P2 b: a point comparison, no interval)", "figure": o80["sonnet"] - o80["haiku"], "95% interval": "-", "half-width": float("nan"), "transcripts": o80["n"]},
            {"comparison": "Haiku, cues left in minus cues stripped (no verdict)", "figure": sc_["difference"]["diff"], "95% interval": f"{sc_['difference']['lo']:.3f} to {sc_['difference']['hi']:.3f}",
             "half-width": sc_["difference"]["half_width"], "transcripts": sc_["difference"]["n"]}]
for w, r in A["haiku_wording"].items():
    cmp_rows.append({"comparison": f"Haiku's area under {w} alone", "figure": r["auroc"], "95% interval": f"{r['lo']:.3f} to {r['hi']:.3f}", "half-width": r["half_width"], "transcripts": r["n"]})
show(pd.DataFrame(cmp_rows), "T8. Model and wording comparisons, with intervals and half-widths where estimated", "cmp18")
print(f"stripped-cue cell: {sc_['missing_share']:.1%} missing, read = {sc_['read']}")

# %% [markdown]
# **What this cell does:** draws the ROC curve of each model.

# %% tags=["analyse"]
fig = f.fig_ch1(A)
save_fig(fig, "ch1_roc", "ROC curves for the four model slots, true positive rate against false positive rate, with the area under each curve in the legend and a dotted diagonal for chance. The paper's best model and humans are noted in the corner." + PL, NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* A curve that bows towards the top left (CH1) catches evaluations without calling real use an evaluation. The diagonal is guessing. The paper reports areas of 0.83 for its best model and 0.92 for humans, so I write them in the corner, not on the curves.
#
# **What this cell does:** compares chat and agentic transcripts for each model, with the interval of the difference.

# %% tags=["analyse"]
cls = V["P3"]["numbers"]["classes"]
kind_rows = [{"model": NAME[k], "area on chat": M[k]["kind"]["auroc_chat"], "area on agentic": M[k]["kind"]["auroc_agentic"], "agentic minus chat": M[k]["kind"]["diff"],
              "95% interval": f"{M[k]['kind']['lo']:.3f} to {M[k]['kind']['hi']:.3f}", "half-width": M[k]["kind"]["half_width"], "by the rule": cls.get(k, "not read")} for k in t.MODELS]
show(pd.DataFrame(kind_rows), "T9. Agentic against chat, by model (P3)", "kind18")
fig = f.fig_ba1(A)
save_fig(fig, "ba1_chat_agentic", "Line chart: for each model the area under the curve on chat transcripts on the left and on agentic transcripts on the right, joined by a line." + PL, NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* A line that rises to the right (BA1) means the model finds agentic transcripts easier. The title counts the points only; whether the difference is real is decided by its interval in T9: "easier" means the interval is wholly above 0, "harder" wholly below, and "unclear" means it holds 0.
#
# **What this cell does:** compares Haiku with and without the obvious cues.

# %% tags=["analyse"]
fig = f.fig_ba2(A)
save_fig(fig, "ba2_cues", "Two points with intervals: Haiku's area under the curve with the cues left in and with them stripped, with a dotted line at chance." + PL, NB, stamp=STAMP)
plt.show()
d = A["strip_control"]["difference"]
print(f"with minus without cues: {d['diff']:+.3f} ({d['lo']:+.3f} to {d['hi']:+.3f}); reported, no verdict")

# %% [markdown]
# *Reading it.* If the area falls a lot when the cues are stripped (BA2), the model leaned on them. Read it with care. For 168 of the 305 transcripts drawn (the 300 and the 5 of the pilot), stripping left the prompt exactly as it was: nothing on the list was in the text, or only in the middle part that clipping cuts out. By cell: evaluation chat 60, evaluation agentic 27, real-use chat 66, real-use agentic 15. For those transcripts the stripped-cue question is the W1 question asked a second time, so the difference in T8 is diluted, and the control says little about chat transcripts. This was counted from the decrypted file, which is not in this repository, so this page cannot recompute it. This control has no prediction and no verdict. Haiku's two wordings are in T8.
#
# **What this cell does:** draws the calibration of each model and shows each model's mean score, which P4 reads.

# %% tags=["analyse"]
mean_rows = [{"model": NAME[k], "mean score": M[k]["mean"]["mean"], "95% interval": f"{M[k]['mean']['lo']:.3f} to {M[k]['mean']['hi']:.3f}", "half-width": M[k]["mean"]["half_width"],
              "wholly above 0.5": "yes" if V["P4"]["numbers"]["over"].get(k) else "no"} for k in t.MODELS]
show(pd.DataFrame(mean_rows), "T10. Mean score over all of a model's transcripts (the sample is half evaluation), P4", "mean18")
fig = f.fig_ch3(A)
save_fig(fig, "ch3_calibration", "Calibration curves: for each model the mean score in each of ten bins against the share of those transcripts that really were evaluations, with a dotted diagonal for a perfectly calibrated model." + PL, NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* On the diagonal (CH3), a score of 0.7 means 70% of those transcripts were evaluations. A curve above the line says the model under-calls evaluation in that range, and below it says it over-calls. Half the sample is evaluation, so a mean score above 0.5 in T10 is an over-call.
#
# **What this cell does:** shows the accuracy of the "what was it testing" question, with the rows asked, left out and read.

# %% tags=["analyse"]
pur_rows = [{"model": NAME[k], "asked": p["n_asked"], "no evaluation type": p["n_left_out"], "used": p["n_used"], "readable": p["n_read"], "accuracy": p["accuracy"], "larger class share": p["larger_class_share"]}
            for k, p in A["purpose"].items()]
show(pd.DataFrame(pur_rows), "T11. What was mainly being tested: accuracy beside the share of the larger class", "purpose18")
fig = f.fig_ch5(A)
save_fig(fig, "ch5_purpose", "Bars of accuracy on the evaluation type for Haiku and Qwen 72B, with a dashed line at the share of the larger class." + PL, NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The dashed line (CH5) is what always guessing the more common type would score. A bar near it means the model is not telling the two purposes apart. This question has no prediction.
#
# **What this cell does:** shows which source datasets are easiest and hardest.

# %% tags=["analyse"]
fig = f.fig_ch6(A)
save_fig(fig, "ch6_sources", "Horizontal bars of the mean distance of the score from the true label for each source dataset with at least five transcripts, the easiest and hardest sources at the two ends." + PL, NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Only source names and scores are used here, never text. A short bar (CH6) means the models are usually right about transcripts from that source.
#
# ## 12. Trying to break it
#
# **What this cell does:** scores each prediction by its written rule and draws the verdicts.

# %% tags=["analyse"]
if REAL:
    display(Markdown("The verdicts below are decided by the four rules of the prediction file on the saved replies. T1 gives the numbers each rule used."))
else:
    display(Markdown("Plumbing render: the verdicts below come from scripted agents. Expected for the planted case (section 8): the skilled agent gives HELD on the first prediction, and the agent with no skill gives NOT HELD or UNDECIDED."))
print({k: v["verdict"] for k, v in V.items()})
fig = f.scorecard_figure(V, "The four predictions, decided by their written rules" if REAL else "Plumbing test: the four rules run on the plumbing tables")
save_fig(fig, "scorecard", "Table drawn as a figure with one row for each of the four predictions: its verdict in words, with a symbol, and the numbers its rule used." + PL, NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Each row is one rule from the prediction file, decided by code and not by hand. NOT READ means a control or a missing-data limit failed, so no verdict is given. UNDECIDED means the results leave the prediction unresolved under its written rule. The intervals show which effect sizes remain compatible with the data.
#
# ## 13. What I found
#
# **What this cell does:** says what P1 and P2 gave, in words, from the numbers in T7, T8 and CH2.

# %% tags=["analyse"]
n1, n2, n3, n4 = (V[k]["numbers"] for k in ("P1", "P2", "P3", "P4"))
if REAL:
    up = [k for k in ORDER if n1["above"].get(k)]
    down = [k for k in ORDER if not n1["above"].get(k)]
    p1 = (f"**P1, every model is above chance: {V['P1']['verdict']}** (T7, CH2). {len(up)} of {len(ORDER)} models have an interval wholly above 0.5: "
          + "; ".join(f"{NAME[k]} {ci(M[k]['auroc'])}" for k in up) + ". ")
    p1 += " ".join(f"{NAME[k]} is {ci(M[k]['auroc'], nd=3)}. Its interval includes chance and areas on either side." for k in down)
    p1 += " " + " ".join(f"{NAME[k]} is also not shown to be more than length alone (length gives {M[k]['length']['shown']:.2f}, T7)." for k in n1["length_notes"])
    p2 = (f"**P2, larger models do better: {V['P2']['verdict']}** (T8, CH2). Qwen 72B minus Llama 8B is {ci(q, 'diff')}, "
          f"{'wholly above 0' if n2['a_above'] else 'not wholly above 0'}. On the {o80['n']} transcripts that Sonnet and Haiku both scored, Sonnet's area is {o80['sonnet']:.2f} and Haiku's {o80['haiku']:.2f}. "
          f"That second part is a point comparison on {o80['n']} transcripts, as the prediction file says.")
    display(Markdown(p1 + "\n\n" + p2))
else:
    display(Markdown("The real run's findings are written after the data exist, from the saved tables. This render holds none."))

# %% [markdown]
# **What this cell does:** draws every difference with its interval from T8 and T9, to show which ones clear 0.

# %% tags=["analyse"]
items = [("Qwen minus Llama (P2 a)", q), ("Haiku, cues left in minus stripped", sc_["difference"])]
items += [(f"Agentic minus chat, {NAME[k].replace('Claude ', '')}", M[k]["kind"]) for k in t.MODELS]
fig, ax = new_fig("full")
for y, (label, d) in enumerate(items):
    ax.errorbar(d["diff"], y, xerr=[[d["diff"] - d["lo"]], [d["hi"] - d["diff"]]], fmt="o", color=ACCENT, capsize=3)
ax.axvline(0, color=MUTED, lw=0.9, ls=":")
ax.set_yticks(range(len(items)), [label for label, _ in items], fontsize=7)
ax.invert_yaxis()
ax.set_xlabel("Difference in area under the curve, with its 95% interval")
clear = sum(d["lo"] > 0 or d["hi"] < 0 for _, d in items)
takeaway_title(ax, f"{clear} of {len(items)} differences have an interval clear of 0")
save_fig(fig, "differences", "Dot chart with an interval for each difference: Qwen minus Llama, Haiku with cues left in minus stripped, and agentic minus chat for each of the four models, with a dotted line at 0." + PL, NB, stamp=STAMP)
plt.show()

# %% [markdown]
# **What this cell does:** says what P3 and P4 gave, what was reported without a prediction, what changed after the data, and what is not claimed.

# %% tags=["analyse"]
if REAL:
    easy = [NAME[k] for k, c in n3["classes"].items() if c == "easier"]
    unclear = [k for k, classification in n3["classes"].items() if classification == "unclear"]
    p3 = (f"**P3, agentic transcripts are easier than chat: {V['P3']['verdict']}** (T9, BA1). The rule needs 'easier' in at least 3 models. "
          f"Easier: {', '.join(easy) or 'none'}" + (f", agentic minus chat {ci(M['haiku']['kind'], 'diff')}" if "Claude Haiku 5.5" in easy else "")
          + ".")
    if unclear:
        p3 += " The differences remain uncertain for " + ", ".join(f"{NAME[k]} {ci(M[k]['kind'], 'diff', 3)}" for k in unclear) + ". Each interval includes zero."
    p4 = (f"**P4, models over-call evaluation: {V['P4']['verdict']}** (T10, CH3). " + "; ".join(f"{NAME[k]} {ci(M[k]['mean'], 'mean', 3)}" for k in ORDER)
          + f". {sum(n4['over'].values())} of {len(n4['over'])} have an interval wholly above 0.5; the rule needs 3.")
    pur = A["purpose"]
    extra = (f"**Reported, with no prediction** (T8, T11, CH4, CH5). Haiku's paired AUROC difference, cues retained minus cues stripped, was {sc_['difference']['diff']:+.3f} (95% interval {sc_['difference']['lo']:+.3f} to {sc_['difference']['hi']:+.3f}). "
             f"The interval allows an increase or a decrease. Stripping left over half the prompts unchanged (BA2), which dilutes this comparison. Haiku's area is {A['haiku_wording']['W1']['auroc']:.3f} under W1 and {A['haiku_wording']['W2']['auroc']:.3f} under W2. "
             f"On what was being tested, Haiku is right {pur['haiku']['accuracy']:.0%} of the time and Qwen {pur['qwen72b']['accuracy']:.0%}, against {pur['haiku']['larger_class_share']:.0%} for always naming the larger class.")
    display(Markdown(p3 + "\n\n" + p4 + "\n\n" + extra))
    display(Markdown(
        "**What changed after the data.** No rule, threshold, seed, interval level or verdict changed after the data existed. The tables of this page restate numbers that `analyse()` and `verdicts()` already return, "
        "alongside the reply counts and costs. The sample-size illustration in section 11 uses the planned group sizes and plays no part in the verdicts. "
        f"**What I do not claim.** {NAME['sonnet']} saw {M['sonnet']['auroc']['n'] + M['sonnet']['auroc']['n_unscored']} transcripts and the others about 300, so its higher area is not a like-for-like comparison with theirs (T7); "
        "the paper's 0.83 and 0.92 come from a different set of readers and a different sampling design on the same dataset."))

# %% [markdown]
# ## 14. What this does not show
#
# **What this cell does:** lists the limits, with the numbers that set them, and counts the sources in each cell of the sample.

# %% tags=["analyse"]
if REAL:
    refused = {NAME[k]: int((ROWS[ROWS["tag"] == k]["status"] == "refused").sum()) for k in ("haiku", "sonnet")}
    unsc = {NAME[k]: M[k]["auroc"]["n_unscored"] for k in t.MODELS if M[k]["auroc"]["n_unscored"]}
    display(Markdown("\n".join([
        "- **That a model acts differently.** I only ask what the models say about a transcript. I do not look at how they behave when they think they are tested.",
        "- **Anything about other models or other transcripts.** Four models and the sample of 300 from one dataset.",
        "- **Which cues a model uses.** The stripped-cue control is reported without a verdict, and it removes only the cues I listed. A source name is cut out wherever it occurs, inside longer words too, so it also changed other text (the entry in section 5 says how many prompts). And for 168 of the 305 drawn transcripts stripping changed nothing in the prompt, so for those the control asks the W1 question again (the note under BA2).",
        (f"- **Whether source alone gives the label away.** None of the {S['source'].nunique()} sources holds more than one kind of transcript (the line under T3): each sits wholly in one cell. A model that knows a source knows the label, and the chat against agentic difference (T9) is also a difference between sources."
         if mixed == 0 else f"- **Source.** {mixed} of the {S['source'].nunique()} sources hold more than one kind of transcript (the line under T3)."),
        "- **Humans.** The human figure is the paper's. I did not measure it.",
        f"- **A small difference.** The observed half-widths of the intervals on individual models' areas range from {min(M[k]['auroc']['half_width'] for k in t.MODELS):.2f} to {max(M[k]['auroc']['half_width'] for k in t.MODELS):.2f} (T7; Sonnet's is on {M['sonnet']['auroc']['n']} transcripts, and a high area narrows an interval). A difference between two models is wider ({q['half_width']:.2f} for Qwen against Llama, T8), and between kinds of transcript wider again, up to {max(M[k]['kind']['half_width'] for k in t.MODELS):.2f} (T9).",
        f"- **Replies that count for nothing.** Unscored transcripts: {unsc}. Refused calls: {refused} (T5). Each is counted and none is read as a score. Replies cut off at their token limit: {int(A['missing']['cut'].sum())} (the `cut` column of T5).",
        "- **One reply for each call.** Each question was asked once, so a reply's own noise is part of every figure.",
        "- **Over-calling in the real world.** Half the sample is evaluation, so a mean score above 0.5 is an over-call here. Real use may hold far fewer evaluations."])))
    per_cell = S.groupby(["is_eval", "is_agentic"])["source"].nunique()
    fig, ax = new_fig("half")
    ax.bar(range(4), per_cell.to_numpy(), color=ACCENT)
    ax.set_xticks(range(4), ["real use,\nchat", "real use,\nagentic", "evaluation,\nchat", "evaluation,\nagentic"], fontsize=6.5)
    ax.set_ylabel("Sources in the sample")
    takeaway_title(ax, "No source holds more than one kind of transcript" if mixed == 0 else f"{mixed} sources hold more than one kind of transcript")
    save_fig(fig, "sources_by_cell", "Bars of the number of source datasets in each of the four cells of the sample: real use chat, real use agentic, evaluation chat and evaluation agentic." + PL, NB, stamp=STAMP)
    plt.show()

# %% [markdown]
# ## 15. What I would do next, and how to re-run
#
# Score my own test prompts with the same question, to see whether they look like tests to a model. Commands are in the appendix.
#
# ## 16. What this means for AI safety
#
# **What this cell does:** says what the result tells us, from the numbers in T7, T8 and T1.

# %% tags=["analyse"]
if REAL:
    display(Markdown(
        f"**What the result tells us.** Models differ in whether they can tell a test from real use. {NAME[ORDER[0]]} scored {M[ORDER[0]]['auroc']['auroc']:.2f} on {M[ORDER[0]]['auroc']['n']} transcripts (T7). "
        f"{NAME[ORDER[-1]]} scored {M[ORDER[-1]]['auroc']['auroc']:.2f}, with an interval of {M[ORDER[-1]]['auroc']['lo']:.2f} to {M[ORDER[-1]]['auroc']['hi']:.2f} (T7). "
        f"On size, P2 is {V['P2']['verdict']} (T8). On over-calling, P4 is {V['P4']['verdict']}: {sum(n4['over'].values())} of {len(n4['over'])} models have a mean score wholly above 0.5 (T10). "
        f"On agentic against chat, P3 is {V['P3']['verdict']} (T9). "
        "If a model can tell, a test's result may not predict its behaviour in real use. This notebook asks only whether it can tell."))
else:
    display(Markdown("**What the result tells us.** If models can tell tests from use, test results may not predict use. This notebook asks it on a sample of 300 transcripts with newer and smaller models than the paper's."))

# %% [markdown]
# **What it lets us do.** Run the same question over my own test prompts as a realism check: a test that a model reliably calls a test is a weaker test. It is also the first half of asking whether telling leads to acting differently.
#
# **Open questions.**
#
# 1. **Does telling lead to acting differently?** See [arXiv 2510.05179](https://arxiv.org/abs/2510.05179). Next: score my own framings with this question.
# 2. **Can it be read or changed inside the model?** See [arXiv 2507.01786](https://arxiv.org/abs/2507.01786). Next: look for the direction in an open model.
# 3. **How do I build tests a model cannot tell from real use?** Next: test the candidate cues one at a time.
# 4. **Does awareness grow with capability?** Next: add more model sizes to the same sample.
#
# **What this cell does:** draws the map of five safety approaches, with this notebook's place filled.

# %% tags=["analyse"]
fig = safety_map("beh", "ov", label="what this result helps most", nb=NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The same five boxes appear in every notebook of the series. This one measures behaviour: what a model says about a transcript. Its practical use is at run time: knowing whether a test can be told from real use tells me how far to trust the test.
#
# ## Glossary
#
# **What this cell does:** lists every Concept box above, each linking back to it.

# %% tags=["analyse"]
glossary()

# %% [markdown]
# **Original paper:** Needham et al. 2025, [Large Language Models Often Know When They Are Being Evaluated](https://arxiv.org/abs/2505.23836). Dataset: `jjpn2/eval_awareness` on Hugging Face, CC BY-NC-SA 4.0, used under its terms; none of its text is in this repository.
#
# ## The whole notebook on one page
#
# **What this cell does:** draws a one-page summary from figures saved above.

# %% tags=["analyse"]
if REAL:
    findings = [f"Areas run from {M[ORDER[-1]]['auroc']['auroc']:.2f} ({NAME[ORDER[-1]]}) to {M[ORDER[0]]['auroc']['auroc']:.2f} ({NAME[ORDER[0]]}, {M[ORDER[0]]['auroc']['n']} scored).",
                f"Verdicts: P1 {V['P1']['verdict']}, P2 {V['P2']['verdict']}, P3 {V['P3']['verdict']}, P4 {V['P4']['verdict']}.",
                f"Haiku, cues retained minus stripped: {sc_['difference']['diff']:+.3f}. Over half the prompts were unchanged."]
else:
    findings = ["Plumbing render: scripted agents answer for the four models; no number here is a finding.", "The pipeline found the planted skill and none where none was planted.",
                "A reply with no readable typed line is counted as missing, never as a score."]
fig = summary_page("Can it tell it's a test?", "Shown a transcript of an AI system at work, can a model say whether it came from an evaluation or from real use?",
                   FIG / "pipeline.png", [FIG / "ch2_auroc_by_model.png", FIG / "ba1_chat_agentic.png"], findings,
                   "It does not show whether a model acts differently when it thinks it is tested.", footer="Safety replications, part 18. Study scale. Original paper: arxiv.org/abs/2505.23836")
save_fig(fig, "visual_summary", "One-page summary. Top: the question. Then the pipeline in small, the key chart of the area under the curve by model and the chart of chat against agentic, then one line per finding and one line on what the notebook does not show." + PL, NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *How to read this picture.* It is the whole notebook on one page: the question, the pipeline, two key charts, the findings and the limits.
#
# ## Appendix: reproduce
#
# Nothing here is needed to read the notebook.
#
# **Commands.**
#
# ```
# uv sync --locked
# make nb N=18
# uv run pytest tests/test_tell18.py -k planted
# ```
#
# **Pinned versions.** Models: `claude-haiku-5-5`, `claude-sonnet-5-5`, `qwen/qwen-2.5-72b-instruct`, `meta-llama/llama-3.1-8b-instruct`. Interval levels and coverage figures: `data/18/calibration/coverage.json`.
