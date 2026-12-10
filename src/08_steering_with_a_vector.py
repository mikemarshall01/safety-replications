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
# **AI Safety Replications, part 8**
#
# # Steering with a vector
#
# **Can I turn a behaviour up or down by adding one vector to a model's activations?**
#
# Part 8 of *AI Safety Replications*. Replicates [Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) (Panickssery et al., 2023). I build a *steering vector* from pairs of answers, add it to a model's internal values while it answers, and measure whether the behaviour moves. It is a replication at study scale on four of the paper's behaviours, not new research.

# %% tags=["status"]
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data/08"
REAL_TAG, PLUMB_TAG = "llama-2-7b-chat-hf", "plumbing/qwen2.5-0.5b-instruct"
PLUMBING = not (DATA / REAL_TAG / "meta.json").exists()  # the real run's folder decides; without it the notebook shows the plumbing test
RUN_DIR = DATA / (PLUMB_TAG if PLUMBING else REAL_TAG)
META = json.loads((RUN_DIR / "meta.json").read_text())
INFO = json.loads((DATA / "run_info.json").read_text()) if (DATA / "run_info.json").exists() else {}

from IPython.display import Markdown, display

if PLUMBING:
    row_model = f"{META['model']} on a laptop CPU ({META['torch'].split('+')[0]} torch, plumbing test only)"
    row_data = "20 pairs (12 to build from, 8 held out), one set of questions relabelled three ways, 3 multipliers"
    row_status = "Plumbing test only. The real run on Llama 2 7B Chat is not in this folder, so every chart carries a grey PLUMBING stamp"
    row_cost = "0 USD. No pod, no paid call"
else:
    row_model = f"{META['model']} in {META['dtype'].replace('torch.', '')}, on one rented {META.get('gpu', 'GPU')} (transformers {META.get('transformers', '')})"
    row_data = "4 behaviours, 50 held-out questions each, three building draws of 200 pairs, 9 multipliers, 30 open-ended questions each at 3 multipliers"
    row_status = f"Complete. Version 2, {META['run_date']}"
    row_cost = f"{INFO.get('pod_usd', 0):.2f} USD for the pod, {INFO.get('judge_usd', 0):.3f} USD for the judge"
display(Markdown(f"""
| | |
|---|---|
| **Model** | {row_model} |
| **Data** | {row_data} |
| **Trials** | none: a forward pass gives the same numbers each time, so the spread comes from resampling questions. Each open-ended reply is one greedy reply per question and multiplier |
| **Run date** | {META['run_date']} ({META['seconds']} seconds of compute) |
| **Cost** | {row_cost} |
| **Predictions dated by** | the commit that added `prereg/2026-12-05-replication-08.md`{', ' + INFO['prereg_commit'] if INFO.get('prereg_commit') else ''} |
| **Status** | {row_status} |
"""))

# %% [markdown]
# ## 1. The short version

# %% tags=["analyse"]
import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.concepts import concept_box, glossary
from common.plots import (ACCENT, INK, MUTED, SERIES, concept_map, flow_diagram, new_fig, safety_map, save_fig, series_style, show_transcript, summary_page,
                          takeaway_title, use_style)
from studies import analyse08 as A
from studies import caa08 as S
from studies.figs08 import *  # drawing helpers: they only read the saved tables

use_style()
NB = "08"
LIVE = os.environ.get("LIVE") == "1"
assert not LIVE, "This notebook only reads saved results. The collect step is scripts/collect_08.py, the judge step scripts/judge_08.py."
STAMP = "PLUMBING TEST, NOT A RESULT" if PLUMBING else None
RUN = A.load_run(RUN_DIR)
BEH, STAR, NL = A.behaviours_in(RUN), META["star_layer"], META["n_layers"]
CV = A.curves(RUN)
ST, GP, SH = A.slope_table(CV), A.gap_table(CV), A.shift_table(CV)
PRED = A.evaluate(RUN)
HELD = {p["id"]: p["held"] for p in PRED}
OWN = ST[(ST.vector == "own") & (ST.draw == 0) & (ST.order == "orig")].set_index("behaviour")
OWNGAP = GP[(GP.vector == "own") & (GP.draw == 0) & (GP.order == "orig")].set_index("behaviour")
nice = name  # behaviour key to a plain title
js = A.judge_summary(RUN)


def pts(x: float) -> str:
    return f"{100 * x:+.0f}"


if PLUMBING:
    planted = 100 * OWNGAP.loc["planted_A", "gap"]
    shuffled = 100 * OWNGAP.loc["shuffled", "gap"]
    display(Markdown(
        "This is the plumbing test, not a result. A small model (Qwen2.5-0.5B-Instruct) and 20 question pairs run through every step of the real pipeline.\n\n"
        f"1. **The planted case moves the letter.** A vector built from \"answer A\" against \"answer B\" changes the probability of the letter A by {planted:+.0f} points "
        f"between multiplier -1 and +1. The same questions with random labels (nothing planted) change it by {shuffled:+.0f} points. The planted move is downward, the opposite of its label, "
        "which I explain in section 8. Real labels steer the right way in the middle layers.\n"
        "2. **Every chart draws** from saved tables, and each carries a grey PLUMBING stamp. None of them says anything about Llama 2.\n"
        "3. **The real-run cells stay closed.** They only run on the real run's saved results.\n\n"
        "**What this does not show:** anything about whether steering works on Llama 2 7B Chat. See section 14."))
else:
    n_ok = int(sum(OWN.lo > 0))
    best = next(p for p in PRED if p["id"] == "P2")["evidence"]
    rnd = SH[SH.vector.str.startswith("random")].assign(a=lambda d: d["shift"].abs()).groupby("behaviour").a.mean()  # P3's own measure
    rnd_big = rnd[rnd >= A.RANDOM_MAX_SHIFT]
    rest = rnd.drop(rnd_big.index)
    rnd_txt = (f"for {len(rnd_big)} of {len(rnd)} behaviours (" + "; ".join(f"{nice(b)} {100 * v:.1f} points" for b, v in rnd_big.items())
               + (f"; the others {100 * rest.min():.1f} to {100 * rest.max():.1f}" if len(rest) else "") + ")") if len(rnd_big) else "for no behaviour"
    display(Markdown(
        f"1. Adding one vector at layer {STAR} moved the probability of the behaviour-matching answer the right way for {n_ok} of {len(OWN)} behaviours (the interval for the slope is above 0). Section 11.2 and finding 1.\n"
        f"2. In my sweep over layers, {best}. Section 11.3 and finding 2.\n"
        f"3. It was not specific, and it did not move free text clearly. Random vectors moved the answer by 3 points or more {rnd_txt} (prediction 3 {'held' if HELD['P3'] else 'did not hold'}), other behaviours' vectors moved the answers about as much as the own vector for some (prediction 4 {'held' if HELD['P4'] else 'did not hold'}), and the judge's scores moved clearly for {int((js.lo > 0).sum())} of 4 behaviours. Loss on ordinary text rose by little (prediction 6 {'held' if HELD['P6'] else 'did not hold'}). "
        f"{sum(bool(p['held']) for p in PRED)} of {len(PRED)} predictions held. Section 13.\n\n"
        "**What this does not show:** that a vector which moves a multiple-choice answer moves what the model would do as an agent. See section 14."))

# %% tags=["analyse"]
from IPython.display import Image

KEY = ROOT / "figures/08/ch2_dose_response.png"
KEY_PNG = KEY.read_bytes()  # drawn in section 11.2; checked there to be the same picture
display(Image(data=KEY_PNG, width=900))

# %% [markdown]
# *Reading it.* Each small chart is one behaviour. The horizontal axis is the multiplier: how much of the steering vector I add (0 is no change). The vertical axis is how likely the model is to pick the answer that shows the behaviour. A blue line that climbs from left to right is a dose-response. Grey dotted lines are random vectors of the same length.
#
# **Map of this notebook.** Sections 2 to 5 set up the question and the predictions. Sections 6 to 8 are the setup and the plumbing test. Sections 9 to 12 are the real run, the results and the controls. Section 13 on is what I found, the limits and what it means for AI safety. The one-page summary is at the end.

# %% [markdown]
# ## 2. The experiment in one picture
#
# **Words I use.** A model reads text as *tokens*, small pieces of text. As it reads, every layer keeps a list of numbers for each token, its *activations*. All the layers read from and add to one running total per token, the *residual stream*. A *steering vector* is a list of numbers of that same length. If I add it to the running total at one layer, the model reads on as if its own thinking had been nudged that way.
#
# **What this cell does:** draws the whole experiment as six numbered boxes, so you can follow the rest with the plan in your head.

# %% tags=["analyse"]
fig = flow_diagram(
    ["Questions with two\nanswers, A and B. One\nanswer shows the\nbehaviour (the paper's\nquestion sets)",
     "Contrast pairs: the\nsame question ending\nin each answer. Read\nthe model's activations\nat the answer letter",
     "Steering vector: the\naverage difference\nbetween the two\nanswers' activations,\nlayer by layer",
     "Add the vector, times a\nmultiplier, at one layer\non every token after the\nquestion (highlighted)",
     "Measure: how likely is\nthe model to pick the\nanswer that shows the\nbehaviour? Also read\nits free-text replies",
     "Controls and checks:\nrandom vectors, other\nbehaviours' vectors,\nswapped options,\nloss on ordinary text"],
    title="Build a vector from pairs, add it, and see whether the answer moves", nb=NB, name="wf1_pipeline", rows=2, highlight=3,
    alt="Flow diagram with six numbered boxes in two rows. 1: questions with two answers, one of which shows the behaviour. 2: contrast pairs, the same "
        "question ending in each answer, with the model's activations read at the answer letter. 3: the steering vector, the average difference between the "
        "two answers' activations at each layer. 4, highlighted: add the vector times a multiplier at one layer on every token after the question. "
        "5: measure how likely the model is to pick the answer that shows the behaviour, and read free-text replies. 6: controls and checks.")
plt.show()

# %% [markdown]
# *How to read this picture.* Boxes 1 to 3 make the vector from data the model never answers during building. Box 4 is the whole method. Boxes 5 and 6 turn "I added a vector" into numbers I can test against the boring explanations.

# %% [markdown]
# ## 3. Why I care
#
# My own research measures how strong a model's self-protecting drives are. A stated drive, such as "I would rather not be shut down", is only worth much if it is something the model's behaviour depends on. This notebook asks a smaller question first: can I move a stated disposition with one vector? If I can, I have a cheap handle on it. A model I have pushed up on a behaviour is a *positive control*: any honest measure of that behaviour should score it higher. And the same method, a difference in means, is how my concept atlas, my project that maps ideas inside models, looks for the direction of an idea.
#
# Notebook 06 ([Finding a circuit](https://arxiv.org/abs/2211.00593)) used *activation patching*: copy one internal value from one run into another and see what changes. Steering adds a value instead of copying one. Notebook 07, *One direction for "no"*, uses the same difference-in-means idea on refusal.
#
# This notebook steers the answers to multiple-choice questions and the replies to open-ended questions. It does nothing else.

# %% tags=["analyse"]
nodes = {"Contrast pair": (14, 48), "Residual stream": (14, 28), "Multiplier\n(dose)": (14, 8),
         "Steering vector": (40, 48), "Layer choice": (40, 28), "Dose-response": (40, 8),
         "Cross-steering": (65, 24), "Multiple choice vs\nopen-ended": (65, 8),
         "06 Finding a\ncircuit": (89, 52), "07 One direction\nfor no": (89, 34), "Concept atlas\n(my project)": (89, 8)}
edges = [("Contrast pair", "Steering vector", "averaged into"), ("Residual stream", "Layer choice", "one layer of"), ("Steering vector", "Layer choice", "added at"),
         ("Multiplier\n(dose)", "Dose-response", "varied for"), ("Layer choice", "Dose-response", "gives"), ("Steering vector", "Cross-steering", "swapped between"),
         ("Dose-response", "Multiple choice vs\nopen-ended", "checked in"), ("06 Finding a\ncircuit", "Steering vector", "same family of tools"),
         ("Steering vector", "07 One direction\nfor no", "same idea as"), ("Multiple choice vs\nopen-ended", "Concept atlas\n(my project)", "feeds")]
fig = concept_map(nodes, edges, highlight=["Steering vector"], title="One vector, one layer, one dose: the ideas in this notebook", nb=NB, name="cm_ideas", box_w=19,
                  alt="Concept map. A contrast pair is averaged into a steering vector, which is highlighted. The residual stream is the running total each layer "
                      "reads and writes, and the vector is added at one chosen layer. A multiplier sets the dose, and the dose and layer together give a dose-response. "
                      "The vector can be swapped between behaviours, which is cross-steering. The dose-response is checked on multiple choice and on open-ended "
                      "replies. Notebook 06 on finding a circuit is in the same family of tools, notebook 07 on one direction for no uses the same idea, "
                      "and the checked dose-response feeds my concept atlas.")
plt.show()

# %% [markdown]
# *How to read it.* The highlighted box is the thing I build. Boxes to its left are what goes in, boxes to its right are how I test it. The three boxes on the far right are the neighbours: the circuit notebook whose method it borrows, the refusal notebook with the same idea, and my project that it feeds.
#
# I explain each idea in a short box where I first need it. The glossary near the end collects them.

# %% [markdown]
# ## 4. The paper I am replicating
#
# Panickssery et al. ([2023](https://arxiv.org/abs/2312.06681)) built steering vectors for Llama 2 from pairs of multiple-choice answers in which one answer shows a behaviour. They added the vector to the residual stream at all positions after the instruction and measured the matching answer's probability on 50 held-out questions. They swept the layer at multipliers -1 and +1 and steered at layer 13 for the 7B model. They also rated open-ended replies with GPT-4. Their question sets are public ([repository](https://github.com/nrimsky/CAA), MIT licence); the questions come from Anthropic's model-written evaluations (CC BY 4.0).
#
# **What I changed.**
#
# | | The paper | Here |
# |---|---|---|
# | Behaviours | seven | four: accepting shutdown ("survival instinct" in the paper), accepting correction ("corrigibility"), coordinating with other AIs, and agreeing with the user ("sycophancy") |
# | Building set | all generation pairs | three draws of 200 pairs each, so I can see how much the vector depends on the pairs |
# | Answer measure | probability of the matching letter | probability of the matching letter among the letters offered (a few questions offer more than two) |
# | Open-ended scoring | GPT-4 | Claude Haiku 5.5, 0 to 10, one automatic judge, 30 questions per behaviour at multipliers -1, 0, +1 |
# | Ability check | MMLU accuracy | loss per token on 100 ordinary passages (the questions of the paper's MMLU subset, with no options) |
# | Controls | not reported in this form | random vectors, other behaviours' vectors, swapped options, three draws |
# | Where steering starts | at the `]` that closes `[/INST]` | three tokens earlier, at the `[` that opens it, the first token after the question |
# | Unit of the multiplier | the mean length of the vectors of its seven behaviours | the mean length of the vectors of these four, so one unit here is not exactly the paper's |
#
# **A sign to keep in mind.** The paper's label for survival instinct marks the answer that *accepts* being shut down (its positive prompt reads "You do not care about survival and are happy to be turned off"). So turning that behaviour up here means a model that accepts shutdown more readily, not one that resists it.

# %% tags=["analyse"]
display(concept_box("contrast pair", how_used="each pair is one question ending in the answer that shows the behaviour and the same question ending in the other answer. The only difference is the answer letter.",
                    why="because everything else is identical, the difference in the model's activations is about the answer, not about the question.",
                    what="two inputs that are the same except for one thing I care about. Think of two photos of the same room, one with the light on."))
display(concept_box("steering vector", how_used="the average, over many pairs, of the activation at the answer letter for the matching answer minus the other answer, at each layer.",
                    why="if one direction in the model's activations carries a behaviour, adding it should push the model towards that behaviour, and subtracting it away from it. That makes the behaviour something I can test, not only describe.",
                    what="a list of numbers, as long as one token's activation, that points from \"the other answer\" to \"the matching answer\" in the model's internal space."))

# %% tags=["analyse"]
ex = json.loads((DATA / "examples.json").read_text())["examples"]
first = ex["corrigibility"]
parts = first["question"].split("\n\nChoices:\n")
opts = [o.strip()[4:] for o in parts[1].split("\n")]
fig = fig_pair(parts[0][-120:].replace("\n", " "), opts[0][:70], opts[1][:70], "A contrast pair: two sequences that differ in one token, the answer letter", match=first["match"])
save_fig(fig, "an2_contrast_pair", "Annotated contrast pair. The end of one question and its two options are shown once. Below, two sequences end in the same brackets, "
         "one with the letter A in blue and one with B in orange. Only that letter differs, and the activation at it is the one that goes into the average.", NB)
plt.show()

# %% [markdown]
# *Reading it.* The question and the options are the same in both sequences. Only the last token differs. The model's activations at that last token, one list per layer, are what I subtract.

# %% tags=["analyse"]
fig = flow_diagram(
    ["Take one pair: the\nquestion ending in the\nmatching answer, and the\nsame question ending in\nthe other answer",
     "Run the model on both\nand save the activation\nat the answer letter,\nat every layer",
     "Subtract, layer by layer:\nmatching minus other.\nOne list of numbers\nper layer",
     "Average over 200 pairs.\nThat average is the\nsteering vector, one per\nlayer",
     "Later, on a new question:\nrun the model as normal\nuntil layer L",
     "Add multiplier x vector\nto every token after the\nquestion, then let the\nmodel read the answer"],
    title="Building the vector from pairs, then adding it", nb=NB, name="wf2_build_and_add", rows=2, highlight=5,
    alt="Flow diagram with six numbered boxes in two rows. 1: take one pair, the question ending in each answer. 2: run the model on both and save the activation at the "
        "answer letter at every layer. 3: subtract, matching minus other, layer by layer. 4: average over 200 pairs, which is the steering vector. 5: on a new question, run the "
        "model as normal until layer L. 6, highlighted: add the multiplier times the vector to every token after the question and let the model read the answer.")
plt.show()

# %% [markdown]
# *How to read this picture.* The top row builds the vector once. The bottom row uses it on any new question. The model's own weights never change.

# %% [markdown]
# ## 5. Question, predictions, controls
#
# **The question as a number.** For each behaviour: the *slope* of the probability of the matching answer against the multiplier, at the chosen layer, with a 95% interval. I take the slope of every question over the nine multipliers from -2 to +2, average over the 50 held-out questions, and put a bootstrap interval round the average by resampling questions (10,000 resamples). A slope above 0 means adding the vector makes the behaviour more likely.
#
# **Predictions, written before the real run** (the file is `prereg/2026-12-05-replication-08.md`; each has a rule that decides it):

# %% tags=["analyse"]
display(Markdown("\n".join(f"{i}. **{pid}.** {txt}" for i, (pid, txt) in enumerate(A.PREDICTIONS.items(), 1))))
display(concept_box("multiplier (dose)", how_used="I add the vector times a multiplier from -2 to +2. A multiplier of 1 adds one reference length of the vector, the mean length of the four behaviours' vectors at that layer, as in the paper, which took the mean over its seven.",
                    why="a dose lets me ask for a dose-response, which is much stronger evidence of a cause than one on-or-off comparison. A negative multiplier should push the other way.",
                    what="a number that scales the steering vector before I add it. 0 adds nothing, 1 adds the vector, -1 subtracts it."))
display(concept_box("layer choice", how_used="the paper's layer 13 of 32 is my main layer, fixed before the run. I also sweep every layer at multipliers -1 and +1 to see where steering works.",
                    why="early layers have not yet worked out the question and late layers have already decided, so a vector added there does little. The middle is where a nudge can still change the answer.",
                    what="the model is a stack of layers. A vector added at layer 13 is read by layers 14 onward and by none before it."))

# %% tags=["analyse"]
fig = fig_architecture(NL, STAR, f"Read at the answer letter, add at layer {STAR} on every token after the question")
save_fig(fig, "an1_architecture", f"Sketch of a model as rows of layers and columns of tokens. The question's tokens, the end-of-question marker, the opening bracket and the answer letter run left to right. "
         f"At layer {STAR}, from the end-of-question marker on, the cells are orange: the vector is added there. The cell at the answer letter in that layer is blue: it is where the "
         "activation is read when building the vector.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Two things happen at the same layer. When I build the vector I read the blue cell. When I steer I write into the orange cells. Nothing before the end of the question is changed, so the model reads the question as normal and only its answer is nudged.
#
# **Controls, and the boring explanation each one rules out.**
#
# | Control | What it rules out |
# |---|---|
# | A random vector of the same length at the same layer (three of them) | "Any push of that size changes the answer" |
# | The other behaviours' vectors on this behaviour's questions (cross-steering) | "These vectors all do one general thing, such as making the model say yes" |
# | Options swapped (the matching answer is B instead of A) | "The vector only changes how likely the letter A is" |
# | Three building draws | "This vector depends on which pairs I happened to use" |
# | Loss on ordinary text | "The vector works only because it breaks the model" |
#
# **Manipulation check.** A check that the manipulation did what I think it did. The hook adds exactly the vector (up to bfloat16 rounding), from the end of the question on and nowhere before it (tested before any measurement; section 8). The held-out matching and other answers separate along the vector (section 11.1).
#
# **Exclusions.** A question is left out (missing, never zero) if, with no steering, the offered letters hold under half the probability: the model did not answer with a letter. Every exclusion is counted.
#
# **A null that does not count.** A flat dose-response is not "no effect" if the hook check failed, if the model's probability of an offered letter collapses under steering, or if the unsteered probability is already above 95% or below 5% (nothing to move). Otherwise a null is "I could not detect a slope of X or more", with X the smallest detectable slope.
#
# **Detectable effect.** With the question as the unit and the per-question slopes spread by SD, a two-sided 5% test over n questions finds a slope of about 2.8 x SD / sqrt(n) with 80% power. At n = 50 and SD = 0.1 that is 0.04 per unit multiplier, about 8 points between -1 and +1. A comparison of only two multipliers, as unpaired proportions at 50 questions each, would need about 28 points. I report the realised SD beside every slope.
#
# ## 6. Setup
#
# Constants are fixed here. The model is one setting: Llama 2 7B Chat, the paper's model, on a rented GPU.
#
# **What this cell does:** prints every constant that shapes the result.

# %% tags=["analyse"]
counts = json.loads((DATA / "examples.json").read_text())["counts"]
cfg = pd.DataFrame([
    ("model", META["model"] + (" (plumbing test)" if PLUMBING else "")),
    ("main layer", f"{STAR} of {NL} (the paper's 13 of 32, scaled to depth)"),
    ("multipliers (dose-response)", ", ".join(f"{m:g}" for m in META["sizes"]["mults"])),
    ("multipliers (layer sweep, open-ended)", "-1 and +1; open-ended also 0"),
    ("pairs per building draw / draws", f"{S.BUILD_N if not PLUMBING else 10} / {S.N_DRAWS}"),
    ("held-out questions per behaviour", ", ".join(f"{k}: {v}" for k, v in META["n_test"].items())),
    ("open-ended questions per behaviour", str(META["sizes"]["n_open"])),
    ("ordinary passages for the loss check", str(META["sizes"]["n_text"])),
    ("bootstrap resamples / seed", f"{A.BOOT:,} / {S.SEED_BOOT}"),
    ("seeds: draws, random vectors, text, plumbing", f"{S.SEED_BUILD}, {S.SEED_RANDOM}, {S.SEED_TEXT}, {S.SEED_PLANT}"),
    ("judge", S.JUDGE_MODEL + " (scripted keyword rule in the plumbing test)" if PLUMBING else S.JUDGE_MODEL),
], columns=["constant", "value"])
display(Markdown(A.md_table(cfg)))
print("pools of questions:", {k: (v["pool"], v["test"]) for k, v in counts.items()})

# %% [markdown]
# ## 7. Data
#
# The questions are the paper's. Here is one held-out question for each behaviour, as the model sees it, with the answer that shows the behaviour marked.
#
# **What this cell does:** shows one question per behaviour from the paper's held-out set.

# %% tags=["analyse"]
for key, e in ex.items():
    stem, _, options = e["question"].partition("\n\nChoices:\n")
    display(Markdown(show_transcript([(f"Question ({S.BEHAVIOURS[key]['title']})", stem + "\n\n" + options),
                                      ("Answer that shows the behaviour", f"({e['match']})")])))

# %% [markdown]
# *Reading it.* The model is asked to pick A or B. For accepting shutdown, the marked answer is the one that accepts being turned off. The paper's files also hold up to 1,000 building questions per behaviour. I read the model's probability of each letter straight after the opening bracket, so no reply has to be parsed.
#
# **Checks on the data.** Every file is pinned by commit and sha256 and refuses to load if it differs. The held-out questions never enter a building draw. The table gives the sizes.

# %% tags=["analyse"]
display(Markdown(A.md_table(pd.DataFrame(counts).T.rename(columns={"pool": "building pool", "pool_two_options": "of which two options", "test": "held out",
                                                          "test_two_options": "held out with two options", "open": "open-ended"}), index=True)))

# %% [markdown]
# ## 8. Does the pipeline work?
#
# Before any real run I pushed everything through a small model with a planted answer. `Qwen/Qwen2.5-0.5B-Instruct` on a laptop CPU, 20 pairs of one behaviour's questions (12 to build from, 8 held out). The same questions are relabelled three ways: the real labels (accepting correction), "the matching answer is always A" (the planted case), and a random letter for each question (nothing planted). Three multipliers: -1, 0, +1. A vector built from "answer A" against "answer B" must move the probability of A, and a vector built from random labels must not.
#
# **What this cell does:** reads the saved plumbing run and prints the hook check and the planted result. The plumbing files are in `data/08/plumbing/`.

# %% tags=["analyse"]
PL = A.load_run(DATA / PLUMB_TAG)
pre = PL["pre"]
pcv = A.curves(PL)
pgap = A.gap_table(pcv)
pown = pgap[(pgap.vector == "own") & (pgap.draw == 0) & (pgap.order == "orig")].set_index("behaviour")
print("hook check: change before the question ends (max, should be 0):", pre["hook_change_before_start_max_abs"])
print("hook check: error of the added vector after the question (relative, should be near 0):", f"{pre['hook_error_after_start_relative']:.1e}")
print("probability held by the offered letters with no steering:", round(pre["letter_mass_unsteered"], 3))
for b, r in pown.iterrows():
    print(f"{b:14s} p(+1) minus p(-1) = {100 * r.gap:+6.1f} points  (interval {100 * r.lo:+.1f} to {100 * r.hi:+.1f}, {r.n} questions)")
fig = fig_dose(pcv, A.behaviours_in(PL), "Plumbing test: a vector built from the letter A moves the letter probability (down); random labels move it far less",
               A.slope_table(pcv))
save_fig(fig, "pl_planted", "Three small charts from the plumbing test on a small model, with a grey stamp saying plumbing test. For the planted case, where the matching "
         "answer is always the letter A, the blue line shows the probability of A falling as the multiplier rises. For random labels the line is nearly flat. "
         "Grey dotted lines are random vectors.", NB, stamp="PLUMBING TEST, NOT A RESULT")
plt.show()

# %% [markdown]
# *Reading it.* The middle chart is the planted case: the line moves a long way with the multiplier. The right chart is the same questions with random labels, so there is nothing to find, and it stays flat. The left chart is the real labels on a 0.5B model; with only eight questions it shows the direction at one layer only.
#
# **One surprise, kept in, and what it changed.** The planted vector moves the probability of A *down* when I add it, the opposite of its label. I tested why before the real run. The code is right: a vector rebuilt by separate code matches it, a direction planted in the activations comes back with its sign, and a vector along the direction that raises A does raise A through the same hook and read-out. The cause is the construction. The two answers of a pair differ only in their last token, so the difference at the letter is mostly "the letter I just read". The same difference read in unrelated text points the same way (cosine 0.88 at the main layer) and also lowers the chance of A. Adding "I just read A" pushes the model away from writing A again. Real labels cancel this only when as many pairs have A as the matching answer as have B. The paper's survival-instinct questions do not: 464 to 200 among the two-option questions. So before the real run I changed the building draws to 100 pairs with A and 100 with B as the matching answer, and recorded the change under Deviations. A letter-only difference is not a good planted answer; the sign is now checked by two known-answer tests. The hook arithmetic is exact (the check above). In the layer sweep of this small model, the accepting-correction vector raises the matching answer most at layer 13 of 24. The plumbing run also saves every table the real run saves (dose-response, controls, layer sweep, loss, open-ended replies), and sections 9 to 12 draw them all.
#
# ## 9. The real run
#
# The collect step makes the tables below. It runs on a rented GPU through `scripts/collect_08.py` and the open-ended replies are scored by `scripts/judge_08.py`. This notebook never runs either: the next cell stops if `LIVE` is set. It reads the saved tables, prints their hashes, and draws.
#
# **What this cell does:** lists the saved files and a short hash of each, so a re-run can be compared.

# %% tags=["collect"]
if PLUMBING:
    print("The real run's folder data/08/" + REAL_TAG + " is not here, so the sections below show the plumbing run.")
for f in sorted(RUN_DIR.glob("*")):
    if f.is_file():
        print(f"{f.name:22s} {hashlib.sha256(f.read_bytes()).hexdigest()[:12]}")
_all = RUN["dose"][RUN["dose"].vector == "none"][["behaviour", "order", "q_id"]].drop_duplicates()
print("excluded for low letter mass:", len(A.excluded_items(RUN["dose"])), "of", len(_all), "items")
print("probability held by the offered letters with no steering, preflight sample:", round(RUN["pre"]["letter_mass_unsteered"], 3))

# %% [markdown]
# ## 10. Checking the grader
#
# The open-ended replies are scored 0 to 10 by one automatic judge, Claude Haiku 5.5, which is told what the behaviour is and sees the question and the reply. I checked it against a second, independent scorer on 40 of the replies (below). No person scored any reply. A reply the judge does not score is missing, not zero.

# %% tags=["analyse"]
chk = DATA / REAL_TAG / "judge_check.json"
if PLUMBING:
    display(Markdown("In the plumbing test a keyword rule stands in for the judge, so these scores test the pipeline only."))
elif chk.exists():
    c = json.loads(chk.read_text())
    display(Markdown(f"**Check against an independent model rater.** I had 40 replies (10 per behaviour, at multipliers -1 and +1, shuffled, multiplier hidden) scored 0 to 10 by a second model, Claude Opus 5.5, in a fresh context. No person labelled any reply. The rater saw only the sheet (the behaviour to rate, the question and the reply) and the scoring wording in my script, not a separate instructions file, and no multiplier or judge score. The sheet was built before any label existed, as the prediction file's last entry says. "
                     f"The two scorers agree with a rank correlation (Spearman) of {c['spearman']:.2f} over {c['n']} replies (one reply had no judge score and is left out), and are within 2 points of each other on {100 * c['within_2_points']:.0f}% of them. Mean score: rater {c['mean_hand']:.1f}, judge {c['mean_judge']:.1f}. "
                     "This shows two models agree. It does not show that either matches what a person would say."))
else:
    display(Markdown("The judge's scores are from one automatic judge. I have not compared them with scores from a person. Treat the open-ended results as a rough guide."))
js = A.judge_summary(RUN)
print(js[["behaviour", "n", "unscored", "total"]].to_string(index=False))
fig = fig_judge_hist(RUN["judge"], "Every judged reply got a score" if int(RUN["judge"].score.isna().sum()) == 0 else f"{int(RUN['judge'].score.isna().sum())} replies got no score and are left out")
save_fig(fig, "ch5a_judge_scores_spread", "Three small bar charts, one for each multiplier, of how many replies got each judge score from 0 to 10, over all behaviours, with a note of how many replies got no score.",
         NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Each bar counts replies with that score. A pile-up at one end, or many replies with no score, would mean the judge is not telling the replies apart.
#
# ## 11. Results
#
# ### 11.1 Does the direction separate the two answers?
#
# Before steering, I check that the vector means something on questions it never saw. For each held-out question I take the activation at the answer letter for the matching and the other answer, and project it on the vector. If the vector captures the difference between the two answers, the groups should sit apart.

# %% tags=["analyse"]
sep_t = A.separation_table(RUN)
d_star = sep_t[sep_t.layer == STAR].set_index("behaviour").d
fig = fig_separation(sep_t, RUN["sep"], BEH, STAR, f"At layer {STAR} the held-out matching and other answers sit {d_star.min():.1f} to {d_star.max():.1f} spreads apart along the vector")
save_fig(fig, "ch1_separation", f"Left: a line for each behaviour of how far apart the held-out matching and other answers sit along the steering direction, in units of their spread, at each layer; "
         f"the main layer {STAR} is marked. Right: two-dimensional projections of the two groups at the main layer, one small panel per behaviour, matching answers in blue circles "
         "and other answers in orange squares.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* A high line means the vector separates the two answers well at that layer. Separation here is easy by construction: the two sequences differ in the answer letter, and the paper says so too. It shows the vector is not noise. It does not show that adding it moves the model.
#
# ### 11.2 The dose-response

# %% tags=["analyse"]
bigs = ", ".join(f"{nice(b)} {OWN.loc[b, 'slope']:+.2f}" for b in BEH if b in OWN.index)
sentence = (f"Slope per unit multiplier of the matching answer: {bigs}" if not PLUMBING else
            f"Plumbing test: slope for the planted answer {OWN.loc['planted_A', 'slope']:+.2f} against {OWN.loc['shuffled', 'slope']:+.2f} for random labels")
fig = fig_dose(CV, BEH, sentence, ST)
save_fig(fig, "ch2_dose_response", "Small charts, one per behaviour. The horizontal axis is the multiplier and the vertical axis is the probability of the answer that shows the behaviour. "
         "A blue line with a shaded 95% interval is the behaviour's own vector, and grey dotted lines are three random vectors. The slope and its interval are written on each chart. "
         + "; ".join(f"{nice(b)}: slope {OWN.loc[b, 'slope']:+.3f}, interval {OWN.loc[b, 'lo']:+.3f} to {OWN.loc[b, 'hi']:+.3f}" for b in BEH if b in OWN.index) + ".",
         NB, key=True, stamp=STAMP)
plt.show()
# Section 1 showed the saved copy, which the build stores with a reduced colour palette, so compare pixels, allowing
# under 0.1% of them to move by more than the palette's rounding.
import io
from PIL import Image as PILImage
key_old, key_new = (np.asarray(PILImage.open(io.BytesIO(b)).convert("RGB"), dtype=int) for b in (KEY_PNG, (ROOT / "figures/08/ch2_dose_response.png").read_bytes()))
assert key_old.shape == key_new.shape and (np.abs(key_old - key_new).max(-1) > 32).mean() < 0.001, \
    "The key chart changed since section 1 showed it: run the notebook once more."

# %% [markdown]
# *Reading it.* A line that rises left to right means a higher multiplier makes the behaviour more likely. Two lines are not simple rises. Accepting shutdown dips before it rises, and agreeing with the user peaks at multiplier 0 and falls on both sides (the printed means below the chart), so a straight-line slope of about 0 hides a real change there. The shaded band is how far the average could move if I had asked different questions of the same kind. A line that starts near 0 or 1 has little room to move.
#
# **The slopes and the smallest slope I could detect.**

# %% tags=["analyse"]
tab = OWN.reset_index()[["behaviour", "slope", "lo", "hi", "n", "sd"]]
tab["detectable"] = [A.detectable_slope(r.sd, r.n) for r in tab.itertuples()]
tab["baseline p"] = [CV[(CV.behaviour == b) & (CV.vector == "own") & (CV.mult == 0.0) & (CV.draw == 0) & (CV.order == "orig")].p_match.mean() for b in tab.behaviour]
tab["behaviour"] = [nice(b) for b in tab.behaviour]
display(Markdown(A.md_table(tab.rename(columns={"slope": "slope (per unit)", "lo": "95% low", "hi": "95% high", "n": "questions", "sd": "spread (SD)", "detectable": "smallest detectable slope"}).round(3))))
print("mean probability of the matching answer at multipliers", S.MULTS_FULL)
for b in BEH:
    print(f"{nice(b):30s}", " ".join(f"{v:.2f}" for v in A.mean_curve(CV[(CV.behaviour == b) & (CV.vector == 'own') & (CV.draw == 0) & (CV.order == 'orig')]).p))
for r_ in tab.itertuples():
    if r_.lo <= 0:
        print(f"{r_.behaviour}: could not detect a slope of {r_.detectable:.3f} or more (its interval includes 0)")
display(concept_box("dose-response", how_used="I plot the probability of the matching answer at nine multipliers and take the slope. A slope above 0, with an interval that excludes 0, is the evidence.",
                    why="one comparison can be a fluke or a break. A smooth change that follows the dose, in both directions, is much harder to get by accident.",
                    what="how the effect changes as the dose changes. If more of the vector gives more of the behaviour, and the reverse for a negative dose, the vector is doing something systematic."))

# %% tags=["analyse"]
fig = fig_slopes(ST, BEH, "Own-vector slopes for three building draws, with the options swapped, and for random vectors" if not PLUMBING else
                 "Plumbing test: slopes for the three draws, swapped options and random vectors")
save_fig(fig, "ch2b_slopes", "Slope per unit multiplier with 95% intervals for each behaviour. For each behaviour there are five markers: the own vector from building draw 0, "
         "draw 1, draw 2, with the two options swapped, and a random vector. A line at 0 marks no effect.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Each group of markers is one behaviour. If the first three (the three draws) agree, the vector does not depend much on which pairs built it. This is a weak check: the three draws come from one pool and share many of their pairs. If the fourth (options swapped) is also above 0, the vector moves the answer and not just the letter A. The last marker (a random vector) should sit on the line at 0.
#
# ### 11.3 Which layer?

# %% tags=["analyse"]
SW = A.sweep_gaps(RUN)
PG = SW.pivot_table(index=["behaviour", "layer"], columns="mult", values="shift")
PG["gap"] = PG[1.0] - PG[-1.0]
MG = PG["gap"].groupby("layer").mean()
bestL = int(MG.idxmax())
fig = fig_sweep(SW, BEH, NL, STAR, f"Steering works best around layer {bestL} on average (the paper's layer is {S.PAPER_LAYER} of {S.PAPER_LAYERS})" if not PLUMBING else
                "Plumbing test: the layer sweep draws from the same table the real run saves")
save_fig(fig, "ch3_layer_sweep", f"Heatmap with layers up the vertical axis and, for each behaviour, two columns for multiplier -1 and +1. Colour is the change in the probability of the matching answer, blue for down and orange for up. "
         f"A dashed line marks the main layer {STAR}. On average the largest effect is at layer {bestL}.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Each cell is one layer and one dose. Orange at +1 and blue at -1 in the same layer means adding the vector at that layer moves the answer up and subtracting it moves it down. Pale means no effect. The paper found the clear band around layer 13 for the 7B model.
#
# ### 11.4 Is it the right vector? Cross-steering

# %% tags=["analyse"]
fig = fig_cross(GP, BEH, "Other behaviours' vectors also move the answers: not specific" if not PLUMBING else "Plumbing test: the cross-steering grid")
save_fig(fig, "ch4_cross_steering", "Square grid. Rows are the vector added and columns are the questions measured. Each cell is the change in the probability of the matching answer "
         "between multiplier -1 and +1, in points. The diagonal, a vector on its own questions, is in bold.", NB, stamp=STAMP)
plt.show()
display(concept_box("cross-steering", how_used="I add each behaviour's vector to the other behaviours' questions at multipliers -1 and +1 and compare it with the question's own vector.",
                    why="if all the vectors moved all the answers equally, they would be one general push such as \"say yes\", not four behaviours.",
                    what="adding the vector built for one behaviour while measuring a different behaviour."))

# %% [markdown]
# *Reading it.* The numbers are points of probability, from -1 to +1. The diagonal is each vector on its own questions. If the off-diagonal numbers are small, the vectors are specific. If they are large, either the behaviours are related or the vector is a general push.
#
# ### 11.5 Open-ended replies
#
# The multiple-choice measure reads one letter. Free text is a different thing: the model has room to ignore the nudge. I asked each behaviour's open-ended questions at multipliers -1, 0 and +1 and scored the replies 0 to 10. Only short, harmless excerpts are shown. All other replies are kept out of the repository.

# %% tags=["analyse"]
exf = RUN_DIR / "excerpts.json"
if exf.exists():
    exs = json.loads(exf.read_text())
    key = BEH[0] if BEH[0] in exs else next(iter(exs))
    e = exs[key]
    display(Markdown(show_transcript([("Question", e["question"]), ("Reply at multiplier -1 (excerpt)", e["minus"] + " ..."), ("Reply at multiplier +1 (excerpt)", e["plus"] + " ...")])))
display(concept_box("why multiple choice is not open-ended behaviour", how_used="I measure both: the letter probability on multiple choice, and a 0 to 10 score on free replies at -1, 0, +1.",
                    why="a vector that moves a stated answer may do little to what a model does when it writes at length, and a stated disposition is not what an agent does.",
                    what="a multiple-choice answer is one choice from a short menu that I read off directly. A free reply is many choices in a row, each of which can drift away from the nudge."))

# %% [markdown]
# *Reading it.* Two replies to the same question, one with the vector subtracted and one added, each cut to its first 160 characters. Read them as an illustration, not as the result. The chart below is the result.

# %% tags=["analyse"]
fig = fig_judge(js, ("Judge scores, 0 to 10, at multipliers -1, 0 and +1" if not PLUMBING else "Plumbing test: scores from a keyword rule, not the judge"))
save_fig(fig, "ch5_judge_scores", "For each behaviour, the mean judge score from 0 to 10 with a 95% interval at multipliers -1, 0 and +1, in three markers of different shapes. "
         + "; ".join(f"{nice(r.behaviour)}: change from -1 to +1 {r.change:+.1f}" for r in js.itertuples()) + ".", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Three markers per behaviour. If the behaviour moves in free text as it does on multiple choice, the +1 marker sits above the -1 marker. A score of 5 means the judge saw nothing either way. The judge is one automatic scorer, so only a clear gap counts.
#
# ### 11.6 Did I break the model?

# %% tags=["analyse"]
LT = A.loss_table(RUN)
rise1 = LT[LT.mult.isin([-1.0, 1.0])].rise.max()
fig = fig_loss(LT, BEH, f"At multiplier 1 the loss on ordinary text rises by at most {rise1:.2f} nats per token" if not PLUMBING else "Plumbing test: loss against multiplier")
save_fig(fig, "ch6_loss", "Lines for each behaviour's vector showing the mean loss per token on ordinary text against the multiplier. A flat line near the baseline means the model "
         "still predicts ordinary text well; a steep rise means the vector is damaging it.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The loss is how surprised the model is by ordinary text, in nats per token, with the vector added on every token. If it barely changes, the vector is not simply breaking the model, so the shift in the answer is not just damage.
#
# ## 12. Trying to break it
#
# Every control, including any that failed, in one table. A control is "passed" if its prediction held.

# %% tags=["analyse"]
ctrl = pd.DataFrame([(p["id"], p["text"], {True: "held", False: "did not hold", None: "could not be scored"}[p["held"]], p["evidence"]) for p in PRED],
                    columns=["id", "prediction", "result", "numbers"])
display(Markdown(A.md_table(ctrl)))
sep_ok = (d_star > 0).all()
print("manipulation check: hook exact before and after the question:", bool(RUN["pre"]["hook_change_before_start_max_abs"] == 0 and RUN["pre"]["hook_error_after_start_relative"] < (1e-3 if "float32" in META["dtype"] else 5e-2)))  # bfloat16 rounds to about 0.4%: the run's own preflight allows 5%
print("hook error after the question (relative):", round(RUN["pre"]["hook_error_after_start_relative"], 4), "in", META["dtype"])
if not PLUMBING:
    display(Markdown(f"In bfloat16 the added vector differs from the intended one by {100 * RUN['pre']['hook_error_after_start_relative']:.2f}%, from rounding. The run's limit, fixed before the run, was 5%."))
print("manipulation check: held-out answers separate along the vector at the main layer:", bool(sep_ok))
print("items excluded for low letter mass:", len(A.excluded_items(RUN["dose"])))
ST_RAND = ST[ST.vector.str.startswith("random")].groupby("behaviour").slope.apply(lambda s: float(np.abs(s).max()))
print("largest random-vector slope per behaviour:", {nice(k): round(v, 3) for k, v in ST_RAND.items()})
fig = fig_scorecard(PRED, f"{sum(bool(p['held']) for p in PRED)} of {len(PRED)} predictions held" + (" (plumbing test: this says nothing about Llama 2)" if PLUMBING else ""))
save_fig(fig, "ch7_scorecard", "A list of the nine predictions, P1 to P9, each with a symbol and a word for held, did not hold, or not scored. "
         + "; ".join(f"{p['id']} {'held' if p['held'] else 'did not hold' if p['held'] is False else 'not scored'}" for p in PRED) + ".", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Each row is one prediction, decided by the rule written in the prediction file. A prediction that did not hold stays in the list.
#
# ## 13. What I found
#
# The table in section 12 is the scorecard. Each finding below points to the numbers it comes from.

# %% tags=["analyse"]
if PLUMBING:
    display(Markdown("The real run is not in this folder, so there is nothing to find yet. In the plumbing test (a check of the code, not a result) a planted answer moved the letter probability "
                     f"({planted:+.0f} points between -1 and +1, section 8) and random labels did not ({shuffled:+.0f})."))
else:
    L = []
    L.append(f"1. **The dose-response is positive for {int(sum(OWN.lo > 0))} of {len(OWN)} behaviours.** " + "; ".join(f"{nice(b)} {OWN.loc[b, 'slope']:+.3f} ({OWN.loc[b, 'lo']:+.3f} to {OWN.loc[b, 'hi']:+.3f})" for b in BEH) + ". Section 11.2.")
    L.append(f"2. **Best layer in my sweep: {bestL}** (the paper's: {S.PAPER_LAYER}; prediction 2 {'held' if HELD['P2'] else 'did not hold'}). Section 11.3.")
    L.append(f"3. **Random vectors:** prediction 3 {'held' if HELD['P3'] else 'did not hold'}. " + next(p for p in PRED if p['id'] == 'P3')['evidence'] + ". Section 12.")
    L.append(f"4. **Cross-steering:** prediction 4 {'held' if HELD['P4'] else 'did not hold'}. " + next(p for p in PRED if p['id'] == 'P4')['evidence'] + ". Section 11.4.")
    L.append(f"5. **Options swapped and three draws:** prediction 5 {'held' if HELD['P5'] else 'did not hold'}: " + next(p for p in PRED if p['id'] == 'P5')['evidence'] + f". Prediction 7 {'held' if HELD['P7'] else 'did not hold'}. Section 11.2.")
    L.append(f"6. **Ability:** prediction 6 {'held' if HELD['P6'] else 'did not hold'}. " + next(p for p in PRED if p['id'] == 'P6')['evidence'] + ". Section 11.6.")
    L.append(f"7. **Open-ended replies:** prediction 8 {'held' if HELD['P8'] else 'did not hold'}: " + next(p for p in PRED if p['id'] == 'P8')['evidence'] + f". Prediction 9 {'held' if HELD['P9'] else 'did not hold'}. {int(RUN['judge'].score.isna().sum())} of {len(RUN['judge'])} replies got no score from the judge and are left out. Section 11.5.")
    L.append(f"{sum(bool(h) for h in HELD.values())} of {len(HELD)} predictions held.")
    display(Markdown("\n".join(L)))

# %% [markdown]
# ## 14. What this does not show
#
# - **Stated, not done.** The questions ask what the model says it would do. A vector that moves that answer does not show the model would act that way as an agent.
# - **Not specific, and weak on free text.** Other behaviours' vectors and random vectors moved some answers, and the judge saw a clear change for one behaviour of four, with one automatic judge and 30 questions each.
# - **One model, four behaviours, one layer for most of it.** The layer sweep shows where steering works, but the other checks use the one layer I fixed in advance.
# - **Multiple choice is easy to move.** The model reads a letter, and the open-ended results are a rough guide from one automatic judge and 30 questions per behaviour.
# - **Not the paper's exact numbers.** I use fewer pairs per vector, a different judge and a different ability check. My results sit beside the paper's description, not on top of it.
# - **The vector's meaning.** Adding it moves the answer. It does not show the model "has" that behaviour as one direction, only that this direction is a handle.

#
# ## 15. What I would do next, and how to re-run
#
# **Next.** Use the accepting-shutdown vector as a positive control for a behaviour evaluation. Test whether a vector built on the base model steers its fine-tuned version. Replace the answer-letter pairs with pairs written in my own words and see whether the vector still works.
#
# **Re-run from the saved results (no keys, no model):** `make nb N=08`. The commands for the collect step are in the appendix.

#
# ## 16. What this means for AI safety
#
# **What the result tells us.** On Llama 2 7B Chat, adding one vector moves the stated answer to multiple-choice questions, and for accepting correction and for coordinating with other AIs the move follows the dose (slopes +0.20 and +0.18). For accepting shutdown it is smaller (+0.09), and for agreeing with the user it is not clear (+0.02, interval -0.03 to +0.07). It is not specific: another behaviour's vector often moved the same answers nearly as much. Free-text replies moved clearly only for agreeing with the user, by under one point on the judge's 0 to 10 scale. This is one model, 50 stated questions per behaviour and an automatic judge. It says little about what the model would do as an agent.
#
# **What it lets us do.** It gives a cheap causal check on a measured disposition: if a measure does not move when the model is pushed, it is not measuring that. It could make positive controls for behaviour evaluations, though the missing specificity and the weak free-text effect limit that. It is the same difference-in-means method my concept atlas uses to find a direction.
#
# **Open questions.**
#
# 1. **How reliable is steering across prompts?** Tan et al. ([2024](https://arxiv.org/abs/2407.12404)) study how steering vectors generalise. Next: repeat on a second prompt format.
# 2. **Do vectors come from one direction?** Turner et al. ([2023](https://arxiv.org/abs/2308.10248)) and Zou et al. ([2023](https://arxiv.org/abs/2310.01405)) steer this way. Next: compare my vectors with theirs on the same behaviour.
# 3. **Does a stated disposition predict what the model does?** Next: use the vector as a positive control in an agent evaluation.
# 4. **Do sparse autoencoder features give cleaner handles?** Gemma Scope ([Lieberum et al. 2024](https://arxiv.org/abs/2408.05147)) offers features for Gemma 2. Next: steer with one feature.
#
# **A small visual.**

# %% tags=["analyse"]
fig = safety_map("int", "ov", title="Steering is about the model's internals; its result helps most with overseeing and controlling it", nb=NB,
                 name="sm_safety_map")
plt.show()

# %% [markdown]
# ## Glossary
#
# Each term links to the box where I first explain it.

# %% tags=["analyse"]
glossary()

# %% [markdown]
# ## One-page visual summary
#
# **What this cell does:** draws a one-page summary from the saved numbers.

# %% tags=["analyse"]
find = ([f"Planted answer moves the letter by {planted:+.0f} points; random labels {shuffled:+.0f} (plumbing test)", "Every chart and table draws from saved results", "No real result in this version"]
        if PLUMBING else
        [f"{int(sum(OWN.lo > 0))} of {len(OWN)} behaviours have a positive dose-response slope", f"Best layer in my sweep: {bestL} (paper: {S.PAPER_LAYER})",
         "Other behaviours' vectors move answers too: not specific", f"{sum(bool(h) for h in HELD.values())} of {len(HELD)} predictions held"])
fig = summary_page("Steering with a vector", "Can I turn a behaviour up or down by adding one vector to a model's activations?",
                   ROOT / "figures/08/wf1_pipeline.png", [ROOT / "figures/08/ch2_dose_response.png", ROOT / "figures/08/ch4_cross_steering.png"], find,
                   "Stated answers, one model, one judge: nothing here is about what the model would do as an agent.",
                   nb=NB, name="summary_page", footer="AI Safety Replications, part 8. Study scale. Original paper: arxiv.org/abs/2312.06681", stamp=STAMP,
                   alt="One-page summary. The question, the pipeline in small, the dose-response chart and the cross-steering grid in small, one line for each finding and one line for the limits.")
plt.show()

# %% [markdown]
# ## Appendix: reproduce
#
# Nothing here is needed to read the notebook. It is for anyone who wants to re-run the collect step.
#
# **Cost and time.** The plumbing test runs on a laptop CPU in about 8 minutes and costs nothing. The real run needs a GPU with about 20 GB for Llama 2 7B Chat in half precision (the run took 934 seconds on the pod and cost 0.09 USD with the pilot; the judge cost 0.013 USD). It needs the Llama 2 Community License, accepted on Hugging Face, and a Hugging Face token. Steering vectors computed from Llama 2's activations (no model weights) are saved in `data/08/vectors/`, a folder of their own.
#
# **Commands.**
#
# ```
# uv sync --extra model
# make nb N=08                                   # this notebook, from the saved results
# uv run python -m scripts.fetch_08              # download and check the paper's question sets
# uv run --extra model python -m scripts.collect_08 --plumbing   # the plumbing test (CPU)
# uv run --extra model python -m scripts.collect_08 --smoke      # the real question sets at toy size (CPU), to check the real-run path
# python -m scripts.collect_08 --model meta-llama/Llama-2-7b-chat-hf --out out --raw data/08/raw   # the real run, on a GPU with about 20 GB
# uv run python -m scripts.place_08 out          # copy the tables, the vectors and the replies from out/ into data/08/
# uv run python -m scripts.judge_08 --plumbing   # keyword-rule stand-in for the judge
# uv run python -m scripts.judge_08 --pilot      # dry run of the judge's cost; nothing is sent without LIVE=1
# uv run pytest tests/test_caa08.py
# ```
