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
# # Watching a skill switch on
#
# **When does a model learn to copy a pattern it has just seen, and which part has to form first?**
#
# Part 28 of *AI Safety Replications*, in the series *How concepts form*. This follows [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895) (Olsson et al., 2022). Their models are not public, so I use the public Pythia checkpoints ([Biderman et al., 2023](https://arxiv.org/abs/2304.01373)) and say so wherever it matters. This is a replication of the method on different models, not of their exact numbers.
#

# %% tags=["status"]
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
RUN_INFO = json.loads((ROOT / "data/28/run_info.json").read_text())

from IPython.display import Markdown, display

display(Markdown(f"""
| | |
|---|---|
| **Status** | {RUN_INFO['status_text']} |
| **Models** | `EleutherAI/pythia-70m` and `EleutherAI/pythia-160m`, the standard models (not the deduped ones). One training run each. |
| **Checkpoints in the tables** | {', '.join(f"{k}: {len(v)}" for k, v in RUN_INFO['sizes'].items())} |
| **Collected on** | {RUN_INFO['machine']}, torch {', '.join(RUN_INFO['torch'])} |
| **Cost** | 0 USD. Nothing here calls a paid service. |
| **Commit** | {RUN_INFO['commit']} |
"""))

# %% [markdown]
# ## 1. The short version
#
# 1. **What I am measuring.** A small language model can learn, at some point in training, to continue a pattern it saw earlier in the same text: "A B ... A" so "B". I date when that switches on, and I test whether it needs an earlier piece, a head that copies the previous token, to be there first.
# 2. **How I check the measuring.** The scoring code finds the right heads on GPT-2 small, where the answer is known, and sees no skill in a model with random weights (section 8).
# 3. **What I found.** In both models the loss on the repeated half falls sharply and the induction heads switch on in the same stretch. The scorecard (section 13) gives 2 of 6 predictions as held and 4 as did not hold, each by a rule I fixed before reading the data:
#    - **Held:** some head has prefix matching above 0.3 after the window (prediction 2), and switching off the previous-token heads cuts the induction heads' prefix matching by 94% in `pythia-70m` and 80% in `pythia-160m`, against -4% and -1% for random heads (prediction 4).
#    - **Did not hold:** the window of the fall starts at step 512, before step 1,000 (prediction 1); the previous-token heads did not switch on strictly earlier, a tie in `pythia-70m` and later in `pythia-160m` (prediction 3); the in-context learning score (token 500 minus token 50) moves most at steps 8 to 64, before the window (prediction 5); and the control second half moves by more than 0.1 nats (prediction 6).
#    - **A control failed:** in `pythia-70m` the control second half drifts 1.18 nats from the first half, over my limit of 1.0.

# **What this does not show:** that a model needs the previous-token head in order to build the induction head. Ablating a head at one checkpoint shows dependence at that checkpoint, not that training needed it first (section 14).
#
# **Map of this notebook.** Sections 2 to 5 explain the idea and my predictions. Sections 6 to 9 set up and check the pipeline. Sections 10 to 12 are the results. Sections 13 to 16 say what I found, what it does not show, and what it means for AI safety.

# %% [markdown]
# ## 2. The experiment in one picture
#
# **Words I use.** A *language model* reads text and scores which word (strictly, which *token*, a piece of a word) comes next. A *checkpoint* is a saved copy of the model part way through training. A *head* is one small part of the model that decides which earlier tokens to look at. I explain each properly below, the first time it matters.
#
# **What this cell does:** draws the whole experiment as numbered boxes.

# %% tags=["analyse"]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common.plots import (ACCENT, INK, MUTED, SERIES, before_after, concept_map, flow_diagram, new_fig, save_fig, series_style,
                          show_transcript, summary_card, takeaway_title, use_style)
from studies import analyse28 as A
from studies.figs28 import *  # drawing helpers: they only read the saved tables

use_style()
NB = "28"
fig = flow_diagram(
    ["Pick a model and a\ncheckpoint from its\ntraining (30 of them)",
     "Feed it random tokens\nshown twice:\nA B C ... then A B C ...",
     "Score every head:\nwho copies the token\nbefore? who looks back\nat the matched token?",
     "Switch heads off,\none at a time and\nin groups, and\nre-measure",
     "Repeat at every\ncheckpoint and date\nwhen each kind of\nhead switches on",
     "Compare the dates:\ndid the previous-token\nheads come first?"],
    title="From one checkpoint to a date, then to an order", nb=NB, name="setup", rows=2, highlight=4,
    alt="Flow diagram with six numbered boxes in two rows. 1: pick a Pythia model and one of 30 checkpoints. 2: feed it random "
        "tokens shown twice. 3: score every head for copying the previous token and for looking back at the matched token. "
        "4: switch heads off one at a time and in groups, and re-measure. 5: repeat at every checkpoint and date when each kind "
        "of head switches on. 6: compare the dates.")
plt.show()

# %% [markdown]
# *How to read this picture.* Boxes 1 to 3 make the scores at one moment in training. Box 4 asks whether the heads matter. Box 5 (highlighted) is the new part compared with looking at one finished model: it turns scores into dates. Box 6 is the question.
#
# **What this cell does:** draws the concept map. The top row is the mechanism, the middle row is what this notebook does with it, and the bottom row is where it connects to other work.

# %% tags=["analyse"]
fig = draw_concept_map(NB)
plt.show()

# %% [markdown]
# *How to read this picture.* The top row is the idea: heads are scored at each checkpoint, one kind writes a note and the other reads it. The middle row is the new part, which turns scores into dates, compares the dates, and tests the dependence. The bottom row is where this connects to my other work, and to notebook 33.

# %% [markdown]
# ## 3. Why I care
#
# Models do not learn everything at once. A skill can sit at zero for a long time and then appear in a short stretch of training. If I want to know when a capability forms, or to spot the checkpoints worth a close look, I need a way to date it, and I need to know whether the date depends on how I measure.
#
# This connects to my own research on how concepts form during training. My *concept atlas* is about when to look for a concept inside a model, not only where. My *concept-formation project* studies how features form, split and depend on each other over training. Copying a pattern is the best-known case of one piece built on another: an *induction head* reads what a *previous-token head* wrote. So this is the positive control for lead-lag maps in that project: a lead that is a real dependence. Notebook 27, *The order things are learned*, is the opposite case, a lead that is not. None of this notebook reports a result from the project.
#
# <a id="concept-in-context-learning"></a>
#
# #### Concept: in-context learning
#
# > **What it is:** a model getting better at predicting the next token because of what is earlier in the same text, with no change to its weights.
# > **How I use it:** two ways. The *in-context learning score* is the loss late in a passage minus the loss early in it. Lower late loss means the model used the earlier text. The *repeated-sequence loss* is the loss on the second copy of a random sequence, which only copying can lower.
# > **Why it matters:** it is the simplest kind of learning that happens while the model is running, and it is where models first show a skill they were never told to have.
#
# <a id="concept-attention-head"></a>
#
# #### Concept: attention head
#
# > **What it is:** a small part of a transformer, the architecture most language models use. At each position it chooses which earlier tokens to read from and how much, and passes on a blend of what it read.
# > **How I use it:** `pythia-70m` has 6 layers of 8 heads, and `pythia-160m` has 12 layers of 12. I score every head and call it "layer.head", so 3.6 is head 6 in layer 3 (counting from 0).
# > **Why it matters:** heads are the unit where behaviours like copying can be pinned to a place.
#
# <a id="concept-previous-token-head"></a>
#
# #### Concept: previous-token head
#
# > **What it is:** a head that, at each position, looks almost entirely at the token just before.
# > **How I use it:** the *previous-token score* of a head is the average share of its attention that lands on the token one step back. A score near 1 means a pure previous-token head.
# > **Why it matters:** it writes "what came before me" next to each token, which is the note the induction head later reads.
#
# <a id="concept-induction-head"></a>
#
# #### Concept: induction head
#
# > **What it is:** a head that completes patterns. If the text has "A B" earlier and now shows "A", it looks at the "B" and lifts the chance of "B" coming next.
# > **How I use it:** I find them by *prefix matching* (next box) on random tokens that repeat, where only copying helps.
# > **Why it matters:** [Olsson et al.](https://arxiv.org/abs/2209.11895) argue these heads explain most of the early in-context learning in transformers. That is their claim, and I test the timing side of it only.
#
# <a id="concept-prefix-matching-and-copying"></a>
#
# #### Concept: prefix matching and copying
#
# > **What it is:** two scores for a head. *Prefix matching*: on a sequence shown twice, from each position in the second copy, how much attention goes to the token that followed the same token in the first copy. *Copying*: whether the head's effect, when it looks at a token, is to raise that same token's chance of coming next.
# > **How I use it:** prefix matching is the main score, measured on 200 random sequences. Copying is computed from the weights alone, with layer norms ignored (section 14 says how close it is to the paper's).
# > **Why it matters:** an induction head needs both, so one score alone could pick a head that looks right and does nothing.
#
# <a id="concept-composition"></a>
#
# #### Concept: one head reading what another wrote (composition)
#
# > **What it is:** a head in a later layer using the output of a head in an earlier layer as part of its input.
# > **How I use it:** the induction circuit is exactly that. The previous-token head writes "my previous token was A" onto each token. The induction head, at the second "A", finds the earlier token whose note says "my previous token was A", which is the "B" position, and reads it.
# > **Why it matters:** it is a case where one part is built on another, so it is a natural test for "which forms first".
#
# **What this cell does:** draws the induction circuit on the example "A B ... A, so B", as two heads.

# %% tags=["analyse"]
fig, ax = new_fig("full")
ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
toks = ["A", "B", "...", "A", "?"]
xs = [10, 25, 45, 65, 85]
for t, x in zip(toks, xs):
    ax.add_patch(plt.Rectangle((x - 5, 4), 10, 7, fc="#F1EFE8" if t != "?" else ACCENT, ec="#8A857B"))
    ax.text(x, 7.5, t, ha="center", va="center", fontsize=10, color="white" if t == "?" else INK)
ax.annotate("", xy=(25, 12), xytext=(10, 12), arrowprops=dict(arrowstyle="-|>", color=SERIES[0], lw=1.6, connectionstyle="arc3,rad=-0.5"))
ax.text(17.5, 21, "1. previous-token head:\n'my previous token is A'\nwritten onto the B", ha="center", fontsize=7, color=SERIES[0])
ax.annotate("", xy=(25, 12), xytext=(65, 12), arrowprops=dict(arrowstyle="-|>", color=SERIES[1], lw=1.6, connectionstyle="arc3,rad=0.35"))
ax.text(45, 30, "2. induction head, standing on the second A: finds the token whose note says\n'my previous token is A' (the B) and reads it", ha="center", fontsize=7, color=SERIES[1])
ax.annotate("", xy=(85, 12), xytext=(65, 12), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
ax.text(75, 14.5, "3. so\nB is next", ha="center", fontsize=6.5, color=MUTED)
takeaway_title(ax, "Copying takes two heads: one writes a note, a later one reads it")
save_fig(fig, "circuit", "Five boxes in a row, A, B, dots, A and a question mark. A blue arrow from B back to A is labelled "
         "previous-token head. An orange arrow from the second A back to B is labelled induction head. A grey arrow to the "
         "question mark says B is next.", NB)
plt.show()

# %% [markdown]
# *Reading it.* The blue arrow runs in layer one of the two. The orange arrow runs in a later layer and depends on the blue head's note. If the blue head is missing, the note is missing, and the orange head has nothing to find.
#
# **What this cell does:** draws a sketch of where the two heads sit in a small transformer.

# %% tags=["analyse"]
fig, ax = new_fig("full")
ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 45)
labels = ["Layer 0", "Layer 1", "A middle layer", "A later layer", "The last layer"]
for i, lab in enumerate(labels):
    y = 3 + i * 7.5
    ax.add_patch(plt.Rectangle((8, y), 60, 6, fc="#F1EFE8", ec="#8A857B"))
    ax.text(10, y + 3, lab, fontsize=7, va="center")
ax.add_patch(plt.Rectangle((41, 3 + 2 * 7.5 + 0.8), 8, 4.4, fc=SERIES[0], ec="none"))
ax.text(45, 3 + 2 * 7.5 + 3, "prev.", color="white", fontsize=6.5, ha="center", va="center")
ax.add_patch(plt.Rectangle((51, 3 + 3 * 7.5 + 0.8), 8, 4.4, fc=SERIES[1], ec="none"))
ax.text(55, 3 + 3 * 7.5 + 3, "induct.", color="white", fontsize=6.5, ha="center", va="center")
ax.annotate("", xy=(52, 3 + 3 * 7.5 + 3), xytext=(46, 3 + 2 * 7.5 + 6.2), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
ax.text(72, 30, "Each layer has several heads, then a\nfeed-forward block. The earlier head's\noutput is carried forward in the residual\nstream, the running total each layer\nadds to. The later head reads it.", fontsize=7, va="center")
ax.text(72, 12, "Which layers these sit in is not\nassumed. I score every head and\nlet the tables say.", fontsize=7, va="center", color=MUTED)
takeaway_title(ax, "The previous-token head sits below the induction head, joined through the residual stream")
save_fig(fig, "architecture", "Sketch of five stacked layers of a small transformer. A blue previous-token head sits in a middle layer. "
         "An orange induction head sits in a later layer with an arrow from the blue one, showing the later head reads the "
         "earlier head's output.", NB)
plt.show()

# %% [markdown]
# *Reading it.* This is an illustration of the idea, not a finding about where the heads are in `pythia-70m` or `pythia-160m`. The positions are measured below.
#
# <a id="concept-checkpoint"></a>
#
# #### Concept: checkpoint
#
# > **What it is:** a saved copy of a model's weights at one moment of its training.
# > **How I use it:** Pythia published 154 for each model, named by training step: `step0` (random weights), `step1` to `step512` in powers of two, then every 1,000 steps to `step143000`. I use 28 of them, plus steps 7,000 and 9,000.
# > **Why it matters:** two models that end up the same can get there by very different paths. Checkpoints are the only way to see the path.
#
# <a id="concept-phase-change"></a>
#
# #### Concept: phase change
#
# > **What it is:** a short stretch of training where a quantity changes a lot, when before and after it changes slowly.
# > **How I use it:** I look for one in the repeated-sequence loss, on an axis where each step is a doubling of training steps (a log axis).
# > **Why it matters:** if skills switch on in narrow windows, the windows tell me when to look closely. Whether the jump is real or an artefact of the ruler is the question notebook 33, *Sudden jumps that aren't real*, asks about the curve from this notebook.
#
# <a id="concept-mean-ablation"></a>
#
# #### Concept: mean ablation
#
# > **What it is:** switching a part off by replacing its output with its average output, instead of zero. The rest of the model then sees a head that says nothing special, not a head that says something odd.
# > **How I use it:** the average is taken over 200 ordinary text passages, at the same checkpoint. I switch off one head at a time, and groups of three.
# > **Why it matters:** if the repeated-sequence loss gets much worse when a head is switched off, the model depends on that head at that checkpoint.
#
# <a id="concept-onset-date"></a>
#
# #### Concept: onset date
#
# > **What it is:** the checkpoint at which a score first reaches half of its largest value over all of training. I use the maximum, not the final value, because head scores can fall late in training.
# > **How I use it:** one date for the induction heads and one for the previous-token heads, each with a 95% interval from resampling the 200 sequences, and the gap to the checkpoint before it.
# > **Why it matters:** the grid has no checkpoint between step 512 and step 1,000, so any date in that gap cannot be resolved. If the two classes get the same date, the answer is *inconclusive*, not "tied and fine".

#
# ## 4. The paper I am replicating
#
# [Olsson et al. (2022)](https://arxiv.org/abs/2209.11895) study small transformers during training. They find a short stretch of training in which the loss on later tokens of a passage drops, a "phase change", and in the same stretch induction heads appear. They argue the heads are the main cause of that drop in small models.
#
# **What I changed.** Their models are not public. I use `pythia-70m` and `pythia-160m`, which come with their whole training history. [Tigges et al. (2024)](https://arxiv.org/abs/2407.10827) also followed circuits across Pythia training; what they found about induction heads I have not checked and do not rely on.
#
# **What I added.** The paper reads the dependence of the second head on the first from the finished model. I test it at every checkpoint, with a group ablation and a matched random group. The rule that picks the groups is fixed before the data (section 5).

#
# ## 5. Question, predictions, controls
#
# **The question as numbers.** At which checkpoint does the repeated-sequence loss fall, which heads switch on in that window, and is the date of the previous-token heads strictly earlier than the date of the induction heads in both models?
#
# **Predictions, written before the run** (the commit that adds `prereg/2026-12-04-replication-28.md` dates them):
#
# 1. The repeated-half loss falls in a narrow window on a log-step axis, between step 1,000 and step 10,000, in both models. "Narrow" means more than half the total fall happens within a factor of 4 in step.
# 2. After that window at least one head has prefix matching above 0.3.
# 3. The previous-token heads have an onset at a strictly earlier checkpoint than the induction heads, in both models. A tie is inconclusive, not a pass.
# 4. Switching off the 3 previous-token heads cuts the induction heads' prefix matching by more than half. Three random heads, one from each chosen head's layer, cut it by under 10%.
# 5. The in-context learning score moves in the same window.
# 6. The loss on a second half that does not repeat does not drop in that window.
#
# **How each one is scored.** The rules are in entries 1 and 2 under Deviations in the prediction file, written before I read any table of the full run, and the scorecard in section 13 applies them in code. In short: the *window* is the pair of checkpoints, no more than a factor of 4 apart, across which the repeated-half loss makes the largest share of its fall. A prediction holds for a model by the rule written for it, and for the pair of models only if it holds in both. One model and not the other is reported as split. In prediction 3 a tie is inconclusive, an onset that cannot be dated counts as did not hold, and inconclusive in one model with did not hold in the other is did not hold.
#
# **Controls, and what each rules out.** `step0` (random weights): scores at chance, so the measures are not reading something built into the architecture. A second half that does not repeat: the loss drop is copying, not just a better model. Random-head ablation: the effect of the group is not just "switching off any three heads hurts". The GPT-2 small check: the scoring code finds heads that people have already found by other means.

#
# ## 6. Setup
#
# **What this cell does:** sets the constants, chooses which tables to read (the full pass once `data/28/run_info.json` says the run is complete, otherwise the plumbing run) and sets the pilot stamp. It also draws where each table comes from.

# %% tags=["analyse"]
SIZES = ("70m", "160m")
FULL = not RUN_INFO["pilot"]          # one flag for the whole notebook, written by scripts/write_run_info_28.py
TABLES = A.DERIVED if FULL else A.PLUMBING
PILOT = not FULL
STAMP = A.PILOT_STAMP if PILOT else None
TAB = {s: A.load_size(TABLES, s) for s in SIZES}
TAB = {s: t for s, t in TAB.items() if t}                     # sizes with any tables
SIZE_STYLE = {s: i for i, s in enumerate(SIZES)}
print("reading", TABLES.relative_to(ROOT), "| pilot:", PILOT, "|", {s: sorted(t) for s, t in TAB.items()})
print("Seeds: sequences 2801, ablation draws 2802, copying-score token sample 2803, bootstrap 2804.")
nodes = {"Hugging Face:\none Pythia\ncheckpoint": (11, 30), "common/pythia.py\nload, delete\nfrom cache": (33, 30),
         "studies/collect28.py\nscores, ablations,\nlosses": (56, 30), "data/28/derived/\nsize/stepN/\ntables": (70, 44),
         "This notebook\ndates onsets,\ndraws charts": (70, 16), "figures/28": (90, 16)}
keys = list(nodes)
fig = concept_map(nodes, [(keys[0], keys[1], ""), (keys[1], keys[2], ""), (keys[2], keys[3], "small copy"), (keys[3], keys[4], "read only"),
                          (keys[4], keys[5], "")], highlight=[keys[4]], title="Where each table comes from", nb=NB, name="data_flow", box_w=17,
                  alt="Data flow diagram. A Pythia checkpoint is loaded by the shared loader, scored by the notebook 28 collector, which "
                      "writes tables per checkpoint. This notebook reads a small copy of those tables and writes the figures.")
plt.show()

# %% [markdown]
# *Reading it.* Read left to right: a checkpoint is loaded, scored by the collector, and written as small tables. This notebook starts at the tables, which is why a new way to date an onset never needs a model.
#
# ## 7. Data
#
# **What the model sees.** The repeated sequences are 50 random token numbers, shown twice, with a start marker in front. A *token* is a piece of a word, and each token has a number. Random numbers mean nothing in the sentence, so the only way to predict the second copy is to copy the first. The ordinary-text passages come from the WikiText-103 validation set, 512 tokens each. The control sequences share the first half and have a fresh random second half.
#
# **The grid.** The step-1 tables are byte-identical to the step-0 tables for every size. For pythia-70m I compared the weights: all 76 tensors are equal. So step 1 adds no information. I keep it on the grid, which means each size has 30 checkpoints and 29 distinct points.
#
# **Checks on the data.** Every sequence has 50 tokens in each half, the two halves match exactly in the repeated set and in no position in the control, the token numbers are all real tokens, and all 200 passages have at least 512 tokens.
#
# **What this cell does:** shows three examples as token numbers, and one passage, then runs those checks and prints the result.

# %% tags=["analyse"]
from studies import collect28 as C
from studies.passages_pythia import P28, load_passages

seqs = C.load_sequences()
rep_demo, ctrl_demo = C.rep_ids(seqs)
for i in range(2):
    first, second = rep_demo[i, 1:6].tolist(), rep_demo[i, 51:56].tolist()
    display(Markdown(show_transcript([("Start marker, then random tokens (first 5 of 50)", str(first)),
                                      ("The same 50 again (first 5 shown)", str(second))])))
display(Markdown(show_transcript([("Control: same first half, new random second half (first 5)", str(ctrl_demo[0, 51:56].tolist()))])))
passage = load_passages(P28)[0]
display(Markdown(show_transcript([("An ordinary passage (first 300 characters)", passage[:300])])))
assert rep_demo.shape == (200, 101) and (rep_demo[:, 1:51] == rep_demo[:, 51:]).all()
assert (ctrl_demo[:, 1:51] == rep_demo[:, 1:51]).all() and (ctrl_demo[:, 51:] != rep_demo[:, 51:]).mean() > 0.99
assert seqs["rep"].min() >= 2 and seqs["rep"].max() < 50254
assert len(load_passages(P28)) == 200
print("data checks passed: 200 repeated sequences, 200 controls, 200 passages")

# %% [markdown]
# ## 8. Does the pipeline work?
#
# Before I read any number as a result, the scoring code has to find a planted answer and report nothing when nothing is planted.
#
# **Check 1: hand-built attention.** A pattern where one head attends exactly to the matched token must score 1 and the others 0. **Check 2: GPT-2 small.** Five heads are usually named as its induction heads: 5.1, 5.5, 6.9, 7.2 and 7.10. My prefix-matching score, run on random repeated tokens, should rank them at the top. **Check 3: `step0`.** Random weights must score near zero and show no loss drop. A failed control is printed as FAIL and reported in the scorecard. It does not stop the notebook.
#
# **What this cell does:** runs check 1 on a made-up pattern, shows the saved result of check 2 (from `scripts/check_gpt2_28.py`), reads the `step0` row of the tables for check 3, and draws checks 2 and 3 from those numbers.

# %% tags=["analyse"]
import torch

pattern = torch.zeros(1, 3, 101, 101)
pattern[..., 0] = 1.0
for d in range(51, 101):
    pattern[:, 1, d, :] = 0
    pattern[:, 1, d, d - 49] = 1.0
print("check 1, prefix score of three hand-built heads (head 1 attends to the matched token):", C.prefix_match_score(pattern)[0].tolist())
g2 = json.loads((ROOT / "data/28/gpt2_check.json").read_text())
print("check 2, GPT-2 small, top heads by prefix matching on %d repeated random sequences:" % g2["n_seq"],
      ", ".join(f"{t['head']} {t['score']:.2f}" for t in g2["top10"][:6]))
print("ranks of the five named heads:", ", ".join(f"{h} is number {r}" for h, r in g2["known_heads_rank"].items()))
cur = {s: A.curves(t) for s, t in TAB.items()}
for s, t in TAB.items():
    h, c = t[min(t)]["heads"], cur[s].iloc[0]
    print(f"check 3, {s} step{min(t)}: best prefix-matching score {h.prefix_match.max():.3f}; loss on first half {c.loss_first:.2f}, repeated half {c.loss_rep:.2f}, "
          f"drop {c['drop']:.2f}")
CONTROLS = A.control_rows(TAB)
for r in CONTROLS[0::2]:
    print(("PASS" if r["ok"] else "FAIL"), r["control"], "|", r["value"], "| limit", r["limit"])
step0 = [{"model": s, "best": float(t[min(t)]["heads"].prefix_match.max()), "drop": float(cur[s].iloc[0]["drop"])} for s, t in TAB.items()]
fig = draw_checks(g2, step0, NB, STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Left: all five named heads are in my top five, so the score finds what other people found. The GPT-2 check is a check on the scoring code, not on Pythia. Right: at random weights the best head scores near zero and the repeated half is no cheaper than the first, so the measures are not reading something built into the architecture.
#
# ## 9. The real run
#
# The collector (`studies/collect28.py`) is written, tested and frozen before the pass. It runs one checkpoint at a time: download, score, ablate, write small tables, delete the checkpoint from the cache. This notebook downloads nothing. It reads the tables, so a new way to date an onset never needs a model.
#
# **What this cell does:** prints the file names, sizes and hashes of the first and last checkpoint of each model from their done markers, and checks that step 1 gives the same tables as step 0.

# %% tags=["collect"]
# Collect cell: nothing is downloaded here. It prints the checks on the saved tables (names, sizes, hashes from the done markers).
for s, t in TAB.items():
    for step in sorted(t):
        m = json.loads((t[step]["dir"] / "_done.json").read_text())
        if step in (min(t), max(t)):
            print(s, f"step{step}", {k: f"{v['bytes']:,} B {v['sha256'][:8]}" for k, v in m["files"].items()}, f"{m['seconds']} s on {m['device']}")
print("total size of the tables read:", f"{sum(f.stat().st_size for f in TABLES.rglob('*') if f.is_file()) / 1e6:.1f} MB")
for s, t in TAB.items():
    if 0 in t and 1 in t:
        same = (t[0]["heads"].equals(t[1]["heads"]) and all(np.array_equal(t[0]["seq"][k], t[1]["seq"][k], equal_nan=True) for k in t[0]["seq"]))
        print(f"{s}: the tables at step 1 are identical to the tables at step 0: {same}")

# %% [markdown]
# ## 10. Results
#
# **How I measure the skill.** For each of 200 random sequences I compare the loss on the first copy with the loss on the second. *Loss* is how surprised the model is by the right token, in natural-log units (nats). A model that has learned to copy is far less surprised the second time. I leave out the first token of the second copy, which has nothing to copy from.
#
# **What this cell does:** draws the loss on the two halves against training step, for each model that has tables.

# %% tags=["analyse"]
fig, ax = new_fig("full")
wins = {}
for s, c in cur.items():
    st = series_style(SIZE_STYLE[s])
    ax.plot(c.step, c.loss_first, color=st["color"], ls=":", marker=st["marker"], label=f"{s}, first copy")
    ax.plot(c.step, c.loss_rep, color=st["color"], ls="-", marker=st["marker"], label=f"{s}, second copy")
    wins[s] = A.window(TAB[s])
    if wins[s]:
        ax.axvspan(wins[s]["a"], wins[s]["b"], color=st["color"], alpha=0.10)
logx(ax); ax.set_ylabel("loss on random tokens (nats)"); ax.legend(fontsize=6.5, ncol=2)
takeaway_title(ax, "At the later checkpoints the second copy is far cheaper to predict than the first" + ("" if not PILOT else " (3 checkpoints)"))
save_fig(fig, "ch1_loss", "Line chart on a log step axis of loss on the first and second copy of a random sequence for each model with tables. "
         "At the first checkpoint the two lines meet. At the later checkpoints the second-copy line sits far below the first-copy line. "
         "A shaded band marks the window W, the pair of checkpoints within a factor of 4 across which the second-copy loss makes the largest share of its fall.", NB, stamp=STAMP, key=True)
plt.show()

# %% [markdown]
# *Reading it.* The dotted line is the loss on the first copy, which random tokens cannot help. It rises from 11.0 nats at step 0 to 14.5 at step 2,000 in `pythia-70m` and 14.2 in `pythia-160m`, because a better-trained model is more surprised by random tokens. The solid line is the second copy, which falls to 3.0 and 1.6 nats by step 2,000. The gap between them is the skill. At the right edge both lines climb: at step 143,000 the first copy is at 20.8 and 26.7 nats and the second copy at 8.4 and 8.2. It looks like a jump only because the grid goes straight from step 100,000 to step 143,000. The checkpoints in between, which I loaded separately (`scripts/check_late_28.py`), show a steady climb, as the final layer norm and the output layer grow larger and the model's predictions become more confident. The loss on ordinary text stays flat (3.83 nats at both steps in `pythia-70m`, 3.32 and 3.36 in `pythia-160m`), so the model has not got worse. It has become more sure of itself, and random tokens, most of them rare, cost more. The gap between the copies does not narrow: it is 12.1 and 12.5 nats in `pythia-70m` at steps 100,000 and 143,000, and 12.6 and 18.5 in `pythia-160m`. The shaded band is the window W, defined in section 5: the pair of checkpoints, no more than a factor of 4 apart, across which the second-copy loss makes the largest share of its fall. It is only as precise as the checkpoints are far apart.
#
# **Prediction 1 as a number.** The largest share of the fall that happens within a factor of 4 in step, per model. It needs to be above 0.5.
#
# **What this cell does:** computes it, and the in-context learning score, from the same tables.

# %% tags=["analyse"]
for s, t in TAB.items():
    w = A.window(t)
    print(f"{s}: largest share of the fall inside a factor of 4 in step: " +
          (f"{w['share']:.2f}, between steps {w['a']} and {w['b']}" if w else "none, no two checkpoints within a factor of 4 show a fall") +
          " (prediction 1 needs more than 0.5, with both steps from 1,000 to 10,000)" + (" [pilot: 3 checkpoints]" if PILOT else ""))
for s, c in cur.items():
    by_step = c.set_index("step")
    for st in (0, 512, 2000, 100000, 143000):
        r = by_step.loc[st]
        print(f"{s} step {st}: loss on first copy {r.loss_first:.1f}, second copy {r.loss_rep:.1f}; in-context score (token 500 minus 50) {r.icl_olsson:+.2f}, smoothed {r.icl_window:+.2f}")
    print(f"{s}: lowest in-context score (token 500 minus 50) {c.icl_olsson.min():+.2f} at step {int(c.step[c.icl_olsson.idxmin()])}; "
          f"lowest smoothed score {c.icl_window.min():+.2f} at step {int(c.step[c.icl_window.idxmin()])}")
fig, ax = new_fig("full")
for s, c in cur.items():
    st = series_style(SIZE_STYLE[s])
    ax.plot(c.step, c.icl_olsson, color=st["color"], marker=st["marker"], ls="-", label=f"{s}, loss at token 500 minus token 50")
    ax.plot(c.step, c.icl_window, color=st["color"], marker=st["marker"], ls=":", label=f"{s}, windows 480 to 511 minus 40 to 59")
ax.axhline(0, color="black", lw=0.8); logx(ax); ax.set_ylabel("in-context learning score (nats; lower is better)"); ax.legend(fontsize=6.5)
takeaway_title(ax, "The smoothed in-context score falls most with the copying loss; the token 500 minus 50 score falls most before it" + ("" if not PILOT else " (3 checkpoints)"))
save_fig(fig, "ch2_icl", "Line chart on a log step axis of two in-context learning scores for each model: loss at token 500 minus token 50, and "
         "a smoothed version. Both fall below zero after training starts.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* A score below zero means the model predicts later tokens better than early ones, so it is using the text so far. Prediction 5 is that this moves in the same window as the copying loss. The token 500 minus 50 score (solid) moves most earlier: it falls to its lowest value, -0.31 in `pythia-70m` and -0.45 in `pythia-160m`, at step 64, which is before the copying loss moves, and is back above zero by step 512 (+0.12 and +0.19). It falls again in the copying window, by 0.09 and 0.18 nats, but less than it fell before step 64. The smoothed score (dotted) does fall in the copying window, to -0.42 and -0.40 at step 2,000. Prediction 5 is scored on the solid one, so it did not hold.
#
# **Which heads?** For every head I computed a prefix-matching score and a previous-token score at every checkpoint. **What this cell does:** draws them as grids of layer by head, at the first, a middle and the last available checkpoint.

# %% tags=["analyse"]
s0 = "70m" if "70m" in TAB else next(iter(TAB))
steps0 = sorted(TAB[s0]); pick = [steps0[0], steps0[len(steps0) // 2], steps0[-1]]
fig, axes = new_fig("full", ncols=3, nrows=2, sharex=True, sharey=True)
for r, col in enumerate(["prefix_match", "prev_tok_text"]):
    for ax, st in zip(axes[r], pick):
        h = TAB[s0][st]["heads"]
        n_l, n_h = h.layer.max() + 1, h["head"].max() + 1
        im = ax.imshow(h[col].to_numpy().reshape(n_l, n_h), vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_title(f"step {st}", fontsize=8)
        if r == 1: ax.set_xlabel("head")
    axes[r][0].set_ylabel("layer\n" + ("prefix matching" if r == 0 else "previous token"))
fig.colorbar(im, ax=axes, shrink=0.8, label="score (0 to 1)")
fig.suptitle(f"{s0}: a few heads light up as training goes on, in different layers for the two scores", x=0.01, ha="left", fontweight="bold", fontsize=10)
save_fig(fig, "ch3_heatmaps", f"Two rows of three grids for {s0}, layers down and heads across. Top row: prefix-matching score. Bottom row: "
         "previous-token score. Columns are the first, a middle and the last checkpoint. Most cells are dark. A few bright cells appear at later "
         "checkpoints, in later layers for prefix matching and in earlier layers for the previous-token score.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Dark is near zero, bright is near one. At the first checkpoint nothing is bright. Later a few heads stand out. In `pythia-70m` the top prefix-matching heads are in layer 3 and the strongest previous-token head is 2.1, one layer earlier, as in the picture of the two-head circuit (the table below lists the heads). Other previous-token heads, such as 0.1 and 5.7, are in other layers.
#
# **What does an induction head look at?** **What this cell does:** draws the attention of the top prefix-matching head of the last checkpoint on one repeated sequence, for the second copy only. Each row is a position in the second copy, each column a position it could look at.

# %% tags=["analyse"]
ind = {s: A.top_heads(t, "prefix_match", 3) for s, t in TAB.items()}
prv = {s: A.top_heads(t, "prev_tok_text", 3) for s, t in TAB.items()}
last = max(TAB[s0]); hd = ind[s0][0]
fig, ax = new_fig("half")
ax.imshow(top_head_attn(TAB, s0, last, hd), aspect="auto", cmap="magma", vmin=0, vmax=1)
d = np.arange(50)
ax.plot(d + 6, d, color="white", ls=(0, (2, 4)), lw=0.8, marker="")
ax.annotate("the stripe: the token\nafter the earlier copy", xy=(30, 28), xytext=(55, 8), color="white", fontsize=6.5, arrowprops=dict(arrowstyle="->", color="white", shrinkB=0))
ax.set_xlabel("position looked at (0 to 100)"); ax.set_ylabel("position in the second copy")
takeaway_title(ax, f"Head {A.head_label(TAB[s0], hd)} looks along the stripe")
save_fig(fig, "an1_attention", f"Heatmap of attention for head {A.head_label(TAB[s0], hd)} of {s0} at step {last}. Rows are the 50 positions of the second "
         "copy of a repeated random sequence and columns are the 101 positions that could be looked at. A bright diagonal stripe "
         "runs parallel to the main diagonal, marked by a dashed white line, one place after the matching token in the first copy.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The dotted white line runs just beside where the head would look if it were attending to the token right after the earlier copy of the current token. Bright pixels on that line mean it does.
#
# **Before and after.** **What this cell does:** draws the same head's attention at the first and the last checkpoint, side by side.

# %% tags=["analyse"]
fig = before_after(lambda ax: (ax.imshow(top_head_attn(TAB, s0, steps0[0], hd), aspect="auto", cmap="magma", vmin=0, vmax=1), ax.set_xlabel("position looked at")),
                   lambda ax: (ax.imshow(top_head_attn(TAB, s0, last, hd), aspect="auto", cmap="magma", vmin=0, vmax=1), ax.set_xlabel("position looked at")),
                   f"Step {steps0[0]}", f"Step {last}", f"Head {A.head_label(TAB[s0], hd)} has no stripe before training and a clear one after")
save_fig(fig, "ba1_head", f"Two heatmaps of attention for head {A.head_label(TAB[s0], hd)} of {s0} on the second copy of a repeated sequence. Left, "
         "at the first checkpoint: pale and spread out, no pattern. Right, at the last: a bright diagonal stripe.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Same head, same sequence, different moment of training. The tables save this array at every grid step from 1,000 to 10,000, and at steps 0 and 143,000, so the stripe can be followed through that range.
#
# **Dating the heads.** Two groups, fixed from the last checkpoint: the 3 heads with the highest prefix matching (the *induction heads*), and the 3 with the highest previous-token score (the *previous-token heads*). For each group I average its score over the group, per sequence, then date the first checkpoint that reaches half of the maximum. A *bootstrap* repeats this on resampled sequences, 1,000 times, to show how much the date moves. **What this cell does:** computes the dates, with intervals and the gap to the checkpoint before.

# %% tags=["analyse"]
onsets = {}
for s, t in TAB.items():
    steps, ind_sc = A.class_scores(t, ind[s], "prefix_seq")
    _, prev_sc = A.class_scores(t, prv[s], "prev_rand_seq")
    onsets[s] = {"induction": A.onset_with_interval(steps, ind_sc), "previous-token": A.onset_with_interval(steps, prev_sc)}
    onsets[s]["order"] = A.order_of(onsets[s]["previous-token"]["onset"], onsets[s]["induction"]["onset"])
rows = [{"model": s, "heads": ", ".join(A.head_label(TAB[s], i) for i in (ind if k == "induction" else prv)[s]), "class": k, "onset step": o[k]["onset"],
         "95% interval": f"{o[k]['low']:.0f} to {o[k]['high']:.0f}", "gap to the checkpoint before": o[k]["gap"]}
        for s, o in onsets.items() for k in ("induction", "previous-token")]
display(pd.DataFrame(rows))
for s, o in onsets.items():
    print(f"{s}: previous-token heads against induction heads: {o['order']}" + (" (pilot: three checkpoints cannot order anything)" if PILOT else ""))

# %% [markdown]
# *Reading it.* "Earlier" means the previous-token heads switch on at a strictly earlier checkpoint. A tie is inconclusive, and so is any case where both dates fall in the 512 to 1,000 gap. The table writes the gap beside each date so the resolution is visible. In `pythia-70m` both classes date to step 1,000, a tie, so the order is inconclusive. In `pythia-160m` the induction heads date to step 1,000 and the previous-token heads to step 2,000, so the previous-token heads are later, the opposite of prediction 3. The intervals are single steps: resampling the 200 sequences does not move any date. The previous-token score keeps rising to the end of training, so half its maximum is reached late. The table in section 12 shows that the order in `pythia-160m` depends on the cut: a tie at 0.4 of the maximum, later at 0.5 and 0.6.
#
# **What this cell does:** draws the scores of the top heads over training, with the dates marked.

# %% tags=["analyse"]
fig, ax = new_fig("full")
for s, t in TAB.items():
    steps = sorted(t)
    for k, (heads, col, ls, lab) in enumerate([(ind[s], "prefix_match", "-", "induction heads, prefix matching"), (prv[s], "prev_tok_rand", "--", "previous-token heads, previous-token score on random tokens")]):
        y = [t[x]["heads"][col].to_numpy()[heads].mean() for x in steps]
        ax.plot(steps, y, color=SERIES[k], ls=ls, marker=series_style(SIZE_STYLE[s])["marker"], label=f"{s}: {lab}")
        o = onsets[s]["induction" if k == 0 else "previous-token"]
        if o["onset"] is not None:
            ax.axvline(max(o["onset"], 0.5), color=SERIES[k], ls=":", lw=0.8)
logx(ax); ax.set_ylabel("mean score of the 3 heads (0 to 1)"); ax.legend(fontsize=6, loc="center left")
takeaway_title(ax, "Both kinds of head switch on after step 256; the dotted lines mark the onset dates" + ("" if not PILOT else " (3 checkpoints)"))
save_fig(fig, "ch4_scores", "Line chart on a log step axis of the mean score of the top three induction heads (prefix matching) and the top three "
         "previous-token heads against training step, for each model with tables. Vertical dotted lines mark each class's onset date.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Solid lines are the induction heads, dashed lines the previous-token heads, with the previous-token score on the random sequences, the score the dates use. If the dashed line rises first, the previous-token heads are earlier. In both models the dashed line starts to rise before the solid line does, but the induction heads then jump to a high score in one step, between 512 and 1,000, so by the half-of-maximum rule the dates are tied or later. In `pythia-160m` the previous-token heads miss the cut at step 1,000 narrowly (0.354 against the 0.369 needed). The full grid has 11 checkpoints before step 1,000 and only 2 more between 1,000 and 3,000, so the resolution is finer early and coarser later.
#
# **Does the model depend on each head?** For each head I replaced its output by its average, one at a time, on the first 64 sequences, and measured how much the second-copy loss went up. **What this cell does:** draws that rise for the six heads I dated.

# %% tags=["analyse"]
fig, ax = new_fig("full")
for s, t in TAB.items():
    steps = sorted(t)
    for k, (heads, lab) in enumerate([(ind[s], "induction"), (prv[s], "previous-token")]):
        y = [t[x]["heads"]["ablate_dloss"].to_numpy()[heads].mean() for x in steps]
        ax.plot(steps, y, color=SERIES[k], ls="-" if k == 0 else "--", marker=series_style(SIZE_STYLE[s])["marker"], label=f"{s}: {lab} heads")
for s, t in TAB.items():
    print(f"{s}, step {max(t)}: rise in second-copy loss from switching off one head, mean over the 3 induction heads "
          f"{t[max(t)]['heads']['ablate_dloss'].to_numpy()[ind[s]].mean():.2f}, over the 3 previous-token heads {t[max(t)]['heads']['ablate_dloss'].to_numpy()[prv[s]].mean():.2f} nats")
ax.axhline(0, color="black", lw=0.8); logx(ax); ax.set_ylabel("rise in second-copy loss (nats)"); ax.legend(fontsize=6.5)
takeaway_title(ax, "Switching off one head raises the copying loss at the later checkpoints" + ("" if not PILOT else " (3 checkpoints)"))
save_fig(fig, "ch5_ablation", "Line chart on a log step axis of the mean rise in second-copy loss when one head at a time is mean-ablated, for the top "
         "three induction heads and the top three previous-token heads, for each model with tables.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* A large rise means the model leans on that head. The previous-token heads can matter a lot too, because later heads read their note. At the last checkpoint switching off one previous-token head raises the second-copy loss by 3.66 nats in `pythia-70m` and 3.03 in `pythia-160m`, against 1.60 and 0.95 for an induction head (means over the three heads, printed above the chart). This one-at-a-time test is weaker than the group test below, since a second head can take over when one is removed.
#
# **The dependence test.** From step 512 on, at every checkpoint, I switch off the 3 previous-token heads together and re-measure the induction heads' prefix matching, and I do the same with 3 random heads from the same layers. The rule that picks them was fixed before the pass. The induction heads for this test are the 3 with the highest prefix matching *at that checkpoint*, with nothing switched off, so the set can change from one checkpoint to the next. **What this cell does:** draws the induction heads' prefix-matching score in three conditions, and the loss, and prints the cut at each checkpoint.

# %% tags=["analyse"]
ga = {s: A.group_ablation(t) for s, t in TAB.items()}
ga = {s: g for s, g in ga.items() if len(g)}
s1 = next(iter(ga)); g = ga[s1]
fig = before_after(
    lambda ax: [ax.bar(np.arange(len(g)) + 0.27 * i, g[c], width=0.27, label=lab, color=SERIES[i]) for i, (c, lab) in enumerate(
        [("base", "nothing off"), ("prev_ablated", "3 previous-token heads off"), ("random_ablated", "3 random heads off")])] + [
        ax.set_xticks(np.arange(len(g)) + 0.27, [str(x) for x in g.step], fontsize=6, rotation=90), ax.set_xlabel("checkpoint"), ax.set_ylabel("induction heads' prefix matching"),
        ax.set_ylim(0, 1.15), ax.legend(fontsize=6, ncol=3, loc="upper left")],
    lambda ax: [ax.bar(np.arange(len(g)) + 0.27 * i, g[c], width=0.27, color=SERIES[i]) for i, c in enumerate(["loss_base", "loss_prev_ablated", "loss_random_ablated"])] + [
        ax.set_xticks(np.arange(len(g)) + 0.27, [str(x) for x in g.step], fontsize=6, rotation=90), ax.set_xlabel("checkpoint"), ax.set_ylabel("second-copy loss (nats)")],
    "Prefix matching of the induction heads", "Second-copy loss", f"{s1}: previous-token heads off, against random heads off")
save_fig(fig, "ba2_dependence", f"Two bar charts for {s1} at each checkpoint from step 512 on. Left: prefix-matching score of the induction heads with nothing "
         "off, with the three previous-token heads off, and with three random heads off. Right: the second-copy loss in the same three cases.", NB, stamp=STAMP)
plt.show()
for s, g in ga.items():
    for r in g.itertuples():
        print(f"{s}, step {r.step}, induction heads {r.heads}: prefix matching {r.base:.2f} -> {r.prev_ablated:.2f} with previous-token heads off ({r.cut_prev:.0%} cut), "
              f"{r.random_ablated:.2f} with random heads off ({r.cut_random:.0%} cut)")

# %% [markdown]
# *Reading it.* Blue is untouched, orange is the previous-token group off, green is the random group off. Prediction 4 says orange loses more than half and green less than a tenth, judged at the last checkpoint (step 143,000). There the previous-token group cuts the induction heads' prefix matching by 94% in `pythia-70m` and 80% in `pythia-160m`, and the random group by -4% and -1%, so prediction 4 held. The other checkpoints are shown with no verdict. The previous-token cut is above 90% in `pythia-70m` and about 98% in `pythia-160m` at most checkpoints. The random group does not always leave the score alone: it cuts 42% at step 60,000 in `pythia-70m` and 25% at step 4,000 in `pythia-160m` (printed above). This shows dependence at a checkpoint. It does not show that training needed the previous-token heads in order to build the induction heads. That would need training again with them held off, which is the next experiment.
#
# **Lead and lag.** **What this cell does:** draws the two onset dates against each other, one point per model. A point on the diagonal is a tie, which is inconclusive.

# %% tags=["analyse"]
fig, ax = new_fig("half")
lim = [0.5, 2e5]
ax.plot(lim, lim, color="black", lw=0.8)
for s, o in onsets.items():
    p, i = o["previous-token"], o["induction"]
    if p["onset"] is None or i["onset"] is None:
        continue
    ax.errorbar(max(p["onset"], 0.5), max(i["onset"], 0.5), xerr=[[max(p["onset"], .5) - max(p["low"], .5)], [max(p["high"], .5) - max(p["onset"], .5)]],
                yerr=[[max(i["onset"], .5) - max(i["low"], .5)], [max(i["high"], .5) - max(i["onset"], .5)]], fmt=series_style(SIZE_STYLE[s])["marker"],
                color=series_style(SIZE_STYLE[s])["color"], label=f"{s}: {o['order']}")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("previous-token onset (step)"); ax.set_ylabel("induction onset (step)"); ax.legend(fontsize=6.5)
ax.text(0.8, 8e4, "above the line: previous-token first", fontsize=6.5, color=MUTED)
takeaway_title(ax, "A point above the line means the previous-token heads came first")
save_fig(fig, "ch6_leadlag", "Scatter on log axes of the induction heads' onset step against the previous-token heads' onset step, one point per model "
         "with interval bars, and a black diagonal for ties. Points above the diagonal mean the previous-token heads switched on first.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* This is the kind of map I plan to use in my concept-formation project, for many pairs of features. Here it has one pair per model and a known mechanism. A point above the line with intervals clear of it would be the "B built from A" pattern. A point on the line is inconclusive, and that is `pythia-70m`. A point below the line means the induction heads came first, and that is `pythia-160m`. Neither model shows the previous-token heads first, so this check does not give the clean positive control I expected.

#
# ## 11. Checking the grader
#
# There is no judge in this notebook. Every measure is a continuous score computed from the model's attention or loss, so there is nothing to hand-label. The checks that play the part of a grader are in section 8.

#
# ## 12. Trying to break it
#
# **Could the loss drop be something other than copying?** The control sequences share the first half and have a fresh random second half. If the loss on that second half fell too, the model would just be better at random tokens. **What this cell does:** compares the control second half with the first half at every checkpoint, prints whether the control stays within 1 nat, and draws the two gaps. A failed control is printed as FAIL and reported in the scorecard.

# %% tags=["analyse"]
for s, c in cur.items():
    print(s, "control second half minus first half, by checkpoint:", {int(r.step): round(r.ctrl_second - r.loss_first, 2) for r in c.itertuples()})
for r in CONTROLS[1::2]:
    print(("PASS" if r["ok"] else "FAIL"), r["control"], "|", r["value"], "| limit", r["limit"])
fig = draw_control_gap(cur, NB, STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The solid line is the control and the dashed line is the repeated half, each as second half minus first half. After step 512 the control second half becomes cheaper than the first half, by 0.6 to 0.9 nats from step 2,000 on, although it has nothing to copy. In `pythia-70m` the gap reaches 1.06 nats at step 80,000 and 1.18 at step 143,000, outside the grey band, which is a FAIL against my limit of 1.0. In `pythia-160m` it stays within 0.84 nats, which passes. A drop of that size in the repeated half is not copying either. The repeated half drops by 9 to 18 nats, so most of its drop is still copying, but in `pythia-70m` the control does not meet the standard I set. By the prediction file, a failed control is reported and changes no verdict.
#
# **Could the dependence be a general "any heads hurt" effect?** That is what the random-head group is for, in the dependence test above. **Could one lucky head drive the dates?** I report the group of 3, and the full distribution of scores is the heatmap grid. **Could the dating rule decide the answer?** The rule (half of the maximum) was fixed first. The table below also gives 0.4 and 0.6 of the maximum, so a reader can see whether the order changes with the cut.
#
# **What this cell does:** reruns the order with the fraction at 0.4 and 0.6.

# %% tags=["analyse"]
sens = []
for s, t in TAB.items():
    steps, ind_sc = A.class_scores(t, ind[s], "prefix_seq")
    _, prev_sc = A.class_scores(t, prv[s], "prev_rand_seq")
    for fr in (0.4, 0.5, 0.6):
        p, i = A.onset_from_curve(steps, prev_sc.mean(1), fr), A.onset_from_curve(steps, ind_sc.mean(1), fr)
        sens.append({"model": s, "fraction of maximum": fr, "previous-token onset": p, "induction onset": i, "order": A.order_of(p, i)})
display(pd.DataFrame(sens))

# %% [markdown]
# ## 13. What I found
#
# **The scorecard.** Every verdict below is computed in code from the saved tables, by the rules in the prediction file. Nothing is typed by hand. A prediction holds for a model by the rule written for it. It holds for the pair of models only if it holds in both. One model and not the other is *split*, and neither is *did not hold*. In prediction 3 a tie is *inconclusive*, an onset that cannot be dated counts as *did not hold*, and inconclusive in one model with did not hold in the other is *did not hold*. The numbers that the rules say to show beside a verdict, without a verdict of their own, are printed on the same line.
#
# **What this cell does:** prints the controls, then one line per prediction with its verdict and each model's numbers, and draws the verdicts as a table.

# %% tags=["analyse"]
print("Controls:")
for r in CONTROLS:
    print(" ", "PASS" if r["ok"] else "FAIL", "|", r["control"], "|", r["value"], "| limit", r["limit"])
SCORES = A.score_predictions(TAB)
print("Scorecard" + (" (pilot tables: the code's reading of the plumbing run, not findings):" if PILOT else ":"))
for line in A.scorecard_lines(SCORES, PILOT):
    print(" ", line)
fig = draw_scorecard(SCORES, tuple(TAB), NB, STAMP)
plt.show()

# %% [markdown]
# *Reading it.* One row per prediction. The first boxes are the models, the last box is the two together. Blue held, orange did not hold, dark grey split, pale grey inconclusive, and an empty box has no verdict. The words are in the boxes, so the colour is not the only cue.
#
# 1. **Prediction 1, did not hold.** The best window is steps 512 to 2,000 in both models, with 0.88 of the fall in `pythia-70m` and 0.93 in `pythia-160m`. The rule needs the window to start at step 1,000 or later, so it fails. Inside 1,000 to 10,000 the largest share is 0.21 and 0.24.
# 2. **Prediction 2, held.** The best head scores 0.93 and 0.95 at step 2,000, the end of the window.
# 3. **Prediction 3, did not hold.** `pythia-70m` is inconclusive (both onsets at 1,000). `pythia-160m` did not hold (previous-token onset 2,000, induction onset 1,000). An inconclusive model with one that did not hold gives did not hold.
# 4. **Prediction 4, held.** The cuts at step 143,000 are 94% and 80% for the previous-token group and -4% and -1% for the random group.
# 5. **Prediction 5, did not hold.** The in-context learning score moves most between steps 8 and 32 in `pythia-70m` and 16 and 64 in `pythia-160m`, before the window.
# 6. **Prediction 6, did not hold.** The control second-half loss changes by +0.69 and +0.61 nats between 512 and 2,000. It rises, and by more than 0.1 either way.
#
# Of the four controls, three pass. The `pythia-70m` control second half drifts 1.18 nats from the first half, over the limit of 1.0, so I treat the copying reading for that model with care.
#
# ## 14. What this does not show
#
# - **That training needed the previous-token heads first.** Ablation at a checkpoint shows the model depends on a head then. To test the order of formation I would have to train again from a checkpoint with the head held off.
# - **That the result holds for larger models.** Two small models, one training run each, so the two sizes are the only replication. Every date is a date for that one run.
# - **Dates inside the gap.** Pythia has no checkpoint between step 512 and step 1,000. If both onsets fall there, the order is inconclusive, and I do not interpolate.
# - **That the copying score is the paper's.** It follows the idea (positive against negative eigenvalues of the OV circuit through the embedding and unembedding, with layer norms ignored) but I have not matched it term by term to theirs.
# - **Anything from the shape of the loss after step 100,000.** The loss on random tokens climbs steadily late in training (first copy 20.8 and 26.7 nats at step 143,000), while the loss on text stays flat. The grid has no checkpoint between 100,000 and 143,000, so on the chart this looks like a jump. Prediction 4, judged at step 143,000, uses prefix matching, which barely moves there, and it holds at step 100,000 too.
# - **That the window rule fits the data.** The rule I fixed puts the best window at 512 to 2,000, which fails prediction 1 by starting before 1,000. The fall is sharp and the grid is coarse there: 512 and 1,000 are the nearest checkpoints, so I cannot say where in between it starts.
# - **That the one-at-a-time ablation is the whole story.** Another head can take over. The group test is a better test and is still a test at one moment.

# %% [markdown]
# ## 15. What I would do next, and how to re-run
#
# **Next.** Train a small two-layer model twice from one checkpoint, once with the previous-token head held off, and see whether the induction head still forms. That is forked training, which my concept-formation project names as a method and which I have not done here.
#
# **Re-run.** `make nb N=28` runs this notebook from the saved tables in under three minutes. The tables come from `uv run python -m scripts.pythia_pass_28_30_31_33`, run on the RTX 3080 PC, which downloads about 52 GB over its run (this notebook and notebooks 30, 31 and 33 together) and deletes each checkpoint after use. Cost: 0 USD.

# %% [markdown]
# ## 16. What this means for AI safety
#
# **What this tells us.** In two small open models a copying skill switches on between step 512 and step 1,000, and switching off the previous-token heads cuts the induction heads' prefix matching at the last checkpoint by 94% and 80%. But the previous-token heads were not earlier than the induction heads (a tie in `pythia-70m`, later in `pythia-160m`), so the dependence shows at a checkpoint and not that one formed first. Two of six predictions held (section 13).
#
# **How far it goes.** Two small models, one training run each. Copying a pattern is a harmless skill that is easy to see. It shows how to date a skill that forms, not that any safety-relevant skill forms the same way.
#
# **What it lets us do.**
#
# - **Pick checkpoints to inspect.** A narrow window tells me which checkpoints deserve a close look.
# - **Date a capability with intervals.** A rule fixed in advance, an interval from resampling and the grid's resolution beside each date make a template for any "the model can now do X" claim.
# - **Test whether one piece rests on another.** A group ablation with a matched random group tests a dependence claim at a checkpoint.
# - **My research.** It is the positive control for lead-lag maps in my concept-formation project.
#
# **A small visual.** The map below shows where this sits among approaches to AI safety.
#
# **What this cell does:** draws the safety map.

# %% tags=["analyse"]
fig = safety_map(0, 2, "notebook 28", NB,
                 "Map of four safety approaches in a row: understand the model's internals, measure its behaviour, shape it in training, and "
                 "oversee and control it at run time. The first box is filled and labelled notebook 28. A curved arrow runs from it to the "
                 "third box, shape it in training, labelled what this result helps most.")
plt.show()

# %% [markdown]
# *Reading it.* The result sits in the first box, because it is about what happens inside a model as it learns. It helps most with the third, because knowing when a skill forms, and what it rests on, tells me which checkpoints to look at while shaping a model in training.
#
# **Open questions.**
#
# 1. What has to go right for an induction head to form? ([Singh et al. 2024](https://arxiv.org/abs/2404.07129))
# 2. Is the suddenness a property of the data? ([Reddy 2023](https://arxiv.org/abs/2312.03002))
# 3. Do circuits stay the same across training and scale? ([Tigges et al. 2024](https://arxiv.org/abs/2407.10827))
# 4. Can a measure of model complexity see heads specialise? ([Wang et al. 2024](https://arxiv.org/abs/2410.02984))
# 5. Is the jump real, or an artefact of the metric? ([Schaeffer et al. 2023](https://arxiv.org/abs/2304.15004)) Notebook 33, *Sudden jumps that aren't real*, asks this of the curve here.
#
# **Next experiment.** Train a small two-layer model twice from one checkpoint, once with the previous-token head held off, and see if the induction head still forms.

# %% [markdown]
# ## Glossary
#
# Each term links to the box where I first explain it.
#
# - [In-context learning](#concept-in-context-learning): doing better on a token because of earlier text, with no change to the weights.
# - [Attention head](#concept-attention-head): a small part of a transformer that chooses which earlier tokens to read.
# - [Previous-token head](#concept-previous-token-head): a head that looks at the token just before.
# - [Induction head](#concept-induction-head): a head that completes "A B ... A" with "B".
# - [Prefix matching and copying](#concept-prefix-matching-and-copying): the two scores used to find induction heads.
# - [Composition](#concept-composition): a later head reading what an earlier head wrote.
# - [Checkpoint](#concept-checkpoint): a saved copy of a model at one step of its training.
# - [Phase change](#concept-phase-change): a short stretch of training where a quantity changes a lot.
# - [Mean ablation](#concept-mean-ablation): switching a part off by replacing its output with its average.
# - [Onset date](#concept-onset-date): the first checkpoint at which a score reaches half its maximum.
#
# **Original paper:** Olsson et al. 2022, [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895). **Models:** Biderman et al. 2023, [Pythia](https://arxiv.org/abs/2304.01373).

# %% [markdown]
# ## One-page visual summary
#
# **What this cell does:** draws a one-page summary card from the saved tables, with the loss chart in the middle.

# %% tags=["analyse"]
fig = summary_card(
    "Watching a skill switch on",
    left=[("Question", "When does a small model learn to copy a pattern it has just seen, and does the head that copies the previous token form first?\nFollows Olsson et al. 2022 on Pythia."),
          ("What I did", "Scored every head of Pythia 70M and 160M at 30 checkpoints on random repeated tokens.\nSwitched heads off, singly and in groups, with random controls.\nDated each kind of head.")],
    right=[("What I found", "Induction heads switch on between steps 512 and 1,000.\nPrevious-token heads off: the induction heads' prefix matching falls 94% (70M) and 80% (160M).\n"
                              "The previous-token heads were not earlier. 2 of 6 predictions held."),
           ("What it does not show", "That training needed the previous-token heads first.\nAnything about large models.\nThe 70M control drifted 1.18 nats, over my limit.")],
    image=ROOT / "figures/28/ch1_loss.png", footer="AI Safety Replications, part 28. Original paper: arxiv.org/abs/2209.11895", nb=NB, name="visual_summary",
    alt="One-page summary card. Left: the question and what I did. Middle: the loss chart for first and second copies of random sequences. "
        "Right: what I found and what it does not show.", stamp=STAMP)
plt.show()

# %% [markdown]
# ## Appendix: reproduce
#
# Nothing here is needed to read the notebook. It is for anyone who wants to re-run it.
#
# **What this cell does:** draws the commands as a short list and checks the budget file is not touched (this notebook spends nothing).

# %% tags=["analyse"]
print("Paid calls in this notebook: none. Cost: 0 USD.")

# %% [markdown]
# **Commands.**
#
# ```
# uv sync --extra model
# make nb N=28                                              # run this notebook from the saved tables
# uv run python -m scripts.check_gpt2_28                    # the GPT-2 small known-answer check
# uv run python -m scripts.pythia_pass_28_30_31_33 --plumbing   # the plumbing run (pythia-70m, 3 checkpoints)
# uv run python -m scripts.pythia_pass_28_30_31_33              # the full pass (about 52 GB, resumable)
# uv run python -m scripts.derive_28                        # the small copy of the tables that this notebook reads
# uv run python -m scripts.write_run_info_28                # refresh the status box
# ```
#
# The collector deletes each checkpoint from the Hugging Face cache after use, and refuses to download if less than the checkpoint's size plus 5 GB is free.
