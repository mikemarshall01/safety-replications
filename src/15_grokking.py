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
# **AI Safety Replications, part 15**
#
# # Grokking: why does a small model memorise first and understand much later?
#
# **A tiny model learns to add numbers on a clock. It gets every training answer right long before it can answer any new question. Then, thousands of steps later, it suddenly can. What is it doing in between?**
#
# Part 15 of *AI Safety Replications*. This replicates [Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217) (Nanda, Chan, Lieberum, Smith and Steinhardt, 2023). It is a small replication on a tiny model I train myself, not new research. If you are new to the series, start here. I explain every term when it first appears, and there is a glossary at the end.

# %% tags=["status"]
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
RUN_INFO = json.loads((ROOT / "data/15/run_info.json").read_text())

from IPython.display import Markdown, display

display(Markdown(f"""
| | |
|---|---|
| **Status** | {RUN_INFO['status_text']} |
| **Model** | {RUN_INFO['model']} |
| **Runs** | {RUN_INFO['runs']} |
| **Compute** | {RUN_INFO['compute']} |
| **Run date** | {RUN_INFO['run_date']} |
| **Spend** | {RUN_INFO['spend_text']} |
| **Commit** | {RUN_INFO['commit']} |
"""))

# %% [markdown]
# ## 1. The short version
#
# 1. In all three seeds the model had at least 99% of the training pairs right by epoch 160 and did not reach 95% on the new pairs, and stay there, until epochs 11,600, 8,480 and 9,540 (section 11, and the table there).
# 2. Inside, the embedding turns into a handful of waves: 6, 3 and 5 key frequencies, holding 98%, 91% and 99% of its weight at the end, against 9% to 15% just after memorising. The progress measures moved long before the test score did (sections 11 and 12).
# 3. The controls behave as the paper says. With no weight decay the test accuracy ended at 1.1%. With 60% of the data the model understood at epoch 320. With shuffled answers it memorised everything and the test accuracy never passed 1.0% (section 12). All nine of my pre-registered predictions held (section 12).
#
# **What this does not show:** that large models learn this way. This is one tiny model, one task whose rule I know exactly, three seeds and one run for each control (section 14). The key chart is in section 11 and the one-page summary is at the end.

# %% [markdown]
# ## 2. The experiment in one picture
#
# **Words I use.** A *model* here is a small program with 227,000 adjustable numbers, called *weights*. *Training* means nudging the weights, many times, to make the model's answers less wrong. One nudge using all the training examples at once is one *epoch* (so an epoch here is one step). I save a *checkpoint*, a copy of all the weights, every 100 epochs, so I can look at the model as it was at any point.
#
# **What this cell does:** loads the plotting helpers and draws the whole experiment as six numbered boxes.

# %% tags=["analyse"]
import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from common.plots import (ACCENT, INK, MUTED, SERIES, before_after, concept_map, flow_diagram, new_fig, save_fig, series_style,
                          show_transcript, summary_card, takeaway_title, use_style)
from common.stats import wilson_interval
from studies.fourier_15 import fourier_basis, fourier_weights, gini, key_frequencies
from studies.figs15 import *  # drawing helpers: they only read the saved tables

use_style()
NB = "15"
fig = flow_diagram(
    ["All 12,769 pairs (a, b).\nThe answer is (a + b)\nmodulo 113, a clock\nwith 113 hours",
     "Split at random:\n30% to train on,\n70% held back to test\non (a fixed seed)",
     "Train a small model\nfor 25,000 epochs.\nSave a checkpoint\nevery 100 epochs",
     "At every checkpoint\nmeasure: losses, which\nrhythms the embedding\nholds, two progress\nmeasures",
     "Repeat as controls:\n3 seeds, no weight\ndecay, 60% of the data,\nshuffled answers",
     "Draw every chart from\nthe saved tables.\nNothing is retrained\nwhile I make charts"],
    title="Train, save checkpoints, measure each one, then draw", nb=NB, name="setup", rows=2, highlight=3,
    alt="Flow diagram with six numbered boxes in two rows. 1: all 12,769 pairs of numbers, the answer is their sum modulo 113. "
        "2: split at random, 30% to train on and 70% held back to test on. 3: train a small model for 25,000 epochs and save a "
        "checkpoint every 100 epochs. 4: at every checkpoint measure losses, the rhythms in the embedding and two progress measures. "
        "5: repeat as controls with 3 seeds, no weight decay, 60% of the data and shuffled answers. 6: draw every chart from the saved tables.")
plt.show()

# %% [markdown]
# *How to read this picture.* Box 3 is the only slow step. Box 4 is where I look inside the model: not just at its score, but at how its parts are arranged. Boxes 5 and 6 test whether what I see is what I think it is. Training happens once, in a separate script (`scripts/train_15.py`). This notebook only reads what that script saved.
#
# **What this cell does:** draws a map of the ideas in this notebook and how they connect. Each idea gets a box later, where I first need it. Come back to this map if you get lost. The outer boxes are other notebooks in the series.

# %% tags=["analyse"]
ideas = {"loss": "Train and test loss\n(how wrong it is)", "mem": "Memorising:\na lookup table", "gen": "Generalising:\na rule that works\non new pairs",
         "wd": "Weight decay:\na pull towards\nsmall weights", "clock": "Modular addition:\na clock", "fourier": "Fourier transform:\nwhich rhythms are in\nthis?",
         "key": "Key frequencies:\nthe few rhythms the\nmodel uses", "prog": "Progress measures:\nrestricted and\nexcluded loss", "phase": "Phase change\n(grokking): a\nsudden shift",
         "n14": "Notebook 14:\nwatching a model\ndevelop", "n06": "Notebook 06:\nfinding a circuit", "atlas": "Concept atlas:\nmy programme"}
fig = concept_map(
    nodes={ideas["loss"]: (13, 50), ideas["mem"]: (38, 50), ideas["gen"]: (63, 50), ideas["wd"]: (88, 50),
           ideas["phase"]: (13, 30), ideas["prog"]: (38, 30), ideas["key"]: (63, 30), ideas["n06"]: (88, 30),
           ideas["n14"]: (13, 10), ideas["clock"]: (38, 10), ideas["fourier"]: (63, 10), ideas["atlas"]: (88, 10)},
    edges=[(ideas["loss"], ideas["mem"], "train falls first"), (ideas["mem"], ideas["gen"], "then, later"), (ideas["wd"], ideas["gen"], "favours"),
           (ideas["clock"], ideas["fourier"], "its rhythms"), (ideas["fourier"], ideas["key"], "finds"), (ideas["key"], ideas["gen"], "is the rule"),
           (ideas["key"], ideas["prog"], "defines"), (ideas["prog"], ideas["phase"], "shows"), (ideas["gen"], ideas["n06"], "a circuit"),
           (ideas["phase"], ideas["n14"], "same view"), (ideas["n06"], ideas["atlas"], "feeds")],
    highlight=[ideas["gen"]], title="The ideas in this notebook, and where they lead", nb=NB, name="concept_map_ideas", box_w=21,
    alt="Concept map of 12 boxes in three rows. Top row: train and test loss, memorising as a lookup table, generalising as a rule that "
        "works on new pairs (highlighted), and weight decay. Middle row: phase change, progress measures, key frequencies, and notebook 06 "
        "on finding a circuit. Bottom row: notebook 14 on watching a model develop, modular addition as a clock, the Fourier transform, "
        "and my concept atlas. Arrows: train loss falls first, then the model generalises; weight decay favours generalising; the clock's "
        "rhythms are found by the Fourier transform, which finds the key frequencies, which are the rule and define the progress measures; "
        "progress measures show the phase change.")
plt.show()

# %% [markdown]
# *How to read this map.* The highlighted box is what this notebook is about: the rule a model finds after it has already memorised. The arrow "the rule" from key frequencies to generalising is the paper's main finding. The rule is written in the rhythms of the clock.

# %% [markdown]
# ## 3. Why I care
#
# A model's score can sit still while something important changes inside it, and then move suddenly. If I only watched the score, I would see nothing, and then a jump. If I looked inside, I could see the change coming. That is the whole case for studying a model's inside as well as its behaviour. It is also why my concept atlas looks inside models at all.
#
# Grokking is the cleanest small example I know. The task is simple and the final rule is known exactly, so I can check my tools against a known answer. That makes it a good first notebook to read, and a test bed for the later ones: notebook 06 finds a circuit, and notebook 14 watches a model develop over training using these same saved checkpoints.
#
# <a id="concept-train-and-test-loss"></a>
#
# #### Concept: train and test loss
#
# > **What it is:** *loss* is a number for how wrong the model's answers are: zero is perfect and bigger is worse. *Train loss* is measured on the examples the model learned from. *Test loss* is measured on examples it never saw. It is like marking a student on the practice questions they studied against fresh exam questions.
# > **How I use it:** I train on 30% of all pairs and test on the other 70%. A model that guessed at random among 113 answers would score a loss of 4.73, so any loss well above that is worse than a guess.
# > **Why it matters:** the gap between the two is the signal. Low train loss with high test loss means the model is not learning the task, it is learning the examples.
#
# <a id="concept-memorising-against-generalising"></a>
#
# #### Concept: memorising against generalising
#
# > **What it is:** *memorising* is storing the answer for each example seen, like learning a times table by heart. *Generalising* is learning the rule, so you can answer examples you never saw.
# > **How I use it:** the model sees 3,830 pairs. It could store all 3,830 answers, or it could find the rule for addition on a clock. Only the rule works on the other 8,939 pairs.
# > **Why it matters:** a model that memorises can look perfect on its training data and fail on anything new. Safety checks that only use data close to the training data can miss this.
#
# **What this cell does:** draws the difference, so the two ideas are clear before I use them.

# %% tags=["analyse"]
mg = {"mem": "Memorising:\none stored answer\nper training pair", "gen": "Generalising:\none rule for\nevery pair", "seen": "A pair seen in\ntraining: look up\nthe stored answer", "new": "A new pair: no\nentry, so a guess",
      "rule": "Any pair: apply\nthe rule", "ok1": "Right", "bad": "Wrong, almost\nalways", "ok2": "Right, on new\npairs too"}
fig = concept_map(
    nodes={mg["mem"]: (14, 36), mg["seen"]: (50, 52), mg["new"]: (50, 30), mg["ok1"]: (86, 52), mg["bad"]: (86, 30), mg["gen"]: (14, 8), mg["rule"]: (50, 8), mg["ok2"]: (86, 8)},
    edges=[(mg["mem"], mg["seen"], ""), (mg["mem"], mg["new"], ""), (mg["seen"], mg["ok1"], ""), (mg["new"], mg["bad"], ""), (mg["gen"], mg["rule"], ""), (mg["rule"], mg["ok2"], "")],
    highlight=[mg["gen"]], title="A lookup table fails on new pairs; a rule does not", nb=NB, name="concept_memorise_generalise", box_w=22,
    alt="Diagram in three rows. Memorising, one stored answer per training pair, leads to two outcomes: for a pair seen in training it looks up the stored "
        "answer and is right; for a new pair it has no entry, so it guesses and is wrong almost always. Generalising, one rule for every pair "
        "(highlighted), applies the rule to any pair and is right on new pairs too.")
plt.show()

# %% [markdown]
# *Reading it.* The top two rows are memorising: it is right on pairs it has seen and guesses on new ones. The bottom row is generalising: one rule, right on every pair. In this notebook the model does the first thing first and the second much later.
#
# <a id="concept-phase-change"></a>
#
# #### Concept: phase change
#
# > **What it is:** a sudden shift from one regime to another, like water freezing. Before and after look different, and the change is quick compared with the time spent in either.
# > **How I use it:** test loss sits high for thousands of epochs and then drops fast. I check whether something inside the model was changing before the drop.
# > **Why it matters:** if large models have capabilities that appear suddenly, I would want a way to see them forming. A phase change in a toy model is the place to learn what such a signal looks like.

# %% [markdown]
# ## 4. The paper I am replicating
#
# [Nanda et al. 2023](https://arxiv.org/abs/2301.05217) train a small transformer to add two numbers modulo 113, using 30% of all pairs. They find the model first memorises the training pairs, then much later gets the held-back pairs right. This delayed jump is called *grokking*; it was first reported by [Power et al. 2022](https://arxiv.org/abs/2201.02177). The paper opens the trained model and shows how it adds: it turns each number into positions on circles, adds the turns, and reads off the answer. It then defines two *progress measures* that track this rule forming during training, even while the test score is still flat.
#
# What I kept: the task, the model, the optimiser settings, the checkpoints every 100 epochs, the Fourier analysis, and both progress measures. What I changed, and why:
#
# - **Plain PyTorch, not TransformerLens.** The model is eleven weight tensors. Plain PyTorch gives ordinary checkpoints that notebook 14 can load. TransformerLens is a library built for pretrained models, and I did not need it here.
# - **Three seeds, not five.** Each seed changes both the train and test split and the starting weights.
# - **25,000 epochs,** the public notebook's count. The paper trains 40,000.
# - **Controls the paper only describes:** a run with no weight decay, a run with 60% of the data, and a shuffled-answers run.
#
# <a id="concept-modular-addition-as-a-clock"></a>
#
# #### Concept: modular addition as a clock
#
# > **What it is:** "modulo 113" means: count round a clock with 113 hours, and when you pass the top, start again at 0. So (a + b) modulo 113 is where the hand points after you start at a and move on b hours. On a 12-hour clock, 9 + 5 gives 2, not 14.
# > **How I use it:** every example is two numbers from 0 to 112 and the answer is their sum on the 113-hour clock. 113 is a prime number, which keeps the maths clean.
# > **Why it matters:** the clock picture is the key. The model does not learn a table of sums. It learns to turn numbers into angles on circles and add the angles.
#
# **What this cell does:** draws the two clock faces: the 12-hour example, then the same idea with 113 hours.

# %% tags=["analyse"]
def draw_clocks():
    fig, (a, b) = new_fig("full", ncols=2)
    for ax in (a, b):
        ax.set_aspect("equal"); ax.set_axis_off(); ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45)
        ax.add_patch(Circle((0, 0), 1, fill=False, ec="#8A857B", lw=1.2))
    x, y = clock_points(12)
    for h in range(12):
        a.text(1.17 * x[h], 1.17 * y[h], str(h), ha="center", va="center", fontsize=8)
    a.plot(x, y, "o", color="#8A857B", ms=3)
    for h, col in ((9, SERIES[0]), (2, SERIES[1])):
        a.add_patch(FancyArrowPatch((0, 0), (0.82 * x[h], 0.82 * y[h]), arrowstyle="-|>", mutation_scale=12, color=col, lw=2))
    a.text(0, -1.38, "On 12 hours, 9 + 5 = 2", ha="center", fontsize=8.5, fontweight="bold")
    a.text(-1.4, 1.3, "blue hand: 9   orange hand: 2", fontsize=7.5, color=MUTED)
    x, y = clock_points(113)
    b.plot(x, y, ".", color="#8A857B", ms=2.5)
    for h, col, lab in ((30, SERIES[0], "a = 30"), (45, SERIES[2], "b = 45"), (75, SERIES[1], "a + b = 75")):
        b.add_patch(FancyArrowPatch((0, 0), (0.9 * x[h], 0.9 * y[h]), arrowstyle="-|>", mutation_scale=12, color=col, lw=2))
        b.text(1.22 * x[h], 1.22 * y[h], lab, color=col, fontsize=8, ha="center", va="center", fontweight="bold")
    b.text(0, -1.38, "On 113 hours, 30 + 45 = 75", ha="center", fontsize=8.5, fontweight="bold")
    fig.suptitle("Adding on a clock: start at a, move on b hours", x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


fig = draw_clocks()
save_fig(fig, "concept_clock", "Two clock faces. Left: a 12-hour clock where 9 plus 5 lands on 2, drawn with a blue hand at 9 and an orange hand "
         "at 2. Right: a 113-hour clock of small dots with hands for a equals 30, b equals 45 and their sum 75.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Each example the model sees is a pair of hands. The answer is where the combined turn lands. Keep this picture: the rest of the notebook is about how a network comes to do it.
#
# <a id="concept-weight-decay"></a>
#
# #### Concept: weight decay
#
# > **What it is:** a small pull on every weight towards zero at each step, so weights only stay large if they earn their place by reducing the loss. It is like a tax on size.
# > **How I use it:** the paper uses a strong setting of 1.0 with the AdamW optimiser (a standard way to nudge weights; the "W" is the weight decay). I also run a control with it switched off.
# > **Why it matters:** a stored lookup table needs lots of large weights. A compact rule needs fewer. Weight decay therefore favours the rule, and the paper argues it is why grokking happens.
#
# <a id="concept-fourier-transform"></a>
#
# #### Concept: Fourier transform
#
# > **What it is:** a way to ask "which rhythms are in this signal?" Any list of numbers can be written as a sum of waves that repeat at different speeds. The speed is the *frequency*: frequency 3 means three full waves across the list. The transform says how much of each frequency is present. Think of a chord: the transform tells you which notes are being played.
# > **How I use it:** the model starts with a table of 113 rows, one per number, called the *embedding*. I take the transform down each column. If the table is made of a few waves, only a few frequencies light up.
# > **Why it matters:** this is how the paper found the rule. After grokking, almost all of the embedding sits in a handful of frequencies, and adding numbers on the clock is exactly what those waves do well.
#
# **What this cell does:** builds a signal from two known waves and shows that the transform finds them. This is the idea in the simplest case.

# %% tags=["analyse"]
def draw_fourier_idea():
    t = np.linspace(0, 1, 113, endpoint=False)
    w3, w7 = np.cos(2 * np.pi * 3 * t), 0.6 * np.sin(2 * np.pi * 7 * t)
    fig, axes = new_fig("full", ncols=4)
    for ax, y, name, st in zip(axes[:3], (w3, w7, w3 + w7), ("a wave, frequency 3", "a wave, frequency 7", "their sum"), (0, 1, 3)):
        ax.plot(np.arange(113), y, color=SERIES[st], lw=1.6, marker="")
        ax.set_title(name, fontsize=8.5); ax.set_xlabel("position (0 to 112)"); ax.set_yticks([-1, 0, 1])
    fw = fourier_weights((w3 + w7)[:, None])
    axes[3].bar(np.arange(1, 57), fw, color="#8A857B"); axes[3].set_title("what the transform finds", fontsize=8.5)
    for k in (3, 7):
        axes[3].annotate(f"frequency {k}", (k, fw[k - 1]), xytext=(k + 12, fw[k - 1] * 0.9), fontsize=7.5, arrowprops=dict(arrowstyle="-", color=MUTED))
    axes[3].set_xlabel("frequency"); axes[3].set_ylabel("amount present")
    fig.suptitle("The transform takes a sum of waves apart: two spikes, at 3 and 7", x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


fig = draw_fourier_idea()
save_fig(fig, "concept_fourier", "Four small charts. The first two show a wave with 3 repeats and a smaller wave with 7 repeats across 113 positions. "
         "The third shows their sum, which looks irregular. The fourth, headed what the transform finds, is a bar chart with two tall "
         "bars at frequency 3 and frequency 7 and nothing elsewhere.", NB)
plt.show()

# %% [markdown]
# *Reading it.* The sum in the third panel looks messy. The last panel shows it is only two waves. The model's embedding is a table whose columns turn out to be sums like this.
#
# <a id="concept-progress-measure"></a>
#
# #### Concept: progress measure
#
# > **What it is:** a number I can compute at every checkpoint that tracks how far the model has got towards its final method, even when the test score has not moved.
# > **How I use it:** the paper's two are *restricted loss* (how well the model does on test pairs if I keep only the key-frequency part of its answer) and *excluded loss* (how well it does on training pairs if I remove that part). I define both properly in section 11, once I have found the key frequencies.
# > **Why it matters:** a plain score can hide progress. A progress measure built from knowing the mechanism can show it, which is the argument for studying internals.
#
# **What this cell does:** sketches the model, so the parts I measure later have names. The sizes are the paper's. It draws the model sketch, using two small helpers, one for a box and one for an arrow, from `studies/figs15.py`.

# %% tags=["analyse"]
def draw_architecture():
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 60)
    for x, t in ((4, "token a\n(0 to 112)"), (22, "token b\n(0 to 112)"), (40, "token =\n(read here)")):
        box(ax, x, 3, 14, 9, t)
    box(ax, 4, 18, 50, 8, "Embedding: a table, 113 rows by 128 numbers, plus a position code", fc=ACCENT, fg="white", fs=7)
    box(ax, 4, 31, 50, 8, "Attention: 4 heads let the = token look at a and b")
    box(ax, 4, 44, 50, 8, "MLP: 512 neurons, then a ReLU (negatives become 0)")
    for x in (11, 29, 47):
        arrow(ax, (x, 12.6), (x, 17.4))
    for y0, y1 in ((26.6, 30.4), (39.6, 43.4)):
        arrow(ax, (29, y0), (29, y1))
    box(ax, 62, 44, 34, 8, "Unembedding: 128 numbers\nto 113 scores", fs=7)
    arrow(ax, (54.8, 48), (61.4, 48))
    box(ax, 62, 31, 34, 8, "Logits: one score for\neach answer 0 to 112", fs=7)
    arrow(ax, (79, 43.4), (79, 39.6))
    for y, n, t in ((22, "1", "Embedding: which rhythms does it hold? (section 11)"),
                    (35, "2", "Attention: which tokens does = look at? (section 11)"),
                    (48, "3", "MLP: restricted and excluded loss (section 11)")):
        ax.add_patch(Circle((1.5, y), 1.7, fc=SERIES[1], ec="none"))
        ax.text(1.5, y, n, ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
    for y, t in ((24, "1  Embedding: which rhythms does it hold?\n    (section 11)"), (19, "2  Attention: which tokens does = look at?\n    (section 11)"),
                 (14, "3  MLP: restricted and excluded loss\n    (section 11)")):
        ax.text(62, y, t, va="center", fontsize=6.8, linespacing=1.25)
    ax.text(4, 57, "The model, with the three places I look marked", fontsize=9, fontweight="bold", va="center")
    ax.text(62, 57, "One layer. The answer is read at the = token.", fontsize=7, color=MUTED, va="center")
    return fig


fig = draw_architecture()
save_fig(fig, "architecture", "Sketch of the one-layer transformer. Three input tokens, a, b and equals, feed an embedding table, then four attention "
         "heads, then an MLP of 512 neurons, then an unembedding to 113 scores. Three numbered orange marks say where I look: 1 the "
         "embedding, 2 the attention, 3 the MLP.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Numbers go in at the bottom as tokens. Each token becomes a row of 128 numbers from the embedding table. Attention mixes the rows. The MLP does the arithmetic. The unembedding turns the result into one score per possible answer, and the biggest score is the model's answer. All 226,688 weights live in these boxes.
#
# ## 5. Question, predictions, controls
#
# **The question as a number.** For each of three seeds: how many epochs pass between the model getting its training pairs right (train accuracy at least 99%) and getting the held-back pairs right (test accuracy at least 95%, and staying there)? I call that the *gap*. Grokking means a gap of at least 2,000 epochs.
#
# **Predictions, written before any real run.** They are in [`prereg/2026-12-04-replication-15.md`](../prereg/2026-12-04-replication-15.md), committed on its own in `cd580fe` in my private history (see `prereg/README.md`), before any real run. I know the paper's results, so these are expectations from the paper, not blind guesses. Here they are as written:
#
# 1. **Grokking in all 3 seeds.** The model memorises within 3,000 epochs, the gap is at least 2,000 epochs, and test accuracy reaches 95% between epoch 5,000 and 25,000. Test loss stays above 3 until after memorising.
# 2. **A handful of frequencies.** Each seed has 3 to 6 key frequencies. At the end they hold at least 80% of the embedding's weight; at the moment of memorising, under 50%. Different seeds do not all pick the same set.
# 3. **Excluded loss rises before test loss falls.** Excluded loss at the start of grokking is at least twice its lowest value.
# 4. **Restricted loss falls before test loss does.** In every seed it reaches half its memorising-time value before test accuracy reaches 20%.
# 5. **Weights shrink.** The sum of squared weights is lower when the model has grokked than when it memorised.
# 6. **The clock-hands rule matches.** The correlation between the model's scores and the rule's scores is at least 0.7 (exploratory).
# 7. **No weight decay (control):** test accuracy is below 50% at 25,000 epochs, and the final key share is below 0.5.
# 8. **60% of the data (control):** the gap is under half of the 30% run's gap, and test accuracy is 95% by epoch 10,000.
# 9. **Shuffled answers (control):** test accuracy never exceeds 5% (chance is 0.9%) and the final key share is below 0.5. Memorising all the random answers is expected but uncertain.
#
# **What each control rules out.**
#
# - *No weight decay* rules out "grokking just happens with enough training". If it still appears, weight decay is not the cause.
# - *60% of the data* tests the paper's claim that more data closes the gap. It rules out "the gap is a fixed delay".
# - *Shuffled answers* rules out "the model finds the rule just by training long enough on any data". With random answers there is no rule to find, so it should memorise and never generalise.
# - *Three seeds* rule out "one lucky run". With three, I can say "all three", not "usually".
#
# **Sample size, plainly.** Three runs cannot give a rate with an interval. I report each seed on its own. The controls are one run each: they show whether something *can* happen, not how often. Test accuracy gets a 95% Wilson interval over the 8,939 test pairs.
#
# ## 6. Setup
#
# **What this cell does:** sets the run names, and switches off anything that could train or call a paid service. The small helpers that load saved files and print their fingerprints, and the constants the charts share, are in `studies/figs15.py`, which the notebook imports in section 2. *LIVE* is the switch that would allow paid steps; here there are none. *Collect* cells would train and write files; here they only load them. *Analyse* cells make tables and charts, and read saved data only.

# %% tags=["collect"]
BUILD_CACHE = os.environ.get("BUILD_CACHE") == "1"  # a missing file stops the notebook unless this is set, so nothing trains by accident
LIVE = os.environ.get("LIVE") == "1"
assert not LIVE, "This notebook only reads saved results. Training is in scripts/train_15.py."
# DATA, P, N_PAIRS, CHANCE_LOSS, the pre-registered thresholds, RUN_LABEL and RUN_STYLE come from studies/figs15.py
PLUMB = DATA / "plumbing"
RUN_NAMES = ["s0", "s1", "s2", "nowd", "frac60", "shuffled"]
SEEDS = ["s0", "s1", "s2"]  # (data seed, start seed): s0 = (598, 999), s1 = (1598, 1999), s2 = (2598, 2999); named in scripts/train_15.py
print("LIVE = False: nothing in this notebook trains a model or calls a paid service.")

# %% [markdown]
# ## 7. Data
#
# **The data is every possible pair.** There are 113 × 113 = 12,769 pairs of numbers, each with one right answer. I split them at random into 3,830 to train on and 8,939 to test on. Nothing else is needed: no files, no text.
#
# **What this cell does:** shows three training examples, in the form the model sees them, as text boxes.

# %% tags=["analyse"]
examples = [(30, 45), (100, 90), (7, 7)]
turns = []
for a, b in examples:
    turns += [("The model sees", f"{a}   {b}   ="), ("The right answer", f"{(a + b) % P}   ({a} + {b} = {a + b}, and {a + b} on a 113-hour clock is {(a + b) % P})")]
display(Markdown(show_transcript(turns)))

# %% [markdown]
# **What this cell does:** builds a small file saying which pairs are in the training set for the 30% and 60% runs, so that the chart below does not need PyTorch. It is a *collect* cell: it writes `data/15/split_masks.npz` only if that file is missing and `BUILD_CACHE=1`.

# %% tags=["collect"]
SPLIT = DATA / "split_masks.npz"
if not SPLIT.exists():
    assert BUILD_CACHE, f"{SPLIT.name} is missing. Run with BUILD_CACHE=1 to build it (needs PyTorch)."
    from studies.grokking_15 import RunConfig, make_data
    masks = {}
    for name, frac in (("frac30", 0.3), ("frac60", 0.6)):
        x, y, yt, tr, te = make_data(RunConfig(name, frac_train=frac))
        m = np.zeros(N_PAIRS, bool)
        m[tr.numpy()] = True
        masks[name] = m.reshape(P, P)
    np.savez_compressed(SPLIT, **masks)
masks = dict(np.load(SPLIT))
print(f"loaded {SPLIT.name} (sha256 {file_hash(SPLIT)}): training pairs {int(masks['frac30'].sum()):,} of 30% run, {int(masks['frac60'].sum()):,} of 60% run")
assert masks["frac30"].sum() == int(N_PAIRS * 0.3) and masks["frac60"].sum() == int(N_PAIRS * 0.6) and not (masks["frac30"] & ~masks["frac60"]).any()

# %% [markdown]
# **What this cell does:** draws the whole addition table. Each square is one pair: its position is (a, b) and its colour is the right answer. Squares with a dark dot are training pairs. The colours repeat in diagonal stripes, because the answer only depends on a + b. That repeat is the clock.

# %% tags=["analyse"]
def draw_data_table():
    fig, (a, b) = new_fig("full", ncols=2)
    table = (np.arange(P)[:, None] + np.arange(P)[None, :]) % P
    for ax, key, title in ((a, "frac30", "30% of pairs to train on (dots)"), (b, "frac60", "60% of pairs (the control)")):
        ax.imshow(table, cmap="twilight", origin="lower", aspect="equal", interpolation="nearest")
        ii, jj = np.nonzero(masks[key])
        sel = np.arange(0, len(ii), 3 if key == "frac30" else 6)
        ax.scatter(jj[sel], ii[sel], s=0.5, c="black", alpha=0.6, linewidths=0)
        ax.set_title(title, fontsize=8.5); ax.set_xlabel("b"); ax.set_ylabel("a"); ax.grid(False)
    a.annotate("stripes: same answer\nalong each diagonal", xy=(85, 28), xytext=(66, 4), fontsize=7, color="white", fontweight="bold",
               arrowprops=dict(arrowstyle="->", color="white"))
    fig.suptitle("The task: every square is one pair; colour is the answer (a + b) mod 113, dots are training pairs", x=0.01, ha="left", fontweight="bold", fontsize=9.5)
    return fig


fig = draw_data_table()
save_fig(fig, "data_table", "Two square colour maps of the 113 by 113 addition table, with the answer shown as a repeating cyclic colour that forms "
         "diagonal stripes. Black dots mark the training pairs: 30% of squares on the left, 60% on the right.", NB)
plt.show()

# %% [markdown]
# *Reading it.* The left panel is what the model learns from: about three in ten squares. It is asked about the other seven in ten. The right panel is the control that gives it six in ten.

# %% [markdown]
# ## 8. Does the pipeline work?
#
# Before any real run, I test the whole pipeline on something tiny, and I test the Fourier code on an embedding I built by hand, where I know the answer. Two checks matter. The code must find the frequencies I planted. And it must report nothing when I plant nothing. This section is for checking my work. If you only want the results, skip to section 9.
#
# **What this cell does:** builds an embedding from waves at two known frequencies (14 and 35), adds a little noise, and asks the Fourier code which frequencies are key. Then it does the same for pure noise, where it should say "none". The plumbing figures are stamped so they cannot be mistaken for results.

# %% tags=["analyse"]
STAMP = "PLUMBING TEST, NOT A RESULT"


def planted_embedding(freqs, p=113, d=32, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    x = np.arange(p)
    w = sum(np.outer(np.cos(2 * np.pi * k * x / p), rng.normal(size=d)) + np.outer(np.sin(2 * np.pi * k * x / p), rng.normal(size=d)) for k in freqs)
    return w + noise * rng.normal(size=(p, d))


planted = fourier_weights(planted_embedding([14, 35]))
noise_only = fourier_weights(np.random.default_rng(1).normal(size=(113, 32)))
found_planted, found_noise = key_frequencies(planted), key_frequencies(noise_only)
fig, (a, b) = new_fig("full", ncols=2, sharey=True)
for ax, fw, found, title in ((a, planted, found_planted, "waves planted at 14 and 35"), (b, noise_only, found_noise, "pure noise, nothing planted")):
    ax.bar(np.arange(1, 57), fw, color=["#0F5E5A" if k in found else "#B9B4A8" for k in range(1, 57)], hatch=None)
    ax.set_title(f"{title}: found {found if found else 'none'}", fontsize=8.5); ax.set_xlabel("frequency")
a.set_ylabel("Fourier weight")
fig.suptitle("The Fourier code finds the two planted frequencies, and finds nothing in noise", x=0.01, ha="left", fontweight="bold", fontsize=10)
save_fig(fig, "plumbing_planted", "Two bar charts of Fourier weight against frequency. Left: an embedding built from waves at 14 and 35 shows two tall "
         "teal bars at those frequencies. Right: pure noise gives low even bars and no teal bar.", NB, stamp=STAMP)
plt.show()
assert found_planted == [14, 35] and found_noise == []
print(f"planted [14, 35] -> found {found_planted}; noise only -> found {found_noise}. The plumbing check passes.")

# %% [markdown]
# *Reading it.* Teal bars are the frequencies the code calls key. Left, it finds exactly 14 and 35. Right, it finds none, so it does not invent structure. The same check is in `tests/test_grokking_15.py`, for modulus 113 and for modulus 17.
#
# The notebook's charts are defined once, in `studies/figs15.py`, and the plumbing run below draws every one of them on a tiny run (modulus 17, 300 epochs). The real charts later use the same functions, so a chart that works here works there. The functions are:
#
# - **Key moments.** A helper finds the key moments in a run, using the definitions I fixed in the pre-registration: when it memorised, when it generalised, and the start and end of the three phases.
# - **CH1,** the main chart: train and test loss on a log-epoch axis, with the three phases shaded and the gap marked.
# - **AN2 and AN3,** the embedding picture. Left: the embedding table itself, 113 numbers across by 128 dimensions down. Right: the same table after the Fourier transform, one row per wave, with the key frequencies boxed.
# - **BA1,** the Fourier weights before and after, side by side with the same axes. A bar is how much of the embedding sits at that frequency.
# - **CH2,** the two progress measures drawn with test loss. *Restricted loss* is measured on test pairs, keeping only the key-frequency part of the model's answer. *Excluded loss* is measured on training pairs, with that part removed.
# - **BA2,** the attention picture. Attention is how much each of the model's four *heads* (separate small attention units) looks at each input token, when it computes the answer at the `=` token. A number near 1 means that head looks almost only there. The strongest token for each head is boxed (both, when they tie).
# - **Frequency by epoch,** a picture of when each frequency appears. Each column is a checkpoint, each row a frequency, and brightness is that frequency's weight in the embedding. The frequencies the model ends up using are marked on the right.
# - **WF2,** the algorithm drawing: the clock-hands rule, drawn from the formula, with the trained model's own scores laid over it. For each key frequency, the model turns *a* into a hand, turns *b* into a hand, adds the two turns, then scores every possible answer by how closely it lines up with the sum.
# - **CH3 to CH6,** the charts that compare runs. CH3 overlays the three seeds. The next three compare a control with the main run: one function draws the comparison with a control (CH4 and CH5), and one draws the chart for the shuffled-answer run (CH6).

# %% [markdown]
# **What this cell does:** runs the plumbing test. It loads the tiny run (modulus 17, 300 epochs, one seed, saved earlier by `scripts/train_15.py --plumbing`), draws every chart above from it with a "plumbing test" stamp, and times the whole thing. The charts are saved as `figures/15/plumbing_*.png`. A contact sheet below shows them small. They show nothing about grokking: 300 epochs is far too short, and the tiny clock has too few pairs.

# %% tags=["analyse"]
import time

t0 = time.time()
PR = load_run("plumbing", PLUMB)
assert PR["meta"]["config"]["p"] == 17 and PR["meta"]["config"]["epochs"] == 300, "not the plumbing run"
emb_p = PR["emb"]
vmax = float(np.abs(emb_p["W_E_after"]).max())
toy = {
    "loss": plot_loss(PR, "Plumbing: train and test loss"),
    "embedding_before": plot_embedding(PR, "before", vmax, "Plumbing: embedding before", "toy"),
    "embedding_after": plot_embedding(PR, "after", vmax, "Plumbing: embedding after", "toy"),
    "fourier_ba": plot_fourier_before_after(PR, "Plumbing: Fourier weights before and after"),
    "progress": plot_progress(PR, "Plumbing: progress measures"),
    "attention": plot_attention(PR, "Plumbing: attention before and after"),
    "fw_by_epoch": plot_fw_by_epoch(PR, "Plumbing: frequency weight by epoch"),
    "seeds": plot_seeds({"s0": PR, "s1": PR, "s2": PR}, "Plumbing: seeds overlay (the same run three times)"),
    "weight_decay": plot_two_runs(PR, PR, "nowd", "weights", "Plumbing: two-run comparison"),
    "shuffled": plot_shuffled(PR, "Plumbing: shuffled-answer layout"),
}
for name, f in toy.items():
    save_fig(f, f"plumbing_{name}", f"Plumbing test chart '{name}' drawn from a tiny 300-epoch run at modulus 17. It checks that the chart code runs; it shows no result.", NB, stamp=STAMP)
    plt.close(f)
print(f"drew {len(toy)} charts from the plumbing run in {time.time() - t0:.1f} seconds (limit: 60)")
assert time.time() - t0 < 60

# %% tags=["analyse"]
import matplotlib.image as mpimg

fig, axes = new_fig("full", nrows=2, ncols=5)
for ax, name in zip(axes.ravel(), toy):
    ax.imshow(mpimg.imread(ROOT / f"figures/15/plumbing_{name}.png")); ax.set_axis_off(); ax.set_title(name, fontsize=6.5)
fig.suptitle("All ten chart types draw from the tiny plumbing run (not a result)", x=0.01, ha="left", fontweight="bold", fontsize=10)
save_fig(fig, "plumbing_contact_sheet", "A grid of ten small thumbnails, the charts drawn from the tiny plumbing run: loss, embedding before and after, Fourier "
         "weights before and after, progress measures, attention, frequency by epoch, seeds, a two-run comparison and a shuffled-answer layout.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The pipeline runs end to end and every chart type draws. A clock this small and a run this short show no grokking, as expected, so these pictures say nothing about the finding. The checks that matter are the planted-frequency test above and the tests in `tests/test_grokking_15.py`.
#
# ## 9. The real run
#
# **How the runs were made.** `scripts/train_15.py` trained each run once, on the Apple GPU of my Mac (4 to 11 minutes per run, on a busy machine, 0 USD). It saved four small files per run in `data/15/`: the loss every 10 epochs, one row of measurements per checkpoint, two embedding matrices with the attention, and the settings. The checkpoints themselves, every 100 epochs, are in `runs/15/checkpoints/` and are not in git. They are about 220 MB per run, so they would live in R2 (my cloud file store), and I have not uploaded them. Notebook 14 will read them from that path.
#
# **What went wrong first.** My first attempt at the main run, seed s0, trained fine but its train loss showed violent spikes late in training, and it understood the new pairs only at epoch 22,330. I think the cause was in my code, not the model. The Apple GPU has no 64-bit numbers, and in 32 bits the usual gradient of the loss is rounded to noise once the loss is below about one in a million (`tests/test_grokking_15.py` shows the size of that error). The public notebook computes the loss in 64 bits for this reason. I replaced the gradient with an exact 32-bit version (the right answer's entry is minus the sum of the other probabilities, which is the same number without the rounding), checked it against the 64-bit gradient, and re-ran every run from scratch. The spikes in seed s0 disappeared, though one brief spike remains in seed s1 (section 11), so I have not shown that this was the only cause. I had seen that first s0 result before I changed the code, and I changed it for the numerical reason, not for the outcome. The first runs are discarded and not used anywhere here.
#
# **What this cell does:** loads the six runs from the saved files, and prints how many rows were loaded and a short fingerprint of each progress table. It trains nothing.

# %% tags=["collect"]
runs = {n: load_run(n) for n in RUN_NAMES}
for n, R in runs.items():
    assert R["prog"].epoch.iloc[-1] == R["meta"]["epochs_trained"] and R["curves"].epoch.iloc[-1] >= R["meta"]["epochs_trained"] - 10, n
print(f"loaded {len(runs)} runs, {sum(len(R['prog']) for R in runs.values())} checkpoint rows in total")

# %% [markdown]
# **What this cell does:** checks that the settings saved with each run are the paper's and the public notebook's, so I am not trusting my own description. It prints the saved configuration next to the source of each value.

# %% tags=["analyse"]
cfg = runs["s0"]["meta"]["config"]
sources = {"p": ("113", "paper section 3"), "frac_train": ("0.3", "paper section 3"), "lr": ("0.001", "paper section 3"),
           "weight_decay": ("1.0", "paper section 3"), "betas": ("[0.9, 0.98]", "public notebook"), "epochs": ("25000", "public notebook (paper: 40,000)"),
           "checkpoint_every": ("100", "public notebook"), "d_model": ("128", "paper section 3"), "n_heads": ("4", "paper section 3"),
           "d_head": ("32", "paper section 3"), "d_mlp": ("512", "paper section 3")}
rows = [f"| `{k}` | {cfg[k]} | {want} | {src} |" for k, (want, src) in sources.items()]
bad = [k for k, (want, _) in sources.items() if json.loads(want) != cfg[k]]
display(Markdown("| setting | my run (s0) | paper or notebook | source |\n|---|---|---|---|\n" + "\n".join(rows)))
fig = table_figure(["setting", "my run (s0)", "paper or notebook", "source"], [[k, str(cfg[k]), want, src] for k, (want, src) in sources.items()],
                   "Every saved setting of run s0 next to the value in the paper or the public notebook", [0.2, 0.2, 0.2, 0.4], [24, 24, 24, 48])
save_fig(fig, "settings_check", "Table drawn as a picture, with four columns: setting, my run (s0), paper or notebook, and source. It lists p, frac_train, lr, weight_decay, betas, epochs, "
         "checkpoint_every, d_model, n_heads, d_head and d_mlp. The value in my run is the same as the paper or public notebook value in every row.", NB)
plt.show()
assert not bad, f"settings differ from the sources: {bad}"
print("every setting of run s0 matches its source")

# %% [markdown]
# *Reading it.* The paper gives the model and the optimiser. The public notebook gives the epoch count and the optimiser's second setting. I changed none of them for the main runs. The controls change one thing each: weight decay, the share of data, or the answers.
#
# ## 10. Checking the measurements
#
# Two checks, before I trust any chart. First, my training loop computes the loss on the GPU as it trains, and a second, separate piece of code recomputes it from the saved weights on the CPU. They should agree. Second, the paper's story says the model ends up applying the clock-hands rule, so the rule's scores should line up with the model's.
#
# **What this cell does:** compares the two independent loss computations at every checkpoint of every run except the last (epoch 25,000, which has no row in the training curve), and prints the largest difference.

# %% tags=["analyse"]
worst = {}
for n, R in runs.items():
    m = R["curves"].merge(R["prog"], on="epoch", suffixes=("_curve", "_ckpt"))
    rel = (m.test_loss_curve - m.test_loss_ckpt).abs() / (m.test_loss_ckpt.abs() + 1e-3)
    acc = (m.train_acc_curve - m.train_acc_ckpt).abs().max()
    worst[n] = (len(m), rel.max(), acc)
    assert rel.max() < 0.05 and acc < 0.02, (n, rel.max(), acc)
display(Markdown("| run | checkpoints compared | largest relative difference in test loss | largest difference in train accuracy |\n|---|---|---|---|\n" +
                 "\n".join(f"| {RUN_LABEL[n]} | {k} | {r:.1e} | {a:.1e} |" for n, (k, r, a) in worst.items())))
fig = table_figure(["run", "checkpoints compared", "largest relative difference in test loss", "largest difference in train accuracy"],
                   [[RUN_LABEL[n], str(k), f"{r:.1e}", f"{a:.1e}"] for n, (k, r, a) in worst.items()],
                   "GPU loss against CPU recomputation, at all but the final checkpoint of every run", [0.22, 0.2, 0.31, 0.27], [26, 22, 36, 30])
save_fig(fig, "cpu_check", "Table drawn as a picture, with one row for each of the six runs and four columns: run, checkpoints compared, largest relative difference in test loss, "
         "and largest difference in train accuracy. The differences are small in every row.", NB)
plt.show()

# %% [markdown]
# *Reading it.* The two computations agree to within a small fraction at every checkpoint compared, so the table I chart is the model I trained. The small gaps come from the GPU and the CPU rounding in slightly different ways.
#
# ## 11. Results
#
# **What this cell does:** prints the fingerprint of each saved table again (they should match section 9), then builds the table of key moments for every run, using the definitions I fixed before the runs. The *gap* is the number of epochs between memorising (train accuracy at least 99%) and understanding (test accuracy at least 95%, and staying there). The 95% interval on final test accuracy is a Wilson interval over the test pairs.

# %% tags=["analyse"]
print({n: file_hash(DATA / f"{n}_progress.csv.gz") for n in RUN_NAMES})


def run_summary(n: str) -> dict:
    R = runs[n]
    ev, g, meta = find_events(R), R["prog"], R["meta"]
    n_test = N_PAIRS - int(N_PAIRS * meta["config"]["frac_train"])
    lo, hi = wilson_interval(round(meta["final"]["test_acc"] * n_test), n_test)
    before = g[g.epoch == meta["before_epoch"]].iloc[0]
    return {"run": n, **ev, "keys": meta["key_freqs"], "fallback": meta["key_freqs_are_fallback_top5"], "test_acc": meta["final"]["test_acc"],
            "ci": (lo, hi), "share_before": before.key_share, "share_after": g.key_share.iloc[-1], "sqw_before": before.sq_weights,
            "corr": meta["ideal_logit_correlation"]}


summ = {n: run_summary(n) for n in RUN_NAMES}
rows = []
for n, s in summ.items():
    keys = ", ".join(map(str, s["keys"])) + (" (top five, no sparse set)" if s["fallback"] else "")
    rows.append(f"| {RUN_LABEL[n]} | {fmt_epoch(s['t_mem'])} | {fmt_epoch(s['t95'])} | {fmt_epoch(s['gap'])} | {s['test_acc']:.1%} ({s['ci'][0]:.1%} to {s['ci'][1]:.1%}) | {keys} | {s['share_after']:.0%} |")
display(Markdown("| run | memorised at epoch | understood at epoch | gap (epochs) | final test accuracy (95% interval) | key frequencies | share of embedding in them |\n|---|---|---|---|---|---|---|\n" + "\n".join(rows)))

# %% [markdown]
# *Reading it.* "Never" means the test accuracy did not reach 95% and stay there. Seeds s0 to s2 are the main runs. The last three rows are controls, one run each, and I discuss them in section 12.
#
# **What this cell does:** draws CH1, the main chart: train and test loss for seed s0 on a log-epoch axis, with the three phases shaded. A log axis gives the early epochs room, so the first few hundred are not squashed against the left edge.

# %% tags=["analyse"]
s = summ["s0"]
fig = plot_loss(runs["s0"], f"Seed s0 had 99% of the training pairs right by epoch {fmt_epoch(s['t_mem'])}, and 95% of the new pairs only by epoch {fmt_epoch(s['t95'])}")
save_fig(fig, "loss_curves", "Line chart on log axes of train loss and test loss against epoch for seed s0. Train loss falls to near zero within a few hundred "
         f"epochs. Test loss stays high, above the random-guess level, until about epoch {fmt_epoch(s['B'])}, then falls to near zero by epoch {fmt_epoch(s['t95'])}. "
         "Three shaded bands mark memorising, circuit forming and cleanup.", NB, key=True)
plt.show()

# %% [markdown]
# *Reading it.* Blue is the loss on the training pairs, orange on the held-back pairs. Blue drops almost at once: the model memorises. Orange stays above the random-guess line (dotted) for thousands of epochs, then drops. The shaded bands are the paper's three phases, found here from the saved tables. They are *memorising* (until the excluded loss is lowest), *circuit forming* (until test accuracy reaches 20%) and *cleanup* (until it reaches 95%). The next charts open the model up and show what changes inside during the long flat stretch.
#
# **What this cell does:** draws AN2 and AN3. These are the embedding table of seed s0, first just after the model memorised the training pairs, then at the end. Both use the same colour scale, so pale means small. Left in each: the table. Right: the same table after the Fourier transform, with the key frequencies boxed. The key frequencies are the ones the final model uses. I box them in both so you can see whether they were already there.

# %% tags=["analyse"]
R0 = runs["s0"]
ev0 = summ["s0"]
ks = [int(k) for k in R0["emb"]["key_freqs"]]
top_k = max(ks, key=lambda k: R0["prog"].iloc[-1][f"fw_{k}"])
vmax = float(np.abs(R0["emb"]["W_E_after"]).max())
fig = plot_embedding(R0, "before", vmax, f"Just memorised (epoch {int(R0['emb']['epoch_before']):,}): the embedding looks like noise, and the key frequencies do not stand out yet",
                     "no pattern\nvisible by eye")
save_fig(fig, "an2_embedding_before", "Two heatmaps of seed s0's embedding at the moment it memorised, on a blue-white-orange colour scale. Left: the table of 113 tokens by 128 "
         "dimensions, looking like noise. Right: the same table after the Fourier transform, with no narrow stripe standing out, and the final key frequencies boxed in black.", NB)
plt.show()

# %% tags=["analyse"]
fig = plot_embedding(R0, "after", vmax, f"At the end (epoch {int(R0['emb']['epoch_after']):,}): still noise to the eye; after the transform only the boxed frequencies remain",
                     f"still no pattern by\neye: the waves repeat\ntoo fast to see")
save_fig(fig, "an3_embedding_after", "Two heatmaps of seed s0's embedding at the end of training, same colour scale as the previous figure. Left: the table still looks like "
         "noise. Right: after the Fourier transform only a few narrow vertical stripes, the boxed key frequencies, are strongly coloured.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Seen directly, the table looks like noise both times: the waves repeat too fast for the eye. The transform makes them visible. At the end, after the transform, the picture is mostly blank except for a few narrow stripes. Each stripe is one frequency: a sine column and a cosine column side by side. Before, the same stripes are not there yet.

# %% [markdown]
# **What this cell does:** draws BA1: the same information as a bar chart, before and after, side by side with the same axes. It also prints the share of the embedding's squared weight that sits in the key frequencies.

# %% tags=["analyse"]
sb, sa = summ["s0"]["share_before"], summ["s0"]["share_after"]
fig = plot_fourier_before_after(R0, f"Seed s0: the key frequencies hold {sb:.0%} of the embedding just after memorising and {sa:.0%} at the end")
save_fig(fig, "ba1_fourier_weights", f"Two bar charts of the embedding's Fourier weight against frequency 1 to 56, same axes. Before, just after memorising, the bars are "
         f"low and similar and the key frequencies hold {sb:.0%} of the weight. After, at the end of training, a few teal bars with diagonal hatching at the key frequencies "
         f"{', '.join(map(str, ks))} are far taller than the rest and hold {sa:.0%}.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Teal hatched bars are the key frequencies. The model was not handed these frequencies. It found them while training, and a different seed finds different ones (see the table in section 11 and the seeds chart below).
#
# **What this cell does:** draws a picture of *when* each frequency appears. Brightness is the weight of that frequency in the embedding, at each checkpoint. If the key frequencies grew slowly over the flat stretch of test loss, I will see them brighten before the end.

# %% tags=["analyse"]
ksh = R0["prog"].set_index("epoch").key_share
e50, e90 = int(ksh[ksh >= 0.5].index[0]), int(ksh[ksh >= 0.9].index[0])
fig = plot_fw_by_epoch(R0, f"The key frequencies hold half of the embedding's weight by epoch {e50:,} and 90% by epoch {e90:,}, as the others fade")
save_fig(fig, "fw_by_epoch", "Heatmap of the embedding's Fourier weight, with checkpoints from epoch 0 to 25,000 on the horizontal axis and frequencies 1 to 56 "
         f"on the vertical axis. Every frequency starts with a similar weight. Most rows fade to dark between about epoch {e50:,} and {e90:,}; the rows at the key frequencies stay bright.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Every frequency starts with a similar weight, because the embedding starts as random numbers. During the long flat stretch of the test loss the picture changes slowly, and then most frequencies fade quickly, while the key ones stay. This fits the paper's *cleanup* phase. The paper's explanation is that weight decay removes what the model no longer needs once the rule works. I did not test that explanation here. The key frequencies are already slightly larger than most others at the moment of memorising (see finding 7 in section 13), which is the first hint of which rhythms will survive.

# %% [markdown]
# **What this cell does:** draws CH2. Here I define the two progress measures properly. Take the model's answer scores. Split them into the part that comes from the key frequencies and the rest. *Restricted loss* keeps only the key-frequency part (plus a constant) and scores it on the test pairs. *Excluded loss* removes the key-frequency part and scores what is left on the training pairs. If the model is following the clock-hands rule, restricted loss should fall as the rule forms. And if the model was memorising before, excluded loss should rise as the model moves its work from the memorised table to the rule.

# %% tags=["analyse"]
g0 = R0["prog"]
excl_min, excl_at_b = g0.excluded_loss.min(), g0.excluded_loss[g0.epoch <= ev0["B"]].iloc[-1]
fig = plot_progress(R0, "Seed s0: restricted loss falls and excluded loss rises long before the test loss falls")
save_fig(fig, "ch2_progress_measures", "Line chart on log axes of four losses for seed s0 against epoch: train loss, test loss, restricted loss and excluded loss. Train loss "
         "falls first. Excluded loss rises sharply after its low point at about epoch 1,400. Restricted loss and test loss both start high and fall later, "
         "restricted loss before test loss. Shaded bands mark the three phases.", NB)
plt.show()

# %% [markdown]
# *Reading it.* All four lines start near the random guess. Train loss (solid blue) drops first. Excluded loss (dotted pink, on the training pairs) drops with it, then climbs back up from its lowest point at the start of the shaded green band. Restricted loss (dotted green, on the test pairs) comes down earlier than the test loss (dashed orange). So there is progress that the test loss hides.

# %% [markdown]
# **What this cell does:** draws WF2, the algorithm the model has learned, as clock hands. Each of the two key frequencies with the largest final Fourier weight gets a clock. For seed s0 these are 19 and 41, the two tallest bars in the right-hand panel of BA1. Frequency 16 is a key frequency too, but its bar is much shorter. For the example 30 + 45: turn a hand to the angle that 30 gives at this frequency, then one for 45, then add the two turns. The right panel scores every possible answer by adding cosines at the key frequencies. The answer whose angle lines up with the summed hand scores highest. The orange line is the trained model's own scores for the same input, rescaled to fit.

# %% tags=["analyse"]
fig = plot_clock_hands(R0, example=0)
save_fig(fig, "wf2_clock_hands", "Algorithm diagram. Two rows of three clock faces, one row per key frequency of seed s0. Each row shows a hand for a equals 30, a hand "
         "for b equals 45, then both turns added to give a hand for the sum. On the right, a line chart scores every answer 0 to 112: the rule's score, from adding "
         "cosines at all four key frequencies, peaks at the correct answer 75, and the trained model's rescaled scores follow the same peak.", NB)
plt.show()
ex = R0["emb"]["examples"][0]
print(f"correlation between the rule's scores and the model's scores over all 12,769 inputs: {R0['meta']['ideal_logit_correlation']:.3f}")

# %% [markdown]
# *Reading it.* The clock faces are drawn from the formula, not from the model. They show the idea: adding two numbers on a clock is adding two turns, and each key frequency is a clock that turns at its own speed. Using several clocks at once removes the ambiguity that one clock leaves: the answer is where *all* of them line up. The right panel is the evidence that the trained model does this: its scores peak at the same answer as the rule's, for this input and, by the correlation printed above, across all of them.
#
# **What this cell does:** draws BA2, the attention before and after. Attention decides which tokens the `=` position reads from. In the paper's analysis, the heads end up sharing their attention between a and b, because the sum needs both.

# %% tags=["analyse"]
att_b, att_a = R0["emb"]["attn_before"], R0["emb"]["attn_after"]
fig = plot_attention(R0, f"Seed s0: where the = token looks, just after memorising (epoch {int(R0['emb']['epoch_before']):,}) and at the end")
save_fig(fig, "ba2_attention", "Two small heatmaps for seed s0 with four rows for the four attention heads and three columns for the tokens a, b and equals. Each cell holds "
         "the average attention weight, with the strongest cell per head boxed in orange. The left panel is just after memorising and the right is at the end of training.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Each row sums to 1. A boxed cell is where that head puts most of its attention on average. I compare the two panels with my eyes only. I did not test how the pattern changes over training, so I only note that it differs.

# %% [markdown]
# **What this cell does:** draws CH3, the three seeds on the same axes, train loss on the left and test loss on the right. Each seed changes the train and test split and the starting weights. If grokking is real and not one lucky run, all three should show a quick drop on the left and a late drop on the right.

# %% tags=["analyse"]
seed_runs = {n: runs[n] for n in SEEDS}
t95s = {n: summ[n]["t95"] for n in SEEDS}
fig = plot_seeds(seed_runs, "All three seeds memorise within a few hundred epochs; test loss follows at " + ", ".join(f"{fmt_epoch(t95s[n])}" for n in SEEDS) + " epochs")
save_fig(fig, "ch3_seeds", "Two line charts on log axes with seeds s0, s1 and s2 overlaid, train loss on the left and test loss on the right, against epoch. Train loss "
         "falls quickly in every seed. Test loss stays high and then falls, at a different epoch in each seed.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Left: all three seeds memorise quickly, at the same time to within a few epochs. Right: the late drop happens at a different epoch in each seed, so the *timing* of grokking varies from seed to seed, though in this run it happens in each. The three seeds also end with different key frequencies, in the table in section 11. The model does not always pick the same rhythms. Any set with the right properties will do.

# %% tags=["analyse"]
for n in SEEDS:
    late = runs[n]["curves"][runs[n]["curves"].epoch > 15000]
    if late.train_loss.max() > 1e-3:
        sp = late.loc[late.train_loss.idxmax()]
        display(Markdown(f"*One thing in the chart that I did not predict: seed {n} has a brief spike near epoch {int(sp.epoch):,}. Its train loss rose to {sp.train_loss:.2f} and its test accuracy fell to "
                         f"{late.test_acc.min():.1%} before recovering. I did not investigate it. It comes after the model had understood the pairs, so it does not change when it did.*"))

# %% [markdown]
# ## 12. Trying to break it
#
# Three controls, one run each. Each changes one thing from seed s0 and asks whether grokking still happens. **What this cell does:** draws CH4. Same data and same starting weights as seed s0, with weight decay switched off. Left: the losses. Right: how big the weights are, measured by the sum of their squares.

# %% tags=["analyse"]
s_w, s_n = summ["s0"], summ["nowd"]
fig = plot_two_runs(runs["s0"], runs["nowd"], "nowd", "weights",
                    f"With weight decay the test accuracy ends at {s_w['test_acc']:.0%}; without it, {s_n['test_acc']:.0%}")
save_fig(fig, "ch4_weight_decay", "Two charts comparing seed s0 with a run that has no weight decay. Left, log axes: train and test loss against epoch for both. "
         f"Right: the sum of squared weights against epoch for both. Final test accuracy is {s_w['test_acc']:.0%} with weight decay and {s_n['test_acc']:.0%} without.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Blue is seed s0, with weight decay. Orange is the same data and starting weights with weight decay off. Both memorise the training pairs (faint lines, left). Only the blue test loss ever drops. On the right, the weights of the run without weight decay only grow, while the blue run's weights shrink, most sharply around the time its test loss falls. This is one run without weight decay, so it shows that grokking did not happen here, not how often it would fail.

# %% [markdown]
# **What this cell does:** draws CH5. Same seeds as s0, with 60% of all pairs as training data instead of 30%. Left: the losses. Right: test accuracy.

# %% tags=["analyse"]
s_6 = summ["frac60"]
fig = plot_two_runs(runs["s0"], runs["frac60"], "frac60", "acc",
                    f"With 60% of the data the model understood at epoch {fmt_epoch(s_6['t95'])}; with 30% it took until epoch {fmt_epoch(summ['s0']['t95'])}")
save_fig(fig, "ch5_data_fraction", "Two charts comparing 30% and 60% of the pairs used for training. Left, log axes: train and test loss against epoch. Right: test accuracy "
         f"against epoch. With 60% the test accuracy reaches 95% at epoch {fmt_epoch(s_6['t95'])}; with 30% it does so at epoch {fmt_epoch(summ['s0']['t95'])}.", NB)
plt.show()

# %% [markdown]
# *Reading it.* With 60% of the pairs the test loss (dashed orange) follows the train loss down almost at once, and test accuracy (right) jumps to 100% within a few hundred epochs. With 30% (blue) there is the long wait. So the delay is not a fixed cost of the task: more data shortens it a lot, as the paper reports. One run each, so I cannot say how the gap changes between 30% and 60%.

# %% [markdown]
# **What this cell does:** draws CH6, the shuffled-answer control. The training answers are shuffled among the training pairs, so there is no rule to find. The test answers are the true ones. Left: the losses. Right: accuracy on both.

# %% tags=["analyse"]
s_s = summ["shuffled"]
c_s = runs["shuffled"]["curves"]
fig = plot_shuffled(runs["shuffled"], f"With shuffled answers, train accuracy reaches {c_s.train_acc.max():.0%} and test accuracy never exceeds {c_s.test_acc.max():.1%}")
save_fig(fig, "ch6_shuffled", "Two charts for the shuffled-answer run. Left, log axes: train loss on the shuffled answers and test loss on the true answers against epoch. "
         f"Right: train and test accuracy against epoch. Train accuracy peaks at {c_s.train_acc.max():.0%}; test accuracy stays at {c_s.test_acc.max():.1%} or below.", NB)
plt.show()

# %% [markdown]
# *Reading it.* With the answers shuffled there is no rule to find. The model still memorises every training pair (blue, train accuracy 100%), but its test accuracy stays at chance (about 1 in 113) for all 25,000 epochs and its test loss stays above the random-guess level. So long training alone does not produce understanding: it needs a rule that exists. One run, so this shows it can memorise without generalising, not how often.
#
# **What this cell does:** scores each pre-registered prediction against the saved tables and prints the result. Nothing here is written by hand: each row is computed. A prediction with several parts holds only if every part holds in every run it covers. The cell first defines the scoring of the nine predictions, then runs it.

# %% tags=["analyse"]
def score_predictions() -> list[tuple[str, str, bool]]:
    out = []
    S = {n: summ[n] for n in SEEDS}
    G = {n: runs[n]["prog"] for n in SEEDS}
    C = {n: runs[n]["curves"] for n in SEEDS}
    p1 = {n: bool(s["t_mem"] is not None and s["t_mem"] < 3000 and s["gap"] is not None and s["gap"] >= GROK_GAP and s["t95"] is not None and 5000 <= s["t95"] <= 25000
                  and C[n].test_loss[C[n].epoch == s["t_mem"]].iloc[0] > 3) for n, s in S.items()}
    out.append(("1. Grokking in all 3 seeds", "; ".join(f"{n}: memorised {fmt_epoch(s['t_mem'])}, understood {fmt_epoch(s['t95'])}" for n, s in S.items()), all(p1.values())))
    p2 = {n: 3 <= len(s["keys"]) <= 6 and s["share_after"] >= 0.8 and s["share_before"] < 0.5 for n, s in S.items()}
    out.append(("2. A handful of key frequencies", "; ".join(f"{n}: {len(s['keys'])} frequencies, {s['share_before']:.0%} then {s['share_after']:.0%}" for n, s in S.items())
                + f"; {len({tuple(s['keys']) for s in S.values()})} different sets", all(p2.values()) and len({tuple(s['keys']) for s in S.values()}) > 1))
    p3 = {n: s["A"] < s["B"] and at_or_before(G[n], "excluded_loss", s["B"]) >= 2 * G[n].excluded_loss.min() for n, s in S.items()}
    out.append(("3. Excluded loss rises before test loss falls", "; ".join(f"{n}: lowest at {fmt_epoch(s['A'])}, test accuracy 20% at {fmt_epoch(s['B'])}" for n, s in S.items()), all(p3.values())))
    p4 = {}
    for n, s in S.items():
        r = at_or_before(G[n], "restricted_loss", s["t_mem"])
        hit = G[n][(G[n].epoch > s["t_mem"]) & (G[n].restricted_loss <= 0.5 * r)].epoch
        p4[n] = len(hit) > 0 and int(hit.iloc[0]) < s["B"]
    out.append(("4. Restricted loss falls before test loss does", "; ".join(f"{n}: {'yes' if v else 'no'}" for n, v in p4.items()), all(p4.values())))
    p5 = {n: at_or_before(G[n], "sq_weights", s["t95"]) < at_or_before(G[n], "sq_weights", s["t_mem"]) for n, s in S.items()}
    out.append(("5. Weights shrink", "; ".join(f"{n}: {at_or_before(G[n], 'sq_weights', s['t_mem']):.0f} to {at_or_before(G[n], 'sq_weights', s['t95']):.0f}" for n, s in S.items()), all(p5.values())))
    out.append(("6. Clock-hands rule matches (correlation at least 0.7)", "; ".join(f"{n}: {s['corr']:.2f}" for n, s in S.items()), all(s["corr"] >= 0.7 for s in S.values())))
    n_, a_ = summ["nowd"], summ["nowd"]["test_acc"]
    out.append(("7. No weight decay: no grokking", f"final test accuracy {a_:.1%}, key share {n_['share_after']:.0%}", a_ < 0.5 and n_["share_after"] < 0.5))
    f6, s0 = summ["frac60"], summ["s0"]
    ok8 = f6["gap"] is not None and s0["gap"] is not None and f6["gap"] < 0.5 * s0["gap"] and f6["t95"] is not None and f6["t95"] <= 10000
    out.append(("8. 60% of data: a much shorter gap", f"gap {fmt_epoch(f6['gap'])} against {fmt_epoch(s0['gap'])} at 30%; understood at {fmt_epoch(f6['t95'])}", bool(ok8)))
    sh = summ["shuffled"]
    out.append(("9. Shuffled answers: never generalises", f"best test accuracy {runs['shuffled']['curves'].test_acc.max():.1%}; key share {sh['share_after']:.0%}; best train accuracy "
                f"{runs['shuffled']['curves'].train_acc.max():.0%}", bool(runs["shuffled"]["curves"].test_acc.max() <= 0.05 and sh["share_after"] < 0.5)))
    return out


scorecard = score_predictions()
display(Markdown("| prediction | what I measured | held? |\n|---|---|---|\n" + "\n".join(f"| {a} | {b} | {'yes' if c else 'NO'} |" for a, b, c in scorecard)))
fig = table_figure(["prediction", "what I measured", "held?"], [[a, b, "yes" if c else "NO"] for a, b, c in scorecard],
                   "Each pre-registered prediction, scored against the saved tables", [0.3, 0.58, 0.12], [34, 72, 6])
save_fig(fig, "scorecard", "Table drawn as a picture, with one row for each of the nine pre-registered predictions and three columns: the prediction, what I measured, and whether it held. "
         f"{sum(c for _, _, c in scorecard)} of the 9 held.", NB)
plt.show()

# %% [markdown]
# *Reading it.* A "NO" is a prediction that did not hold, and I keep it as written. Section 13 says what I make of each.
#
# ## 13. What I found
#
# **What these cells do:** the first works out the numbers the findings need, from the saved tables. The second writes each finding from them, so every number below comes from an output above, not from my memory. After the findings and a chart, the last cell checks that every number quoted in section 1 matches the tables. If a number in the short version ever disagrees with the data, that cell fails.

# %% tags=["analyse"]
def seeds_list(fn, fmt="{}"):
    return ", ".join(fmt.format(fn(summ[n])) for n in SEEDS)


k_grok = sum(summ[n]["gap"] is not None and summ[n]["gap"] >= GROK_GAP for n in SEEDS)
n_sets = len({tuple(summ[n]["keys"]) for n in SEEDS})
sh_lo, sh_hi = min(summ[n]["share_after"] for n in SEEDS), max(summ[n]["share_after"] for n in SEEDS)
b_lo, b_hi = min(summ[n]["share_before"] for n in SEEDS), max(summ[n]["share_before"] for n in SEEDS)
g0, a0 = runs["s0"]["prog"], runs["s0"]["emb"]
att_even = np.abs(a0["attn_after"][:, :2] - 0.5).max()
rank0 = {}
for n in SEEDS:  # exploratory: how large were the eventual key frequencies, among the 56, at the moment of memorising?
    gg = runs[n]["prog"]
    fwb = gg[gg.epoch == runs[n]["meta"]["before_epoch"]].iloc[0][fw_cols(gg)].to_numpy()
    rk = (-fwb).argsort().argsort() + 1
    rank0[n] = [int(rk[k - 1]) for k in summ[n]["keys"]]
top10 = sum(r <= 10 for v in rank0.values() for r in v)
n_keys = sum(len(v) for v in rank0.values())
sqw = {n: (at_or_before(runs[n]["prog"], "sq_weights", summ[n]["t_mem"]), at_or_before(runs[n]["prog"], "sq_weights", summ[n]["t95"])) for n in SEEDS}

# %% tags=["analyse"]
findings = [
    f"**Grokking appeared in {k_grok} of 3 seeds.** The model memorised the training pairs at epochs {seeds_list(lambda s: fmt_epoch(s['t_mem']))} and got the new pairs right (and stayed right) at epochs "
    f"{seeds_list(lambda s: fmt_epoch(s['t95']))}, gaps of {seeds_list(lambda s: fmt_epoch(s['gap']))} epochs (table in section 11; charts CH1 and CH3).",
    f"**A few frequencies carry the embedding.** The key frequencies were {'; '.join(f'seed {n}: ' + ', '.join(map(str, summ[n]['keys'])) for n in SEEDS)}. They held {b_lo:.0%} to {b_hi:.0%} of the "
    f"embedding's weight just after memorising and {sh_lo:.0%} to {sh_hi:.0%} at the end (charts BA1 and the frequency-by-epoch chart). {n_sets} different sets across 3 seeds.",
    f"**The progress measures move before the test score does.** In seed s0 excluded loss was lowest ({g0.excluded_loss.min():.1e}) at epoch {fmt_epoch(summ['s0']['A'])} and had risen to "
    f"{at_or_before(g0, 'excluded_loss', summ['s0']['B']):.1f} by epoch {fmt_epoch(summ['s0']['B'])}, when test accuracy first reached 20%. Restricted loss went from {at_or_before(g0, 'restricted_loss', summ['s0']['t_mem']):.1f} "
    f"at memorising to {at_or_before(g0, 'restricted_loss', summ['s0']['B']):.2f} at that point, while test loss was still {runs['s0']['curves'].test_loss[runs['s0']['curves'].epoch == summ['s0']['B']].iloc[0]:.0f} (chart CH2). "
    + ("Predictions 3 and 4 held in all three seeds (scorecard above)." if all(ok for a, _, ok in scorecard if a[0] in "34") else "Predictions 3 and 4 did not both hold in every seed (scorecard above)."),
    f"**The weights shrink as the model groks.** The sum of squared weights went from {sqw['s0'][0]:,.0f} at memorising to {sqw['s0'][1]:,.0f} at understanding in seed s0 "
    f"({', '.join(f'{n}: {a:,.0f} to {b:,.0f}' for n, (a, b) in sqw.items() if n != 's0')} in the others).",
    f"**The clock-hands rule matches the model, partly.** The correlation between the rule's scores and the model's scores was {seeds_list(lambda s: s['corr'], '{:.2f}')} in the three seeds. "
    "It is well above zero, and below 1. I did not look into why it is not higher.",
    f"**Attention changes too.** In seed s0, at the end each head splits its attention between a and b (largest departure from 0.50 is {att_even:.1e}); just after memorising, the heads leaned towards one token each (chart BA2).",
    f"**Exploratory, not pre-registered: the winners are already slightly ahead.** At the moment of memorising, {top10} of the {n_keys} key frequencies across the three seeds were among the 10 largest of 56 "
    f"(ranks {'; '.join(f'{n}: ' + ', '.join(map(str, v)) for n, v in rank0.items())}). Chance would put about {n_keys * 10 / 56:.1f} there. The weights were still close together (chart BA1), so this is a lean, not a pattern you could see.",
    f"**Controls.** With no weight decay the model memorised but its test accuracy ended at {summ['nowd']['test_acc']:.1%}. With 60% of the data it understood at epoch {fmt_epoch(summ['frac60']['t95'])}, a gap of "
    f"{fmt_epoch(summ['frac60']['gap'])} epochs. With shuffled answers its best train accuracy was {runs['shuffled']['curves'].train_acc.max():.0%} and its best test accuracy {runs['shuffled']['curves'].test_acc.max():.1%} (charts CH4 to CH6).",
]
display(Markdown("\n".join(f"{i}. {t}" for i, t in enumerate(findings, 1))))
failed = [a for a, _, ok in scorecard if not ok]
display(Markdown("**Predictions that did not hold:** " + ("none, all nine held." if not failed else "; ".join(failed) + ". They stay as written in section 5.")))
display(Markdown(f"**Smallest detectable effect.** Three seeds cannot detect a difference in how long grokking takes: the seeds' gaps differ by up to {max(summ[n]['gap'] for n in SEEDS) - min(summ[n]['gap'] for n in SEEDS):,} epochs "
                 "from each other and I have no estimate of their spread beyond that. The controls are single runs, so each shows only that a behaviour happened or did not."))

# %% tags=["analyse"]
from IPython.display import Image

display(Image(filename=str(ROOT / "figures/15/ch2_progress_measures.png"), width=900))  # the progress-measures chart from section 11, shown again beside the findings
display(Markdown("*Reading it.* This is the progress-measures chart for seed s0 from section 11, shown again beside the findings. Train loss falls first. Restricted loss, on the test pairs, comes down before the test loss does, "
                 "and excluded loss climbs back up from its lowest point."))

# %% tags=["analyse"]
SHORT_CHECKS = {
    **{f"{n} understood at": (q, summ[n]["t95"]) for n, q in zip(SEEDS, (11600, 8480, 9540))},
    **{f"{n} memorised by": (160, summ[n]["t_mem"]) for n in SEEDS},
    **{f"{n} key frequencies": (q, len(summ[n]["keys"])) for n, q in zip(SEEDS, (6, 3, 5))},
    **{f"{n} share at end (%)": (q, round(100 * summ[n]["share_after"])) for n, q in zip(SEEDS, (98, 91, 99))},
    "share before, lowest (%)": (9, round(100 * b_lo)), "share before, highest (%)": (15, round(100 * b_hi)),
    "no weight decay test accuracy (%)": (1.1, round(100 * summ["nowd"]["test_acc"], 1)),
    "60% data understood at": (320, summ["frac60"]["t95"]),
    "shuffled best test accuracy (%)": (1.0, round(100 * runs["shuffled"]["curves"].test_acc.max(), 1)),
    "all nine predictions held": (True, all(ok for _, _, ok in scorecard)),
}
bad = [k for k, (quoted, actual) in SHORT_CHECKS.items() if quoted != actual]
assert not bad, f"section 1 quotes numbers that differ from the tables: {bad}"
print(f"all {len(SHORT_CHECKS)} numbers quoted in section 1 match the saved tables")

# %% [markdown]
# ## 14. What this does not show
#
# - **One tiny model on one task.** A 1-layer model with about 227,000 weights, on addition modulo 113. It says nothing by itself about how large models learn, or whether their sudden jumps have the same cause.
# - **Three seeds, and one run for each control.** I can say "in all three seeds", not "usually". The controls show that something can or cannot happen in one run, not how often. The timing of grokking varies between seeds, and three seeds cannot say how much.
# - **A task whose answer is known exactly.** That is why the progress measures work: I built them from the final rule. For a task where I do not know the rule, I would not know which frequencies to keep, so these two measures cannot be used as they are.
# - **The key frequencies come from the final model.** I use the end of training to decide what to look for earlier. That is how the paper does it, and it is fine for studying one run. It is not a warning system, because it needs the end of the run.
# - **Eyes, not tests, for the attention charts.** I show them and say they differ. I did not measure how the attention changes over training.
# - **Weight decay and the data fraction were each tried at one setting.** The paper tries several values. I do not show how the gap depends on them.
# - **GPU, not CPU, for training.** The runs used the Apple GPU in 32-bit numbers, with the exact-gradient fix described in section 9. Section 10 shows the saved tables agree with a CPU recomputation of the same checkpoints. I did not repeat a whole run on the CPU, so a CPU run could differ in the exact epoch of each event. My first attempt, without the fix, was discarded after I had seen its result.
# - **One late spike I did not explain.** Seed s1 shows a brief rise in loss near epoch 23,750, after it had understood the pairs (section 11).
# - **Close to the paper, not identical.** The paper's three phases end at about 1,400, 9,400 and 14,000 epochs. For seed s0 mine end at 1,500, 10,110 and 11,600, by my own thresholds, so the two are not strictly comparable. I did not try to match them.
#
# ## 15. What I would do next, and how to re-run
#
# **Next.** A later notebook, number 14, will use these checkpoints to compute a measure of how complex the model is at each point in training (the local learning coefficient) and check whether it also shows the phases. Beyond that: other tasks than addition, a sweep over weight decay and the data fraction, and more seeds, so the timing can have an interval.
#
# **Re-run from the saved results (no keys, under three minutes on a laptop):** `make nb N=15`. To rebuild the saved tables from scratch, train each run with `scripts/train_15.py` (4 to 11 minutes each on an Apple GPU, on a busy machine). The commands and the file map are in the appendix.

# %% [markdown]
# ## 16. What this means for AI safety
#
# **What the result tells us.** On a toy task, a model's test score sat flat for thousands of epochs while its inside kept changing. Measures built from the final rule moved long before the score did, in all three seeds. So a flat score does not mean nothing is happening. This reaches only as far as one tiny model on one task, with three seeds, where I know the rule exactly. Whether sudden jumps in large models have a hidden build-up like this is not shown here.
#
# **What it lets us do.** It supports measuring a model's inside during training, not only its scores, because a score can hide change. It also gives a known-answer test bed: a tool that reads internals should find these key frequencies in these saved checkpoints (`runs/15/checkpoints/`), and notebook 14 will test a complexity curve on them. For my concept atlas, this is the plainest case for looking inside.
#
# **Open questions.**
#
# 1. Do capability jumps in large models have hidden progress measures, or are some jumps an effect of how they are scored? [Schaeffer et al. 2023](https://arxiv.org/abs/2304.15004) argue the second for some tasks. Next: re-score a known jump with a smoother metric.
# 2. Can a jump be forecast? Notebook 02 and [Jones et al. 2025](https://arxiv.org/abs/2502.16797) forecast rare behaviours. Next: forecast the epoch of grokking from the first 2,000 epochs.
# 3. Does a hidden behaviour form the same way under fine-tuning? [Betley et al. 2025](https://arxiv.org/abs/2502.17424) find that narrow fine-tuning can broadly misalign a model. Next: track internal measures through such a fine-tune.
# 4. Why does weight decay lead to the rule? [Power et al. 2022](https://arxiv.org/abs/2201.02177) first reported grokking, and [Varma et al. 2023](https://arxiv.org/abs/2309.02390) offer a circuit-efficiency account. Next: test their predictions on these checkpoints.
# 5. Does grokking happen beyond clean algorithmic tasks? [Liu et al. 2022](https://arxiv.org/abs/2210.01117) study it beyond algorithmic data. Next: repeat on a task with no exact rule.

# %% tags=["analyse"]
def safety_map(here: str, helps: list[tuple[str, str]], name: str, alt: str):
    names = {"int": "Understand the model's\ninternals", "beh": "Measure its\nbehaviour", "tr": "Shape it\nin training", "ov": "Oversee and control\nit at run time"}
    nodes = {names["int"]: (22, 40), names["beh"]: (78, 40), names["tr"]: (22, 12), names["ov"]: (78, 12)}
    fig = concept_map(nodes=nodes, edges=[(names[here], names[h], label) for h, label in helps], highlight=[names[here]], title="Where this notebook sits among approaches to safety",
                      nb=NB, name=name, alt=alt, box_w=22)
    return fig


fig = safety_map("int", [("tr", "measure internals during training"), ("ov", "read internals while it runs")], "safety_map",
                 "Map of four approaches to AI safety: understand the model's internals (highlighted, this notebook), measure its behaviour, shape it in training, "
                 "and oversee and control it at run time. Two arrows run from understanding internals: one to shaping the model in training, "
                 "labelled measure internals during training, and one to overseeing and controlling it at run time, labelled read internals while it runs.")
plt.show()

# %% [markdown]
# *Reading it.* This notebook is in the highlighted box. Its result helps most with the two boxes the arrows point to: if internal measures show a model changing before its scores do, training can be watched, and stopped or steered, on those measures, and a deployed model could in principle be watched the same way. The second arrow is a use I have not tested here.

# %% [markdown]
# ## Glossary
#
# Each term links to the box where I first explain it.
#
# - [Train and test loss](#concept-train-and-test-loss): how wrong the model's answers are, on the examples it learned from and on new ones.
# - [Memorising against generalising](#concept-memorising-against-generalising): storing the answer to each example, against learning the rule.
# - [Phase change](#concept-phase-change): a sudden shift from one regime to another.
# - [Modular addition as a clock](#concept-modular-addition-as-a-clock): adding numbers on a clock with 113 hours.
# - [Weight decay](#concept-weight-decay): a small pull on every weight towards zero at each step.
# - [Fourier transform](#concept-fourier-transform): a way to ask which rhythms (frequencies) are in a signal.
# - [Progress measure](#concept-progress-measure): a number computed at every checkpoint that tracks progress towards the final method.
#
# **Other terms, explained where they first appear:** *weight* (an adjustable number in the model), *epoch* (one training step on all the training pairs), *checkpoint* (a saved copy of all the weights), *embedding* (the table that turns each number into a row of 128 numbers), *attention head* (a small unit that decides which tokens to read from), *key frequency* (one of the few frequencies the final model uses), *restricted loss* and *excluded loss* (the paper's two progress measures), *grokking* (test performance jumping long after training performance), *seed* (the number that fixes the random choices), *gap* (epochs between memorising and understanding), *Wilson interval* (a 95% range for a proportion).
#
# **Original paper:** Nanda et al. 2023, [Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217). **First report of grokking:** Power et al. 2022, [Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets](https://arxiv.org/abs/2201.02177). **Public notebook the settings come from:** [Grokking_Demo.ipynb in TransformerLens](https://github.com/TransformerLensOrg/TransformerLens/blob/main/demos/Grokking_Demo.ipynb).

# %% [markdown]
# ## One-page visual summary
#
# **What this cell does:** draws a one-page summary card from the same saved tables as everything above. The middle is the key figure.

# %% tags=["analyse"]
S0, S1, S2 = summ["s0"], summ["s1"], summ["s2"]
fig = summary_card(
    "Grokking: a tiny model memorises first and understands later",
    left=[("Question", "A small transformer learns to add numbers modulo 113 from 30% of the pairs. Why does it get the held-back pairs right so long after it has got the training pairs right?\nReplicates Nanda et al. 2023."),
          ("What I did", "Trained 6 runs from scratch: 3 seeds, no weight decay, 60% of the data, shuffled answers.\nSaved a checkpoint every 100 epochs and measured each: losses, Fourier weights of the embedding, restricted and excluded loss.")],
    right=[("What I found", f"Memorised at epoch {S0['t_mem']}, understood at {S0['t95']:,}, {S1['t95']:,} and {S2['t95']:,} (3 seeds).\n{min(len(summ[n]['keys']) for n in SEEDS)} to {max(len(summ[n]['keys']) for n in SEEDS)} frequencies hold {sh_lo:.0%} to {sh_hi:.0%} of the embedding.\n"
                              + ("All nine predictions held." if all(ok for _, _, ok in scorecard) else "Not all predictions held.")),
           ("What it does not show", "That large models learn this way. One tiny model, one task with a known answer, three seeds, one run per control.")],
    image=ROOT / "figures/15/loss_curves.png", footer="AI Safety Replications, part 15. Local runs, 0 USD. Original paper: arxiv.org/abs/2301.05217",
    nb=NB, name="visual_summary",
    alt="One-page summary card. Left: the question and what I did. Middle: the main chart of train and test loss for seed s0 on log axes, with the three phases shaded. "
        "Right: what I found, with the epochs at which each seed memorised and understood, and what the result does not show.")
plt.show()

# %% [markdown]
# *Reading it.* This is the whole notebook on one page. Left: the question and what I did. Middle: the main chart, where the blue train loss falls early and the orange test loss falls much later. Right: the numbers for the three seeds and the limit. Read it alone first, then go back to the sections for the evidence.

# %% [markdown]
# ## Appendix: reproduce
#
# Nothing here is needed to read the notebook. It is for anyone who wants to re-run it, or to use the checkpoints.
#
# **What this cell does:** lists every saved file for this notebook, with its size and fingerprint, so you can see what is in the repository and what is not.

# %% tags=["analyse"]
files = sorted(p for p in DATA.glob("*") if p.is_file() and p.name != "run_info.json")
display(Markdown("| file in `data/15/` | size | sha256 (first 12) |\n|---|---|---|\n" + "\n".join(f"| `{p.name}` | {p.stat().st_size / 1e3:.0f} KB | {file_hash(p)} |" for p in files)
                 + f"\n\nTotal: {sum(p.stat().st_size for p in files) / 1e6:.1f} MB, committed to git (the small tables).\n\n"
                 "Checkpoints (the large files, **not in git**): `runs/15/checkpoints/<run>.pt` for `s0 s1 s2 nowd frac60 shuffled`, about 220 MB each. "
                 "Each file is a dict `{\"epochs\": [n], \"state\": {name: tensor of shape [n, ...]}, \"config\": {...}}`, one entry every 100 epochs from 0. "
                 "They would be uploaded to R2 (cloud storage); I have not uploaded anything. Notebook 14 will load them with `studies.grokking_15.load_state(model, d[\"state\"], i)`."))

# %% [markdown]
# **What this cell does:** draws the data flow: which step made which file.

# %% tags=["analyse"]
flow = {"script": "scripts/train_15.py\n(Apple GPU, 4 to 11\nminutes per run)", "curves": "data/15/*_curves.csv.gz\nloss every 10 epochs", "prog": "data/15/*_progress.csv.gz\none row per checkpoint",
        "emb": "data/15/*_embeddings.npz\n2 embeddings, attention", "ckpt": "runs/15/checkpoints/*.pt\nnot in git (R2)", "nb": "This notebook\nreads the tables", "n14": "Notebook 14\nwill read checkpoints"}
fig = concept_map(
    nodes={flow["script"]: (14, 30), flow["curves"]: (42, 52), flow["prog"]: (42, 38), flow["emb"]: (42, 24), flow["ckpt"]: (42, 8), flow["nb"]: (84, 38), flow["n14"]: (84, 8)},
    edges=[(flow["script"], flow["curves"], ""), (flow["script"], flow["prog"], ""), (flow["script"], flow["emb"], ""), (flow["script"], flow["ckpt"], ""),
           (flow["curves"], flow["nb"], ""), (flow["prog"], flow["nb"], "saved tables"), (flow["emb"], flow["nb"], ""), (flow["ckpt"], flow["n14"], "stable path")],
    highlight=[flow["nb"]], title="Where each file for notebook 15 comes from", nb=NB, name="data_flow", box_w=24,
    alt="Data flow diagram. A training script writes three small tables into data/15 and a set of checkpoint files into runs/15, which are not in git. This "
        "notebook reads the three tables. Notebook 14 reads the checkpoints.")
plt.show()

# %% [markdown]
# **Commands.**
#
# ```
# uv sync --extra model                          # PyTorch is only needed to train, not to read this notebook
# make nb N=15                                   # run this notebook from the saved tables, no keys, no training
# uv run python -m scripts.train_15 --plumbing   # the tiny modulus-17 test, a few seconds
# uv run python -m scripts.train_15 --run s0     # one real run: s0 s1 s2 nowd frac60 shuffled
# uv run python -m scripts.train_15 --run s0 --epochs 40000   # the one allowed extension, only if a run has not grokked
# BUILD_CACHE=1 make nb N=15                     # rebuilds only the small split-mask file, if it is missing
# uv run pytest tests/test_grokking_15.py        # the plumbing tests, including the planted-frequency test
# ```
#
# The tables are gzip CSV, not parquet, because the repository does not depend on pyarrow yet. Training uses the Apple GPU (`mps`) when there is one and the CPU otherwise.
