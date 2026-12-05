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
# **AI Safety Replications, part 27**
#
# # The order things are learned
#
# **Does a network learn the strongest pattern in its data first, and can a formula say when each pattern arrives?**
#
# Part 27 of *AI Safety Replications*, in the series *How concepts form*. This replicates [Exact solutions to the nonlinear dynamics of learning in deep linear neural networks](https://arxiv.org/abs/1312.6120) (Saxe, McClelland and Ganguli, 2013), with a data set in the style of [A mathematical theory of semantic development in deep neural networks](https://arxiv.org/abs/1810.10531) (Saxe, McClelland and Ganguli, 2019). It is a small replication on toy networks, not new research. Everything is computed on a laptop, so it costs nothing.

# %% tags=["status"]
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
RUN_INFO = json.loads((ROOT / "data/27/run_info.json").read_text())

from IPython.display import Image, Markdown, display

display(Markdown(f"""
| | |
|---|---|
| **Status** | {RUN_INFO['status_text']} |
| **Networks** | {RUN_INFO['models']} |
| **Runs** | {RUN_INFO['settings']} |
| **Run date** | {RUN_INFO['run_date']} |
| **Spend** | {RUN_INFO['spend_text']} |
| **Commit** | {RUN_INFO['commit']} |
"""))

# %% [markdown]
# ## 1. The short version
#
# 1. Strong patterns arrive first. In a network with one hidden layer, trained on a tree of 8 items, the pattern "this is a living thing" reaches half strength first, then "animal or plant", then the group splits, then the single items. This held in all 10 starts, for both kinds of start (sections 11 and 13).
# 2. A formula says when. The time to half strength is (1 / 2s) times the natural log of (s / u0 minus 1), where s is how strong the pattern is and u0 is where it starts. The simulation matches it to within 0.2%, and the curves fit with R² above 0.9999 from the start the formula assumes. The plain "one over s" rule is 16% off for the strongest pattern, so the log term matters (sections 11 and 13).
# 3. The order comes from depth, and it is not a dependence. With no hidden layer every pattern arrives at the same time. Data built with equal strengths gives no order. Taking the strongest pattern out of the data leaves the others' timing unchanged from the exact start and moves them by no more than about 3% (median) from a random start (sections 12 and 13).
#
# **What this does not show:** that real language models learn in this order, or that a lead between two concepts in a real model is only the order of strengths. These are linear networks on 8 items. See section 14.
#
# **Map of this notebook.** Sections 2 to 5 set the question and the predictions. Sections 6 to 8 build the data and prove the code on a problem with a planted answer. Sections 9 to 13 hold the real run and its checks. Sections 14 to 16 say what it does not show and what it means for safety. The one-page summary is at the end.

# %% [markdown]
# ## 2. The experiment in one picture
#
# **Words I use.** A *network* here is a stack of matrices that turns an item (one of 8 animals and plants) into its properties (can it fly, does it bloom). *Training* nudges the matrices, a little at a time, to cut the error. A *mode* is one pattern in the data, such as "animals against plants". Its *strength* is how strongly the data shows it. The *time to half strength* is how long training takes to learn half of it.
#
# **What this cell does:** draws the whole experiment as six numbered boxes.

# %% tags=["analyse"]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from common.plots import (ACCENT, INK, MUTED, SERIES, before_after, concept_map, flow_diagram, new_fig, save_fig,
                          series_style, show_transcript, summary_card, takeaway_title, use_style)

use_style()
NB = "27"
fig = flow_diagram(
    ["A tree of 8 items\nand 15 properties\n(canary, robin, oak...)",
     "Correlation matrix:\nwhich properties go\nwith which items",
     "Split it into modes,\nstrongest first\n(highlighted step)",
     "Train a network by\ngradient descent from\nsmall weights",
     "At 300 checkpoints,\nread each mode's\nstrength",
     "Compare with the\nformula, and with\nfour controls"],
    title="From a tree of facts to the order in which a network learns them", nb=NB, name="pipeline", rows=2, highlight=2,
    alt="Flow diagram with six numbered boxes in two rows. 1: a tree of 8 items and 15 properties. 2: the correlation matrix of "
        "which properties go with which items. 3: split it into modes, strongest first. 4: train a network by gradient descent "
        "from small weights. 5: at 300 checkpoints read each mode's strength. 6: compare with the formula and with four controls.")
plt.show()

# %% [markdown]
# *How to read this picture.* Box 3 is the idea the whole notebook rests on. The matrix in box 2 can be taken apart into independent patterns, and a linear network learns each one on its own clock. Boxes 4 and 5 are the training run. Box 6 is where I check the clock against a formula.
#
# **What this cell does:** draws the concept map. The middle row is this notebook. The outer boxes are the neighbouring notebooks and the part of my research this feeds.

# %% tags=["analyse"]
nodes = {"Tree of items\nand properties": (14, 46), "Modes, strongest\nfirst (SVD)": (38, 46), "Learning clock of\neach mode": (62, 46),
         "Order of learning": (86, 46), "Hidden layer\n(depth)": (38, 28), "Starting-weight\nscale": (62, 28),
         "Null baseline:\nlead, no dependence": (86, 28), "27 This notebook": (14, 28),
         "26 Many ideas in\nfew neurons": (14, 8), "28 and 30: when do\nconcepts appear": (38, 8),
         "Concept-formation\nproject (my research)": (86, 8)}
edges = [("Tree of items\nand properties", "Modes, strongest\nfirst (SVD)", "is split into"),
         ("Modes, strongest\nfirst (SVD)", "Learning clock of\neach mode", "each has one"),
         ("Learning clock of\neach mode", "Order of learning", "gives"),
         ("Hidden layer\n(depth)", "Learning clock of\neach mode", "makes it a plateau"),
         ("Starting-weight\nscale", "Learning clock of\neach mode", "sets the delay"),
         ("Order of learning", "Null baseline:\nlead, no dependence", "is the"),
         ("Null baseline:\nlead, no dependence", "Concept-formation\nproject (my research)", "to beat"),
         ("26 Many ideas in\nfew neurons", "27 This notebook", "features form"),
         ("27 This notebook", "28 and 30: when do\nconcepts appear", "predicts order for")]
fig = concept_map(nodes, edges, highlight=["27 This notebook"], title="The ideas in this notebook and what they connect to", nb=NB,
                  name="concept_map", box_w=19,
                  alt="Concept map. A tree of items and properties is split into modes, strongest first. Each mode has its own learning "
                      "clock, which gives the order of learning. Depth makes each clock a plateau then a jump, and the starting-weight "
                      "scale sets the delay. The order of learning is the null baseline, a lead without dependence, which a lead-lag "
                      "map in my concept-formation project has to beat. This notebook follows notebook 26 and predicts an order for "
                      "notebooks 28 and 30.")
plt.show()

# %% [markdown]
# *How to read this picture.* Read the top row left to right: data, patterns, clocks, order. The two boxes under it are the knobs I turn: depth and starting scale. The bottom-right box is why I built this: before I say one concept is built from another, I need to know how often one simply arrives first because it is stronger. Nothing here reports a result from my concept-formation project. This notebook builds a known-answer test for it.
#
# ## 3. Why I care
#
# When a model learns, some things appear before others. If I want to say that concept B is built from concept A, I will look for A arriving before B. But A can arrive first for a dull reason: A is simply a stronger pattern in the data. In a linear network this happens with no dependence at all. A strong pattern is learned quickly and a weak one slowly, and they do not touch each other.
#
# So I want to know what "first" looks like when nothing depends on anything. That is the *null baseline*: the result you get when the effect you are looking for is absent. A claim that one concept leads another has to beat it. This links to the concept atlas, where I expect broad concepts before fine ones, and to the concept-formation project, which maps leads and lags between features across training. This notebook gives that project a known-answer case and a clean S-shaped curve to practise on.
#
# <a id="concept-linear-network"></a>
#
# #### Concept: linear network
#
# > **What it is:** a network with no bends in it. Each layer multiplies by a table of numbers (a matrix), and nothing else. Stacking two such layers still gives one matrix, but the *training* of two layers behaves very differently from one. I call a network *deep* when it has more than one weight matrix, that is, at least one hidden layer.
# > **How I use it here:** the network maps an item to its properties by multiplying twice, through a hidden layer of 8 units. I can solve its training exactly, which is why I can check a formula.
# > **Why it matters:** it is the simplest network that shows long plateaus and sudden jumps, so it is the right place to ask what is due to the data and what is due to the network.
#
# <a id="concept-singular-value-decomposition"></a>
#
# #### Concept: singular value decomposition (SVD)
#
# > **What it is:** a way to take a table of numbers apart into independent patterns, strongest first. For each pattern it gives a direction on the item side, a direction on the property side, and one number for how strong the pattern is.
# > **How I use it here:** I apply it to the table "which property goes with which item". The patterns it finds are the splits of the tree: living things, animals against plants, birds against fish, and so on.
# > **Why it matters:** in a linear network each pattern is learned separately, so the table's patterns are the units to track.
#
# <a id="concept-mode-and-mode-strength"></a>
#
# #### Concept: mode and mode strength
#
# > **What it is:** a mode is one pattern from the SVD. Its strength (also called a singular value) says how much of the table that pattern accounts for.
# > **How I use it here:** at each checkpoint I measure how much of each mode the network has learned. When a mode is fully learned its measured strength equals the data's strength *s*.
# > **Why it matters:** "has the network learned this concept yet?" becomes one number rising from 0 to *s*.
#
# <a id="concept-plateau-and-sudden-transition"></a>
#
# #### Concept: plateau and sudden transition
#
# > **What it is:** a plateau is a stretch where the error barely falls. A sudden transition is the short stretch after it where the pattern is learned fast, like a switch.
# > **How I use it here:** each mode's curve is S-shaped. I read the time it reaches half strength as the moment it is learned.
# > **Why it matters:** if a real model shows a plateau then a jump, I should ask whether a strength-and-depth story already explains it before I look for something more complicated.
#
# <a id="concept-starting-weight-scale"></a>
#
# #### Concept: starting-weight scale
#
# > **What it is:** how big the numbers in the network are before training. I call a mode's starting strength *u0*.
# > **How I use it here:** I set it exactly (u0 = 0.001) in the *decoupled start*, where every mode begins at the same size, and I also use a small random start. I change it at four values from 0.000001 to 0.5.
# > **Why it matters:** the smaller the start, the longer the plateau. A large start removes the plateau.
#
# <a id="concept-null-baseline"></a>
#
# #### Concept: null baseline
#
# > **What it is:** what you would see if the thing you are looking for were not there.
# > **How I use it here:** in these networks no mode depends on another, and yet modes still arrive in an order. That order is the null.
# > **Why it matters:** a lead between two concepts in a real model only means something if it is larger or different from the null.
#
# <a id="concept-a-lead-without-dependence"></a>
#
# #### Concept: a lead without dependence
#
# > **What it is:** A arrives before B, but B does not need A. The two are learned at once, A is just faster.
# > **How I use it here:** a lead-lag map of the modes, then a test: take A out of the data and see if B changes.
# > **Why it matters:** the test separates "B waited for A" from "B was slower than A".
#
# ## 4. The paper I am replicating
#
# [Saxe, McClelland and Ganguli (2013)](https://arxiv.org/abs/1312.6120) solve the training of deep linear networks exactly. I read the formulas in the paper itself: equation 10 (the equation for one mode), equation 12 (its solution) and equation 15 (the same for more layers).
#
# **What they did.** They took the input-output correlation matrix (here the table of which property goes with which item) and split it into modes. They showed that when the weights start from a special "decoupled" start, each mode is learned on its own, following a sigmoid whose midpoint is set by the mode's strength. A mode of strength *s*, starting at *u0*, has strength *u(t) = s e^(2st) / (e^(2st) - 1 + s/u0)* at time *t*, measured in units of the paper's time constant (I set it to 1). It reaches half of *s* at *t = (1 / 2s) ln(s/u0 - 1)*. A formula like this, which gives the answer directly by putting in numbers, with no step-by-step simulation, is called a *closed form*.
#
# **What they found.** Stronger modes are learned sooner, and the time is not simply proportional to 1 over *s*. The log term bends it. Deeper networks have longer plateaus and sharper jumps. The same sigmoid also describes simulations from small random starts and from a nonlinear network, roughly.
#
# **What I changed.** I use a tree of 8 items in the style of the same authors' [2019 paper](https://arxiv.org/abs/1810.10531), so the modes carry names (living thing, animal against plant). I use plain numpy for the networks, with 10 starts per setting. I add controls: the no-hidden-layer network, equal-strength data, and taking the strongest mode out of the data. The paper's formula is for a network with 1 hidden layer and exact whitened inputs, which is what I use. The deeper-network curves come from solving their equation 15 numerically.
#
# ## 5. Question, predictions, controls
#
# **The question as a number.** For each mode, the time to half strength, and how well the formula predicts it.
#
# **Predictions.** I wrote ten predictions and committed them before the real run, in [`prereg/2026-12-04-replication-27.md`](../prereg/2026-12-04-replication-27.md) (commit `d0066ed`, in my private history, see `prereg/README.md`). They stay as written, including any that turn out wrong:
#
# 1. In every start, for both kinds of start, half-strength times rise as strength falls across the four levels of the tree (3.87, 2.65, 1.73, 1.00).
# 2. For the decoupled start, each time is within 10% of the closed form with its log term. The plain 1/s rule is more than 10% off for the strongest mode at u0 = 0.001, and still more than 5% off at u0 = 0.000001.
# 3. The curves fit the closed form with R² above 0.98 from the decoupled start. The random start fits worse.
# 4. With no hidden layer, all modes reach half strength at the same time (spread under 2% or 5%). No order, no plateau.
# 5. Data built to have equal strengths gives no order in a deep network.
# 6. As the starting scale grows from 0.000001 to 0.5, the gap between the first and last mode's time falls at every step, and at 0.5 the weakest modes are at half strength before training starts.
# 7. With 3 and 5 hidden layers the order still holds from the decoupled start, and times get longer.
# 8. tanh and ReLU networks keep the order but leave the formula by more than 10% for at least one level.
# 9. Taking out the strongest mode moves the others' times by under 5%.
# 10. In a lead-lag map every stronger mode leads every weaker mode, and removing the strongest delays nobody.
#
# **Controls, and the boring explanation each rules out.**
#
# | Control | Boring explanation it rules out |
# |---|---|
# | No hidden layer (shallow network) | the order comes from the data alone and not from depth |
# | Data with equal strengths, built not shuffled | the order is an artefact of how I read the modes |
# | Two modes of equal strength (inside the tree) | a tie is broken by noise in the code |
# | Decoupled start and random start | the result needs a special start |
# | A planted 4 by 4 problem with a known answer | the code itself is wrong (section 8) |
#
# **Power.** There are no rates here. Every number is shown for all 10 starts or as a median with its range. A difference in time smaller than the range over starts is not resolved. The decoupled start has the same dynamics in every start by construction (only a hidden rotation changes), so its spread is numerical noise, and I say so where it matters.
#
# ## 6. Setup
#
# **What this cell does:** sets every constant in one place. Seeds are named. Nothing here needs keys, and the notebook only reads saved tables. `LIVE` stays false because nothing paid is run.

# %% tags=["collect"]
import hashlib
import subprocess

BUILD_CACHE = os.environ.get("BUILD_CACHE") == "1"  # explicit: a missing file is built only then, never silently
LIVE = os.environ.get("LIVE") == "1"
assert not LIVE, "This notebook only reads the cache and spends nothing."

DATA = ROOT / "data/27"
N_STARTS = 10         # starts per setting; start k uses seed k
U0 = 1e-3             # the main starting strength of every mode
ETA = 1e-3            # gradient step; time t = ETA * step
HALF_TOLERANCE = 0.10  # "matches the closed form" means within 10%
# The four levels of the tree. Modes within a level have the same strength. Strengths are the data's singular values.
LEVELS = {"living thing (s = 3.87)": [0], "animal vs plant (2.65)": [1], "group splits (1.73)": [2, 3],
          "single items (1.00)": [4, 5, 6, 7]}
LEVEL_MODES = list(LEVELS.values())
REP = [m[0] for m in LEVEL_MODES]  # one representative mode per level, for drawing
from studies.figs27 import *  # drawing helpers: they only read the saved tables


def show_table(df: pd.DataFrame, fmt: dict | None = None) -> None:
    """Show a data frame as a Markdown table (no index). fmt maps a column to a format string such as "{:.2f}"."""
    fmt = fmt or {}
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(fmt[c].format(r[c]) if c in fmt and not isinstance(r[c], str) else str(r[c]) for c in cols) + " |")
    display(Markdown("\n".join(rows)))

# %% [markdown]
# ## 7. Data
#
# The data is a small *tree of facts*. There are 8 items: two birds (canary, robin), two fish (salmon, sunfish), two trees (oak, pine) and two flowers (rose, daisy). There are 15 properties, one for each branch of the tree. "Can grow" belongs to all 8 items. "Can move" belongs to the 4 animals and "has roots" to the 4 plants. "Can fly", "can swim", "is tall" and "blooms" belong to one group of 2 each. The last 8 properties belong to one item each, such as "is yellow" for the canary.
#
# I write the facts as a table, called *Y*, with one row per property and one column per item. An entry is 1 if the item has the property and 0 if not. The network's job is to produce a column of Y when it is shown the matching item. The input for each item is a one-hot vector (a list of 8 numbers with a single 1), so the inputs are *whitened*: no two items overlap. That is the case the paper solves.
#
# **What this cell does:** shows three of the 8 items as transcripts: what the network is shown and what it has to produce.

# %% tags=["collect"]
from studies.modes_27 import (ITEMS, MODE_NAMES, PROPERTIES, equal_strength_matrix, half_time_theory, haar_modes, modes_of,
                              remove_mode, theory_curve, tree_matrix)

Y = tree_matrix()
U_TREE, S_TREE, V_TREE = modes_of(Y)
for item in ("canary", "salmon", "oak"):
    j = ITEMS.index(item)
    props = [PROPERTIES[i] for i in np.flatnonzero(Y[:, j])]
    display(Markdown(show_transcript([("Shown to the network", f"item {j + 1} of 8: {item} (a one-hot input)"),
                                      ("Network must produce", f"{len(props)} properties: " + ", ".join(props))])))

# %% [markdown]
# **What this cell does:** checks the data before I use it. The table rebuilds from its modes. The strengths equal numpy's own SVD. The 8 item patterns are exactly at right angles, as they must be.

# %% tags=["collect"]
checks = {
    "Y has 15 rows, 8 columns and only 0 or 1": Y.shape == (15, 8) and set(np.unique(Y)) == {0.0, 1.0},
    "modes rebuild Y (largest error under 1e-12)": np.abs(U_TREE @ np.diag(S_TREE) @ V_TREE.T - Y).max() < 1e-12,
    "strengths equal numpy's SVD": np.allclose(np.sort(S_TREE)[::-1], np.linalg.svd(Y, compute_uv=False)),
    "item patterns are orthonormal": np.allclose(haar_modes().T @ haar_modes(), np.eye(8)),
    "property patterns are orthonormal": np.allclose(U_TREE.T @ U_TREE, np.eye(8)),
}
print(pd.Series(checks).to_string())
print("strengths:", np.round(S_TREE, 3))
assert all(checks.values())

# %% [markdown]
# The tree has a built-in order of importance. Whether an item is a living thing is shared by all 8, so it is the strongest pattern. Whether it is an animal or a plant is shared by 4 of the 8. Whether a bird is a canary or a robin is shared by none of the others.
#
# **What this cell does:** draws the tree. Each branch point is marked with the mode it carries and that mode's strength *s*, found by the SVD. The colour of the outline is the level.

# %% tags=["analyse"]
def draw_tree():
    """The tree of items with each mode marked on the split it captures (AN1)."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 62)
    leaf_x = [6.25 + 12.5 * i for i in range(8)]
    group_x = [(leaf_x[2 * i] + leaf_x[2 * i + 1]) / 2 for i in range(4)]
    kind_x = [(group_x[0] + group_x[1]) / 2, (group_x[2] + group_x[3]) / 2]
    level_of = {m: lv for lv, ms in enumerate(LEVEL_MODES) for m in ms}
    def mode_text(k):
        return f"mode {k + 1}: {MODE_NAMES[k]}, s = {S_TREE[k]:.2f}"
    internal = [("living thing", 50, 52, [0], 70, 9), ("animal", kind_x[0], 37, [2], 30, 9), ("plant", kind_x[1], 37, [3], 30, 9)]
    names = ["bird", "fish", "tree", "flower"]
    internal += [(names[i], group_x[i], 23, [4 + i], 23, 9) for i in range(4)]
    parents = {(kind_x[0], 37): (50, 52), (kind_x[1], 37): (50, 52)}
    for i, gx in enumerate(group_x):
        parents[(gx, 23)] = (kind_x[i // 2], 37)
    for (cx, cy), (px, py) in parents.items():
        ax.plot([px, cx], [py - 5, cy + 4.5], color=MUTED, lw=1, ls="-", marker="")
    ax.text(50, 44.5, mode_text(1) + " (the split below)", ha="center", va="center", fontsize=6, color=INK,
            bbox=dict(fc="white", ec=SERIES[level_of[1]], lw=1.5, boxstyle="round,pad=0.3"), zorder=5)
    for i, lx in enumerate(leaf_x):
        gx = group_x[i // 2]
        ax.plot([gx, lx], [23 - 4.5, 11 + 3], color=MUTED, lw=1, ls="-", marker="")
        ax.add_patch(FancyBboxPatch((lx - 5.2, 8), 10.4, 6, boxstyle="round,pad=0.2,rounding_size=1", fc="#F1EFE8", ec="#8A857B"))
        ax.text(lx, 11, ITEMS[i], ha="center", va="center", fontsize=6.5, color=INK)
    for name, x, y, ms, w, h in internal:
        colour = SERIES[level_of[ms[-1]]]
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.2,rounding_size=1.2", fc="white", ec=colour, lw=2))
        ax.text(x, y + h / 2 - 1.8, name, ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
        for r, k in enumerate(ms):
            ax.text(x, y + h / 2 - 4.6 - 2.6 * r, mode_text(k), ha="center", va="center", fontsize=6, color=INK)
    ax.set_title("Each split in the tree is one mode, and higher splits are stronger", loc="left")
    return fig


fig = draw_tree()
save_fig(fig, "tree_modes", "Tree diagram. The top box, living thing, carries mode 1, strength 3.87. A label on the split under it marks mode 2, "
         "animal against plant, strength 2.65. Below are animal and plant boxes carrying bird against fish and tree against flower, "
         "strength 1.73 each. Below those are four group boxes, bird, fish, tree and flower, each carrying a split between its two "
         "items, strength 1.00. The 8 items are at the bottom.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Strength falls as you go down the tree: 3.87, 2.65, 1.73 and then 1.00. Four splits share the value 1.00 and two share 1.73. Modes with the same strength are a built-in test of ties.
#
# **What this cell does:** draws Y as a heatmap, with the four blocks of properties labelled.

# %% tags=["analyse"]
def draw_matrix():
    """The properties-by-items table, with its blocks named (AN2)."""
    fig, ax = new_fig("full")
    ax.imshow(Y, cmap="Blues", aspect="auto", vmin=0, vmax=1.3, extent=(-0.5, 7.5, 14.5, -0.5))
    ax.grid(False)
    ax.set_xticks(range(8), ITEMS, fontsize=7); ax.xaxis.tick_top()
    ax.set_yticks(range(15), PROPERTIES, fontsize=7)
    ax.set_xlim(-0.5, 13.5)
    for y_ in (0.5, 2.5, 6.5):
        ax.plot([-0.5, 7.5], [y_, y_], color=INK, lw=1.2, ls="-", marker="")
    for (i, j) in zip(*np.nonzero(Y)):
        ax.text(j, i, "1", ha="center", va="center", fontsize=6.5, color="white")
    blocks = [(0, "1 property shared by all 8\n(carries mode 1)"), (1.5, "2 properties for the kinds\n(carry mode 2)"),
              (4.5, "4 properties for the groups\n(carry modes 3 and 4)"), (10.5, "8 properties, one per item\n(carry modes 5 to 8)")]
    for y_, text in blocks:
        ax.text(8.0, y_, text, ha="left", va="center", fontsize=6.5, color=INK)
    for side in ("left", "right", "bottom", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title("Each branch of the tree is a block of rows: one for all, two kinds, four groups, eight items", loc="left", pad=14, fontsize=9)
    return fig


fig = draw_matrix()
save_fig(fig, "correlation_matrix", "Heatmap of 15 properties by 8 items, with a 1 in each cell where the item has the property. Row 1 "
         "(can grow) is all ones. Rows 2 and 3 (can move, has roots) are ones for the first four and last four items. Rows 4 to 7 "
         "are ones for one pair of items each. Rows 8 to 15 have one 1 each, on the diagonal. Labels on the right name each block "
         "and the modes it carries.", NB)
plt.show()

# %% [markdown]
# *Reading it.* This table is the *input-output correlation matrix* in the paper's words. Because the inputs are one-hot, it is exactly what a network is asked to reproduce. The SVD turns it into 8 modes. The next picture shows that step as a workflow.
#
# **What this cell does:** draws how the table becomes modes, and how each mode then learns by itself.

# %% tags=["analyse"]
fig = flow_diagram(
    ["The table Y\n15 properties\nby 8 items",
     "SVD: Y is a sum\nof 8 modes, each a\nstrength s times a\nproperty pattern and\nan item pattern",
     "Network starts small:\neach mode begins at\nstrength u0",
     "Training grows each\nmode by itself,\nfaster if s is larger"],
    title="Why a linear network learns the modes one clock at a time", nb=NB, name="from_table_to_modes", highlight=1,
    alt="Flow diagram with four boxes. 1: the table Y, 15 properties by 8 items. 2: SVD splits Y into 8 modes, each a strength s "
        "times a property pattern and an item pattern. 3: the network starts small, with each mode at strength u0. 4: training grows "
        "each mode by itself, faster if s is larger.")
plt.show()

# %% [markdown]
# *How to read this picture.* Box 1 is the input table. Box 2 pulls it apart into 8 independent patterns, each with a strength. Box 3 is where the network starts: every pattern at the same small size, u0. Box 4 is the key claim: training grows each pattern on its own, faster when its strength is larger.
#
# ## 8. Does the pipeline work?
#
# Before any real run I test the code on a problem where I know the answer. The problem is a 4 by 4 table with two planted modes of strength 4 and 1. Both start at u0 = 0.001.
#
# The formula says the time to half strength is (1 / 2s) ln(s / u0 - 1). For s = 4 that is 1.04 and for s = 1 it is 3.45. The ratio is 4 ln(999) / ln(3999) = 3.33. It is *not* 4. The simple rule "time is proportional to 1 over s" would give 4, and the log term pulls it down to 3.33, whatever small u0 I choose. So a correct implementation must give a ratio near 3.33, not 4.
#
# I also run two controls: two modes of equal strength (4 and 4), which must arrive together, and a table with nothing planted, which must show nothing. The planted run is also a unit test (`tests/test_modes_27.py`).
#
# **What this cell does:** loads the plumbing tables saved by `scripts/train_27.py --plumbing`. A missing file is built only when `BUILD_CACHE=1`.

# %% tags=["collect"]
def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


PLUMB = DATA / "plumbing"
if not (PLUMB / "plumbing.json").exists():
    assert BUILD_CACHE, "plumbing tables are missing. Run with BUILD_CACHE=1 to build them (this recomputes)."
    subprocess.run([sys.executable, "-m", "scripts.train_27", "--plumbing"], check=True, cwd=ROOT, capture_output=True)
plumbing = json.loads((PLUMB / "plumbing.json").read_text())
plumb_curves = {k: pd.read_csv(PLUMB / f"plumbing_{k}.csv.gz") for k in plumbing}
for k in plumbing:
    print(f"loaded plumbing_{k}.csv.gz (sha256 {file_hash(PLUMB / f'plumbing_{k}.csv.gz')})")
RATIO_KNOWN = 4 * np.log(999) / np.log(3999)

# %% tags=["analyse"]
STAMP_PLUMB = "PLUMBING TEST, NOT A RESULT"


def plot_plumbing():
    """Three panels: planted 4 and 1, equal 4 and 4, nothing planted."""
    fig, axes = new_fig("full", ncols=3, sharey=True)
    titles = {"planted": "Planted strengths 4 and 1", "equal": "Planted 4 and 4", "nothing": "Nothing planted"}
    for ax, (key, df) in zip(axes, plumb_curves.items()):
        for k in range(2):
            ax.plot(df.t, df[f"m{k}"], label=f"mode {k + 1}", **{**series_style(k), "marker": ""})
        if key != "nothing":
            for k, s in enumerate(plumbing[key]["s"][:2]):
                ax.plot(df.t, theory_curve(df.t.values, s, U0), color="black", lw=1, ls=":", label="closed form" if k == 0 else None, marker="")
                ht = plumbing[key]["half_time"][k]
                ax.plot([ht], [s / 2], marker="o", color="black", ms=4)
        ax.set_title(titles[key], loc="left", fontsize=9)
        ax.set_xlabel("time t (steps x 0.001)"); ax.set_xlim(0, 6)
    axes[0].set_ylabel("learned strength of the mode")
    axes[0].legend(loc="center right", fontsize=7)
    r = plumbing["planted"]["half_time"]
    fig.suptitle(f"The code finds the planted order, with time ratio {r[1] / r[0]:.2f} against the formula's {RATIO_KNOWN:.2f} (not 4)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


fig = plot_plumbing()
save_fig(fig, "plumbing", "Three line-chart panels of learned strength of a mode against time. Left: planted strengths 4 and 1, two "
         "S-shaped curves that rise to 4 and 1, the stronger one first, with dotted closed-form curves on top and dots at half "
         "strength. Middle: planted 4 and 4, the two curves lie on top of each other. Right: nothing planted, both curves stay at zero.",
         NB, stamp=STAMP_PLUMB)
plt.show()

# %% tags=["analyse"]
p = plumbing["planted"]
ratio = p["half_time"][1] / p["half_time"][0]
table = pd.DataFrame({
    "test": ["strength of mode 1 (planted 4)", "strength of mode 2 (planted 1)", "half-strength time ratio, planted 4 and 1",
             "half-strength time ratio, planted 4 and 4", "anything found when nothing planted"],
    "known answer": [4.0, 1.0, round(RATIO_KNOWN, 3), 1.0, "nothing"],
    "measured": [p["final"][0], p["final"][1], round(ratio, 3),
                 round(plumbing["equal"]["half_time"][1] / plumbing["equal"]["half_time"][0], 3),
                 "nothing" if all(h is None for h in plumbing["nothing"]["half_time"]) and max(abs(x) for x in plumbing["nothing"]["final"]) < 1e-9 else "FOUND SOMETHING"],
    "allowed": ["within 2%", "within 2%", "within 10%", "within 1%", "no mode reaches half strength"]})
show_table(table)
assert abs(p["final"][0] / 4 - 1) < 0.02 and abs(p["final"][1] - 1) < 0.02 and abs(ratio / RATIO_KNOWN - 1) < 0.10
assert abs(plumbing["equal"]["half_time"][1] / plumbing["equal"]["half_time"][0] - 1) < 0.01
print(f"plumbing test passed: ratio {ratio:.3f} against the closed form {RATIO_KNOWN:.3f}, a gap of {abs(ratio / RATIO_KNOWN - 1):.2%}")

# %% [markdown]
# *Reading it.* The recovered strengths are 4.000 and 1.000, and the ratio is 3.33, within 0.2% of the formula's 3.33. Equal modes arrive together, and nothing planted gives nothing. The code passes, and I can trust it on the real data.
#
# ## 9. The real run
#
# The real run trains 20 settings of network, 10 starts each. A *setting* is one choice of data, start, depth and activation. Each start trains 8 modes at once. Training takes about 40 seconds in total on a laptop.
#
# - **Start.** `dec` is the decoupled start, every mode begins at exactly u0. `rand` is a small random Gaussian start sized so a typical mode begins near u0.
# - **Depth.** The number of weight matrices: 1 (no hidden layer), 2 (one hidden layer), 4 (three hidden layers), 6 (five hidden layers). Hidden layers have 8 units, or 32 for the nonlinear networks.
# - **Data.** `tree` is the table Y. `equal` has the same patterns but all strengths set to 2.0, built directly, with the same total size. `removed` is Y with the strongest mode taken out.
#
# Each time I read the learned strength of mode *k* as the projection of the network's output onto that mode. The time to half strength is the first time it reaches half of its final value *s*, found by linear interpolation between checkpoints.
#
# **What this cell does:** the collect step. It loads the saved tables and prints their hashes. A missing file is built only when `BUILD_CACHE=1`, which runs `scripts/train_27.py`.

# %% tags=["collect"]
from studies.modes_27 import half_times, r_squared

if not (DATA / "modes.csv.gz").exists():
    assert BUILD_CACHE, "modes.csv.gz is missing. Run with BUILD_CACHE=1 to build it (this recomputes, about 40 seconds)."
    subprocess.run([sys.executable, "-m", "scripts.train_27"], check=True, cwd=ROOT, capture_output=True)
SETTINGS = json.loads((DATA / "settings.json").read_text())
MODES_TABLE = pd.read_csv(DATA / "modes.csv.gz")
print(f"loaded modes.csv.gz: {len(MODES_TABLE):,} rows (sha256 {file_hash(DATA / 'modes.csv.gz')}), settings.json (sha256 {file_hash(DATA / 'settings.json')})")


def load_run(name: str) -> dict:
    """t, strengths (starts, checkpoints, 8 modes), final strengths s of the data, and half-strength times (starts, 8 modes)."""
    d = MODES_TABLE[MODES_TABLE.setting == name].sort_values(["seed", "step"])
    n_seeds = d.seed.nunique()
    st = d[[f"m{k}" for k in range(8)]].to_numpy().reshape(n_seeds, -1, 8)
    t = d.t.to_numpy().reshape(n_seeds, -1)[0]
    s = np.array(SETTINGS[name]["s"])
    return {"t": t, "st": st, "s": s, "ht": half_times(t, st, s), "cfg": SETTINGS[name]}


RUN = {name: load_run(name) for name in SETTINGS}

# %% tags=["collect"]
def converged(run: dict) -> np.ndarray:
    """Per start: True if every mode with s > 0 ended within 2% of its final strength s."""
    live = run["s"] > 0
    return np.all(run["st"][:, -1, live] / run["s"][live] > 0.98, axis=1)


overview = pd.DataFrame([{"setting": n, "data": r["cfg"]["data"], "start": r["cfg"]["start"], "weight matrices": r["cfg"]["layers"],
                          "activation": r["cfg"].get("act", "none"), "u0": r["cfg"]["u0"], "time run": r["cfg"]["t_max"],
                          "starts converged (of 10)": int(converged(r).sum())} for n, r in RUN.items()])
show_table(overview, {"u0": "{:g}", "time run": "{:g}"})
n_not = overview[overview["starts converged (of 10)"] < N_STARTS]
print(f"{len(n_not)} of {len(overview)} settings have starts that did not finish within the time run: {', '.join(n_not.setting)}")
fig = plot_converged(overview, N_STARTS, NB)
plt.show()

# %% [markdown]
# *Reading it.* All the decoupled settings and most random ones finish. The deep random starts (3 and 5 hidden layers) do not: in nearly every start at least one of the weakest modes is still climbing when the time budget ends. I raised their time budget once, from 40 and 60 to 150 and 300, after the first run, and they still did not finish (see deviations in the pre-registration file). Where a mode never reaches half strength I count it as arriving last and say so.
#
# ## 10. Checking the grader
#
# There is no grader or judge in this notebook. Every number comes from the networks' own weights, so there is nothing to compare with hand labels.
#
# ## 11. Results
#
# I start with the main case: one hidden layer, the tree data, and the two kinds of start. Then I turn the knobs one at a time: depth, starting scale and activation.
#
# **What this cell does:** defines the small helpers used from here on. `level_times` averages the half-strength time over the modes in a level. `keeps_order` says whether the four level times rise strictly, with a mode that never reaches half strength counted as last.

# %% tags=["analyse"]
METRICS: dict = {}  # every number quoted in the text is stored here, so the findings and the short-version check read the same values


def pct_small(x: float, floor: float = 1e-4) -> str:
    """A share as a percentage with two decimals, or 'under 0.01%' when it is below the floor (so 'within 0.00%' never appears)."""
    return f"under {floor:.2%}" if x < floor else f"{x:.2%}"


def level_times(ht: np.ndarray) -> np.ndarray:
    """(starts, 4): half-strength time per level, the mean over the modes in it. NaN if any mode in the level never got there."""
    return np.stack([ht[:, m].mean(axis=1) for m in LEVEL_MODES], axis=1)


def keeps_order(ht: np.ndarray) -> np.ndarray:
    """Per start: True if the four level times rise strictly. A level that never reaches half strength counts as infinitely late."""
    lv = np.where(np.isnan(level_times(ht)), np.inf, level_times(ht))
    with np.errstate(invalid="ignore"):
        return np.all(np.diff(lv, axis=1) > 0, axis=1)


def normalised(run: dict, k: int) -> np.ndarray:
    """Learned strength of mode k as a share of its final strength, (starts, checkpoints)."""
    return run["st"][:, :, k] / run["s"][k]


def tie_spread(ht: np.ndarray) -> float:
    """Largest gap between modes of one level, as a share of their mean time, over starts and levels (levels with two or more modes)."""
    return float(max(((ht[:, m].max(axis=1) - ht[:, m].min(axis=1)) / ht[:, m].mean(axis=1)).max() for m in LEVEL_MODES if len(m) > 1))


for name in ("main_dec", "main_rand"):
    METRICS[f"order_{name}"] = int(keeps_order(RUN[name]["ht"]).sum())
METRICS["tie_spread_dec"] = tie_spread(RUN["main_dec"]["ht"])
METRICS["tie_spread_rand"] = tie_spread(RUN["main_rand"]["ht"])
LEVEL_NAMES = list(LEVELS)
med_dec = np.median(level_times(RUN["main_dec"]["ht"]), axis=0)
print("median half-strength time by level, decoupled start, one hidden layer:", dict(zip(LEVEL_NAMES, med_dec.round(2))))
print(f"order kept: {METRICS['order_main_dec']} of 10 decoupled starts, {METRICS['order_main_rand']} of 10 random starts")

# %% [markdown]
# **What this cell does:** draws the main result. Left: the decoupled start, with the simulation as dots and the closed-form curve as a line, for one mode from each level. Right: the random start, 10 thin lines and their median, with the closed form (dotted) for comparison. I also compute R², the share of the variation in the curves that the formula explains, pooled over all 8 modes.

# %% tags=["analyse"]
def curve_r2(name: str) -> float:
    """R squared of the closed form (u0 = 0.001) against the simulated strengths, pooled over modes and checkpoints, shares of s."""
    run = RUN[name]
    pred = np.stack([theory_curve(run["t"], s, U0) / s for s in run["s"]], axis=1)
    return r_squared(run["st"] / run["s"], np.broadcast_to(pred, run["st"].shape))


METRICS["r2_dec"], METRICS["r2_rand"] = curve_r2("main_dec"), curve_r2("main_rand")


def plot_modes_over_time():
    """CH1: strength of one mode per level over time, simulation against the closed form."""
    fig, (a, b) = new_fig("full", ncols=2, sharey=True)
    tg = np.linspace(0, 6, 400)
    dec, rnd = RUN["main_dec"], RUN["main_rand"]
    keep = np.flatnonzero(dec["t"] <= 6)[::4]
    for i, (name, k) in enumerate(zip(LEVEL_NAMES, REP)):
        st = series_style(i)
        a.plot(tg, theory_curve(tg, dec["s"][k], U0), color=st["color"], ls=st["ls"], lw=1.6, label=name, marker="")
        a.plot(dec["t"][keep], dec["st"][0, keep, k], color=st["color"], marker=st["marker"], ls="none", ms=3.5, mfc="white")
        sel = rnd["t"] <= 6
        for sd in range(N_STARTS):
            b.plot(rnd["t"][sel], rnd["st"][sd, sel, k], color=st["color"], lw=0.7, alpha=0.3, marker="")
        b.plot(rnd["t"][sel], np.median(rnd["st"][:, sel, k], axis=0), color=st["color"], ls=st["ls"], lw=2, marker="")
        b.plot(tg, theory_curve(tg, rnd["s"][k], U0), color="black", lw=0.9, ls=":", label="closed form" if i == 0 else None, marker="")
    a.set_title(f"Exact start, R² = {METRICS['r2_dec']:.7f}", loc="left", fontsize=9)
    b.set_title(f"Random start, R² = {METRICS['r2_rand']:.3f}", loc="left", fontsize=9)
    for ax in (a, b):
        ax.set_xlabel("time t (steps x 0.001)"); ax.set_xlim(0, 6)
    a.set_ylabel("learned strength of the mode")
    h, lab = a.get_legend_handles_labels()
    h2, lab2 = b.get_legend_handles_labels()
    fig.legend(h + h2, lab + lab2, loc="outside lower center", ncol=5, fontsize=7)
    fig.suptitle("Stronger patterns are learned first, and the formula follows each curve", x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


fig = plot_modes_over_time()
save_fig(fig, "modes_over_time", "Two line-chart panels of the learned strength of one mode from each of four levels against time from 0 to 6. "
         "Each curve is an S shape that rises to its mode's strength: 3.87, 2.65, 1.73 and 1.00. The strongest rises first, at about "
         "time 1, and the weakest last, at about time 3.5. Left, from the exact start, simulation dots lie on the closed-form lines, "
         f"R squared {METRICS['r2_dec']:.7f}. Right, from a random start, 10 thin lines per mode scatter around the dotted closed form "
         f"and the median, R squared {METRICS['r2_rand']:.3f}.", NB, key=True)
plt.show()
display(Markdown(f"*Reading it.* Each curve waits near zero, then rises quickly, then flattens at the mode's strength. The strongest waits about {med_dec[0]:.1f} time units and the weakest about {med_dec[3]:.1f}. From the exact start the dots sit on the formula (R² = {METRICS['r2_dec']:.7f}). From a random start the curves scatter, because each mode starts at a different small size, but the median follows the formula (R² = {METRICS['r2_rand']:.3f}) and the order holds in {METRICS['order_main_rand']} of 10 starts."))

# %% [markdown]
# **What this cell does:** plots the time to half strength against strength, the test of the formula's log term. The blue line is the closed form. The dashed line is the plain "one over s" rule, scaled to agree at the weakest mode. The dotted line is the closed form again, with a much smaller start (u0 = 0.000001), where the plain rule should do better.

# %% tags=["analyse"]
def plot_half_vs_strength():
    """CH2: time to half strength against mode strength."""
    fig, ax = new_fig("full")
    sg = np.linspace(0.8, 4.2, 200)
    th = np.array([half_time_theory(s, U0) for s in sg])
    t_ref = half_time_theory(1.0, U0)
    ax.plot(sg, th, color=SERIES[0], lw=2, label="closed form, u0 = 0.001", marker="")
    ax.plot(sg, t_ref / sg, color=SERIES[1], ls="--", lw=1.6, label="plain 1/s rule (matches at s = 1)", marker="")
    ax.plot(sg, [half_time_theory(s, 1e-6) for s in sg], color=MUTED, ls=":", lw=1.4, label="closed form, u0 = 0.000001", marker="")
    s_lv = [S_TREE[m[0]] for m in LEVEL_MODES]
    dec = np.median(level_times(RUN["main_dec"]["ht"]), axis=0)
    ax.plot(s_lv, dec, ls="none", marker="o", color=SERIES[2], ms=7, mfc="white", mew=1.8, label="simulation, exact start")
    lt = level_times(RUN["main_rand"]["ht"])
    ax.errorbar(np.array(s_lv) + 0.04, np.median(lt, axis=0), yerr=[np.median(lt, axis=0) - lt.min(axis=0), lt.max(axis=0) - np.median(lt, axis=0)],
                ls="none", marker="D", color=SERIES[3], ms=5, capsize=3, label="simulation, random start (median, range)")
    gap = t_ref / s_lv[0] / half_time_theory(s_lv[0], U0) - 1  # against the closed form, so the gap does not depend on the run
    METRICS["gap_1s_1e-3"] = gap
    METRICS["gap_1s_1e-6"] = half_time_theory(1.0, 1e-6) / s_lv[0] / half_time_theory(s_lv[0], 1e-6) - 1
    ax.annotate(f"plain rule {abs(gap):.0%} too early\nat the strongest mode", xy=(s_lv[0], t_ref / s_lv[0]), xytext=(2.2, 0.35),
                arrowprops=dict(arrowstyle="->", color=MUTED), fontsize=7.5)
    ax.set_ylim(0, 9)
    ax.set_xlabel("strength of the mode, s"); ax.set_ylabel("time to half strength")
    ax.legend(fontsize=6.8, loc="upper right")
    takeaway_title(ax, "The formula's log term matters: the plain 1/s rule is wrong for the strongest mode")
    return fig


fig = plot_half_vs_strength()
save_fig(fig, "half_time_vs_strength", "Line chart of time to half strength against mode strength s from 0.8 to 4.2. A solid blue closed-form "
         "curve falls from about 4 to about 0.9. A dashed one-over-s line falls faster and lies below it at large s. A dotted closed form "
         "for a much smaller start lies above both. Simulation points at s = 1, 1.73, 2.65 and 3.87 sit on the solid curve, for the exact "
         f"start as circles and for the random start as diamonds with range bars. The plain rule is {abs(METRICS['gap_1s_1e-3']):.0%} too "
         "early at s = 3.87.", NB)
plt.show()
th_all = np.array([half_time_theory(s, U0) for s in RUN["main_dec"]["s"]])
METRICS["closed_form_err"] = float(np.max(np.abs(np.median(RUN["main_dec"]["ht"], axis=0) / th_all - 1)))
display(Markdown(f"*Reading it.* The simulation from the exact start matches the closed form to within {METRICS['closed_form_err']:.2%} at every mode. The plain 1/s rule, scaled to agree at s = 1, puts the strongest mode {abs(METRICS['gap_1s_1e-3']):.0%} too early. With a start a thousand times smaller (dotted) it is still {abs(METRICS['gap_1s_1e-6']):.0%} off. So the 1/s rule is a limit that is approached only as the start goes to zero. The random start sits close to the line with a spread, and is slower for the weakest modes."))

# %% [markdown]
# ### The depth of the network
#
# The claim from the paper's theory is that the *order comes from depth*. A network with no hidden layer should learn every mode at the same speed. A deeper network should learn them in stages.
#
# **What this cell does:** shows the same data learned by a shallow network (no hidden layer) and by a deep one (one hidden layer). Both start from the exact start, and both axes are the same. Each curve is a mode's learned strength as a share of its final strength.

# %% tags=["analyse"]
def draw_curves(run_name: str, tmax: float, title: str):
    """A function that draws the four representative modes of one run, normalised, into an axis."""
    def draw(ax):
        run = RUN[run_name]
        sel = run["t"] <= tmax
        for i, (name, k) in enumerate(zip(LEVEL_NAMES, REP)):
            ax.plot(run["t"][sel], normalised(run, k)[0, sel], label=name, **{**series_style(i), "marker": ""})
        ax.set_xlim(0, tmax); ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("time t (steps x 0.001)"); ax.set_ylabel("share of final strength")
    return draw


METRICS["shallow_spread_dec"] = float(np.max((RUN["shallow_dec"]["ht"].max(1) - RUN["shallow_dec"]["ht"].min(1)) / RUN["shallow_dec"]["ht"].mean(1)))
METRICS["shallow_spread_rand"] = float(np.max((RUN["shallow_rand"]["ht"].max(1) - RUN["shallow_rand"]["ht"].min(1)) / RUN["shallow_rand"]["ht"].mean(1)))
METRICS["shallow_half"] = float(np.median(RUN["shallow_dec"]["ht"]))
fig = before_after(draw_curves("shallow_dec", 6, ""), draw_curves("main_dec", 6, ""), "No hidden layer: one clock", "One hidden layer: staged",
                   f"Adding one hidden layer turns one shared clock into four, strongest first")
fig.axes[0].legend(loc="lower right", fontsize=6.5)
save_fig(fig, "shallow_vs_deep", "Two line-chart panels with the same axes, share of final strength against time from 0 to 6. Left, no hidden "
         "layer: the four curves lie on top of each other, rising smoothly and reaching half strength together at time 0.69. Right, one "
         "hidden layer: four S-shaped curves with a flat start, the strongest rising first and the weakest last, between times 1.1 and 3.5.", NB)
plt.show()
display(Markdown(f"*Reading it.* With no hidden layer the strength of every mode rises at the same speed and reaches half at t = {METRICS['shallow_half']:.2f}, whatever its strength (spread across modes {METRICS['shallow_spread_dec']:.2%} from the exact start, {METRICS['shallow_spread_rand']:.2%} from the random one). There is no plateau and no order. With one hidden layer a stronger mode is learned earlier, and each curve has a flat start. This is the cleanest sign that the order comes from depth and not from the data alone."))

# %% [markdown]
# **What this cell does:** compares 1, 3 and 5 hidden layers (left), and shows how the four levels' half-strength times grow with depth (right). The dashed lines on the left are the numerical solution of the paper's equation 15 for 5 hidden layers.

# %% tags=["analyse"]
DEPTHS = [("shallow_dec", 0), ("main_dec", 1), ("L4_dec", 3), ("L6_dec", 5)]
DEPTH_TIMES = {h: np.median(level_times(RUN[n]["ht"]), axis=0) for n, h in DEPTHS}


def plot_depth():
    """CH3: curves for 5 hidden layers against equation 15, and half-strength time by level against depth."""
    fig, (a, b) = new_fig("full", ncols=2)
    run = RUN["L6_dec"]
    sel = run["t"] <= 40
    for i, (name, k) in enumerate(zip(LEVEL_NAMES, REP)):
        st = {**series_style(i), "marker": ""}
        a.plot(run["t"][sel], normalised(run, k)[0, sel], label=name, **st)
        a.plot(run["t"][sel], theory_curve(run["t"][sel], run["s"][k], U0, 6) / run["s"][k], color="black", ls=(0, (2, 3)), lw=1, marker="")
    a.set_xlabel("time t (steps x 0.001)"); a.set_ylabel("share of final strength"); a.set_xlim(0, 40)
    a.set_title("5 hidden layers: simulation and equation 15", loc="left", fontsize=9)
    a.legend(loc="lower right", fontsize=6.5)
    for i, name in enumerate(LEVEL_NAMES):
        b.plot([h for _, h in DEPTHS], [DEPTH_TIMES[h][i] for _, h in DEPTHS], label=name, **series_style(i))
    b.set_yscale("log"); b.set_xticks([0, 1, 3, 5]); b.set_xlabel("hidden layers"); b.set_ylabel("time to half strength")
    b.set_title("Longer plateaus with depth, same order", loc="left", fontsize=9)
    fig.suptitle("Deeper networks wait longer and then switch faster, and the order does not change", x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


fig = plot_depth()
save_fig(fig, "depth", "Two panels. Left: share of final strength against time from 0 to 40 for a network with five hidden layers, four S-shaped "
         "curves for the four levels, strongest first, with dashed black curves from the paper's equation 15 lying on the simulation. "
         "Right: time to half strength on a log axis against the number of hidden layers 0, 1, 3 and 5, four lines that all rise and stay "
         "in the same order, strongest mode lowest.", NB)
plt.show()
rows = []
for name, h in (("shallow_dec", 0), ("main_dec", 1), ("L4_dec", 3), ("L6_dec", 5), ("shallow_rand", 0), ("main_rand", 1), ("L4_rand", 3), ("L6_rand", 5)):
    r = RUN[name]
    rows.append({"hidden layers": h, "start": r["cfg"]["start"], "order kept (of 10 starts)": int(keeps_order(r["ht"]).sum()),
                 "starts finished (of 10)": int(converged(r).sum()), "half time, living thing": np.nanmedian(r["ht"][:, 0]),
                 "half time, single items": np.nanmedian(r["ht"][:, 4:])})
depth_table = pd.DataFrame(rows)
METRICS["order_L4_dec"], METRICS["order_L6_dec"] = [int(keeps_order(RUN[n]["ht"]).sum()) for n in ("L4_dec", "L6_dec")]
METRICS["order_L4_rand"], METRICS["order_L6_rand"] = [int(keeps_order(RUN[n]["ht"]).sum()) for n in ("L4_rand", "L6_rand")]
METRICS["depth_longer"] = all(DEPTH_TIMES[1][i] < DEPTH_TIMES[3][i] < DEPTH_TIMES[5][i] for i in range(4))
show_table(depth_table, {"half time, living thing": "{:.2f}", "half time, single items": "{:.2f}"})

# %% tags=["analyse"]
display(Markdown(f"*Reading the table.* The order holds in {METRICS['order_L4_dec']} and {METRICS['order_L6_dec']} of 10 exact starts at 3 and 5 hidden layers, but in only {METRICS['order_L4_rand']} and {METRICS['order_L6_rand']} of 10 random starts. The random deep starts also do not finish: in almost every start one or more of the four weakest modes (strength 1.00) is still climbing when the time I give it runs out, and their times are spread widely. So at depth the random start loses the clean order. With the exact start the plateau in the weakest mode grows from {DEPTH_TIMES[1][3]:.1f} (1 hidden layer) to {DEPTH_TIMES[5][3]:.1f} (5 hidden layers)."))

# %% [markdown]
# ### The starting scale
#
# A mode's plateau is the time it takes to climb away from its start. A bigger start should shorten the plateaus and blur the stages.
#
# **What this cell does:** draws the same four curves for four starting strengths u0 (0.000001, 0.001, 0.1 and 0.5), from the exact start. The *span* printed on each panel is the gap in time between the first and the last level to reach half strength.

# %% tags=["analyse"]
U0_LABEL = {1e-6: "0.000001", 1e-3: "0.001", 0.1: "0.1", 0.5: "0.5"}
SCALES = [("scale_dec_1e-06", 1e-6), ("main_dec", 1e-3), ("scale_dec_0.1", 0.1), ("scale_dec_0.5", 0.5)]
SPAN = {}
for name, u0 in SCALES:
    lt = np.median(level_times(RUN[name]["ht"]), axis=0)
    SPAN[u0] = float(lt.max() - lt.min())
for name, u0 in [("scale_rand_1e-06", 1e-6), ("main_rand", 1e-3), ("scale_rand_0.1", 0.1), ("scale_rand_0.5", 0.5)]:
    lt = np.median(level_times(RUN[name]["ht"]), axis=0)
    SPAN[("rand", u0)] = float(lt.max() - lt.min())


def plot_scale():
    """CH4: normalised curves at four starting strengths."""
    fig, axes = new_fig("full", ncols=4, sharey=True)
    for ax, (name, u0) in zip(axes, SCALES):
        run = RUN[name]
        sel = run["t"] <= 8
        for i, k in enumerate(REP):
            ax.plot(run["t"][sel], normalised(run, k)[0, sel], **{**series_style(i), "marker": ""})
        ax.set_xlim(0, 8); ax.set_ylim(-0.02, 1.05); ax.set_xlabel("time t", fontsize=8)
        ax.set_title(f"u0 = {U0_LABEL[u0]}\nspan {SPAN[u0]:.2f}", loc="left", fontsize=8.5)
        if u0 == 1e-6:
            handles = ax.get_lines()
    axes[0].set_ylabel("share of final strength")
    fig.legend(handles, LEVEL_NAMES, loc="outside lower center", ncol=4, fontsize=7)
    fig.suptitle("A bigger start shortens every plateau and the stages merge", x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


fig = plot_scale()
save_fig(fig, "start_scale", "Four line-chart panels sharing the vertical axis, share of final strength against time from 0 to 8, one panel for each "
         "starting strength u0: 0.000001, 0.001, 0.1 and 0.5. In the first, four S curves are far apart, with a span of 4.95. At 0.001 "
         "they are closer, span 2.39. At 0.1 they are closer still, span 0.63. At 0.5 the curves start at or above half strength and "
         "overlap, span 0.28.", NB)
plt.show()
METRICS["span_fall"] = all(SPAN[a] > SPAN[b] for a, b in [(1e-6, 1e-3), (1e-3, 0.1), (0.1, 0.5)])
METRICS["half_at_step0"] = bool(np.all(RUN["scale_dec_0.5"]["ht"][:, 4:] == 0))
display(Markdown(f"*Reading it.* The span falls from {SPAN[1e-6]:.2f} to {SPAN[1e-3]:.2f} to {SPAN[0.1]:.2f} to {SPAN[0.5]:.2f} as the start grows, so the stages merge. At u0 = 0.5 the four weakest modes (strength 1.00) are already at half strength at step 0 (time 0), so they have no plateau at all. The random start gives the same fall: spans {SPAN[('rand', 1e-6)]:.2f}, {SPAN[('rand', 1e-3)]:.2f}, {SPAN[('rand', 0.1)]:.2f} and {SPAN[('rand', 0.5)]:.2f}."))

# %% [markdown]
# ### Nonlinear networks
#
# Real networks have bends in them. A tanh network and a ReLU network, each with one hidden layer of 32 units and a small random start, learn the same task.
#
# **What this cell does:** draws the median curve for the linear network and the two nonlinear ones, with a cross at the closed-form half-strength time for each level (u0 = 0.001, the height 0.5) so I can see how far each leaves the formula.

# %% tags=["analyse"]
NONLIN = [("main_rand", "linear (random start)"), ("tanh_rand", "tanh"), ("relu_rand", "ReLU")]
TH_LV = [half_time_theory(S_TREE[m[0]], U0) for m in LEVEL_MODES]
for name, _ in NONLIN:
    lt = np.median(level_times(RUN[name]["ht"]), axis=0)
    METRICS[f"dev_{name}"] = [float(x / th - 1) for x, th in zip(lt, TH_LV)]
    METRICS[f"order_{name}"] = int(keeps_order(RUN[name]["ht"]).sum())


def plot_nonlinear():
    """CH5: linear, tanh and ReLU networks against the closed form."""
    fig, axes = new_fig("full", ncols=3, sharey=True)
    for ax, (name, label) in zip(axes, NONLIN):
        run = RUN[name]
        sel = run["t"] <= 8
        for i, k in enumerate(REP):
            ax.plot(run["t"][sel], np.median(normalised(run, k), axis=0)[sel], label=LEVEL_NAMES[i], **{**series_style(i), "marker": ""})
            ax.plot([TH_LV[i]], [0.5], marker="x", color=SERIES[i], ms=7, mew=2, ls="none", label="formula half-strength time" if i == 0 else None)
        ax.set_xlim(0, 8); ax.set_ylim(-0.02, 1.05); ax.set_xlabel("time t", fontsize=8)
        ax.set_title(label, loc="left", fontsize=9)
    axes[0].set_ylabel("share of final strength (median of 10 starts)")
    h, lab = axes[0].get_legend_handles_labels()
    order = [0, 2, 3, 4, 1] if len(h) == 5 else list(range(len(h)))
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="outside lower center", ncol=5, fontsize=7)
    fig.suptitle("Bent networks keep the order but leave the formula (crosses)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


fig = plot_nonlinear()
def pct_list(key: str) -> str:
    return ", ".join(f"{x:+.0%}" for x in METRICS[key])


save_fig(fig, "tanh_relu", "Three line-chart panels sharing the vertical axis, median share of final strength against time from 0 to 8, for a linear "
         "network from a random start, a tanh network and a ReLU network. Each has four S curves, strongest first. Crosses mark the "
         "closed-form half-strength time for each level, at the height 0.5. Gap between each curve's half-strength time and its cross, "
         f"strongest level first: linear {pct_list('dev_main_rand')}; tanh {pct_list('dev_tanh_rand')}; ReLU {pct_list('dev_relu_rand')}.", NB)
plt.show()
dv = pd.DataFrame({label: [f"{x:+.0%}" for x in METRICS[f"dev_{n}"]] for n, label in NONLIN}, index=LEVEL_NAMES)
display(dv)
display(Markdown(f"*Reading it.* The table gives each level's median half-strength time against the closed form (plus means later, minus earlier). Both bent networks keep the order of the four levels ({METRICS['order_tanh_rand']} of 10 starts for tanh, {METRICS['order_relu_rand']} of 10 for ReLU). Both leave the formula. The tanh network is early at every level, by {abs(max(METRICS['dev_tanh_rand'])):.0%} to {abs(min(METRICS['dev_tanh_rand'])):.0%}. The ReLU network is within {max(abs(x) for x in METRICS['dev_relu_rand'][:2]):.0%} at the two strongest levels and early by {abs(METRICS['dev_relu_rand'][2]):.0%} and {abs(METRICS['dev_relu_rand'][3]):.0%} at the two weakest. The linear network from a random start is within {max(abs(x) for x in METRICS['dev_main_rand'][:3]):.0%} at the three strongest levels and late by {METRICS['dev_main_rand'][3]:.0%} at the weakest. The formula is for a linear network from the exact start, and I do not expect it to carry over exactly."))

# %% [markdown]
# ## 12. Trying to break it
#
# Now the controls. The first asks whether the order is in the data or in the network. The second is the test that matters for my research: if I take the strongest mode out of the data, do the others change?
#
# ### Equal strengths
#
# **What this cell does:** trains the one-hidden-layer network on data built to have the same 8 patterns, all at strength 2.0. If the order comes from the strengths it must vanish. Each point is one mode's half-strength time.

# %% tags=["analyse"]
def plot_equal():
    """Control: half-strength time of each of the 8 modes, tree against equal-strength data."""
    fig, ax = new_fig("full")
    x = np.arange(1, 9)
    for i, (name, label) in enumerate([("main_dec", "tree data, exact start"), ("main_rand", "tree data, random start"),
                                       ("equal_dec", "equal strengths, exact start"), ("equal_rand", "equal strengths, random start")]):
        ht = RUN[name]["ht"]
        med = np.median(ht, axis=0)
        off = (i - 1.5) * 0.12
        st = series_style(i)
        if "rand" in name:
            ax.errorbar(x + off, med, yerr=[med - ht.min(0), ht.max(0) - med], fmt=st["marker"], color=st["color"], capsize=2, ms=4.5, label=label)
        else:
            ax.plot(x + off, med, ls="none", marker=st["marker"], color=st["color"], ms=5.5, mfc="white", mew=1.5, label=label)
    ax.set_xticks(x, [f"{k}\n{MODE_NAMES[k - 1]}" for k in x], fontsize=6)
    ax.set_xlabel("mode (strength falls from left to right in the tree data)"); ax.set_ylabel("time to half strength")
    ax.legend(fontsize=6.8, loc="upper left")
    takeaway_title(ax, "Equal strengths, no order: from the exact start every mode arrives together")
    return fig


METRICS["equal_spread_dec"] = float(((RUN["equal_dec"]["ht"].max(1) - RUN["equal_dec"]["ht"].min(1)) / RUN["equal_dec"]["ht"].mean(1)).max())
METRICS["equal_first_modes"] = len(set(np.argmin(RUN["equal_rand"]["ht"], axis=1).tolist()))
METRICS["equal_spread_rand"] = float(np.median((RUN["equal_rand"]["ht"].max(1) - RUN["equal_rand"]["ht"].min(1)) / RUN["equal_rand"]["ht"].mean(1)))
METRICS["equal_rand_order"] = int(keeps_order(RUN["equal_rand"]["ht"]).sum())
fig = plot_equal()
save_fig(fig, "equal_strength", "Dot chart of the time to half strength for the 8 modes. For the tree data from the exact start, circles climb in four steps "
         "from about 1.1 for mode 1 to 3.5 for the last four modes. For equal-strength data all eight circles lie on one flat line at "
         "about 1.9. The random-start diamonds follow the same pattern with range bars, and for the equal-strength data they are flat "
         "on average with wide scatter.", NB)
plt.show()
display(Markdown(f"*Reading it.* On equal-strength data the 8 times are within {pct_small(METRICS['equal_spread_dec'])} of each other from the exact start, and the first mode to arrive from a random start is not the same in every start ({METRICS['equal_first_modes']} different modes were first across 10 starts). The tree's order comes from the data's strengths, not from how I read the modes. Modes of equal strength inside the tree arrive together from the exact start (largest gap {pct_small(METRICS['tie_spread_dec'])}). From the random start a tie is broken by luck of the start: the largest gap between tied modes is {METRICS['tie_spread_rand']:.0%} of their time."))

# %% [markdown]
# ### Taking the strongest mode out
#
# **What this cell does:** the null demonstration. I train the same network on the tree data and on the tree data with mode 1 (living thing) removed, from the same starts. If the other modes were waiting for the strongest, they would be slower, or different, without it. The left panel is the animal-versus-plant mode with the full data. The right panel is the same mode when mode 1 is gone.

# %% tags=["analyse"]
def draw_mode_two(full: str, removed: str, which: str, mode: int = 1):
    """Two draw functions for before_after: the same mode's normalised curve in the full data and in the data with mode 1 removed."""
    def make(name):
        def draw(ax):
            run = RUN[name]
            sel = run["t"] <= 6
            for sd in range(N_STARTS):
                ax.plot(run["t"][sel], normalised(run, mode)[sd, sel], color=SERIES[3], lw=0.7, alpha=0.4, marker="")
            ax.plot(run["t"][sel], np.median(normalised(run, mode), axis=0)[sel], color=SERIES[3], lw=2, ls="-", marker="", label="random start, median of 10")
            dec = RUN[name.replace("rand", "dec")]
            ax.plot(dec["t"][sel], normalised(dec, mode)[0, sel], color=SERIES[0], lw=1.6, ls="--", marker="", label="exact start")
            ax.set_xlim(0, 6); ax.set_ylim(-0.02, 1.05); ax.set_xlabel("time t (steps x 0.001)"); ax.set_ylabel(f"share of final strength: {MODE_NAMES[mode]}")
        return draw
    return make(full), make(removed)


def shifts(a: str, b: str) -> np.ndarray:
    """Percentage change of each remaining mode's half-strength time when mode 1 is removed, paired by start. (starts, 7)"""
    return 100 * (RUN[b]["ht"][:, 1:] / RUN[a]["ht"][:, 1:] - 1)


SH_DEC, SH_RAND = shifts("main_dec", "removed_dec"), shifts("main_rand", "removed_rand")
METRICS["removal_dec_max"] = float(np.abs(SH_DEC).max())
METRICS["removal_rand_median_max"] = float(np.median(np.abs(SH_RAND), axis=0).max())
METRICS["removal_rand_extreme"] = float(np.abs(SH_RAND).max())
METRICS["removal_rand_delay"] = float(SH_RAND.max())
before, after = draw_mode_two("main_rand", "removed_rand", "removal")
fig = before_after(before, after, "Full data (mode 1 present)", "Mode 1 taken out of the data",
                   "Without the strongest mode, animal against plant arrives at the same time")
fig.axes[0].legend(loc="lower right", fontsize=6.5)
save_fig(fig, "removal", "Two line-chart panels with the same axes: share of final strength of the animal-against-plant mode against time from 0 to 6. "
         "Left, full data: ten thin purple lines from random starts and a thick median line rise as an S shape, with a dashed blue "
         "line from the exact start. Right, with mode 1 removed from the data: the same S shapes, nearly the same, with the dashed "
         "exact-start line unchanged.", NB)
plt.show()
display(Markdown(f"*Reading it.* From the exact start nothing moves: the largest change in any other mode's half-strength time is {pct_small(METRICS['removal_dec_max'] / 100)}, because in these networks the modes are independent. From the random start the median change is at most {METRICS['removal_rand_median_max']:.1f}% for every mode. One start moves a mode by {METRICS['removal_rand_extreme']:.0f}% (the largest shift is towards {'earlier' if abs(SH_RAND.min()) >= abs(SH_RAND.max()) else 'later'}). The largest delay when the strongest is removed is {METRICS['removal_rand_delay']:.1f}%, so removing mode 1 never makes another mode wait longer."))

# %% [markdown]
# ### The lead-lag map, and why it is the null
#
# A *lead-lag map* says, for every pair of modes, how much earlier one reaches half strength than the other. A positive number means the row leads the column. It is the simplest version of the map my concept-formation project draws for real features across checkpoints.
#
# **What this cell does:** draws the map for the random-start network (the realistic case, left) and next to it the change in each mode's time when the strongest mode is removed (right). The map shows who is first. The right panel asks who *depends*.

# %% tags=["analyse"]
def lead_matrix(name: str) -> np.ndarray:
    """Median over starts of t_half(column) - t_half(row), 8 x 8. Positive: the row mode leads the column mode."""
    ht = RUN[name]["ht"]
    return np.nanmedian(ht[:, None, :] - ht[:, :, None], axis=0)


def every_stronger_leads(name: str) -> int:
    """Number of starts in which every mode leads every weaker mode strictly."""
    ht = np.where(np.isnan(RUN[name]["ht"]), np.inf, RUN[name]["ht"])
    s = RUN[name]["s"]
    ok = [all(ht[sd, i] < ht[sd, j] for i in range(8) for j in range(8) if s[i] > s[j] + 1e-9) for sd in range(len(ht))]
    return int(sum(ok))


METRICS["lead_all_dec"], METRICS["lead_all_rand"] = every_stronger_leads("main_dec"), every_stronger_leads("main_rand")


def plot_lead_lag():
    """CH6: lead-lag map of the modes and the effect of removing the strongest."""
    fig, (a, b) = new_fig("full", ncols=2, gridspec_kw={"width_ratios": [1.15, 1]})
    lm = lead_matrix("main_rand")
    im = a.imshow(lm, cmap="RdBu_r", vmin=-3, vmax=3)
    a.grid(False)
    a.set_xticks(range(8), [str(k + 1) for k in range(8)], fontsize=7); a.set_yticks(range(8), [f"{k + 1} {MODE_NAMES[k]}" for k in range(8)], fontsize=6.5)
    a.set_xlabel("column mode (the one that follows)"); a.xaxis.set_label_position("bottom")
    for i in range(8):
        for j in range(8):
            a.text(j, i, f"{lm[i, j]:.1f}", ha="center", va="center", fontsize=5.5, color="white" if abs(lm[i, j]) > 1.7 else INK)
    a.set_title("Lead-lag map (row leads column by ... time)", loc="left", fontsize=9)
    fig.colorbar(im, ax=a, shrink=0.8, label="time units")
    x = np.arange(2, 9)
    b.axhline(0, color=INK, lw=0.8); b.axhspan(-5, 5, color="grey", alpha=0.12, label="within 5%")
    b.plot(x - 0.12, np.median(SH_DEC, axis=0), ls="none", marker="o", color=SERIES[0], mfc="white", mew=1.5, ms=6, label="exact start")
    med = np.median(SH_RAND, axis=0)
    b.errorbar(x + 0.12, med, yerr=[med - SH_RAND.min(0), SH_RAND.max(0) - med], ls="none", marker="D", color=SERIES[3], capsize=2.5, ms=4.5, label="random start (median, range)")
    b.set_xticks(x, [str(k) for k in x]); b.set_xlabel("mode that follows"); b.set_ylabel("change in its half-strength time, %")
    b.set_title("Take mode 1 out: no one waits", loc="left", fontsize=9)
    b.legend(fontsize=6.5, loc="lower left")
    fig.suptitle("Every mode leads, none depends: the leader can be removed and the followers do not wait", x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


fig = plot_lead_lag()
save_fig(fig, "lead_lag", "Two panels. Left, an 8 by 8 heatmap of how much earlier the row mode reaches half strength than the column mode, from the "
         "random start, red where the row leads. Mode 1 leads everything, and the pattern is a smooth gradient with tied modes near zero. "
         "Right, the percentage change in half-strength time of modes 2 to 8 when mode 1 is removed: exact-start circles at zero and "
         "random-start diamonds with range bars. The random-start medians sit inside the grey band of 5%, and the ranges reach as low as "
         f"minus {METRICS['removal_rand_extreme']:.0f}% (earlier). No start is delayed by more than {METRICS['removal_rand_delay']:.2f}%, which is effectively zero.", NB)
plt.show()
display(Markdown(f"*Reading it.* Every stronger mode leads every weaker one in {METRICS['lead_all_dec']} of 10 exact starts and {METRICS['lead_all_rand']} of 10 random starts. A lead-lag map of a real model that shows A leading B would look like this map. It does not tell me that B needs A. Here the right panel says B does not. This is the null, and I want a real concept-formation result to beat it."))

# %% [markdown]
# ## 13. What I found
#
# **What this cell does:** scores each of my ten predictions against the numbers, using the thresholds I wrote down before the run. Each line is generated from the saved tables.

# %% tags=["analyse"]
M = METRICS
scorecard = [
    ("1", "order holds in every start, both kinds; ties arrive together (exact start)",
     f"order kept {M['order_main_dec']}/10 exact, {M['order_main_rand']}/10 random; tie gap {pct_small(M['tie_spread_dec'])}",
     M["order_main_dec"] == 10 and M["order_main_rand"] == 10 and M["tie_spread_dec"] < 0.01),
    ("2", "closed form within 10%; plain 1/s rule over 10% off at u0 = 0.001 and over 5% off at 0.000001",
     f"closed form within {M['closed_form_err']:.2%}; plain rule off by {abs(M['gap_1s_1e-3']):.1%} and {abs(M['gap_1s_1e-6']):.1%}",
     M["closed_form_err"] < 0.10 and abs(M["gap_1s_1e-3"]) > 0.10 and abs(M["gap_1s_1e-6"]) > 0.05),
    ("3", "R² above 0.98 from the exact start; random start lower",
     f"R² {M['r2_dec']:.7f} exact, {M['r2_rand']:.3f} random", M["r2_dec"] > 0.98 and M["r2_rand"] < M["r2_dec"]),
    ("4", "no hidden layer: all modes at the same time (under 2% exact, under 5% random)",
     f"spread {M['shallow_spread_dec']:.2%} exact, {M['shallow_spread_rand']:.2%} random", M["shallow_spread_dec"] < 0.02 and M["shallow_spread_rand"] < 0.05),
    ("5", "equal-strength data: no order in a deep network",
     f"exact spread {pct_small(M['equal_spread_dec'])}; {M['equal_first_modes']} different first modes in 10 random starts", M["equal_spread_dec"] < 0.02 and M["equal_first_modes"] > 1),
    ("6", "bigger start: span falls at every step; at 0.5 the weakest are at half strength at step 0",
     f"spans {SPAN[1e-6]:.2f}, {SPAN[1e-3]:.2f}, {SPAN[0.1]:.2f}, {SPAN[0.5]:.2f}", M["span_fall"] and M["half_at_step0"]),
    ("7", "3 and 5 hidden layers: order holds from the exact start, times longer",
     f"order {M['order_L4_dec']}/10 and {M['order_L6_dec']}/10 exact; random {M['order_L4_rand']}/10 and {M['order_L6_rand']}/10",
     M["order_L4_dec"] == 10 and M["order_L6_dec"] == 10 and M["depth_longer"]),
    ("8", "tanh keeps the order in every start, ReLU in 8 of 10 or more; both leave the formula by over 10% at some level",
     f"order tanh {M['order_tanh_rand']}/10, ReLU {M['order_relu_rand']}/10; largest gap {max(abs(x) for x in M['dev_tanh_rand']):.0%} and {max(abs(x) for x in M['dev_relu_rand']):.0%}",
     M["order_tanh_rand"] == 10 and M["order_relu_rand"] >= 8 and max(abs(x) for x in M["dev_tanh_rand"]) > 0.10 and max(abs(x) for x in M["dev_relu_rand"]) > 0.10),
    ("9", "removing the strongest mode moves the others by under 5% (exact start under 0.1%)",
     f"exact start {pct_small(M['removal_dec_max'] / 100)}; random start median at most {M['removal_rand_median_max']:.1f}% (one start {M['removal_rand_extreme']:.0f}%)",
     M["removal_dec_max"] < 0.1 and M["removal_rand_median_max"] < 5),
    ("10", "every stronger mode leads every weaker one in every start; removal delays nobody",
     f"{M['lead_all_dec']}/10 exact, {M['lead_all_rand']}/10 random; largest delay {M['removal_rand_delay']:.1f}%",
     M["lead_all_dec"] == 10 and M["lead_all_rand"] == 10 and M["removal_rand_delay"] <= 1.0),
]
card = pd.DataFrame(scorecard, columns=["#", "prediction (shortened)", "what I measured", "held"])
card["held"] = card["held"].map({True: "yes", False: "NO"})
show_table(card)
print(f"{(card.held == 'yes').sum()} of {len(card)} predictions held")

# %% tags=["analyse"]
display(Markdown(f"""
1. **Strong patterns arrive first.** From the exact start the four levels reach half strength at t = {med_dec[0]:.2f}, {med_dec[1]:.2f}, {med_dec[2]:.2f} and {med_dec[3]:.2f}, in that order, in all 10 starts. From the random start the order holds in {M['order_main_rand']} of 10 starts. Section 11, first figure.
2. **The closed form, log term included, fits.** The simulated half-strength times are within {M['closed_form_err']:.2%} of (1 / 2s) ln(s/u0 - 1) at every mode. R² is {M['r2_dec']:.7f} from the exact start and {M['r2_rand']:.3f} from a random one. The plain 1/s rule is {abs(M['gap_1s_1e-3']):.0%} off at the strongest mode ({abs(M['gap_1s_1e-6']):.0%} at u0 = 0.000001). Section 11, second figure.
3. **The order comes from depth.** With no hidden layer every mode reaches half strength at t = {M['shallow_half']:.2f}, with a spread of {M['shallow_spread_dec']:.2%}. Section 11, the shallow against deep figure.
4. **It is not a dependence.** Data with equal strengths gives a spread of {pct_small(M['equal_spread_dec'])} across modes from the exact start. Taking the strongest mode out changes the others by {pct_small(M['removal_dec_max'] / 100)} from the exact start, and by a median of at most {M['removal_rand_median_max']:.1f}% from the random start (one start moved a mode by {M['removal_rand_extreme']:.0f}%, towards earlier). Section 12.
5. **A bigger start blurs the stages.** The gap between the first and last level falls from {SPAN[1e-6]:.2f} to {SPAN[1e-3]:.2f} to {SPAN[0.1]:.2f} to {SPAN[0.5]:.2f} as u0 grows from 0.000001 to 0.5. Section 11, starting scale.
6. **Depth and bends change the formula's reach.** The order stays in tanh ({M['order_tanh_rand']}/10) and ReLU ({M['order_relu_rand']}/10) networks, but they leave the closed form by up to {max(abs(x) for x in M['dev_tanh_rand']):.0%} and {max(abs(x) for x in M['dev_relu_rand']):.0%}. Deep random starts lose the clean order ({M['order_L4_rand']}/10 and {M['order_L6_rand']}/10 at 3 and 5 hidden layers). Section 11.
"""))

# %% tags=["analyse"]
display(Image(filename=str(ROOT / "figures/27/modes_over_time.png"), width=900))
display(Markdown("*Reading it.* This is the first figure of section 11, shown again beside the findings. Finding 1 is the order of the four curves, strongest first. Finding 2 is the formula following each one."))

# %% [markdown]
# **What this cell does:** checks the short version at the top. Each number I quoted there is recomputed from the saved tables and compared, so the summary cannot drift from the results.

# %% tags=["analyse"]
quoted = [
    ("order holds in all 10 starts, both kinds of start", True, M["order_main_dec"] == 10 and M["order_main_rand"] == 10),
    ("simulation within 0.2% of the closed form", True, M["closed_form_err"] < 0.002),
    ("R² above 0.9999 from the exact start", True, M["r2_dec"] > 0.9999),
    ("plain 1/s rule 16% off at the strongest mode", True, round(abs(M["gap_1s_1e-3"]) * 100) == 16),
    ("no hidden layer: every pattern at the same time", True, M["shallow_spread_dec"] < 0.02),
    ("equal strengths: no order", True, M["equal_spread_dec"] < 0.02),
    ("removal: exact start unchanged", True, M["removal_dec_max"] < 1e-3),
    ("removal: random start median no more than about 3%", True, M["removal_rand_median_max"] <= 3.1),
]
show_table(pd.DataFrame([(c, "yes" if ok else "NO") for c, _, ok in quoted], columns=["claim in the short version", "matches the tables"]))
assert all(ok for _, _, ok in quoted), f"a number in the short version no longer matches the tables: {[c for c, _, ok in quoted if not ok]}"

# %% [markdown]
# ## 14. What this does not show
#
# - **Nothing about real language models.** These are small networks on 8 items with a perfectly clean tree. Real data is not a tree, real inputs overlap, and real models are not linear. The nonlinear networks I tried kept the order but not the formula.
# - **Nothing about dependence in real models.** In these networks the modes are independent by construction, so "taking the strongest out changes nothing" is partly built in. The exact start makes it exact. The random start, where modes share hidden units, is the nearer test, and there one start moved a mode by about 28%. A real model sits further from this than my random start does.
# - **Deep random starts are not finished.** In the 3 and 5 hidden-layer random runs the weakest modes had not all reached 98% of their strength when I stopped. I did not find a reason beyond slowness, and I did not test one. Their order and times are partial.
# - **The formula assumes a special start.** The closed form is exact for the decoupled start. From a random start it is an approximation, and the random start is closer to what a real network does.
# - **I picked the data.** A different tree, with different group sizes, would give different strengths. The order follows from the strengths, but the numbers would change.
# - **Time is in my own units.** t is step times 0.001. The paper's time constant is set to 1. The numbers are comparable across my settings, not directly with the paper's axes.
# - **No pilot data.** There was no pilot run. Nothing here was run before the predictions except the 4 by 4 plumbing problem.
#
# ## 15. What I would do next, and how to re-run
#
# **Cost and time.** 0 USD and about 40 seconds of training on a laptop CPU. No keys, no downloads.
#
# **Next.** Compare the order predicted here with the onset dates of real features in notebooks 28 and 30. The null made here tells me how large a lead has to be before I read it as "B is built from A".
#
# **Commands.**
#
# ```
# uv sync
# make nb N=27                           # run this notebook from the saved tables, no keys
# uv run python -m scripts.train_27 --plumbing   # rebuild the plumbing tables (seconds)
# uv run python -m scripts.train_27              # retrain every setting (about 40 seconds) and rewrite data/27/
# uv run pytest tests/test_modes_27.py           # the planted-mode test and the data checks
# ```
#
# ## 16. What this means for AI safety
#
# **What the result tells us.** In a linear network a stronger pattern in the data is learned sooner, a formula gives the time, and the staged, sudden-looking learning comes from the data's strengths and the network's depth alone. No pattern waits for another. This is a result about linear networks on 8 items. Real models are not linear and their data is not a clean tree. The bent networks kept the order and left the formula.
#
# **What it lets us do.** First, a null to beat. Before I say one concept is built from another, I can check whether the lead is just a difference in strength. Here a lead appears with no dependence, and removing the leader changes nothing. Second, a first guess at the order features should appear in training: broad and strong first. This feeds my concept-formation project, which needs a known-answer case for its lead-lag and change-point methods. I report no result from that project here.
#
# **Open questions.**
#
# 1. Does simplest-first hold in nonlinear networks? ([Nakkiran et al. 2019](https://arxiv.org/abs/1905.11604); [Refinetti et al. 2022](https://arxiv.org/abs/2211.11567)). Next: train the same tree with a larger nonlinear network and compare the order with this null.
# 2. Does a tree in the data predict a tree in a language model? ([Park et al. 2024](https://arxiv.org/abs/2406.01506)). Next: compare this order with when categories appear in notebooks 28 and 30.
# 3. Are the stages seen in transformers the same mechanism? ([Hoogland et al. 2024](https://arxiv.org/abs/2402.02364)). Next: look for the same S-shaped curves at those stage boundaries.
# 4. When is an order a true dependence? ([Singh et al. 2024](https://arxiv.org/abs/2404.07129)). Next: run the removal test on a real pair of features.
#
# **A small picture.** The map below marks where this notebook sits among the main approaches to AI safety.
#
# **What this cell does:** draws the safety map, with this notebook marked and an arrow to the approach its result helps most.

# %% tags=["analyse"]
fig = safety_map(0, 2, "notebook 27", NB,
                 "Map of four safety approaches in a row: understand the model's internals, measure its behaviour, shape it in training, oversee "
                 "and control it at run time. The first box is filled and labelled notebook 27. A curved arrow runs "
                 "from it to the third box, shape it in training, labelled what this result helps most.")
plt.show()
display(Markdown("*Reading it.* The result sits in the first box, because it is about what happens inside a network as it learns. It helps most with the third, because knowing what should arrive first in training tells me what to check, and when."))

# %% [markdown]
# ## Glossary
#
# Each term links to the box where I first explain it.
#
# - [Linear network](#concept-linear-network): a network that only multiplies by tables of numbers, with no bends.
# - [Singular value decomposition](#concept-singular-value-decomposition): a way to split a table into independent patterns, strongest first.
# - [Mode and mode strength](#concept-mode-and-mode-strength): one pattern from the split, and how much of the table it accounts for.
# - [Plateau and sudden transition](#concept-plateau-and-sudden-transition): a long flat stretch, then a fast rise.
# - [Starting-weight scale](#concept-starting-weight-scale): how big the numbers are before training.
# - [Null baseline](#concept-null-baseline): what you would see if the effect you are looking for were absent.
# - [A lead without dependence](#concept-a-lead-without-dependence): A arrives first, but B does not need A.
#
# **Original paper:** Saxe, McClelland and Ganguli 2013, [Exact solutions to the nonlinear dynamics of learning in deep linear neural networks](https://arxiv.org/abs/1312.6120).

# %% [markdown]
# ## One-page visual summary
#
# **What this cell does:** draws a one-page summary card from the saved tables. The middle is the key figure.

# %% tags=["analyse"]
fig = summary_card(
    "The order things are learned",
    left=[("Question", "Does a network learn the strongest pattern in its data first, and can a formula say when each pattern arrives?\n"
                       "Replicates Saxe et al. 2013."),
          ("What I did", "Trained linear networks on a tree of 8 items, 10 starts per setting.\nRead each pattern's strength at "
                         "300 checkpoints.\nControls: no hidden layer, equal strengths, a planted problem, strongest pattern removed.")],
    right=[("What I found", f"Strongest first, in all 10 starts.\nThe formula with its log term fits: within {M['closed_form_err']:.2%}, "
                            f"R² {M['r2_dec']:.7f}.\nThe plain 1/s rule is {abs(M['gap_1s_1e-3']):.0%} off.\nNo hidden layer: no order."),
           ("What it does not show", "That real models learn this way. A lead here needs no dependence: take the leader out and the "
                                      "others do not wait.\nDeep random starts did not finish.")],
    image=ROOT / "figures/27/modes_over_time.png", footer="AI Safety Replications, part 27. Original paper: arxiv.org/abs/1312.6120",
    nb=NB, name="visual_summary",
    alt="One-page summary card. Left: the question and what I did. Middle: the key chart of mode strength against time, an S-shaped curve for "
        "each of four levels, strongest first, with the formula matching. Right: what I found, and what it does not show.")
plt.show()

# %% [markdown]
# *How to read this card.* Left: the question and what I did. Middle: the key chart, four S-shaped curves, strongest first, with the formula following each one. Right: the main findings and their limits.

# %% [markdown]
# ## Appendix: reproduce
#
# Nothing here is needed to read the notebook.
#
# **Cost.** 0 USD. Nothing in this notebook calls a paid service, so the budget guard has nothing to print: no dry-run table, no ledger rows.
#
# **What this cell does:** draws the data flow, so you can see which step made which file.

# %% tags=["analyse"]
flow = {"code": "studies/modes_27.py\nnetworks, closed form,\nplanted problem", "tests": "tests/test_modes_27.py\nplanted-mode test",
        "script": "scripts/train_27.py\ntrains 20 settings\nand the plumbing", "modes": "data/27/modes.csv.gz\nstrengths per start\nand checkpoint",
        "plumb": "data/27/plumbing/\nthe planted problem", "nb": "This notebook\nreads, fits, draws", "figs": "figures/27\nand alt.json"}
fig = concept_map(
    nodes={flow["code"]: (14, 44), flow["tests"]: (14, 14), flow["script"]: (40, 44), flow["modes"]: (66, 52), flow["plumb"]: (66, 28),
           flow["nb"]: (88, 40), flow["figs"]: (88, 12)},
    edges=[(flow["code"], flow["script"], "used by"), (flow["code"], flow["tests"], "checked by"), (flow["script"], flow["modes"], "writes"),
           (flow["script"], flow["plumb"], "writes"), (flow["modes"], flow["nb"], "saved cache"), (flow["plumb"], flow["nb"], "saved cache"),
           (flow["nb"], flow["figs"], "")],
    highlight=[flow["nb"]], title="Where each file in data/27 comes from", nb=NB, name="data_flow",
    alt="Data flow diagram. The network code is used by a training script and checked by a test. The script writes a table of strengths and "
        "the plumbing tables. This notebook reads both and writes the figures.")
plt.show()
display(Markdown("*Reading it.* Everything to the right of the saved tables runs in seconds with no keys. The training script is the only slow step, about 40 seconds."))
