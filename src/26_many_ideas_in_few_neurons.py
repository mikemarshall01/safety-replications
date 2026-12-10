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
# **AI Safety Replications, part 26**
#
# # Many ideas in few neurons
#
# **How can a small network hold more ideas than it has neurons, and what decides how many it packs in?**
#
# Part 26 of *AI Safety Replications*, in the series *How concepts form*. This replicates [Toy Models of Superposition](https://arxiv.org/abs/2209.10652) (Elhage et al., 2022; [web version](https://transformer-circuits.pub/2022/toy_model/index.html)). It is a small replication on made-up data, not new research. Everything here ran on ordinary computer processors (CPUs), on two machines, and cost nothing. The table below says which machine ran which part.

# %% tags=["status"]
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data/26"
RUN = json.loads((DATA / "run_info.json").read_text())

from IPython.display import Markdown, display

PLAN = RUN["plan"]
PARTS = RUN["parts"]  # per part: the machine, seconds, date and commit that collected it (data/26/parts.json)
MAC_PARTS = [k for k, v in PARTS.items() if v["machine"].startswith("Mac")]
PC_PARTS = [k for k, v in PARTS.items() if v["machine"].startswith("Linux")]
PART_NAMES = {
    "x": "examples",
    "known": "LLC known-answer checks",
    "ct": "c's theory grid (after the bug fix)",
    "ct_first": "c's theory grid (first fit)",
}
names = lambda ks: ", ".join(PART_NAMES.get(k, k) for k in ks)
minutes = lambda ks: round(sum(PARTS[k]["seconds"] for k in ks) / 60)
display(
    Markdown(f"""
| | |
|---|---|
| **Status** | Complete. Version 2, 4 Dec 2026 |
| **Models** | toy networks trained from scratch on made-up sparse features. No language model, no API. |
| **Sizes** | parts a to d: 5 to 200 features squeezed into 1 to 20 numbers. Parts e to g: 6 features into 2, and 20 into 5. |
| **Seeds** | {PLAN["seeds"]} models per setting, each with its own start and its own data draws |
| **Machine 1: Mac** | parts {names(MAC_PARTS)}: about {minutes(MAC_PARTS)} minutes on CPU. An M2 Pro, but that is taken from my notes from the day: the machine was not recorded when these parts ran. |
| **Machine 2: PC** | parts {names(PC_PARTS)}: about {minutes(PC_PARTS)} minutes on CPU, WSL2 Ubuntu on x86_64, recorded when they ran. |
| **Run date** | {RUN["date"]}; PyTorch {RUN["torch"]} on the PC, the Mac's version was not recorded |
| **Cost** | 0 USD |
| **Commit** | {RUN["commit"]} |

Each part comes from one machine only, so no chart mixes the two. The same seed can give slightly different weights on different machines.
""")
)

# %% tags=["analyse"]
import subprocess

import pandas as pd

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

from common.plots import (
    ACCENT,
    INK,
    MUTED,
    SERIES,
    before_after,
    concept_map,
    flow_diagram,
    new_fig,
    safety_map,
    save_fig,
    series_style,
    summary_card,
    use_style,
)
from studies import read26 as r
from studies.figs26 import *  # the drawing helpers: they only read the saved tables

use_style()
NB = "26"
BUILD_CACHE = os.environ.get("BUILD_CACHE") == "1"  # explicit: a missing table is only built when this is set
LIVE = os.environ.get("LIVE") == "1"
assert not LIVE, "This notebook only reads saved tables. Training is in scripts/run_26.py."
PLUMB = DATA / "plumbing"
STAMP_PLUMBING = "PLUMBING TEST, NOT A RESULT"
print("LIVE = False: nothing in this notebook trains a model or calls an API.")


# %% tags=["analyse"]
def load(name: str, folder: Path = DATA) -> dict:
    """Read one saved table (an .npz file) into a dict of arrays. A missing file stops the notebook unless BUILD_CACHE=1."""
    path = folder / f"{name}.npz"
    if not path.exists():
        assert BUILD_CACHE, (
            f"{path.name} is missing. Build it with BUILD_CACHE=1 (it re-trains), or run scripts/run_26.py."
        )
        part = {"c_theory_2_1": "ct", "c_2_1": "c", "c_3_2": "c"}.get(name, name)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.run_26",
                "plumbing" if folder == PLUMB else "real",
                *([] if folder == PLUMB else [part, "--no-info"]),
            ],
            check=True,
        )
    return {k: v for k, v in np.load(path).items()}


# %% [markdown]
# **What this cell does:** gives the reading helpers I use all through the notebook. A feature is *stored* when the length of its column of weights is above 0.5. The length of a feature's column is the size of the arrow the network draws for it.


# %% tags=["analyse"]
def stored_counts(W: np.ndarray) -> np.ndarray:
    """Number of stored features for every model in a stack of weights (..., m, n)."""
    return r.n_stored(W)


def summarise(x: np.ndarray, axis: int = -1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, minimum and maximum over the seed axis."""
    return x.mean(axis), x.min(axis), x.max(axis)


def sparsity_label(S: float) -> str:
    return f"S = {S:g}"


def hash_line(folder: Path, names: list[str]) -> str:
    import hashlib

    return ", ".join(
        f"{n} {hashlib.sha256((folder / n).read_bytes()).hexdigest()[:8]}" for n in names if (folder / n).exists()
    )


# %% tags=["analyse"]
def show_table(df) -> None:
    """Show a DataFrame as a Markdown table (no extra libraries needed)."""
    df = df.reset_index() if df.index.name or not df.index.equals(pd.RangeIndex(len(df))) else df
    head = "| " + " | ".join(str(c) for c in df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "\n".join(
        "| " + " | ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in row) + " |"
        for row in df.itertuples(index=False)
    )
    display(Markdown(head + body))


# %% [markdown]
# ## 1. The short version
#
# I trained thousands of tiny networks to rebuild made-up features through a narrow middle, and read their weights directly. I wrote ten predictions down before the real run. Six held and four did not. Every number below comes from the table in section 13.
#
# - **What held.** When every feature is always on, a network with 5 middle numbers keeps exactly the 5 most important of 20 features. As the features get rarer, it keeps more: 11 of 20 on average when each feature is on 1% of the time. The same network without its ReLU (the step that turns negative numbers into zero) never keeps more than 5. Five equally important rare features squeezed into two numbers spread out as a regular pentagon in all five models. During training, the error drops sharply each time a feature is taken in.
# - **What did not hold.** (1) For one extra feature, I mapped when it is dropped, given its own number, or squeezed in, and compared that map with the answer worked out from the paper's theory. They matched in 71% of cells, not the 80% I predicted. After seeing that, I found a bug in my theory calculation; with it fixed the match is 82%, but the fix came after the result, so the prediction still counts as failed (section 11, part c). (2) The paper finds that, as features get rarer, the room each feature gets pauses at half a number. I saw it near one half at only one of my twelve levels, not two or more. (3) A measure of how complex the solution is, the local learning coefficient (LLC), went up at 20 of 21 moments when a feature was taken in, but by more than my bar (twice its estimated error) at only 6 of the 21. (4) My own idea, "knobs and levers", says early features change what later features do. I tested a toy version: restart training from a saved point with feature 1 switched off. No later feature moved by more than the spread across five models. The two comparison restarts behaved as they should.
# - **What it means.** The basic picture replicates: when features are rare, a small network holds more ideas than it has neurons, and the ReLU makes that possible. The finer claims did not come through cleanly at this size. My toy test of knobs and levers found nothing, and it could only have seen large shifts.

# %% tags=["analyse"]
from IPython.display import Image

KEY_PNG = (ROOT / "figures/26/chart_stored_vs_sparsity.png").read_bytes()  # drawn in part (b); checked there to be the same picture
display(Image(data=KEY_PNG, width=900))

# %% [markdown]
# *Reading it.* This is the key figure, from part (b). The ReLU line (blue) climbs from 5 features stored when every feature is always on to 11 of 20 on average when each is on 1% of the time. The linear line (orange) stays at 5, the number of middle numbers. The rest of the notebook explains how I got it, and the four predictions that did not hold.

# %% [markdown]
# ## 2. The experiment in one picture
#
# **Words I use here, in plain terms.** A *feature* is one thing the network might keep track of. In this notebook each feature is a made-up number, so I know the truth. A *hidden dimension* is one of the few numbers in the middle of the network that has to carry all the features. *Sparsity* is how often a feature is off. *Importance* is how much I care about getting a feature right. The boxes in section 3 explain each of these properly.
#
# **What this cell does:** draws the toy network. Features go in on the left, are squeezed through a few numbers in the middle, and the network tries to rebuild them on the right.


# %% tags=["analyse"]
def toy_workflow_steps() -> list[str]:
    return [
        "Make sparse made-up\nfeatures: each is off\n(S) or 0 to 1",
        "Train the small network\nto rebuild them,\nweighted by importance",
        "Save the weights at\nlog-spaced steps",
        "Read the weights: which\nfeatures are stored, and\nat what angle",
        "Estimate the LLC at\neach saved step",
        "Fork a run: switch one\nearly feature off and\nrestart from a save",
    ]


CONCEPT_NODES = {
    "Feature": (10, 54),
    "Sparsity": (36, 54),
    "Importance": (62, 54),
    "Hidden dimension": (89, 54),
    "Polysemantic\nneuron": (10, 31),
    "Superposition": (38, 31),
    "Interference": (64, 31),
    "Notebooks\n09 and 29": (90, 31),
    "Feature\ndimensionality": (10, 7),
    "Phase change": (34, 7),
    "Knobs and levers\n(my idea)": (61, 7),
    "My research\nprogramme": (90, 7),
}
CONCEPT_EDGES = [
    ("Feature", "Superposition", "more features\nthan numbers"),
    ("Sparsity", "Superposition", "makes it\naffordable"),
    ("Importance", "Superposition", "decides who\ngets stored"),
    ("Hidden dimension", "Interference", "too few for\nall of them"),
    ("Superposition", "Interference", "costs"),
    ("Superposition", "Polysemantic\nneuron", "looks like"),
    ("Superposition", "Phase change", "switches on\nsharply"),
    ("Superposition", "Feature\ndimensionality", "measured by"),
    ("Interference", "Notebooks\n09 and 29", "untangled\nby"),
    ("Phase change", "Knobs and levers\n(my idea)", "the fork reads\nwhen each\nswitches on"),
    ("Knobs and levers\n(my idea)", "My research\nprogramme", "full test\nbelongs here"),
]

# %% tags=["analyse"]
fig = plot_toy_model(n_show=5, m_show=2)
save_fig(
    fig,
    "toy_model",
    "Diagram of the toy network. Five circles on the left are the input features, each mostly zero. Lines join each to two hidden "
    "circles in the middle, labelled h1 and h2, and from there to five circles on the right, the rebuilt features. Under the left half is the rule h equals W x. "
    "Under the right half is x prime equals ReLU of W transpose h plus b.",
    NB,
)
plt.show()

# %% [markdown]
# *Reading it.* The middle has fewer circles than the two sides, so the network cannot give each feature its own. If it stored one feature per middle number it could keep only as many features as it has numbers. The rule under the right half is the whole model: multiply by W, multiply back by W transposed, add a bias b, and cut anything below zero (*ReLU* is "replace negative numbers with zero"). Each column of W is one feature's *arrow*, its direction in the middle.

# %% [markdown]
# ## 3. Why I care
#
# A network has a fixed number of neurons, but the world it models has far more things in it. If each neuron meant exactly one thing, a network could know only as many things as it has neurons. Real networks seem to do better than that, and I want to know how. My concept-formation research asks how an idea comes to exist inside a network, and how I would know when it did. This notebook builds the simplest place where I know the right answer: made-up features, where I can see what the network keeps and what it drops.
#
# I also have an idea of my own that I want a first look at. The box comes first because part (g) tests a small version of it.
#
# <a id="concept-knobs-and-levers-my-idea"></a>
#
# #### Concept: Knobs and levers (my idea)
#
# > **What it is:** my own idea, in my own words: "things you can manipulate or change to change things". My hypothesis is that some early features in a network act as knobs: they change what later features do. This is a hypothesis, not a finding.
# > **How I use it here:** part (g) is a toy test of it. I train a small network, save its full state part-way through, switch one early feature off, and watch when, and at what angle, each later feature forms. I compare that with a fork where nothing changes, and a fork that changes a feature the network never stores.
# > **Why it matters:** if it holds in real models, a few early features would be the place to watch and to steer. The full test belongs to my concept-formation project, not to this notebook. In this toy, any effect can only come from features competing for room, not from one feature being built out of another, so even a clear result here does not show my idea is true.
#
# <a id="concept-feature"></a>
#
# #### Concept: feature
#
# > **What it is:** one thing a network might keep track of, such as "this text is in French". In a real network a feature is thought to be a direction in the numbers inside the model.
# > **How I use it:** here a feature is one made-up number between 0 and 1 that the network must rebuild. I know the true features, so I can check what the network stored.
# > **Why it matters:** if I want to look inside a model for its ideas, I need to know what counts as one.
#
# <a id="concept-hidden-dimension"></a>
#
# #### Concept: hidden dimension
#
# > **What it is:** one of the numbers in the middle of the network. With 2 hidden dimensions, everything the network knows about its inputs has to fit in 2 numbers.
# > **How I use it:** I call the number of them *m* and the number of features *n*. In most runs n is bigger than m.
# > **Why it matters:** m sets how much room there is. The whole question is what happens when n is bigger than m.
#
# <a id="concept-sparsity"></a>
#
# #### Concept: sparsity
#
# > **What it is:** how often a feature is off. I write it S. At S = 0.9 a feature is zero nine times in ten.
# > **How I use it:** every feature in a run has the same S. When S = 0 all features are on all the time (dense).
# > **Why it matters:** real concepts are sparse: most of the time most of them do not apply. Sparsity is what lets features share room, because they are rarely on together.
#
# <a id="concept-importance"></a>
#
# #### Concept: importance
#
# > **What it is:** how much I care about getting one feature right. It multiplies that feature's error in the loss.
# > **How I use it:** feature i has importance 0.7 to the power i, so the first matters most and the later ones fade.
# > **Why it matters:** when there is not enough room, importance decides who gets stored.
#
# <a id="concept-superposition"></a>
#
# #### Concept: superposition
#
# > **What it is:** a model can store far more ideas than it has numbers, by giving each idea its own direction and letting directions overlap a little. It works because most ideas are absent most of the time, like a crowded room where only a few people talk at once.
# > **How I use it:** I count how many features the toy network stores as the features get sparser, and check it against what the paper reports.
# > **Why it matters:** if real models do this, one neuron can respond to several unrelated things, and reading single neurons can mislead. That is why the atlas looks for directions, not neurons.
#
# <a id="concept-interference"></a>
#
# #### Concept: interference
#
# > **What it is:** the price of sharing. When two features share space, a signal on one is partly read as the other.
# > **How I use it:** it shows up as the off-diagonal cells of W transposed times W.
# > **Why it matters:** it is the cost the network weighs against storing one more feature. Sparse features switch on together rarely, so the cost is small.
#
# <a id="concept-polysemantic-neuron"></a>
#
# #### Concept: polysemantic neuron
#
# > **What it is:** a neuron that responds to several unrelated things.
# > **How I use it:** with sparse features, a single hidden number ends up serving several features. In the toy network that is what a polysemantic neuron is.
# > **Why it matters:** it is the reason a single neuron is a poor unit to read in a real model.
#
# **What this cell does:** draws the map of ideas in this notebook, with the neighbouring notebooks and the part of my programme this feeds.

# %% tags=["analyse"]
fig = concept_map(
    nodes=CONCEPT_NODES,
    edges=CONCEPT_EDGES,
    highlight=["Knobs and levers\n(my idea)"],
    title="The ideas in this notebook, its neighbours and my programme",
    nb=NB,
    name="concept_map",
    box_w=16,
    alt="Concept map. Top row: feature, sparsity, importance and hidden dimension. Middle row: polysemantic neuron, superposition, interference and "
    "notebooks 09 and 29. Bottom row: feature dimensionality, phase change, knobs and levers (my idea, highlighted) and my research programme. Arrows show that "
    "features, sparsity and importance lead to superposition, and that the hidden dimension limits it through interference. Superposition costs interference, "
    "which notebooks 09 and 29 untangle; it looks like polysemantic neurons, is measured by feature dimensionality and switches on sharply as a phase change. "
    "The fork reads when each feature switches on, which links the phase change to knobs and levers, and the full test of that belongs to my research programme.",
)
plt.show()

# %% [markdown]
# *Reading it.* Read down the page. Top row: the ingredients I set. Middle: what they produce, and the neighbouring notebooks 09 and 29, which untangle features that share space. Bottom: what I measure and where it leads. My own idea is highlighted at the bottom, because part (g) is its smallest possible test. The full test belongs to my research programme, not to this notebook.

# %% [markdown]
# ## 4. The paper I am replicating
#
# [Elhage et al. 2022](https://arxiv.org/abs/2209.10652) ([web version](https://transformer-circuits.pub/2022/toy_model/index.html)) train small networks to rebuild sparse made-up features through a bottleneck. They find that when features are dense, the network keeps only as many as it has dimensions. When features are sparse, it keeps more than that and stores them in superposition. They find the change from one to the other is sharp, like a phase change in physics. They also find that features settle into set shapes, such as pairs pointing in opposite directions, triangles and pentagons, so each feature gets a simple fraction of a dimension.
#
# What I kept: the model, the loss with an importance for each feature, the sparse made-up features, the ReLU and the linear comparison, the 5-features-in-2-numbers picture, the 20-features-in-5-numbers sweep over sparsity, the phase diagram for one extra feature, and the feature dimensionality. What I changed, and why:
#
# - **Five models per setting.** The paper's phase diagram averages ten models per point and drops the worst. I train five and take the most common answer, to keep the run short on a CPU.
# - **Two machines.** Parts (a), (e), (f), (g), the examples and the LLC known-answer checks ran on a Mac. Parts (b), (c) with its theory grid, and (d) ran on a Windows PC under WSL2 Ubuntu. Each part comes from one machine, and `data/26/parts.json` records which. The Mac was not recorded when its parts ran; I take it from my notes from the day.
# - **My own cut-off for "stored".** A feature counts as stored when the length of its weight column is above 0.5. The paper says a feature is represented when the length of its column is near 1. My line is looser, and I fixed it before any real run.
# - **The paper's own optimiser settings I could not confirm.** The web page does not give them. I used AdamW at a learning rate of 0.001 with a small weight decay, and batches (the number of samples used in one training step) of 1,024 (or 512 for the large grids). Where my picture differs from the paper's, that is one possible reason.
# - **Part (g), the fork, and part (f), the LLC, are my additions.** The paper has no fork. The LLC follows [Chen et al. 2023](https://arxiv.org/abs/2310.06301), who study the same toy model. These two parts are an extension, not a replication.
# - **The weights in parts (e) to (g) start small.** The paper starts from the usual spread. Small starts let me see each feature rise from nothing, so the onset step means something.
# - **Different sparsity levels and sizes.** The paper's 20-in-5 figure runs from 1 − S = 1 down to 0.001 (S up to 0.999). I used S = 0, 0.5, 0.7, 0.8, 0.9, 0.95 and 0.99, so my sparsest level is the paper's fifth of seven. Its five-in-two figure uses 0%, 80% and 90% sparsity; I used 0, 0.7 and 0.95. Its numbers-per-feature plot uses 400 features in 30 numbers on a fine grid from 1/(1 − S) = 1 to 10; I used 200 in 20 on 12 levels from 1 to 200. All my levels were fixed in the pre-registration.

# %% [markdown]
# ## 5. Question, predictions, controls
#
# **The question as a number.** In the toy network, how many features does it store, out of 20, when it has 5 hidden numbers, as the features go from always on to on 1% of the time? And, in part (g), does switching off feature 1 part-way through training move the step at which any later feature joins by more than the spread across five models?
#
# **Predictions, written before the run.** The commit that adds `prereg/2026-12-04-replication-26.md` (5e4bc80) dates them. They stay here as written, including any that turn out wrong. Section 13 reports each as held or not held. For the parts run on the Mac (a, e, f, g), the order of the run and this commit was not recorded; the data was committed 52 minutes after it.
#
# 1. With dense features (S = 0), the ReLU model stores exactly the 5 most important features, in all 5 seeds.
# 2. The number stored rises with sparsity: at S = 0.99 the mean is at least 8 (m + 3), and it never falls by more than 1 between neighbouring levels.
# 3. Five equally important sparse features in two numbers form a pentagon: in at least 4 of 5 seeds all five are stored, with every gap between neighbours within 15 degrees of 72.
# 4. The linear model never stores more than 5, at any sparsity.
# 5. In the 2-features-in-1-number phase diagram all three outcomes appear, and the trained answer matches the theory's in at least 80% of cells.
# 6. In the 200-in-20 model the mean number of hidden numbers per feature (D\*) is within 0.05 of 1 at the densest level, and within 0.05 of 1/2 at two or more levels.
# 7. In training, the loss falls in steps: at least 70% of feature onsets coincide with a loss drop at least 3 times the usual, and the share beats chance by 20 points.
# 8. The LLC rises at those steps: at least 70% of onsets, by more than 2 standard errors; at least 90% of checkpoints have R-hat under 1.1.
# 9. The fork: the unchanged fork matches the original exactly; switching off feature 1 moves at least one later feature by more than the seed spread; switching off a never-stored feature moves none.
# 10. Controls: with importance shuffled the stored features are the most important ones (80% overlap), and the untrained model's loss is at least twice the trained loss.
#
# **What each control rules out.** The table in section 12 pairs each control with the boring explanation it rules out.

# %% tags=["analyse"]
fig = plot_prediction_sketch(m=5)
save_fig(
    fig,
    "chart_prediction_sketch",
    "A sketch of my predictions before the run, for 20 features in 5 numbers, with sparsity from 0 to 0.99 across the bottom and features stored up the side. "
    "A dot at 5 when dense (prediction 1), a shaded band from 8 to 20 at S = 0.99 (prediction 2), and a hatched area from 0 to 5 where the linear model must stay (prediction 4). No data.",
    NB,
)
plt.show()

# %% [markdown]
# *Reading it.* This is what I expected before any real run, drawn from predictions 1, 2 and 4: exactly 5 stored when the features are dense (the dot), at least 8 at S = 0.99 (the shaded band), and the linear model inside the hatched area, at 5 or fewer. The key figure above shows what happened.

# %% [markdown]
# ## 6. Setup
#
# Nothing here trains a model: the training is in `scripts/run_26.py` and the tables it saved are in `data/26/`. Parts are lettered (a) to (g), and each is one section of results below.
#
# | Part | Question | Size |
# |---|---|---|
# | (a) | What does the network keep when 5 features go through 2 numbers? | n = 5, m = 2, three sparsity levels |
# | (b) | How many does it keep as the features get sparser? | n = 20, m = 5, seven sparsity levels |
# | (c) | When does one extra feature get stored, and how? | n = 2, m = 1 and n = 3, m = 2, a 20 by 20 grid |
# | (d) | What share of a number does each feature get? | n = 200, m = 20 |
# | (e) | How does the network arrive at its answer during training? | n = 6, m = 2, 37 distinct log-spaced steps (40 values rounded to whole steps, three repeat) plus step 0 |
# | (f) | Does the local learning coefficient (LLC) see those steps? | the same saved steps |
# | (g) | What happens to later features if I switch an early one off? | n = 20, m = 5, forked from a saved state |
#
# **What this cell does:** draws the steps of the whole notebook as six numbered boxes.

# %% tags=["analyse"]
fig = flow_diagram(
    toy_workflow_steps(),
    title="Make features, train, save, read the weights, measure complexity, fork",
    nb=NB,
    name="setup",
    rows=2,
    highlight=3,
    alt="Flow diagram with six numbered boxes in two rows. 1: make sparse made-up features, each off with probability S or a number from 0 to 1. "
    "2: train the small network to rebuild them, weighted by importance. 3: save the weights at log-spaced steps. 4: read the weights to see which "
    "features are stored and at what angle, highlighted. 5: estimate the local learning coefficient at each saved step. 6: fork a run by switching "
    "one early feature off and restarting from a saved step.",
)
plt.show()

# %% [markdown]
# *Reading it.* Box 4 is where the findings come from: I read the weights directly, because I know what every feature should look like. Boxes 5 and 6 are the later parts: a measure of how complex the solution is, and a small intervention.
#
# **What this cell does:** puts every size, seed and threshold in one place.

# %% tags=["analyse"]
LLC_WORDS = {
    "lr": "step size",
    "gamma": "pull to the start",
    "nbeta": "inverse temperature",
    "chains": "chains",
    "steps": "steps per chain",
    "burn_in": "burn-in steps",
    "batch": "batch size",
    "n_data": "data points",
}
CONFIG = [
    ("a feature is stored when its column is longer than", f"{r.STORED:g}"),
    ("two features share a direction when the cosine between them is at least", f"{r.SHARES:g}"),
    ("random seed", RUN["seed"]),
    ("models per setting", PLAN["seeds"]),
    ("importance of feature i", "0.7 to the power i, so feature 1 matters most"),
    ("optimiser", "AdamW, learning rate 0.001, weight decay 0.01"),
    ("fork in part (g): restart step, and total steps", f"{PLAN['g_fork']} and {PLAN['g_steps']}"),
    ("LLC sampler in part (f)", ", ".join(f"{LLC_WORDS[k]} {v:g}" for k, v in RUN["llc_settings"].items())),
]
show_table(pd.DataFrame(CONFIG, columns=["setting", "value"]))


# %% [markdown]
# ## 7. Data
#
# The data is made up, and that is the point: I know every feature's true value. Each sample is a row of n numbers. Each number is 0 with probability S, and otherwise a random value between 0 and 1.
#
# **What this cell does:** loads twelve example samples at four sparsity levels (saved once, from a fixed seed) and draws each as a strip: one row per sample, one column per feature, dark for a larger value, white for zero.

# %% tags=["collect"]
ex = load("examples")
print("examples.npz:", hash_line(DATA, ["examples.npz"]))


def plot_examples(ex: dict):
    fig, axes = new_fig("full", ncols=len(ex["S"]), sharey=True)
    for ax, s, x in zip(axes, ex["S"], ex["x"]):
        ax.imshow(x, cmap="Blues", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_title(f"S = {s:g}", fontsize=8)
        ax.set_xlabel("feature", fontsize=7)
        ax.set_xticks([0, 9, 19], [1, 10, 20])
    axes[0].set_ylabel("sample (12 shown)", fontsize=7)
    fig.suptitle(
        "At S = 0.99 almost every entry is zero: a sample is a few features, not a crowd",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=10,
    )
    return fig


fig = plot_examples(ex)
save_fig(
    fig,
    "data_examples",
    "Four heat strips of twelve made-up samples with twenty features each, at sparsity 0, 0.7, 0.9 and 0.99. At 0 every cell is shaded. "
    "At 0.7 about a third are shaded. At 0.9 about one in ten. At 0.99 only a handful of cells in the whole strip are shaded.",
    NB,
)
plt.show()

# %% [markdown]
# *Reading it.* Left to right the strips get emptier. The left strip is the dense case: every feature is on in every sample. The right strip is the sparse case, where a sample mentions only one or two features.
#
# **What this cell does:** checks the generator on 100,000 samples per level. The share of zeros should equal S, and the non-zero values should average 0.5.

# %% tags=["analyse"]
import pandas as pd

chk = pd.DataFrame(
    {
        "S": ex["S"],
        "share of zeros": ex["zero_share"].round(4),
        "mean of the non-zero values": ex["nonzero_mean"].round(4),
    }
)
show_table(chk)
assert np.allclose(ex["zero_share"], ex["S"], atol=0.003) and np.allclose(ex["nonzero_mean"], 0.5, atol=0.01), (
    "the generator is off"
)
print("Check passed: the zero share matches S and the non-zero mean is 0.5.")

# %% [markdown]
# ## 8. Does the pipeline work?
#
# Before any real run I proved the whole pipeline on something tiny, where the right answer is planted. This is the *plumbing test*: it shows the pipeline finds a planted answer, and that the pieces that should do nothing do nothing.
#
# **The planted answer.** Three features with importance 1, 0.5 and 0.25, dense (S = 0), squeezed into two numbers. The network can keep only two. The two most important are features 1 and 2, so W transposed times W must come out within 0.1 of the matrix with 1, 1, 0 down the diagonal and zeros elsewhere. The linear model (no ReLU) must give the same answer: it keeps the top two directions of the importance-weighted data. Both train at a fixed learning rate on a fixed set of 65,536 samples until the loss changes by under one part in a million over 500 steps, capped at 20,000 steps. A run that hits the cap is reported as "not converged", not as a wrong answer.

# %% tags=["analyse"]
kn3 = json.loads((PLUMB / "known_answer_n3.json").read_text())
rows = [
    {
        "model": k,
        "converged": v["converged"],
        "steps": v["steps"],
        "largest error in W^T W": round(v["max_abs_error"], 4),
        "within 0.1": v["max_abs_error"] < 0.1,
    }
    for k, v in kn3.items()
]
show_table(pd.DataFrame(rows))
assert all(x["within 0.1"] and x["converged"] for x in rows)
err_kn3 = max(v["max_abs_error"] for v in kn3.values())
fig = plot_known_answer(kn3)
save_fig(
    fig,
    "known_answer",
    "Three small three by three heatmaps side by side, each cell labelled with its value. Left: the planted answer, 1, 1 and 0 down the diagonal "
    f"and 0 elsewhere. Middle: W transposed times W of the ReLU model. Right: the same for the linear model. Both match the planted answer; the largest error is {err_kn3:.3f}.",
    NB,
)
plt.show()

# %% [markdown]
# *Reading it.* Both models keep features 1 and 2 at full length and drop feature 3, within 0.002 of the planted answer. This is also the first "no effect" case: with dense features the ReLU adds nothing over the linear model.
#
# **What this cell does:** shows the known-answer checks for the LLC sampler (part f), run with the same settings as the real estimates. The first is notebook 14's check. The second is a bowl-shaped loss with the same number of weights as my model, where the true LLC is half the number of weights. The pull towards the starting point (*localisation*) lowers the answer by a known factor, so I compare with that.

# %% tags=["analyse"]
ka = json.loads((DATA / "known_answer.json").read_text())
q = ka["quadratic"]
show_table(
    pd.DataFrame(
        [
            {
                "check": "notebook 14's four-weight loss",
                "true LLC": ka["toy_14"]["true"],
                "estimate": round(ka["toy_14"]["estimate"], 3),
                "relative error": round(ka["toy_14"]["rel_error"], 3),
                "R-hat": round(ka["toy_14"]["rhat"], 3),
            },
            {
                "check": f"bowl with {int(2 * q['true'])} weights (expect {q['expected_with_localisation']:.2f} after localisation)",
                "true LLC": q["true"],
                "estimate": round(q["estimate"], 3),
                "relative error": round(q["rel_error"], 3),
                "R-hat": round(q["rhat"], 3),
            },
        ]
    )
)

# %% [markdown]
# **What this cell does:** runs every chart in this notebook once on the plumbing data (toy sizes, two models per setting, a few hundred steps) and saves each with a grey stamp, "PLUMBING TEST, NOT A RESULT". The real charts come in section 11.


# %% tags=["analyse"]
def plumbing_figures() -> dict:
    a, b, e, f, g, d = (load(n, PLUMB) for n in ("a", "b", "e", "f", "g", "d"))
    figs = {
        "chart_stored_vs_sparsity": plot_stored_vs_sparsity(b, b["W_relu"].shape[2]),
        "chart_wtw_across_sparsity": plot_wtw_across_sparsity(b),
        "annotated_wtw": plot_wtw_annotated(b["W_relu"][-1, 0], b["S"][-1]),
        "before_after_directions": plot_before_after_directions(a),
        "annotated_pentagon": plot_pentagon(a)[0],
        "chart_phase": plot_phase(load("c_2_1", PLUMB), load("c_theory_2_1", PLUMB), load("c_3_2", PLUMB))[0],
        "chart_dimensionality": plot_dimensionality(d, *dimensionality_tables(d)),
        "chart_dynamics": plot_dynamics(e)[0],
        "chart_llc": plot_llc(f, e),
        "before_after_fork": plot_fork(fork_tables(g)),
    }
    for name, fig in figs.items():
        plumbing_title(fig, name)
        save_fig(
            fig,
            name,
            f"A plumbing-test version of the chart '{name}' on toy-size data, with a grey stamp.",
            f"{NB}/plumbing",
            stamp=STAMP_PLUMBING,
        )
    return figs


pfigs = plumbing_figures()
print("drawn and saved to figures/26/plumbing:", ", ".join(pfigs))
for name in ("chart_phase", "before_after_fork"):
    display(pfigs[name])
for fig in pfigs.values():
    plt.close(fig)

# %% [markdown]
# *Reading it.* These are rough on purpose: two models, 300 steps. They prove every chart draws from the saved files and nothing else. The two shown are the ones with the most moving parts, the phase diagram and the fork.

# %% [markdown]
# ## 9. The real run
#
# Training is in `scripts/run_26.py`. It ran on two machines, on CPU only; the cell below lists each part with its machine, time and commit. It saved one small table (an `.npz` file, a bundle of arrays) per part into `data/26/`. This notebook reads those tables and trains nothing. Every model in a batch is independent: I train many at once as one block of numbers, and a test (`tests/test_26_toy.py`) checks that changing one model's weights leaves another's gradient unchanged.
#
# **What this cell does:** the *collect* step. It loads each saved table. A missing table is only rebuilt when `BUILD_CACHE=1`; otherwise the notebook stops, so a result can never be silently recomputed. It prints a short hash of each file.
#
# After the collect step, a diagram shows which step made which file.

# %% tags=["collect"]
TABLES = ["a", "b", "c_2_1", "c_theory_2_1_first", "c_theory_2_1", "c_3_2", "d", "e", "f", "g"]
T = {name: load(name) for name in TABLES}
files = [f"{n}.npz" for n in TABLES]
for fn in files:
    print(f"{fn:20s} {(DATA / fn).stat().st_size / 1e3:8.0f} kB   hash {hash_line(DATA, [fn]).split()[-1]}")
print("saved fork state:", (DATA / "g_fork_state.pt").name, f"{(DATA / 'g_fork_state.pt').stat().st_size / 1e3:.0f} kB")
show_table(
    pd.DataFrame(
        [
            {
                "part": PART_NAMES.get(k, k),
                "machine": v["machine"].split(". Inferred")[0],
                "seconds": v["seconds"],
                "date": v["date"],
                "commit": v["commit"],
            }
            for k, v in PARTS.items()
        ]
    )
)

# %% tags=["analyse"]
flow = {
    "gen": "made-up sparse\nfeatures",
    "train": "scripts/run_26.py\ntraining (CPU)",
    "tables": "data/26/*.npz\nsaved tables",
    "state": "g_fork_state.pt\nweights, optimiser,\nrandom state",
    "llc": "LLC sampler\n(devinterp)",
    "nb": "This notebook\nreads and plots",
    "figs": "figures/26\nand alt.json",
}
fig = concept_map(
    nodes={
        flow["gen"]: (10, 42),
        flow["train"]: (35, 42),
        flow["tables"]: (61, 42),
        flow["state"]: (35, 14),
        flow["llc"]: (61, 14),
        flow["nb"]: (89, 42),
        flow["figs"]: (89, 14),
    },
    edges=[
        (flow["gen"], flow["train"], ""),
        (flow["train"], flow["tables"], ""),
        (flow["train"], flow["state"], "saved at the fork,\nthen restarted from"),
        (flow["tables"], flow["llc"], "reads saved steps,\nwrites the LLC table"),
        (flow["tables"], flow["nb"], ""),
        (flow["nb"], flow["figs"], ""),
    ],
    highlight=[flow["nb"]],
    title="Where each file in data/26 comes from",
    nb=NB,
    name="data_flow",
    box_w=19,
    alt="Data flow diagram. Made-up sparse features feed the training script, which writes saved tables and, at the fork, a state file that the fork restarts from. "
    "The LLC sampler reads saved steps and writes an LLC table. This notebook reads the tables and writes the figures.",
)
plt.show()

# %% [markdown]
# *Reading it.* Read the top row from left to right: the training script makes the saved tables, and this notebook reads them and writes the figures. Below: the fork's saved state, which part (g) restarts from, and the LLC sampler, which reads saved steps and writes its own table. Nothing in this notebook trains a model.

# %% [markdown]
# ## 10. Checking the grader
#
# There is no judge or grader in this notebook. The "grader" is my own reading of the weights, and its definitions are fixed in the pre-registration and checked on shapes with known answers in the test file: a pentagon gives each feature 2/5 of a dimension, antipodal pairs give 1/2, and a block of right angles gives 1.

# %% [markdown]
# ## 11. Results
#
# One short section per part. Under every chart: what it shows, and what to notice. "Seeds" below means the five models in each setting.
#
# ### Part (a): five features in two numbers

# %% tags=["analyse"]
a = T["a"]
n_lo, n_hi = int(stored_counts(a["W"][0, 0])), int(stored_counts(a["W"][-1, 0]))
fig = plot_before_after_directions(a)
save_fig(
    fig,
    "before_after_directions",
    "Two panels of arrows from the origin in a plane, with a dotted unit circle. Left: dense features, where two blue arrows point at "
    "right angles and the rest are grey and short. Right: sparse features, where more blue arrows fan out around the circle. "
    f"{n_lo} stored with dense features, {n_hi} with sparse features (S = {a['S'][-1]:g}).",
    NB,
)
plt.show()

# %% [markdown]
# *Reading it.* Left: with dense features the network keeps two features at right angles and drops the other three (grey, not stored). Right: with sparse features it keeps more than two, and they can no longer all be at right angles (model 0 of 5; the table below has all five).
#
# **What this cell does:** the same five features, now all equally important and sparse (S = 0.95). If there is no reason to prefer one, the network should spread them evenly, as a pentagon.

# %% tags=["analyse"]
fig, gaps, cosines = plot_pentagon(a)
save_fig(
    fig,
    "annotated_pentagon",
    "Left: five blue arrows in a plane, numbered, about equally spaced around a dotted circle. Right: a bar chart of the cosine between each of "
    f"the ten pairs: five neighbouring pairs at {max(cosines):+.2f}, a small leak, and five far pairs at {min(cosines):+.2f}, cut off by the ReLU.",
    NB,
)
plt.show()

# %% [markdown]
# *Reading it.* Left: the arrows of one model, 72 degrees apart. Right: the cosine between each pair of arrows. Neighbours point partly the same way (+0.31), so a signal on one leaks a little into the rebuild of the other: that is the interference. Pairs two steps apart point partly opposite ways (-0.81). The ReLU cuts that negative leak to zero, which is why five arrows in two numbers can work at all.


# %% tags=["analyse"]
def pentagon_ok(W: np.ndarray, tol: float = 15.0) -> bool:
    """All five stored, and every gap between neighbouring arrows within `tol` degrees of 72."""
    if (r.norms(W) <= r.STORED).any():
        return False
    ang = np.sort(np.degrees(np.arctan2(W[1], W[0])) % 360)
    gaps = np.diff(np.append(ang, ang[0] + 360))
    return bool(np.all(np.abs(gaps - 360 / W.shape[1]) <= tol))


pent = [pentagon_ok(W) for W in a["W_equal"]]
levels_a = list(a["S"])
tab_a = pd.DataFrame(
    {f"S = {s:g}": stored_counts(a["W"][i]) for i, s in enumerate(levels_a)},
    index=[f"seed {k}" for k in range(a["W"].shape[1])],
)
tab_a["equal importance, S = 0.95"] = stored_counts(a["W_equal"])
show_table(tab_a)
print(f"Regular pentagon (all five stored, gaps within 15 degrees of 72): {sum(pent)} of {len(pent)} seeds.")

# %% [markdown]
# ### Part (b): twenty features in five numbers
#
# **What this cell does:** counts the stored features at each of seven sparsity levels, for the ReLU model and the linear model (same maths without the ReLU). The line is the mean of five seeds and the band runs from the lowest to the highest.

# %% tags=["analyse"]
b = T["b"]
m_b = b["W_relu"].shape[2]
fig = plot_stored_vs_sparsity(b, m_b)
save_fig(
    fig,
    "chart_stored_vs_sparsity",
    "Line chart of the number of features stored against sparsity from 0 to 0.99. The ReLU line rises from 5 at S equal to 0 "
    "to 11 at S equal to 0.99 and never falls. The linear line stays at 5. A dotted line marks the 5 hidden numbers. Bands show lowest to highest over five seeds. "
    "Collected on the PC.",
    NB,
    key=True,
)
plt.show()
# Section 1 showed the saved copy, which the build stores with a reduced colour palette, so compare pixels, allowing
# under 0.1% of them to move by more than the palette's rounding.
import io
from PIL import Image as PILImage
key_old, key_new = (np.asarray(PILImage.open(io.BytesIO(b)).convert("RGB"), dtype=int) for b in (KEY_PNG, (ROOT / "figures/26/chart_stored_vs_sparsity.png").read_bytes()))
assert key_old.shape == key_new.shape and (np.abs(key_old - key_new).max(-1) > 32).mean() < 0.001, \
    "The key chart changed since section 1 showed it: run the notebook once more."

# %% [markdown]
# *Reading it.* The ReLU line (blue) starts at 5 when every feature is always on and climbs to 11 on average at S = 0.99, never falling from one level to the next. The band runs from the lowest to the highest of five seeds. The linear line (orange) stays on the dotted line at 5 at every sparsity. The table below has the numbers.

# %% [markdown]
# **What this cell does:** draws one W transposed times W heatmap from the first ReLU model at S = 0.9, with the stored features (diagonal) and the interference (off-diagonal) pointed out.

# %% tags=["analyse"]
k90 = int(np.argmin(np.abs(b["S"] - 0.9)))
fig = plot_wtw_annotated(b["W_relu"][k90, 0], b["S"][k90])
save_fig(
    fig,
    "annotated_wtw",
    "A twenty by twenty heatmap in blue and orange for one model at sparsity 0.9. The first nine diagonal cells, the most important features, "
    "are blue (about 1, fully stored) and the other eleven are blank. Several off-diagonal cells are orange, about minus 1: those features are stored as "
    "opposite pairs. Notes point to the diagonal as how strongly each feature is stored, and to the largest off-diagonal cell, features 4 and 5 at minus 1.01, as "
    "interference. Collected on the PC.",
    NB,
)
plt.show()

# %% [markdown]
# *Reading it.* Each row and column is one feature, most important first. Blue cells on the diagonal are features the model stores (about 1 means fully stored); this model stores the first nine. Orange cells off the diagonal, near minus 1, are pairs stored pointing in opposite directions, a cheap way for two features to share a number. Everything after feature 9 is blank: not stored.

# %% [markdown]
# **What this cell does:** the seven W transposed times W heatmaps side by side, from S = 0 to S = 0.99.

# %% tags=["analyse"]
fig = plot_wtw_across_sparsity(b)
save_fig(
    fig,
    "chart_wtw_across_sparsity",
    "Seven small twenty by twenty heatmaps in a row, for sparsity from 0 to 0.99. At 0 only five diagonal cells are blue. As sparsity rises "
    "more diagonal cells turn blue, about 11 at 0.99, and orange off-diagonal cells near minus 1 appear beside them, marking opposite pairs. Collected on the PC.",
    NB,
)
plt.show()

# %% [markdown]
# *Reading it.* Each small square is the same kind of map as above, for one sparsity level and the first seed only. Read left to right: the blue diagonal gets longer as features get rarer, from 5 at S = 0 to 11 at S = 0.99, and orange opposite-pair cells appear beside it. At S = 0.99 there are also paler cells: some features overlap a little without being exact opposites.

# %% tags=["analyse"]
cnt_relu, cnt_lin = stored_counts(b["W_relu"]), stored_counts(b["W_linear"])
tab_b = pd.DataFrame(
    {
        "S": b["S"],
        "ReLU, mean": cnt_relu.mean(1).round(1),
        "ReLU, lowest": cnt_relu.min(1),
        "ReLU, highest": cnt_relu.max(1),
        "linear, mean": cnt_lin.mean(1).round(1),
        "linear, highest": cnt_lin.max(1),
    }
)
show_table(tab_b)
dense_ok = all(set(np.flatnonzero(r.norms(W) > r.STORED)) == set(range(m_b)) for W in b["W_relu"][0])
print("Dense (S = 0) ReLU models store exactly the top", m_b, "features in every seed:", dense_ok)

# %% [markdown]
# ### Part (c): when does one extra feature get stored?
#
# <a id="concept-phase-change"></a>
#
# #### Concept: phase change
#
# > **What it is:** a sudden shift from one regime to another, like water freezing. Before and after look different, and the change is quick compared with the time spent in either.
# > **How I use it:** I ask whether the toy network's answer jumps as sparsity or importance crosses a line, instead of sliding smoothly.
# > **Why it matters:** if large models have capabilities that appear suddenly, I would want a way to see them forming. A phase change in a toy model is the place to learn what such a signal looks like.
#
# **What this cell does:** trains a 20 by 20 grid of small networks, five seeds each, as one batched block. The first feature has importance 1. The *extra* feature (the last one) has a relative importance from 0.1 to 10. Every feature is on a share of the time from 1 (always) down to 0.01. Each cell is coloured by what happened to the extra feature: *not stored*, given *its own dimension*, or stored in *superposition* (its arrow points within about 72 degrees of another stored feature's arrow, or of that arrow reversed: the cosine between them, ignoring its sign, is 0.3 or more). When the five models split evenly, the tie goes to the answer listed first (not stored, then own dimension, then superposition); 4 cells are tied, and the other choice gives 72% and 83% in the comparisons below. The second and third panels are the paper's own comparison, worked out from its theory: for each cell, the best loss I can reach with three fixed shapes, one that drops the extra feature, one that gives it its own number, and one that stores the two as an opposite pair.

# %% tags=["analyse"]
c21, c32, th_first, th = T["c_2_1"], T["c_3_2"], T["c_theory_2_1_first"], T["c_theory_2_1"]
fig, p21, ag21, p32, ag32 = plot_phase(c21, th, c32, theory_first=th_first)
agree = float((p21 == th_first["phase"]).mean())  # pre-registered test: the first collection
agree_fixed = float((p21 == th["phase"]).mean())  # after a bug fix made after seeing the first result
save_fig(
    fig,
    "chart_phase",
    "Four colour grids, each 20 by 20, with importance of the extra feature across the bottom from 0.1 to 10 and how often a feature is on up the side. "
    "Colours: grey not stored, orange own dimension, blue superposition. First: trained networks with 2 features in 1 number. In the bottom rows, where features are often on, "
    "the left half is grey and the right half orange; higher up, where features are rare, most cells are blue, with scattered grey and orange cells. Second: my first theory grid, "
    f"which is blue almost everywhere, even in the bottom row, because of a bug explained in the text: {agree:.0%} match. Third: the theory grid after the bug fix, grey on the left "
    f"and orange on the right in the bottom rows and blue higher up, a close match to the first panel's layout: {agree_fixed:.0%} match. Fourth: trained networks with 3 features in 2 numbers, a similar pattern to the first panel with more "
    "orange towards high importance. All collected on the PC.",
    NB,
)
plt.show()

# %% [markdown]
# *Reading it.* First panel: in the bottom rows, where features are on most of the time, the extra feature is dropped when it matters less than the first and gets its own number when it matters more. Higher up, where features are rare, it is mostly squeezed in, as the paper finds. The edge between "dropped" and "own number" at the bottom is sharp. Higher up the picture is speckled: some cells flip between answers, and my five models agree with their most common answer 86% of the time. Last panel: the bigger case shows the same three outcomes in a similar layout.
#
# The second panel, my first theory grid, has a bug that I found only after I saw the result. It shows superposition even in the bottom row, where every feature is always on. The paper says plainly that "sparsity is necessary for superposition to occur", and my own trained networks agree. The bug was in how I fitted the theory grid. In each fixed shape, a feature the shape leaves out can only be guessed by its bias, a constant the network adds. My fit started that bias at zero. At zero the ReLU blocks the signal that training uses to adjust it, so it stayed at zero instead of moving to the feature's average. The best constant guess is the feature's average, and trained networks do find it: in part (b), the dense models' dropped features all have a bias of about 0.5, the average of a feature that is always on. So the first grid charged the two "throw one away" shapes too much, and it picked superposition too often.
#
# I fixed the fit by starting each bias at its feature's average, and ran the grid again. That is the third panel. The fix, and the fact that I made it after seeing the first result, are recorded as a dated change in the pre-registration before the new grid was collected. The first grid is kept in `data/26/c_theory_2_1_first.npz`.
#
# **Beside the paper's diagram.** The paper's 2-in-1 diagram ([Superposition as a Phase Change](https://transformer-circuits.pub/2022/toy_model/index.html#phase-change)) puts dense features at the top. Mine puts them at the bottom, so turn mine upside down to compare. In the paper, the dense end splits at importance 1 into 'not represented' on the left and 'dedicated dimension' on the right. Below a dome-shaped edge, from about 0.17 of the time on at importance 0.1 and 10 up to about 0.6 at importance 1, every cell is superposition (read by eye from the paper's figure). My trained grid has the same split at the dense end and an edge in about the same place on the left (0.18 at importance 0.1). The main difference is below the edge. 37 of my 200 cells where features are on under 10% of the time are not superposition (23 not stored, 14 own dimension), while the paper's are all superposition. In 35 of those 37 cells at least one of my five models did store the extra feature in superposition, and in all 35 that model had the lowest loss (a check added after seeing the data). So the speckle comes from models that stopped in a worse arrangement. The paper trains ten models per point and drops the one with the highest loss; I train five and take the most common answer, with my own optimiser settings and 8,000 steps. Those are the likely reasons; I did not test which.
#
# **What this cell does:** compares the trained 2-in-1 grid with the first theory grid, which is the pre-registered test, and then with the grid after the bug fix. As a cross-check, it also repairs the first grid by hand. A left-out feature guessed as 0 costs its importance times its average squared value; guessed as its average, it costs its importance times its variance. I subtract the difference and compare the repaired grid with the re-run one.

# %% tags=["analyse"]
share = lambda p: {PHASES[i]: round(float((p == i).mean()), 3) for i in range(3)}
print(
    f"PRE-REGISTERED TEST, first theory grid: the modal trained phase matches the theory's in {agree:.0%} of the 400 cells."
)
print(
    f"AFTER A BUG FIX MADE AFTER SEEING THE FIRST RESULT (post hoc): matches the re-collected theory grid in {agree_fixed:.0%} of the 400 cells."
)
print(
    "Share of cells in each phase, trained 2-in-1:",
    share(p21),
    "| first theory:",
    share(th_first["phase"]),
    "| fixed theory:",
    share(th["phase"]),
    "| trained 3-in-2:",
    share(p32),
)
print(
    f"Superposition in the always-on row: first theory {int((th_first['phase'][0] == 2).sum())} of 20 cells, fixed theory {int((th['phase'][0] == 2).sum())} of 20."
)
print(f"Mean share of seeds that agree with the modal answer: 2-in-1 {ag21.mean():.0%}, 3-in-2 {ag32.mean():.0%}")
dropped_bias = b["b_relu"][0][r.norms(b["W_relu"][0]) <= r.STORED]
print(
    f"Part (b), dense models: bias of the {dropped_bias.size} dropped features, lowest to highest: {dropped_bias.min():.3f} to {dropped_bias.max():.3f}"
)
mean_sq = (
    th_first["density"] / 2
) ** 2  # squared mean of a feature that is on a share `density` of the time, uniform on 0 to 1 when on
L_hand = th_first["loss"].copy()
L_hand[:, :, 0] -= th_first["rel"][None, :] * mean_sq[:, None]  # shape [1, 0]: the extra feature is thrown away
L_hand[:, :, 1] -= mean_sq[:, None]  # shape [0, 1]: the first feature (importance 1) is thrown away
th_hand = L_hand.argmin(-1)
agree_hand = float((p21 == th_hand).mean())
print(
    f"Cross-check: first grid corrected by hand {agree_hand:.0%} against re-collected {agree_fixed:.0%}; the two theory grids differ in {int((th_hand != th['phase']).sum())} of 400 cells; "
    f"largest loss difference {np.abs(L_hand - th['loss']).max():.4f}."
)
dense_rows, rare_rows = th["density"] > 0.5, th["density"] < 0.1
dis = {
    k: (int((p21 != t_["phase"])[dense_rows].sum()), int((p21 != t_["phase"])[rare_rows].sum()))
    for k, t_ in (("first", th_first), ("fixed", th))
}
print(
    f"Cells that disagree, rows where features are on over half the time ({int(dense_rows.sum() * 20)} cells): first grid {dis['first'][0]}, fixed grid {dis['fixed'][0]}; "
    f"rows where they are on under 10% of the time ({int(rare_rows.sum() * 20)} cells): first {dis['first'][1]}, fixed {dis['fixed'][1]}."
)
fig = plot_agreement(p21, th_first, th)
save_fig(
    fig,
    "chart_agreement",
    "Two 20 by 20 grids with the same axes as the phase chart. Each cell is light where the trained 2-in-1 answer matches the theory grid and black where it "
    f"does not. Left: against the first theory grid, {agree:.0%} match, with a solid black band in the dense rows at the bottom. Right: against the grid after the fix, "
    f"{agree_fixed:.0%} match: the always-on row now agrees, only {dis['fixed'][0]} of the {int(dense_rows.sum() * 20)} cells where features are on over half the time still differ, and the other black cells are scattered through the middle and upper rows, where features are rarer.",
    NB,
)
plt.show()

# %% [markdown]
# *Reading it.* Against the first grid, the pre-registered test, the match is 71%, below the 80% I predicted. Against the grid after the bug fix, it is 82%. Correcting the first grid's saved losses by hand gives the same phase in every one of the 400 cells, so the fix did what I expected and nothing else. The losses themselves differ by at most about 0.03, in cells far from any boundary, where the fitted bias had not quite reached its best value in 1,500 steps. The 82% is the better description of how close my trained networks are to the paper's theory. The 71% is the pre-registered result, and the verdict in section 13 uses it.

# %% [markdown]
# ### Part (d): what share of a number does each feature get?
#
# <a id="concept-feature-dimensionality"></a>
#
# #### Concept: feature dimensionality
#
# > **What it is:** how much of a dimension one feature gets. If two features share one direction as an opposite pair, each gets half a dimension. If five features share two dimensions as a pentagon, each gets two fifths.
# > **How I use it:** for each stored feature I take its squared length and divide it by how much it overlaps every feature, itself included (the paper's definition). A feature with a direction of its own scores 1; one that shares a line with an opposite partner scores 1/2. *D\** is the whole model's version: hidden numbers divided by the total squared length of all the feature columns.
# > **Why it matters:** the paper finds the values do not spread smoothly. They stick at simple fractions, which means the network chooses from a short list of shapes.
#
# **What this cell does:** trains 200 features in 20 numbers at twelve sparsity levels, five seeds each, and plots D\* and each stored feature's own share against how sparse the features are. The dotted lines are the fractions that simple shapes give: 1 (right angles), 3/4 (tetrahedron), 2/3 (triangle), 1/2 (opposite pair), 2/5 (pentagon), 3/8 (square antiprism).

# %% tags=["analyse"]
d = T["d"]
dstar, per = dimensionality_tables(d)
fig = plot_dimensionality(d, dstar, per)
save_fig(
    fig,
    "chart_dimensionality",
    "Two panels against how sparse the features are, on a log axis. Left: the number of hidden numbers per feature, D star, falling from 1 at dense "
    "features to about 0.06 at the sparsest level, with no flat stretch; dotted lines mark 1 and one half, and the curve crosses one half once. Right: dots for each stored "
    "feature's own share of a dimension, tightly bunched at each sparsity level and falling with it, with dotted lines at 1, 3/4, 2/3, 1/2, 2/5 and 3/8. Collected on the PC.",
    NB,
)
plt.show()

x_d = 1 / d["density"]
tab_d = pd.DataFrame(
    {
        "1 / (1 - S)": x_d.round(1),
        "D*, mean": dstar.mean(1).round(3),
        "D*, lowest": dstar.min(1).round(3),
        "D*, highest": dstar.max(1).round(3),
        "features stored per model": stored_counts(d["W"]).mean(1).round(1),
    }
)
show_table(tab_d)
near_half = int((np.abs(dstar.mean(1) - 0.5) <= 0.05).sum())
print(
    f"Levels where the mean D* is within 0.05 of 1/2: {near_half}. Levels where it is within 0.05 of 1: {int((np.abs(dstar.mean(1) - 1) <= 0.05).sum())}."
)

# %% [markdown]
# *Reading it.* Left: one point per sparsity level, the mean of five models (the band from lowest to highest is too narrow to see). It passes 1/2 once, at the third level, and keeps falling. Right: each dot is one stored feature. At each level the dots bunch tightly. At the third level they sit on 1/2; at the fourth they split between about 1/2, 2/5 and 3/8; from the fifth level on they fall below every dotted fraction. The table gives the numbers.
#
# D\* starts at 1 when features are always on, as predicted. Then it falls steadily, to about 0.06 at the sparsest level. It passes 1/2 at one level (0.51) and drops straight through. The paper, with 400 features in 30 numbers (I used 200 in 20), finds the curve is "sticky" at 1 and 1/2: it stays at 1/2 over a range of sparsity, because features pair up as opposites. The paper's pause runs from about 2.5 to 3.7 on this axis, narrower than the gap between my levels, so only one level (2.6) could land in it. There D\* is 0.51, as in the paper. Prediction 6 needed two levels near 1/2, so it did not hold, but my grid could not have shown the pause either way. Each stored feature's own share (right panel) is tightly bunched at each level, and at the level where D\* is 0.51 the shares sit at 1/2, the opposite-pair value. Two cautions: my sparsity grid is coarse, so a short pause could fall between levels; and in the dense case almost no feature passes my 0.5 line, because with equal importance the network spreads its 20 numbers thinly over all 200 features.

# %% [markdown]
# ### Part (e): how the network arrives at its answer
#
# <a id="concept-checkpoint"></a>
#
# #### Concept: checkpoint
#
# > **What it is:** a saved copy of a model's weights at one moment in training, like a save point in a video game.
# > **How I use it:** I save the weights at 37 distinct log-spaced steps (40 values rounded to whole steps, three repeat) plus step 0. Log-spaced means the same ratio between neighbours, not the same gap. Early checkpoints are close together in steps and late ones are far apart.
# > **Why it matters:** without checkpoints I only ever see the finished model. With them I can replay training and ask when something changed.
#
# <a id="concept-log-scale"></a>
#
# #### Concept: log scale
#
# > **What it is:** an axis where each step of equal length means "ten times more" (or any fixed ratio), not "the same amount more". On a log axis of steps, 10 to 100 takes as much room as 100 to 1,000.
# > **How I use it:** I plot training steps on a log axis, because most of the change happens early and a plain axis would crush it into the left edge.
# > **Why it matters:** the same picture on a plain axis would hide the events I am looking for.
#
# **What this cell does:** trains 6 features in 2 numbers (sparsity 0.95, small starting weights, five seeds), saves the weights at 37 distinct log-spaced steps (40 values rounded to whole steps, three repeat) plus step 0, and draws the loss and each feature's length against steps. A feature's *onset* is the first checkpoint from which its length stays above 0.5 to the end of the run. A feature that never reaches 0.5, or falls back below it, has no onset.

# %% tags=["analyse"]
e = T["e"]
fig, onsets_e = plot_dynamics(e)
ev = event_tables(e)
joined = [j for j, o in enumerate(onsets_e) if np.isfinite(o)]
never = [j for j, o in enumerate(onsets_e) if not np.isfinite(o)]
and_list = lambda xs: ", ".join(str(x) for x in xs[:-1]) + f" and {xs[-1]}" if len(xs) > 1 else str(xs[0])
save_fig(
    fig,
    "chart_dynamics",
    "Two stacked panels with a shared log-step axis. Top: the loss of five seeds falling from step 1 to step 10,000, one seed drawn bold. Bottom: the length of each "
    "of six feature columns for that seed, with dotted vertical lines where each feature's length passes 0.5 for good and a dashed horizontal line at 0.5. "
    f"For that seed, features {and_list([j + 1 for j in joined])} join at steps {and_list([f'{onsets_e[j]:.0f}' for j in joined])}; "
    f"features {and_list([j + 1 for j in never])} never stay above 0.5. {int(ev.loss_aligned.sum())} of {len(ev)} readable onsets line up with a sharp loss drop.",
    NB,
)
plt.show()

# %% [markdown]
# *Reading it.* Top: the loss of all five models on a log scale; the bold line is model 0. It falls in a few steep drops between about step 150 and step 1,500, with flat stretches in between. Bottom: model 0's six features. Each dotted vertical line marks a feature crossing 0.5 for good, and each lines up with a drop in the bold loss above. Feature 4 rises above 0.5 and falls back, and feature 5 never reaches it, so neither has an onset. The counts for all five models follow.

# %% tags=["analyse"]
n_ev = len(ev)
n_win = len(set(zip(ev.seed, ev.onset)))
print(
    f"Onsets that can be read (not at the very start or end of the run): {n_ev} over {e['W'].shape[1]} seeds, at {n_win} distinct checkpoints "
    "(several features of one model can join at the same saved step, so they share one loss window and one LLC window)."
)
print(
    f"Share where the log loss fell by at least 3 times its usual 3-checkpoint drop: {ev.loss_aligned.mean():.0%}. The same test at a random checkpoint passes {ev.chance.mean():.0%}."
)
print(
    "Onset step of each feature in model 0:",
    ", ".join(
        f"feature {j + 1}: {o:.0f}" if np.isfinite(o) else f"feature {j + 1}: none" for j, o in enumerate(onsets_e)
    ),
)

# %% [markdown]
# ### Part (f): does the local learning coefficient see those steps?
#
# *Extension, not a replication.*
#
# <a id="concept-local-learning-coefficient-llc"></a>
#
# #### Concept: local learning coefficient (LLC)
#
# > **What it is:** one number for how degenerate the loss landscape is around a particular set of weights. Roughly, it counts the directions in which the weights are pinned down, half a point for each fully pinned direction, less for directions with a flat floor, and nothing for directions where the weights can move freely without raising the loss. A lower number means a more degenerate spot, a simpler solution.
# > **How I use it:** I work out the LLC at each checkpoint of part (e), so it becomes a curve over training. I estimate it with a sampler (next box), following [Chen et al. 2023](https://arxiv.org/abs/2310.06301), who study this same toy model. The sampling code follows the pattern of notebook 14.
# > **Why it matters:** if the LLC changes when a feature joins, one number could flag that something structural changed, without my reading the weights.
#
# <a id="concept-sgld-sampling"></a>
#
# #### Concept: SGLD sampling (and chains, burn-in, step size)
#
# > **What it is:** *Stochastic Gradient Langevin Dynamics* (SGLD) is a random walk around a starting point in weight space. Each step moves the weights a little downhill on the loss, using a small random batch of data, and then adds a little random noise. It is like a hiker in fog who is always nudged downhill but also shaken about, so the walk explores the neighbourhood without wandering off. A *chain* is one such walk. *Burn-in* is the early part of a walk, thrown away. The *step size* is how far each move goes. A gentle pull (*localisation*) keeps the walk near where it began.
# > **How I use it:** for each checkpoint I start 4 chains from its weights, record the loss at every step, drop the burn-in, and average. The LLC estimate is a fixed multiple of how much higher the average loss on the walk is than the loss at the checkpoint itself.
# > **Why it matters:** the estimate is only as good as the walk. A walk that has not settled gives a number that means little, so I show the chains and their R-hat (1.0 is perfect, over 1.1 is a warning).
#
# **What this cell does:** draws the LLC at every saved step for each of five seeds (line = mean of 4 chains, band = one standard error), with the moments a feature of seed 0 joined marked. The right panel shows the four chains at the checkpoint with the highest LLC, to see whether they settled.

# %% tags=["analyse"]
f = T["f"]
fig = plot_llc(f, e)
ev_f = event_tables(e, f)
ti0 = int(np.nanargmax(np.nanmean(f["llc"][:, 0], -1)))  # the checkpoint the right panel shows
save_fig(
    fig,
    "chart_llc",
    "Left: the local learning coefficient against log training steps for five seeds, with small bands, and dotted vertical lines where features of seed 0 join. "
    "Right: the loss seen by four sampler chains at one checkpoint, to show whether they settled. "
    f"The LLC rises from about 0 to about {np.nanmax(np.nanmean(f['llc'], -1)):.0f} by step {int(f['steps'][-1]):,} but rose by more than two standard errors at only "
    f"{int(ev_f.llc_aligned.sum())} of {len(ev_f)} onsets; R-hat {f['rhat'][ti0, 0]:.2f}.",
    NB,
)
plt.show()

ok_r = float(np.nanmean(f["rhat"][e["steps"] > 0] < 1.1))
print(f"Checkpoints (step 0 left out) where R-hat is under 1.1: {ok_r:.0%}.")
print(
    f"At the {len(ev_f)} readable feature onsets: the LLC rose by more than 2 standard errors in {ev_f.llc_aligned.mean():.0%} of them; it rose at all in {(ev_f.llc_rise > 0).mean():.0%}."
)
print(
    f"Standard error of a rise, lowest to highest over the {len(ev_f)} onsets: {ev_f.llc_se.min():.2f} to {ev_f.llc_se.max():.2f}."
)
print(
    "Largest LLC of each model:",
    ", ".join(f"{v:.2f}" for v in np.nanmax(np.nanmean(f["llc"], -1), 0)),
    "| at step 0:",
    ", ".join(f"{v:.2f}" for v in np.nanmean(f["llc"][0], -1)),
)

# %% [markdown]
# *Reading it.* Left: each model's LLC rises from about 0 at the start to about 1.5 to 2 by the end, but it jumps up and down from one saved step to the next; the bands are one standard error from four chains. The dotted lines are model 0's onsets. Right: the four chains at model 0's checkpoint with the highest LLC overlap and wander over the same range, with R-hat 1.07, under the 1.1 warning line. Some early estimates are below zero. The true LLC cannot be, so this is the sampler's noise.
#
# The 21 onsets fall at 14 distinct checkpoints, so some share one LLC window. Each LLC value is the average of four sampler runs, and those runs differ by about 0.4. So a rise has an uncertainty (standard error) of about 0.13 to 0.4. My bar was a rise of at least twice that, and most rises were smaller, so prediction 8 did not hold as written. The R-hat half of the prediction passed. This is what "noisy on a model this small" means in practice: the direction matches the idea that the LLC rises as features join, but four chains are too few to show it at the bar I set. The paper I replicate has no LLC. [Chen et al. 2023](https://arxiv.org/abs/2310.06301) use it on this toy, but my settings and test differ from theirs, so I do not put their numbers beside mine.

# %% [markdown]
# ### Part (g): the knobs-and-levers fork
#
# *Extension, not a replication.*
#
# This is the toy test of my idea (the first box in section 3). One run of 20 features in 5 numbers is trained. At a fixed step I save everything needed to continue it exactly: the weights, the optimiser's running averages and step counts, and the state of the random-number generator that draws the data. Then I continue from that save three times, with the same data draws in each:
#
# 1. **Nothing changed.** It must match the original run exactly. If it does not, the save is incomplete and nothing below can be trusted.
# 2. **The knob.** Switch feature 1 off (its importance becomes zero) from the fork onwards.
# 3. **The control.** Switch off the least important feature that the original run never stores in any model, the same change on a feature that cannot matter.
#
# Then I read, for each *later* feature (one that joins after the fork), when it joins and at what angle to feature 1's direction at the fork. In this toy, any effect can only come from features competing for room. It is not one feature being built out of another, so a clear result here would not show my idea is true in a real model.
#
# **What this cell does:** compares the three forks with the original run. Solid lines are the fork and dotted lines are the original, the mean of five models; the later features are numbered at the right.

# %% tags=["analyse"]
g = T["g"]
ft = fork_tables(g)
assert [j + 1 for j in ft["later"]] == [10, 11], "the real run's later features should be features 10 and 11"
fig = plot_fork(ft)
mk = ft["moves"]["knob"]
shifts = " and ".join(f"{-x['median_shift']:.0f}" for x in mk)
exact = float(np.abs(g["W_unchanged"] - g["W_orig"][np.flatnonzero(g["steps"] == int(g["fork"]))[0] :]).max())
save_fig(
    fig,
    "before_after_fork",
    "Three panels with the same axes: training steps from the fork onwards across the bottom, and the mean length of each later feature's column up the side. "
    "Solid lines are the fork and dotted lines of the same colour are the original run. Left: nothing changed, solid on top of dotted. Middle: feature 1 switched off. "
    f"Right: a never-stored feature switched off. With feature {ft['knob'] + 1} off, features {' and '.join(str(x['feature']) for x in mk)} join a median "
    f"{shifts} steps earlier, less than the spread across models (over {int(min(x['spread'] for x in mk)) // 100 * 100} steps), "
    f"so neither counts as moved; the unchanged fork {'matches exactly' if exact <= 1e-6 else f'differs by {exact:.1e}'}.",
    NB,
)
plt.show()

print(
    f"Unchanged fork against the original run: largest difference in any weight, any model, any checkpoint = {exact:.1e}"
)
print(
    f"Fork step {ft['fork']}; knob = feature {ft['knob'] + 1}; control = feature {ft['control'] + 1}; later features (join after the fork in at least 3 of 5 models): {[j + 1 for j in ft['later']]}"
)
for k in ("knob", "control"):
    display(Markdown(f"**{k}**"))
    show_table(
        pd.DataFrame(ft["moves"][k]).rename(
            columns={
                "median_shift": "median shift in onset (steps)",
                "spread": "seed spread (std of original onsets)",
                "n_seeds": "seeds compared",
                "lost": "seeds where it no longer forms",
                "moved": "moved",
            }
        )
    )
print(
    "Median angle to feature 1's direction at the fork, when each later feature joins: "
    + "; ".join(
        f"feature {j + 1}: {ft['angles']['orig'][i]:.0f} degrees in the original run, {ft['angles']['knob'][i]:.0f} with the knob"
        for i, j in enumerate(ft["later"])
    )
)

# %% [markdown]
# *Reading it.* Left: the unchanged fork's solid lines sit exactly on the dotted original, so the restart is exact. Middle: with feature 1 switched off, features 10 and 11 cross 0.5 a little earlier and end longer, but the shift in their onset is smaller than the spread across the five models, so by my pre-registered rule neither moved. Right: switching off feature 20, which is never stored, changes nothing. The lines are means over five models; the tables give the median shift and the spread.
#
# The unchanged fork matches the original run exactly, so the save is complete and the comparison is fair. Only two features count as *later*: features 10 and 11. Switching off feature 1 shifted their median onset by 10 and 235 steps earlier. The seed spread of those onsets is over 500 steps, so neither counts as moved, and prediction 9 (ii) did not hold. The control fork changed nothing, as it should. Their median angle to feature 1's direction at onset was 84 to 86 degrees in the original run and 72 to 93 degrees in the knob fork (the cell above). This test could only have seen a shift of about 500 steps or more. A smaller effect, if there is one, needs more models or more later features. The paper has no fork, so there is no paper number to set beside this.

# %% [markdown]
# ## 12. Trying to break it
#
# Four controls, plus the forks. Each rules out a boring explanation.
#
# | Control | The boring explanation it rules out |
# |---|---|
# | Linear model (no ReLU) | The network stores extra features because of something other than the ReLU |
# | Dense features (S = 0) | Storing more than m features happens whatever the sparsity |
# | Importance shuffled across features | The network stores the first features because of their position, not their importance |
# | An untrained model | The trained counts are not just the starting spread (untrained: 11 to 15 columns above 0.5; dense trained: exactly 5) |
# | Unchanged fork | The fork itself changes the run |
# | Fork on a never-stored feature | Any change to the importances changes the later features |

# %% tags=["analyse"]
Wsh, perm = b["W_shuffled"], b["perm"]
imp_rank = np.argsort(np.argsort(perm))  # position of each feature in the importance order after the shuffle
overlap = []
for W in Wsh:
    st = np.flatnonzero(r.norms(W) > r.STORED)
    top = set(np.flatnonzero(perm < len(st)))  # the len(st) most important features after the shuffle
    overlap.append(len(top & set(st)) / max(len(st), 1))
loss_ratio = b["loss_init"] / b["loss_relu"]
init_stored = stored_counts(b["W_init"])
print(f"Linear: most features stored in any model at any sparsity = {int(cnt_lin.max())} (m = {m_b}).")
print(f"Dense ReLU (S = 0): features stored, per seed = {cnt_relu[0].tolist()}; exactly the top {m_b}: {dense_ok}.")
print(
    f"Shuffled importance (S = {float(b['S_shuffled']):g}): the stored set is the most important features in {np.mean(overlap):.0%} of the overlap, by seed {np.round(overlap, 2).tolist()}."
)
print(
    f"Untrained models: features above 0.5 at step 0 = {init_stored.tolist()} (so the 0.5 line alone is not the test); loss of the untrained model is "
    f"{loss_ratio.min():.1f} to {loss_ratio.max():.1f} times the trained loss."
)
print(
    f"Unchanged fork: largest weight difference {exact:.1e}. Control fork: features that moved = {[x['feature'] for x in ft['moves']['control'] if x['moved']]}; knob fork: {[x['feature'] for x in ft['moves']['knob'] if x['moved']]}."
)
fig = plot_controls(cnt_relu, cnt_lin, b["S"], overlap, loss_ratio, m_b)
save_fig(
    fig,
    "chart_controls",
    "Three panels. Left: mean features stored against sparsity for the ReLU and linear models, with a dotted line at 5; the linear line stays on it "
    f"and the ReLU line starts on it when dense. Middle: for each of five seeds with shuffled importance, the share of stored features that are the most important ones, "
    f"{np.mean(overlap):.0%} on average, above a dashed line at 0.8. Right: the untrained model's loss divided by the trained loss at each sparsity, on a log axis, "
    f"{loss_ratio.min():.1f} or more, above a dashed line at 2.",
    NB,
)
plt.show()

mean_stored = cnt_relu.mean(1)
moved_knob = [x["feature"] for x in ft["moves"]["knob"] if x["moved"]]
moved_control = [x["feature"] for x in ft["moves"]["control"] if x["moved"]]
quad_ok = abs(q["estimate"] - q["expected_with_localisation"]) / q["expected_with_localisation"] < 0.2
checks_known = {
    "n = 3 planted answer": all(x["within 0.1"] and x["converged"] for x in rows),
    "LLC, notebook 14's loss": ka["toy_14"]["rel_error"] < 0.2,
    "LLC, 18-weight bowl": bool(quad_ok),
}

# %% [markdown]
# *Reading it.* Left: the linear model never stores more than 5, and the ReLU model stores exactly 5 when dense, so storing more needs both the ReLU and sparsity. Middle: with the importances shuffled, the stored features are still the most important ones (96% on average), so it is importance that decides, not position. Right: the untrained models do at least 4.7 times worse than the trained ones. With the two comparison forks in part (g), every control behaves as it should.

# %% [markdown]
# ## 13. What I found
#
# **What this cell does:** checks each pre-registered prediction against the saved tables and builds the table below. Nothing in it is typed by hand: each row is computed.

# %% tags=["analyse"]
h9 = {
    "(i) unchanged fork matches": exact <= 1e-6,
    "(ii) knob moves a later feature": len(moved_knob) >= 1,
    "(iii) control moves none": len(moved_control) == 0,
}
word = lambda ok: "held" if ok else "did not hold"
H = [  # (prediction, what I measured, held?, what the paper reports)
    (
        "1. Dense features keep the top 5",
        f"stored sets exactly features 1 to 5 in {sum(set(np.flatnonzero(r.norms(W) > r.STORED)) == set(range(m_b)) for W in b['W_relu'][0])} of 5 seeds",
        dense_ok,
        "figure only: a dense model of this size represents only as many features as it has dimensions",
    ),
    (
        "2. Storage rises with sparsity",
        f"mean stored at S = {b['S'][-1]:g}: {mean_stored[-1]:.1f} (need 8 or more); biggest fall between levels: {max(0.0, -np.diff(mean_stored).min()):.1f} (need at most 1)",
        bool(mean_stored[-1] >= m_b + 3 and np.diff(mean_stored).min() >= -1),
        "figure only, same sizes and importances (20 in 5, 0.7 to the i): the number of extra features grows with sparsity",
    ),
    (
        "3. A pentagon",
        f"{sum(pent)} of {len(pent)} seeds (need 4)",
        sum(pent) >= 4,
        "a regular pentagon at importance 1 and S = 0.95 (figure)",
    ),
    (
        "4. Linear never stores more than 5",
        f"most stored by the linear model: {int(cnt_lin.max())}",
        bool(cnt_lin.max() <= m_b),
        "the linear model always learns the top m features",
    ),
    (
        "5. Phase diagram",
        f"phases present: {sorted({PHASES[i] for i in np.unique(p21)})}; trained matches the first theory grid in {agree:.0%} of cells (need 80%). "
        f"Post hoc, after a bug fix made after seeing the first result: {agree_fixed:.0%} (not used for the verdict)",
        bool(len(np.unique(p21)) == 3 and agree >= 0.8),
        "figure only, ten models per point with the worst dropped: a phase change 'observed in both the empirical and theoretical diagrams'; no agreement figure is given",
    ),
    (
        "6. Dimensionality sticks",
        f"D* at the densest level {dstar.mean(1)[0]:.2f}; levels within 0.05 of 1/2: {near_half} (need 2)",
        bool(abs(dstar.mean(1)[0] - 1) <= 0.05 and near_half >= 2),
        "D* is 'sticky' at 1 and 1/2 (figure; 400 features in 30 numbers)",
    ),
    (
        "7. Steps in the loss",
        f"{ev.loss_aligned.mean():.0%} of {len(ev)} onsets line up with a loss drop; chance {ev.chance.mean():.0%} (need 70% and 20 points over chance)",
        bool(ev.loss_aligned.mean() >= 0.7 and ev.loss_aligned.mean() - ev.chance.mean() >= 0.2),
        "no number: describes discrete 'energy level' jumps in feature dimensionality during training",
    ),
    (
        "8. The LLC sees them",
        f"LLC rose by over 2 standard errors at {ev_f.llc_aligned.mean():.0%} of {len(ev_f)} onsets (need 70%); it rose at all at {(ev_f.llc_rise > 0).mean():.0%}; "
        f"R-hat under 1.1 at {ok_r:.0%} of checkpoints (need 90%)",
        bool(ev_f.llc_aligned.mean() >= 0.7 and ok_r >= 0.9),
        "not in the paper (my extension)",
    ),
    (
        "9. The fork",
        f"(i) unchanged fork differs by {exact:.0e} (need 1e-6 or less): {word(h9['(i) unchanged fork matches'])}. (ii) later features moved by the knob: "
        f"{moved_knob or 'none'}: {word(h9['(ii) knob moves a later feature'])}. (iii) moved by the control: {moved_control or 'none'}: {word(h9['(iii) control moves none'])}",
        all(h9.values()),
        "not in the paper (my extension)",
    ),
    (
        "10. Controls",
        f"shuffled importance overlap {np.mean(overlap):.0%} (need 80%); untrained loss {loss_ratio.min():.1f} or more times the trained loss (need 2)",
        bool(np.mean(overlap) >= 0.8 and loss_ratio.min() >= 2),
        "not reported in the paper",
    ),
]
n_held = int(sum(h[2] for h in H))

# %% tags=["analyse"]
verdict = pd.DataFrame(
    {
        "prediction": [h[0] for h in H],
        "what I measured": [h[1] for h in H],
        "held?": [word(h[2]) for h in H],
        "what the paper reports": [h[3] for h in H],
    }
)
show_table(verdict)
print("Known-answer checks: " + "; ".join(f"{k}: {'passed' if v else 'FAILED'}" for k, v in checks_known.items()))
assert all(checks_known.values()), "a known-answer check failed: do not read the results"
print(
    f"{n_held} of {len(H)} predictions held. Prediction 9 needs all three parts: {', '.join(f'{k} {word(v)}' for k, v in h9.items())}."
)
SC = [
    (
        "1. dense keeps the top 5 (seeds)",
        int(sum(set(np.flatnonzero(r.norms(W) > r.STORED)) == set(range(m_b)) for W in b["W_relu"][0])),
        5,
        True,
        H[0][2],
    ),
    ("2. stored at S = 0.99", round(float(mean_stored[-1]), 1), m_b + 3, True, H[1][2]),
    ("3. pentagon (seeds)", sum(pent), 4, True, H[2][2]),
    ("4. linear stores at most 5", int(cnt_lin.max()), m_b, False, H[3][2]),
    ("5. phase diagram match", round(agree, 2), 0.8, True, H[4][2]),
    ("6. D* levels near 1/2", near_half, 2, True, H[5][2]),
    ("7. onsets with a loss drop", round(float(ev.loss_aligned.mean()), 2), 0.7, True, H[6][2]),
    ("8. onsets with an LLC rise", round(float(ev_f.llc_aligned.mean()), 2), 0.7, True, H[7][2]),
    ("9. later features moved by the knob", len(moved_knob), 1, True, H[8][2]),
    ("10. shuffled-importance overlap", round(float(np.mean(overlap)), 2), 0.8, True, H[9][2]),
]
fig = plot_scorecard(SC, n_held)
save_fig(
    fig,
    "chart_scorecard",
    "A dot chart with one row per prediction. Each dot is the result divided by the bar I set before the run, on a log axis, with a dashed line at 1. "
    f"{n_held} of {len(H)} predictions held (filled dots on or right of the line); predictions {', '.join(str(k + 1) for k, h in enumerate(H) if not h[2])} did not "
    f"(hollow crosses left of it): the phase diagram matched in {agree:.0%} of cells against 80%, {near_half} level near 1/2 against 2, the LLC rose by over 2 standard errors "
    f"at {ev_f.llc_aligned.mean():.0%} of onsets against 70%, and the knob moved {len(moved_knob)} later features against 1.",
    NB,
)
plt.show()

# %% [markdown]
# *Reading it.* Six of ten predictions held, and the four that failed stay in the table as written. The core results held: dense features keep the top 5, more are kept as features get sparser, the linear model never keeps more than 5, the pentagon forms, the loss drops as each feature joins, and the controls behave. The four failures each have a different cause. Prediction 5 failed against my first theory grid (71%). That grid had a bug, which I fixed and re-ran after seeing the result; the match is then 82%, shown beside it, but the verdict stays with the pre-registered 71%. Prediction 6 failed because only one of my levels falls inside the paper's pause, so the test as written could not pass; at that level D\* is 0.51, as in the paper. Prediction 8 failed because four chains give too wide an error for the bar I set, though the LLC went up at almost every onset. Prediction 9 failed only on part (ii): switching off feature 1 did not move the later features by more than the seed spread. Parts (i) and (iii), the two comparison forks, held.

# %% [markdown]
# ## 14. What this does not show
#
# - **Made-up features, not real concepts.** Every feature here is a random number I generated. Nothing says a language model's ideas are built like these, or that they are as sparse.
# - **Tiny networks.** One hidden layer, from 1 to 20 hidden numbers. The paper makes the same point about its own toy model.
# - **Five models per setting.** I can say "in four of five", not "usually". The paper averages ten models per point and drops the worst. Where the answer differs between seeds, I say so and show all of them.
# - **My own cut-off for "stored".** The line at 0.5 is mine and was fixed before the real run. A different line moves the counts. The untrained control shows why: a random start already has columns above 0.5.
# - **Optimiser settings are not the paper's.** The paper does not give them on its web page. I used AdamW at 0.001. The phase diagram is sensitive to such settings, so where mine differs from the paper's, that may be why.
# - **The LLC is noisy on a model this small.** I show the chains and the known-answer checks. The estimates depend on the step size, which I chose by a rule fixed beforehand on a spare seed.
# - **The fork tests competition for room only.** It cannot test whether one feature is built out of another, which is what I would most like to know. It is one early feature switched off in one toy, so it says nothing about whether real models have knobs.
# - **Onsets are read from a saved grid.** In part (g) every 10th step is saved. An onset is only as exact as that grid.
# - **The fork could only see big shifts.** Only two features join after the fork, and their onsets vary by over 500 steps across models. A shift smaller than that would not count as moved. So "did not move" means "I could not detect a shift of about 500 steps or more", not "no effect".
# - **My first theory grid for part (c) had a bug, found after I saw the result.** A thrown-away feature's bias started at zero and could not move, so that grid picked superposition too often. I recorded the fix as a dated change in the pre-registration, ran the grid again, and kept the first grid. Prediction 5 is scored on the first grid (71%, did not hold). The 82% after the fix is a post hoc result, not a test of a prediction made in advance.
# - **Two machines, one of them not recorded.** Parts (b), (c) and (d) ran on the PC, the rest on a Mac. The Mac's details come from my notes from the day, not from a record made at the time. No chart mixes the two.
# - **The order of the Mac runs and the pre-registration is not recorded.** For the parts run on the Mac (a, e, f, g), the order of the run and the pre-registration commit (5e4bc80) was not recorded; the data was committed 52 minutes after it.
#
# ## 15. What I would do next, and how to re-run
#
# **Next.** Train a sparse autoencoder, as in notebook 29, on this toy's hidden layer and count how many of the true features it finds. Then the forked-training test of my idea on a real model, in the concept-formation project: that is the full test, and this notebook only builds the smallest one.
#
# **Re-run from the saved tables (no keys, under three minutes on an ordinary CPU):** `make nb N=26`. The commands to rebuild the tables are in the appendix.

# %% [markdown]
# ## 16. What this means for AI safety

# %% tags=["analyse"]
fig = safety_map(
    "int",
    [("tr", "dates when ideas form in training"), ("ov", "single neurons can mislead a monitor")],
    title="Where this notebook sits among approaches to safety",
    nb=NB,
    alt="Map of five approaches to AI safety: understand the model's internals (highlighted, this notebook), measure its behaviour, shape it in training, oversee and control it "
    "at run time, and consider its welfare. Two arrows run from understanding internals: one to shaping the model in training, labelled dates when ideas form in training, "
    "and one to overseeing and controlling it at run time, labelled single neurons can mislead a monitor.",
)
plt.show()

# %% [markdown]
# *Reading it.* This notebook sits in the highlighted box. Its result helps most with the two boxes the arrows point to. The second arrow is the warning: a monitor that reads single neurons would miss ideas that share them. The first is a use I have only built the test bed for: dating when a feature forms during training.

# %% tags=["analyse"]
display(
    Markdown(f"""
**What the result tells us.** My toy networks kept {mean_stored[0]:.0f} of 20 features when the features were always on, and {mean_stored[-1]:.0f} when each was on 1% of the time, through only {m_b} hidden numbers. The linear version never kept more than {int(cnt_lin.max())}. So a small network can hold more ideas than it has neurons, and sparsity pays for it. This reaches only as far as one-layer toys, five models per setting and features I invented. Later work finds readable features inside real language models, up to a frontier model ([Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features); [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/)). For my result to carry over to frontier systems, their concepts would have to be sparse, outnumber their neurons and be stored as directions. I have not tested that.

**What it lets us do.** First, a warning: when features are sparse, a neuron should respond to several unrelated things, so a monitor that reads single neurons can be misled. That is why dictionaries of directions are needed: 09 uses a ready-made one; 29 builds one. Second, a known-answer test bed: any feature-finding tool should recover these networks' true features, and the saved onsets are known cases for dating when a feature forms. For my concept atlas, this is why it looks for directions, not neurons.

**Open questions.**

1. Do sparse autoencoders recover the true features of a real model? [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) shows how. Next: train a sparse autoencoder, as in notebook 29, on this toy and count the true features it finds.
2. How does superposition relate to memorising the training set? [Superposition, Memorization, and Double Descent](https://transformer-circuits.pub/2023/toy-double-descent/index.html) studies it in a toy. Next: train this toy on a small fixed set and see whether it stores samples instead of features.
3. Are the steps in training here developmental stages? See [Chen et al. 2023](https://arxiv.org/abs/2310.06301) and [Hoogland et al. 2024](https://arxiv.org/abs/2402.02364). Next: rerun part (f) with 16 chains, so each onset can meet my bar.
4. Can features in superposition be read reliably at frontier scale? [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/) is the largest attempt I know. Next: plant known features in a small open model and check whether an autoencoder finds them.
""")
)

# %% [markdown]
# ## Glossary
#
# Each term links to the box where I first explain it.
#
# - [Knobs and levers (my idea)](#concept-knobs-and-levers-my-idea): my hypothesis that some early features change what later ones do. Not a finding.
# - [Feature](#concept-feature): one thing a network might keep track of.
# - [Hidden dimension](#concept-hidden-dimension): one of the few numbers in the middle of the network.
# - [Sparsity](#concept-sparsity): how often a feature is off.
# - [Importance](#concept-importance): how much I care about getting one feature right.
# - [Superposition](#concept-superposition): storing more features than there are dimensions, by sharing space.
# - [Interference](#concept-interference): the price of sharing: a signal on one feature is partly read as another.
# - [Polysemantic neuron](#concept-polysemantic-neuron): a neuron that responds to several unrelated things.
# - [Phase change](#concept-phase-change): a sudden shift from one regime to another.
# - [Feature dimensionality](#concept-feature-dimensionality): how much of a dimension one feature gets.
# - [Checkpoint](#concept-checkpoint): a saved copy of the weights at one moment in training.
# - [Log scale](#concept-log-scale): an axis where each step means "times a fixed ratio".
# - [Local learning coefficient (LLC)](#concept-local-learning-coefficient-llc): one number for how degenerate the loss landscape is around a set of weights.
# - [SGLD sampling](#concept-sgld-sampling): a noisy random walk around a checkpoint, used to estimate the LLC.
#
# **Original paper:** Elhage et al. 2022, [Toy Models of Superposition](https://arxiv.org/abs/2209.10652). **For the LLC:** [Chen et al. 2023](https://arxiv.org/abs/2310.06301).

# %% [markdown]
# ## One-page visual summary
#
# **What this cell does:** draws a one-page summary card from the saved tables. The middle is the key figure, the number of features stored against sparsity.

# %% tags=["analyse"]
SHORT = [
    "dense keeps the top 5",
    "more kept when rarer",
    "pentagon",
    "linear at most 5",
    "theory-map match",
    "pause at 1/2",
    "loss drops",
    "complexity rise",
    "feature-1 switch",
    "controls",
]
SUMMARY_FOUND = (
    f"{n_held} of {len(H)} predictions held.\n"
    f"With rare features, 5 numbers held {mean_stored[-1]:.0f} of 20 features; a linear network, never more than {int(cnt_lin.max())}.\n"
    f"Did not hold: {', '.join(SHORT[i] for i, h in enumerate(H) if not h[2])}."
)
fig = summary_card(
    "Many ideas in few neurons",
    left=[
        (
            "Question",
            "How can a small network hold more ideas than it has neurons, and what decides how many it packs in?\nReplicates Elhage et al. 2022 on made-up features.",
        ),
        (
            "What I did",
            "Trained thousands of tiny networks to squeeze made-up features through a few numbers and rebuild them. "
            "Read which features each kept, and at what angles. LLC and fork: extension, not a replication.",
        ),
    ],
    right=[
        ("What I found", SUMMARY_FOUND),
        (
            "What it does not show",
            "That real language models work like this, or that my knobs-and-levers idea is true: switching feature 1 off tests competition for room only.\nFive models per setting.",
        ),
    ],
    image=ROOT / "figures/26/chart_stored_vs_sparsity.png",
    footer="AI Safety Replications, part 26. Made-up features. Original paper: arxiv.org/abs/2209.10652",
    nb=NB,
    name="visual_summary",
    alt="One-page summary card. Left: the question and what I did. Middle: the key chart of features stored against sparsity for the ReLU and linear models. "
    f"Right: what I found, and what it does not show. {n_held} of {len(H)} predictions held; {mean_stored[-1]:.0f} of 20 features stored at S = {b['S'][-1]:g}, "
    f"linear never above {int(cnt_lin.max())}; {len(H) - n_held} predictions did not hold.",
    stamp=None,
)
plt.show()

# %% [markdown]
# *Reading it.* The card puts the question, the method, the key chart and the results on one page. The middle chart is the stored-features chart from part (b). Every number on it comes from the tables above, including the four predictions that did not hold.

# %% [markdown]
# ## Appendix: reproduce
#
# Nothing here is needed to read the notebook. It is for anyone who wants to re-run it.

# %% [markdown]
# **Commands.**
#
# ```
# uv sync                                       # to run this notebook
# uv sync --extra devinterp                     # to collect the data again
# make nb N=26                                   # run this notebook from the saved tables, no keys
# BUILD_CACHE=1 make nb N=26                     # build any missing table (this re-trains)
# uv run python -m scripts.run_26 plumbing       # the whole pipeline at toy size
# uv run python -m scripts.run_26 real a b c d e f g known x ct   # the real run, part by part (needs the devinterp extra)
# ```
#
# The real run needs `devinterp`, which is an optional extra (`uv sync --extra devinterp`); `torch` comes with the base environment. Training ran on CPU on two machines, with the parts split as in the table in section 9: about 25 minutes on the Mac (not recorded at the time; my notes from the day say an M2 Pro) and about 72 minutes, including the first theory grid, on the PC with 4 threads, shared with other jobs. Nothing here calls a paid API and no spend was recorded.
