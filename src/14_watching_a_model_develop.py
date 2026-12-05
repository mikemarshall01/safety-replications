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
# **AI Safety Replications, part 14**
#
# # Watching a model develop
#
# **Does training happen in stages, and can one number see the stages?**
#
# Part 14 of *AI Safety Replications*. Study scale, on a small model I train myself. This replicates [Loss Landscape Degeneracy and Stagewise Development in Transformers](https://arxiv.org/abs/2402.02364) (Hoogland et al., 2024), the in-context linear regression part. It is a small replication, not new research.
#
# I use plain words first and the exact term second. Every new idea gets a short *Concept* box the first time I need it, and there is a glossary near the end.
#
# **What this cell does:** shows the status box: its status, which machine made the data, and the commit and versions.

# %% tags=["status"]
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
PLUMBING = (
    os.environ.get("NB14_PLUMBING") == "1"
)  # the plumbing test runs this whole notebook on the tiny model's tables
DATA = ROOT / "data/14" / ("plumbing" if PLUMBING else "")
NB = "14/plumbing" if PLUMBING else "14"
STAMP = "PLUMBING TEST, NOT A RESULT" if PLUMBING else None
RUN_INFO = json.loads((DATA / "run_info.json").read_text())

from IPython.display import Markdown, display


display(
    Markdown(f"""
| | |
|---|---|
| **Status** | {RUN_INFO["status_text"]} |
| **Model** | {RUN_INFO["model"]} |
| **Training** | {RUN_INFO["training"]} |
| **Seeds** | {RUN_INFO["seeds"]} |
| **Checkpoints** | {RUN_INFO["checkpoints"]} |
| **LLC sampler** | {RUN_INFO["sampler"]} |
| **Run date** | {RUN_INFO["run_date"]} |
| **Compute and cost** | {RUN_INFO["compute"]} |
| **Commit** | {RUN_INFO["commit"]} |
| **Versions** | {", ".join(f"{k} {v}" for k, v in RUN_INFO.get("versions", {}).items())} |
""")
)

# %% [markdown]
# ## 1. The short version
#
# 1. I trained the paper's small model twice (seeds 0 and 1) and tracked one number through training, the local learning coefficient (LLC). My rule, fixed before the run, found one level stretch in each seed: the flat start, from step 12 to step 104 in seed 0 and to step 76 in seed 1. I predicted at least 3. So, by my rule, which is not the paper's, stages did not appear at this scale, with these settings. Prediction 1 did not hold (sections 11 and 13).
# 2. The estimate mostly follows the loss (a check I added after seeing the results, so not a test). To estimate the number, the sampler wanders away from each checkpoint. At most checkpoints it ends near the same loss, 4.38, worse than guessing zero. So at 25 of the 30 checkpoints in each seed the LLC is just 66.7 times how far the checkpoint's own loss sits below 4.38. Plotted against the loss, the points fall on a straight line (correlation -0.9998 and -0.9997), and their scatter about it is about the size of the spread between single chains. The paper's own numbers for its first two stages give the same multiple, about 67, so this looks like the method at these settings, not a slip in my code. Up to step 20,991 the curve tells me little that the loss curve does not (section 13).
# 3. With no stage boundaries, my prediction that they line up with the model's behaviour is not tested. On a second model, one that memorises its training data and much later learns the general rule (notebook 15), the LLC fell from 2,749 to 178, as I predicted. I read only the direction of that fall, not its size (section 12).
#
# ![Line chart of the LLC estimate against training step on a log axis for seeds 0 and 1. Both curves sit near 18 at the start, climb to a peak of about 166, then dip. A labelled bar at the top left marks each seed's one plateau.](../figures/14/llc_two_seeds.png)
#
# *Reading it.* Both seeds give the same curve: flat at the start (the one plateau the rule finds, marked by the bar), a long climb while the model learns, and a dip near the end.
#
# **What this does not show:** anything about large language models, or that the paper's stages are absent. The paper defines a stage differently (section 4), trained 5 times as long and measured 190 checkpoints, not 30.
#
# **How this notebook runs.** Training a model and estimating the learning coefficient take hours. They run in `scripts/run_14.py`, not in the notebook. The notebook reads the saved tables in `data/14/` and draws everything from them, so changing a chart never re-trains anything. Cells tagged *collect* load the saved files and print a short fingerprint of each. Cells tagged *analyse* make the tables and charts.
#
# **What this cell does:** loads every saved table and prints its fingerprint. It stops with a message if one is missing.

# %% tags=["collect"]
import hashlib

import numpy as np
import pandas as pd


def file_hash(path: Path) -> str:
    """Short SHA-256 fingerprint of a saved file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:10]


def read_tables(pattern: str, required: bool = True) -> pd.DataFrame:
    """Read and stack every saved table that matches the pattern. Prints each file's name, row count and fingerprint."""
    files = sorted(DATA.glob(pattern))
    if required and not files:
        raise FileNotFoundError(
            f"{pattern} is missing from {DATA}. Build it with scripts/run_14.py (see the appendix); the notebook "
            f"never trains."
        )
    for f in files:
        print(f"loaded {f.name:36s} (sha256 {file_hash(f)})")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


beh = read_tables("behaviour_seed*.parquet")
by_k = read_tables("loss_by_k_seed*.parquet")
demo = read_tables("demo_seed*.parquet")
train_log = read_tables("train_log_seed*.parquet")
base = read_tables("baselines.parquet")
PRIMARY = "eps_0p3"  # the primary curve is the one at step size 0.0003 (see the pre-registration, deviation 4)
llc = read_tables(f"llc_seed*_{PRIMARY}.parquet")
traces = read_tables(f"llc_traces_seed*_{PRIMARY}.parquet")
sens = pd.concat(
    [read_tables("llc_seed0_main.parquet", required=False), read_tables("llc_seed0_eps_0p1.parquet", required=False)],
    ignore_index=True,
)
calib = read_tables("calibration/calibration_llc.parquet", required=False)
grok = read_tables("grok_llc.parquet", required=False)
grok_curves = read_tables("grok_curves.parquet", required=False)
grok_calib = read_tables("grok_calibration_llc.parquet", required=False)
toy = json.loads((DATA / "toy_known_answer.json").read_text())
SEEDS = sorted(int(v) for v in beh.seed.unique())
train_info = {s: json.loads((DATA / f"train_info_seed{s}.json").read_text()) for s in SEEDS}
llc_info = json.loads((DATA / f"llc_info_{PRIMARY}.json").read_text())
cfg, smp = train_info[SEEDS[0]]["cfg"], {**llc_info["settings"], "lr": llc_info["lr_used"]}
CHAINS = int(llc[[c for c in llc.columns if c.startswith("llc_chain")]].notna().all().sum())
print(
    f"\nseeds {', '.join(map(str, SEEDS))}, {beh.groupby('seed').size().iloc[0]} checkpoints each (including step 0), "
    f"{CHAINS} chains per LLC estimate"
)

# %% [markdown]
# ## 2. The experiment in one picture
#
# **Words I use.** A *model* here is a small neural network. *Training* means adjusting its numbers (its *weights*) many times so it gets better at a task. A *checkpoint* is a saved copy of the weights at one moment in training. The *loss* is the model's error score: lower is better. The *loss landscape* is the loss seen as a surface over all the weights, with valleys where the model does well. A valley is *degenerate* when its floor is flat, so the weights can move without the loss rising. The *local learning coefficient* (LLC) is one number I work out for each checkpoint; it scores how degenerate the valley around that checkpoint is, and is explained in section 4. A *sampler* is a small program that takes many random steps around a checkpoint and records the loss at each; I use one to estimate the LLC. A *stage*, in my pre-registered rule, is a stretch of training where the LLC stays level. The paper uses the opposite convention: its stage boundaries are the places where the LLC curve is level, and a stage is the rise or fall between two of them (section 4). A *seed* is the number that fixes a run's random choices, so two seeds are two independent repeats. *Pre-registered* means written in a dated file before I ran anything. A *deviation* is a dated change to that plan.
#
# A *plateau* is a stretch where the LLC curve is level.
#
# A *correlation* of 1 means two curves rise and fall together; -1 means one rises as the other falls.
#
# The *learning rate* is how big each training adjustment is.
#
# **What this cell does:** loads the chart style and the helpers every chart below uses, then draws the whole experiment as five numbered boxes.

# %% tags=["analyse"]
import matplotlib.pyplot as plt
import matplotlib.ticker

from common.plots import (
    ACCENT,
    INK,
    SERIES,
    concept_map,
    flow_diagram,
    new_fig,
    save_fig,
    series_style,
    show_transcript,
    summary_card,
    takeaway_title,
    use_style,
)
from studies import stages14

import textwrap


def sup(fig, text: str, width: int = 88) -> None:
    """Figure title that states the finding, wrapped so it never runs past the edge."""
    fig.suptitle(textwrap.fill(text, width), x=0.01, ha="left", fontweight="bold", fontsize=10)


def plain_log_ticks(axis) -> None:
    """Log axis labelled 1, 2, 5 times powers of ten in plain numbers, with no crowded minor labels."""
    axis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def fmt_step(v: float) -> str:
    """A step size as written in the text (0.0001, not 1e-04 or 0.000)."""
    return np.format_float_positional(float(v), trim="-")


def save_fig_tidy(fig, name: str, alt: str, nb: str, **kw):
    """save_fig, after hiding minor tick labels that sit outside the axis range (they are not drawn, but they fail the clipping check)."""
    fig.canvas.draw()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = sorted(lim)
            for tick in axis.get_minor_ticks():
                if not lo <= tick.get_loc() <= hi:
                    tick.label1.set_visible(False)
    return save_fig(fig, name, alt, nb, **kw)


use_style()


LLC_EVERY = "every" if llc[llc.seed == SEEDS[0]].step.gt(0).sum() >= cfg["n_ckpt"] else "every second"
fig = flow_diagram(
    [
        "Train a small model\non a task: predict\nthe next number from\nexamples in front of it",
        f"Save a copy of the\nmodel (a checkpoint)\n{cfg['n_ckpt']} times, spaced evenly\nin log steps",
        f"At {LLC_EVERY}\ncheckpoint, work out\none number: the local\nlearning coefficient (LLC)",
        "Look for level stretches\nin the LLC curve with\na rule I fixed before\nthe run: the stages",
        "Compare the stages with\nwhat the model can do:\nits loss, and how well it\nuses the examples",
    ],
    title="Train, save, measure one number, find stages, compare with behaviour",
    nb=NB,
    name="setup",
    highlight=2,
    rows=2,
    stamp=STAMP,
    alt="Flow diagram with five numbered boxes in two rows. 1: train a small model on a task of predicting the next "
        "number from examples. "
    f"2: save {cfg['n_ckpt']} checkpoints spaced evenly in log steps. 3: at {LLC_EVERY} checkpoint work out the local "
    f"learning coefficient. 4: find level "
    "stretches, the stages, with a rule fixed before the run. 5: compare the stages with what the model can do.",
)
plt.show()

# %% [markdown]
# *How to read this picture.* Box 3 is the new tool. Boxes 1 and 2 are ordinary training. Boxes 4 and 5 ask whether the new number sees anything the ordinary measures do not. "Log steps" means the gaps between checkpoints grow: many checkpoints early, when things change fast, and fewer later. Box 4 is my rule; section 4 says how the paper's differs.
#
# **What this cell does:** draws the ideas in this notebook and how they connect. The two outer boxes are the notebooks and the part of my research programme that this one feeds.

# %% tags=["analyse"]
cm_nodes = {
    "Training run": (12, 48),
    "Checkpoints": (12, 30),
    "Loss landscape": (38, 48),
    "Degeneracy": (38, 30),
    "SGLD sampler": (38, 12),
    "Local learning\ncoefficient (LLC)": (64, 30),
    "Stages (level\nstretches)": (64, 12),
    "Behaviour measures": (90, 12),
    "15 Grokking": (64, 48),
    "19 Fine-tuning": (90, 30),
    "Concept atlas\n(my programme)": (90, 48),
}
cm_edges = [
    ("Training run", "Checkpoints", "saves"),
    ("Training run", "Loss landscape", "crosses"),
    ("Loss landscape", "Degeneracy", "has"),
    ("Degeneracy", "Local learning\ncoefficient (LLC)", "scored by"),
    ("SGLD sampler", "Local learning\ncoefficient (LLC)", "estimates"),
    ("Checkpoints", "SGLD sampler", "start points"),
    ("Local learning\ncoefficient (LLC)", "Stages (level\nstretches)", "level stretches"),
    ("Behaviour measures", "Stages (level\nstretches)", "compared"),
    ("Local learning\ncoefficient (LLC)", "15 Grokking", "tested on (sec. 12)"),
    ("Stages (level\nstretches)", "19 Fine-tuning", "next: alarm?"),
    ("19 Fine-tuning", "Concept atlas\n(my programme)", "feeds"),
]
fig = concept_map(
    cm_nodes,
    cm_edges,
    highlight=["Local learning\ncoefficient (LLC)", "Stages (level\nstretches)"],
    title="The ideas in this notebook and what they feed",
    nb=NB,
    name="concept_map",
    box_w=17,
    alt="Concept map. A training run saves checkpoints and crosses a loss landscape. The landscape has degeneracy, "
        "which "
    "the local learning coefficient measures. An SGLD sampler, started from each checkpoint, estimates the "
    "coefficient. Level "
    "stretches of the coefficient are the stages, which I compare with behaviour measures. Outer boxes: notebook 15 on "
    "grokking is where section 12 tests the coefficient. Notebook 19, on fine-tuning, is not yet published and will ask whether a stage change "
    "could be an alarm, "
    "which would feed my concept atlas.",
)
plt.show()

# %% [markdown]
# *How to read this picture.* The two highlighted boxes are what the notebook is about. Everything to their left is the machinery that produces the number. The right-hand boxes are where the idea goes next in this series.
#
# ## 3. Why I care
#
# When I fine-tune or train a model, I mostly watch one number, the loss, and a few test scores. Those can sit still while something inside the model changes, and they can jump when little has changed inside. For safety work I want to know *when* during training a change happens, so I can look closely at the right checkpoints. If a worrying behaviour forms during fine-tuning, I would like an alarm that rings when something structural changes, not only when a score moves.
#
# My concept atlas asks what post-training changes inside a model. This notebook is the tool for the other question: when does it change? Notebook 15 (grokking) leans on it. Notebook 19 (a narrow lesson, a broad change), not yet published, will lean on it too.
#
# <a id="concept-checkpoint"></a>
#
# #### Concept: checkpoint
#
# > **What it is:** a saved copy of a model's weights at one moment in training, like a save point in a video game.
# >
# > **How I use it:** I save 60 checkpoints per training run, spaced evenly in *log steps* (the same ratio between neighbours, not the same gap). Early checkpoints are close together in steps and late ones are far apart.
# >
# > **Why it matters:** without checkpoints I only ever see the finished model. With them I can replay training and ask when something changed.
#
# <a id="concept-developmental-stage"></a>
#
# #### Concept: developmental stage
#
# > **What it is:** a stretch of training with one character, separated from the next by a clear change. People draw the line in two ways. One way calls the level stretches the stages, like a child who plateaus for months and then picks up a new skill. The paper does the opposite: it puts the stage boundaries where the LLC curve is level (its slope is zero, a *critical point*), and a stage is the rise or fall between two boundaries.
# >
# > **How I use it:** my pre-registered rule takes the first way. I call a stretch a stage when my LLC curve stays level for several checkpoints in a row (the exact rule is in section 5), and the *boundary* between two stages is the middle of the change between them. So my rule does not test the paper's own definition; section 13 adds an exploratory look with the paper's.
# >
# > **Why it matters:** if stages are real, a handful of checkpoints sum up a whole training run, and a change of stage is something to look at.
#
# <a id="concept-log-scale"></a>
#
# #### Concept: log scale
#
# > **What it is:** an axis where each step of 1 in the exponent means ten times bigger. On a log axis of training steps, 10, 100, 1,000 and 10,000 are evenly spaced. A factor of ten in steps is a *decade*, and a *log-log* chart has both axes on log scales, so a power law is a straight line.
# >
# > **How I use it:** every chart of training steps in this notebook has a log axis. The first 100 steps matter as much as the last 10,000.
# >
# > **Why it matters:** on a normal axis the early changes would be squashed against the left edge and invisible.
#
# ## 4. The paper I am replicating
#
# **Paper:** Hoogland, Wang, Farrugia-Roberts, Carroll, Wei and Murfet, [Loss Landscape Degeneracy and Stagewise Development in Transformers](https://arxiv.org/abs/2402.02364) (2024; I read the August 2025 version). This line of work is called *developmental interpretability*: studying how a model's internals form during training.
#
# **What they did.** They trained two small transformers, one on language and one on in-context linear regression. A *transformer* is the kind of neural network behind today's language models. At many checkpoints they estimated the LLC. They put a stage boundary at each *critical point* of the LLC curve, where it is level (in their words, "critical points (that is, plateaus, where the first derivative vanishes)"), so each stage is a rise or a fall of the LLC between two such points. They found that the model's internal structure and behaviour changed at those boundaries. For the regression model they report five stages, in five seeds.
#
# **What I replicate.** The in-context linear regression experiment only. The task and the model are the paper's: a 2-layer transformer, 4 attention heads per layer, embedding size 64 (*attention heads* are the parts that let it look back at earlier items, and the *embedding size* is how many numbers it uses for each item), 51,717 weights, inputs with 4 numbers and 8 examples per sequence, noise variance 0.125 (appendix F.2 and Table 4 of the paper; the model size is the paper's, and the code checks the weight count). I confirmed those sizes in the paper on 4 Dec 2026.
#
# **What I changed, and why.**
#
# | | The paper | Mine | Why |
# |---|---|---|---|
# | Training steps | 500,000 | 100,000 | My budget was a few hours of CPU time. |
# | Checkpoints | 190 | 60 saved, evenly spaced in log steps; LLC at every second one (30) | The machine was shared and busy, so I halved the sampling to stay near a four-hour budget (recorded in the pre-registration). |
# | Training runs | one seed for the main results; five in appendix B.4 | two (seeds 0 and 1) | Time. Two seeds let me see whether a stage repeats, but give the count no interval. |
# | Stage rule | boundaries at critical points of the LLC curve (where it is level); a stage is a rise or fall between them | a stage is a level stretch found by a slope rule fixed before the run (section 5) | I wrote my rule before checking the paper's exact definition. So prediction 1 tests my rule, not the paper's. Section 13 adds an exploratory look with the paper's definition. |
# | Sampler | 10 chains of 5,000 steps, the first 1,000 discarded; batches of 1,024 from a fixed set of 2^20 (about a million) samples | 4 chains of 1,200 steps, the first 450 discarded; batches of 256 from 8,192 fixed inputs | Time. The paper reports up to 72 CPU hours of sampling per training run. Step size 0.0003, localisation 13.3 and inverse temperature 66.7 are the paper's. |
# | Sampler code | the SGLD update in the paper's appendix A.3, equation 8 | `devinterp` 2.0.1's SGLD sampler (section 9) | The library's pull back to the start, γ(w − w*), matches the formula the paper samples from, exp(−nβ · loss − (γ/2)‖w − w*‖²). The paper's printed update step (equation 8) has half that pull, (γ/2)(w − w*). So my setting, 13.3, matches the paper's formula and is twice the pull in that printed step. |
# | In-context learning score | a difference of losses between positions in the input | loss at the last position divided by loss at the first (section 11) | A ratio reads the same at any loss level. The two scores are not directly comparable. |
# | Machine | TPUs for training (1 to 5 TPU-hours per run) and CPUs for the LLC (up to 72 CPU-hours per run), appendices F.2.3 and A.4.2 | one PC, CPU only | No GPU was needed at this size. |
#
# Because I shorten the run and the sampler, I should not expect the same five stages at the same steps. I fixed what I expect before running (section 5).
#
# <a id="concept-in-context-learning"></a>
#
# #### Concept: in-context learning
#
# > **What it is:** a model getting better at a task by using examples it is shown in its input, without changing any weights. Show a model "2 → 4, 3 → 6" and it works out "doubling" from the examples alone.
# >
# > **How I use it:** each input to my model holds up to 8 pairs (x, y) where y is a weighted sum of the four numbers in x, plus a little noise. The weights of that sum are new for every input, so the model has to work them out from the earlier pairs in the same input and predict the next y.
# >
# > **Why it matters:** in-context learning is how large language models adapt to a prompt. A small clean version lets me check, step by step, what the model is doing.
#
# **What this cell does:** draws one input as the model sees it: pairs of x and y laid out as a row of *tokens* (one item of the input; here each x and each y is one token), with the model's job marked, and saves it with its alt text.

# %% tags=["analyse"]
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def plot_task_layout():
    """One input as 2K tokens (x1, y1, x2, y2, ...) with the prediction points marked."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    labels = ["x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"]
    w, gap = 9.2, 2.4
    for i, lab in enumerate(labels):
        x0 = 2 + i * (w + gap)
        is_x = lab.startswith("x")
        ax.add_patch(
            FancyBboxPatch(
                (x0, 17),
                w,
                8,
                boxstyle="round,pad=0.3,rounding_size=1",
                fc="#F1EFE8" if is_x else "#DCEBE9",
                ec="#8A857B",
            )
        )
        ax.text(x0 + w / 2, 21, lab, ha="center", va="center", fontsize=9)
        if is_x:
            ax.add_patch(
                FancyArrowPatch(
                    (x0 + w / 2, 16.6),
                    (x0 + w / 2 + w + gap, 16.6),
                    connectionstyle="arc3,rad=0.9",
                    arrowstyle="-|>",
                    mutation_scale=9,
                    color=ACCENT,
                    lw=1.2,
                )
            )
            ax.text(
                x0 + w / 2 + (w + gap) / 2,
                8.2,
                f"guess {lab.replace('x', 'y')}",
                ha="center",
                fontsize=6.5,
                color=ACCENT,
            )
    ax.text(
        2,
        33,
        "x = 4 numbers (an input)     y = 1 number = (hidden weights of this input) . x + noise     the weights are "
        "new for every input",
        fontsize=7.2,
        color="#3D3D3D",
    )
    ax.text(
        2,
        2.0,
        "The model reads left to right and may only look backwards. At each x it guesses the y that follows, using "
        "the pairs before it.",
        fontsize=7.2,
        color="#3D3D3D",
    )
    ax.set_title("Each input is a row of tokens: at each x the model guesses the next y", loc="left")
    return fig


fig = plot_task_layout()
save_fig_tidy(
    fig,
    "task_layout",
    "A row of eight boxes labelled x1, y1, x2, y2, x3, y3, x4, y4 (the real inputs have eight pairs). A curved arrow "
    "from each x box to the following y box is labelled guess y. A caption explains that x is four numbers and y is "
    "one number made "
    "from hidden weights, new for every input, plus noise.",
    NB,
    stamp=STAMP,
)
plt.show()

# %% [markdown]
# *Reading it.* I only draw four pairs to keep it readable; the real inputs have eight. The first guess has nothing to go on. The last guess has seven pairs to learn from. A model that uses the examples gets better as it moves right.
#
#
# <a id="concept-loss-landscape"></a>
#
# #### Concept: loss and the loss landscape
#
# > **What it is:** the *loss* is a number for how wrong the model is on its training task: lower is better. Picture every possible setting of the model's weights as a spot on a map, with the loss as the height at that spot. That map is the *loss landscape*. Training is a walk downhill.
# >
# > **How I use it:** my model has 51,717 weights, so its landscape has 51,717 directions. I cannot draw that. I draw a 2-direction cartoon of it below, and I measure the real one only through the sampler in the next boxes.
# >
# > **Why it matters:** the shape of the landscape around the model's weights says how many different weight settings would do about as well, and that is what the LLC measures.
#
# <a id="concept-degeneracy"></a>
#
# #### Concept: degeneracy
#
# > **What it is:** many different weight settings giving (nearly) the same loss. A valley with a wide flat floor is degenerate: you can wander far along it without climbing. A narrow pit is not: any step sideways costs you.
# >
# > **How I use it:** the drawing below has two valleys, one with a wide flat floor and one narrow. The learning coefficient tells them apart even though both are the bottom of a valley.
# >
# > **Why it matters:** in the theory behind the paper, a more degenerate spot is a simpler solution, because many settings give the same answer. If a model moves from one kind of solution to another during training, the degeneracy should change. That is the bet this notebook tests.
#
# **What this cell does:** draws a 2-direction loss landscape with a broad, flat-bottomed valley on the left and a narrow, sharp one on the right. In the right-hand chart it counts how much of each valley lies below a loss ceiling, as the ceiling is lowered, and saves both.


# %% tags=["analyse"]
def valley_areas():
    """Area of each valley below a loss ceiling, for ceilings from 0.003 to 0.3, and the log-log slope of each (the learning coefficient)."""
    g = np.linspace(-1.5, 1.5, 1500)
    gx, gy = np.meshgrid(g, g)
    cell = (g[1] - g[0]) ** 2
    ceilings = np.logspace(-2.5, -0.5, 12)
    vol = {
        "flat": np.array([(((gx**4 + gy**4) < c).sum()) * cell for c in ceilings]),
        "sharp": np.array([((8 * (gx**2 + gy**2) < c).sum()) * cell for c in ceilings]),
    }
    slope = {k: np.polyfit(np.log(ceilings), np.log(v), 1)[0] for k, v in vol.items()}
    return ceilings, vol, slope


def plot_loss_surface(ceilings, vol, slope):
    """Left: a made-up 2-weight landscape. Right: the area of each valley below a loss ceiling, as the ceiling falls (log scales)."""
    X, Y = np.meshgrid(np.linspace(-3.4, 3.4, 700), np.linspace(-1.7, 2.1, 390))
    height = np.minimum(
        (X + 1.7) ** 4 + Y**4, 8 * ((X - 1.7) ** 2 + Y**2)
    )  # flat floor x^4 + y^4 on the left, narrow pit 8 (x^2 + y^2) on the right
    fig, (a, b) = new_fig("full", ncols=2, gridspec_kw={"width_ratios": [1.25, 1]})
    a.contourf(X, Y, height, levels=[0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2], cmap="Greys_r", extend="max")
    a.contour(X, Y, height, levels=[0.1, 0.4, 1.6], colors="white", linewidths=0.6)
    for x0, label in ((-1.7, "broad, flat-bottomed valley:\nlow LLC"), (1.7, "narrow, sharp valley:\nhigh LLC")):
        a.text(x0, 1.75, label, ha="center", va="center", fontsize=7.5)
    a.set_xlabel("weight 1")
    a.set_ylabel("weight 2")
    a.grid(False)
    a.set_title("A made-up landscape with two weights", loc="left", fontsize=9)
    for i, (k, lab) in enumerate((("flat", "flat-bottomed"), ("sharp", "narrow"))):
        b.plot(ceilings, vol[k], label=f"{lab}: slope {slope[k]:.2f}", **series_style(i))
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel("loss ceiling (how close to the bottom)")
    b.set_ylabel("area of the valley under the ceiling")
    b.legend(loc="lower right", fontsize=7.5)
    b.set_title("Lower the ceiling: narrow empties faster", loc="left", fontsize=9)
    sup(
        fig,
        "The learning coefficient is how fast a valley empties as the ceiling falls: slope 0.5 for flat-bottomed, 1 "
        "for narrow",
    )
    return fig


SURFACE_CEILINGS, SURFACE_VOL, SURFACE_SLOPE = valley_areas()
fig = plot_loss_surface(SURFACE_CEILINGS, SURFACE_VOL, SURFACE_SLOPE)
save_fig_tidy(
    fig,
    "loss_surface",
    "Two panels. Left: a grey contour map of a made-up landscape with two weights, with a broad flat-bottomed valley "
    "on "
    "the left labelled low LLC and a narrow sharp valley on the right labelled high LLC. Right: a log-log chart of "
    "the area of each valley "
    f"below a loss ceiling against the ceiling. The flat-bottomed valley's line has slope {SURFACE_SLOPE['flat']:.2f} "
    f"and the narrow valley's "
    f"has slope {SURFACE_SLOPE['sharp']:.2f}. The slope is the learning coefficient.",
    NB,
    stamp=STAMP,
)
plt.show()

# %% [markdown]
# *Reading it.* Left: lighter means higher loss. Both valleys reach the same lowest loss. Right: lower the ceiling towards the bottom and ask how much of each valley is still under it. The area under the ceiling falls as a power of the ceiling, and the power (the slope on a log-log chart) is the learning coefficient. The flat-bottomed valley keeps most of its area and has the smaller number. The narrow one empties fast and has the larger one. The numbers for this made-up pair are exact: 0.5 and 1 (the slopes printed on the chart come from counting area on a grid).
#
# <a id="concept-local-learning-coefficient"></a>
#
# #### Concept: local learning coefficient (LLC)
#
# > **What it is:** one number for how degenerate the loss landscape is around a particular set of weights. Roughly, it counts the directions in which the weights are pinned down, half a point for each fully pinned direction, less for directions with a flat floor, and nothing for directions where the weights can move freely without raising the loss. A lower number means a more degenerate spot, a simpler solution.
# >
# > **How I use it:** I work out the LLC at each checkpoint, so the LLC becomes a curve over training. I do not compute it exactly. I estimate it with a sampler (next box). It is also *local*: it describes the neighbourhood of one checkpoint, not the whole landscape.
# >
# > **Why it matters:** the paper's claim is that when the model's internal structure changes, this number changes, and that between changes it stays level. If true, the LLC curve is a way to see the stages of training that the loss curve hides. Source: [Lau et al. 2023](https://arxiv.org/abs/2308.12108).
#
# <a id="concept-sgld"></a>
#
# #### Concept: SGLD sampling (and chains, burn-in, step size)
#
# > **What it is:** *Stochastic Gradient Langevin Dynamics* (SGLD) is a random walk around a starting point in weight space. Each step moves the weights a little downhill on the loss, using a small random *batch* of data (the handful of inputs the loss is measured on at one step), and then adds a little random noise. It is like a hiker in fog who is always nudged downhill but also shaken about, so the walk explores the neighbourhood without wandering off. A *chain* is one such walk. *Burn-in* is the early part of a walk, thrown away. The *step size* is how far each move goes. A gentle pull (*localisation*) keeps the walk near where it began.
# >
# > **How I use it:** for each checkpoint I start 4 chains from its weights, record the loss at every step, drop the burn-in, and average. The LLC estimate is a fixed multiple (the *inverse temperature*) of how much higher the average loss on the walk is than the loss at the checkpoint itself. Steep valley walls push the walk's loss up a lot. A flat floor lets it wander cheaply. That is why the number tracks degeneracy.
# >
# > **Why it matters:** the estimate is only as good as the walk. A walk that has not settled, or a step size that is too big or too small, gives a number that means little. Sections 8, 9 and 12 check this.
#
# <a id="concept-rhat"></a>
#
# #### Concept: sampler convergence (R-hat and drift)
#
# > **What it is:** checks on whether a random walk has settled. *R-hat* compares the spread between the four chains with the spread inside each chain: near 1.00 means the chains agree, above 1.1 is a warning. *Drift* is how much the loss moved between the first and second half of a chain after burn-in. A walk that is still drifting has not settled.
# >
# > **How I use it:** I report both for every checkpoint, plot the raw loss traces for the best and the worst checkpoint, and count the share of checkpoints under 1.1.
# >
# > **Why it matters:** an LLC from an unsettled walk is noise with a plausible-looking number attached. *Diverged* means the walk's loss shot off to infinity (a *non-finite* loss), so there is no estimate at all.
#
# **What this cell does:** draws the recipe for one estimate. Box 5 is the one to remember.

# %% tags=["analyse"]
fig = flow_diagram(
    [
        "Start at one\ncheckpoint's weights.\nWrite down its loss\non a fixed data set",
        "Take a step: move the\nweights downhill a\nlittle, add noise, pull\ngently back to the start",
        f"Record the loss on a\nsmall random batch\n({smp['batch']} inputs). Repeat for\n{smp['steps']:,} steps",
        f"Throw away the first\n{smp['burn_in']} steps (burn-in).\nAverage the rest.\nRepeat for {smp['chains']} chains",
        "LLC = inverse\ntemperature x (average\nwalk loss minus the\ncheckpoint's own loss)",
    ],
    title="One LLC estimate: start, wander nearby, compare the average loss",
    nb=NB,
    name="one_llc_estimate",
    highlight=4,
    rows=2,
    stamp=STAMP,
    alt=f"Flow diagram with five numbered boxes. 1: start at one checkpoint's weights and note its loss. 2: take a "
        f"step, moving the weights "
    f"downhill a little, adding noise and pulling gently back to the start. 3: record the loss on a random batch of "
    f"{smp['batch']} inputs, "
    f"for {smp['steps']} steps. 4: discard the first {smp['burn_in']} steps and average the rest, over "
    f"{smp['chains']} chains. 5: the LLC is "
    "the inverse temperature times the average walk loss minus the checkpoint's loss.",
)
plt.show()

# %% [markdown]
# *Reading it.* This is all the sampler does. The library I use is `devinterp`; section 9 says which part of it. The one thing to remember is box 5: the estimate is a *difference* between the walk's average loss and the loss where the walk began.
#
#
# ## 5. Question, predictions, controls
#
# **The question as a number.** In each of two training runs, how many level stretches (plateaus) does the LLC curve have under a rule I fixed in advance, and does each boundary between stretches line up with a visible change in something the model does?
#
# **Predictions.** I wrote them, and the rule that decides them, in `prereg/2026-12-04-replication-14.md`. The commit that added that file (`35c23eb`) is before any real training run, so it dates the predictions. Later changes are recorded in the file's Deviations section, each in its own dated commit: the sampler's step size and the number of checkpoints measured (`3169b7c`), the grokking addendum (`e0b4701`), which step size gives the primary curve (`b9e814e`), the move to the PC (`186d555`) and the grokking source (`9474a27`). All of these came before any stage rule was applied to a real curve. Three notes came after the results and are marked so: prediction 2 as "not tested" (`2f5a893`); note 8 (`218a1bd`), written after two separate checks, on the paper's stage definition, the walk-loss analysis in section 13 and some corrections of record; and note 9 (`ce5e5d1`), on what was already known when note 8 was written. The cell below prints the file's hypotheses and stage rule, which are unchanged since `35c23eb`.
#
# **What this cell does:** reads the pre-registration file and shows its hypotheses and its stage rule.

# %% tags=["analyse"]
prereg = (ROOT / "prereg/2026-12-04-replication-14.md").read_text()
section = prereg.split("## Hypotheses")[1].split("## Controls")[0] if "## Hypotheses" in prereg else prereg
display(Markdown("## Hypotheses" + section))

# %% [markdown]
# **Controls, and what each one can and cannot rule out.** The last row was added after the results.
#
# | Control | The boring explanation it tests | What it can show |
# |---|---|---|
# | A toy model whose LLC is known exactly (section 8) | "The sampler and the formula give wrong numbers even when the answer is known." | Only at the toy's own sampler settings (section 8), not the real run's. |
# | LLC of the untrained model (step 0) | "The estimator reports a high number for a model that has learned nothing." | It does not show that the number tracks anything beyond the loss. |
# | A second training run (seed 1) | "The stages are an accident of one run." | With two seeds, agreement, not an interval. |
# | Three step sizes for the sampler (section 12) | "The curve's shape is an artefact of one sampler setting." | The shape only; the level moves with the step size. |
# | Sampler traces and a convergence score (section 12) | "The sampler never settled, so each estimate is noise." | That the chains agree, not that they found the right answer. |
# | The chance rate for a random boundary (section 12) | "Something changes in the behaviour almost everywhere, so any boundary will line up." | Not used: there were no boundaries. |
# | The LLC against the checkpoint's own loss (section 13, added after the results) | "The LLC curve is the loss curve in another form." | It mostly is, up to step 20,991. |
#
# **The rule that finds stages.** The code that applies it is printed below so you can read it. It uses only the saved LLC table, so it can be checked without re-running anything.
#
# <a id="concept-plateau-rule"></a>
#
# #### Concept: plateau rule (slope under a threshold for k checkpoints)
#
# > **What it is:** a written recipe for deciding where a curve is level. At each checkpoint I fit a short straight line through its neighbours and read its slope. If the slope is small for five checkpoints in a row, that stretch is a plateau.
# >
# > **How I use it:** "small" means below the larger of two things: 15% of the curve's total height per tenfold increase in steps, and three times the slope's own noise from the sampler. The second part stops a curve that is only noise from being cut into stages.
# >
# > **Why it matters:** if I chose the threshold after seeing the curve, I could find stages in anything. Fixing it first is the honest test.
#
# **What this cell does:** prints the source of the rule, then tests it on three made-up curves with noise added: a staircase with four levels, a flat line and a steady ramp. The rule should find four plateaus, one and none. It draws the result and checks the counts.

# %% tags=["analyse"]
import inspect

print(inspect.getsource(stages14.plateaus))
print(inspect.getsource(stages14.boundaries))


def planted_curves(seed: int = 14):
    """Three made-up LLC curves with noise: a four-level staircase, a flat line and a steady ramp, with the plateau count planted in each."""
    rng = np.random.default_rng(seed)
    steps = np.geomspace(10, 100_000, 56)
    stair = np.repeat([0.0, 10.0, 25.0, 15.0], 14) + rng.normal(0, 0.3, 56)
    return steps, {
        "Staircase": (stair, 4),
        "Flat line": (5 + rng.normal(0, 0.2, 56), 1),
        "Steady ramp": (np.linspace(0, 20, 56) + rng.normal(0, 0.2, 56), 0),
    }


def plot_planted():
    """Run the stage rule on the planted curves and draw them; returns the figure and the found and planted counts."""
    steps, curves = planted_curves()
    fig, axes = new_fig("full", ncols=3)
    found = {}
    for ax, (name, (y, want)) in zip(axes, curves.items()):
        runs = stages14.plateaus(steps, y, se=np.full(len(y), 0.3 if "Stair" in name else 0.2))
        found[name] = (len(runs), want)
        ax.plot(steps, y, "o", ms=2.5, color=SERIES[0])
        for j, (a, b) in enumerate(runs):
            ax.axvspan(steps[a], steps[b], color=SERIES[2], alpha=0.18)
        ax.set_xscale("log")
        ax.set_xlabel("step")
        ax.set_title(f"{name}: found {len(runs)}, planted {want}", loc="left", fontsize=8.5)
    axes[0].set_ylabel("made-up LLC")
    sup(fig, "The stage rule finds the four planted levels, one level stretch in a flat line and none in a steady ramp")
    return fig, found


fig, PLANTED = plot_planted()
save_fig_tidy(
    fig,
    "planted_stages",
    "Three small scatter charts of made-up LLC curves against step on a log axis with green bands where the rule "
    "finds plateaus. A four-level staircase shows four bands. A noisy flat line shows one band. A steady ramp shows "
    "none.",
    NB,
    stamp="PLUMBING TEST, NOT A RESULT",
)
plt.show()
print({k: f"found {a}, planted {b}" for k, (a, b) in PLANTED.items()})
assert all(a == b for a, b in PLANTED.values())

# %% [markdown]
# *Reading it.* The flat line counts as one plateau, because the whole curve is level. That is the rule saying "no stages", and it is how I read a result of one plateau. The ramp has no level stretch at all.
#
# ## 6. Setup
#
# **What this cell does:** lists every setting in one place: the model, the training run, the sampler and the stage rule. Nothing here can change a result, because this notebook only reads saved tables.

# %% tags=["analyse"]
LIVE = os.environ.get("LIVE") == "1"
assert not LIVE, "This notebook only reads saved tables. Training and sampling are in scripts/run_14.py."
display(
    Markdown(f"""
| Setting | Value |
|---|---|
| Model | {cfg["layers"]} layers, {cfg["heads"]} heads, embedding size {cfg["d_embed"]}, MLP size {cfg["d_mlp"]} |
| Task | {cfg["D"]} numbers per input, {cfg["K"]} examples per sequence, noise variance {cfg["sigma2"]} |
| Training | {cfg["steps"]:,} steps, batch {cfg["batch"]}, Adam, peak learning rate {cfg["lr"]}, one-cycle linear schedule |
| Training seeds | {", ".join(map(str, SEEDS))} (the seed fixes the starting weights and the stream of training data) |
| Checkpoints | {cfg["n_ckpt"]} evenly spaced in log steps, plus step 0 (the untrained model). LLC at {LLC_EVERY} checkpoint: {llc[llc.seed == SEEDS[0]].step.gt(0).sum()} plus step 0 |
| Sampler | devinterp SGMCMC.sgld, {smp["chains"]} chains of {smp["steps"]:,} steps, {smp["burn_in"]} burn-in, step size {smp["lr"]}, localisation {smp["gamma"]}, inverse temperature {smp["nbeta"]}, batch {smp["batch"]}, {smp["n_data"]:,} fixed contexts |
| Stage rule | slope over {stages14.SLOPE_POINTS} checkpoints, flat if under {stages14.SLOPE_FRACTION:.0%} of the range per decade or {stages14.NOISE_SIGMAS:g} slope-noise units, plateau = {stages14.K_WINDOW} in a row |
| Behaviour link | within {stages14.ALIGN_WINDOW} checkpoints, at least {stages14.ALIGN_RATIO:g} times the median change |
""")
)
print("LIVE = False: nothing in this notebook trains a model or runs the sampler.")

# %% [markdown]
# ## 7. Data
#
# The "data" are not a file of examples. A fresh batch of inputs is made at every training step from a random-number recipe, so the model never sees the same input twice. For the checks below I make a fixed set of 2,048 inputs that is the same for every checkpoint.
#
# **What this cell does:** makes three example inputs with the same recipe the training uses (with its own seed, for display only) and shows them as text.


# %% tags=["analyse"]
def example_context(seed: int, D: int = 4, K: int = 4, sigma2: float = 0.125):
    """One input made with the task's recipe. Returns the hidden weights, x (K, D) and y (K)."""
    rng = np.random.default_rng(seed)
    t = rng.normal(size=D)
    x = rng.normal(size=(K, D))
    return t, x, x @ t + rng.normal(0, np.sqrt(sigma2), K)


for i, seed in enumerate((1, 2, 3), start=1):
    t, x, y = example_context(seed)
    turns = [(f"Pair {k + 1}", f"x = ({', '.join(f'{v:+.2f}' for v in x[k])})\ny = {y[k]:+.2f}") for k in range(3)]
    turns.append(
        (
            "The model's job",
            f"Given pairs 1 to 3 and x = ({', '.join(f'{v:+.2f}' for v in x[3])}), guess y.\n"
            f"The answer is {y[3]:+.2f}. The hidden weights for this input were ({', '.join(f'{v:+.2f}' for v in t)}).",
        )
    )
    display(Markdown(f"**Example input {i}**\n\n" + show_transcript(turns)))

# %% [markdown]
# *Reading it.* The hidden weights are never shown to the model. It sees only the pairs. With three pairs and four hidden weights the problem is not fully pinned down, which is why even the best possible predictor still makes errors at first. Each new pair narrows it.
#
# <a id="concept-baseline-predictors"></a>
#
# #### Concept: baseline predictors (guess zero, least squares, ridge)
#
# > **What it is:** simple rules for the same job, to measure the model against. *Guess zero* ignores the examples. *Least squares* fits a straight line through the pairs so far. *Ridge regression* does the same but pulls the fitted weights gently towards zero, which is the best you can do when you know the hidden weights are drawn from a bell curve with the noise level I use.
# >
# > **How I use it:** I compute all three on the same fixed inputs. Ridge is the best possible predictor for this task, so a model that matches it has learned to use the examples as well as it can. Guess zero is what a model does if it ignores them.
# >
# > **Why it matters:** "the loss went down" says little. "The model went from guess zero to ridge" says what it learned.
#
# **What this cell does:** checks the baselines against facts I can work out by hand, then draws their loss at each position in the input and saves the chart.

# %% tags=["analyse"]
b_in = base[base.dist == "in"].pivot(index="k", columns="predictor", values="loss")
b_ood = base[base.dist == "ood"].pivot(index="k", columns="predictor", values="loss")
checks = {
    "guess zero at the first position is about D + noise = 4.125 (2,048 inputs, so give or take 0.4)": abs(
        b_in.loc[1, "zero"] - 4.125
    )
    < 0.4,
    "ridge equals guess zero at the first position (nothing to learn from yet)": abs(
        b_in.loc[1, "ridge"] - b_in.loc[1, "zero"]
    )
    < 1e-6,
    "ridge at the last position is close to the noise floor 0.125": 0.125 < b_in.loc[8, "ridge"] < 0.35,
    "ridge beats guess zero from position 2 onwards": bool((b_in.loc[2:, "ridge"] < b_in.loc[2:, "zero"]).all()),
}
for name, ok in checks.items():
    print(("PASS  " if ok else "FAIL  ") + name)
assert all(checks.values())


def plot_baselines():
    """Loss of the three baselines at each position in the input, for normal and wide inputs."""
    fig, axes = new_fig("full", ncols=2, sharey=True)
    for ax, (tab, title) in zip(
        axes, ((b_in, "Inputs like the training inputs"), (b_ood, "Inputs 4 times wider (variance 4)"))
    ):
        for i, name in enumerate(["zero", "ols", "ridge"]):
            if name in tab:
                ax.plot(
                    tab.index,
                    tab[name],
                    label={"zero": "guess zero", "ols": "least squares", "ridge": "ridge (best possible)"}[name],
                    **series_style(i),
                )
        ax.axhline(0.125, color="grey", lw=1)
        ax.set_yscale("log")
        ax.set_xlabel("position in the input (examples seen so far + 1)")
        ax.set_title(title, loc="left", fontsize=9)
    axes[0].set_ylabel("average squared error (log scale)")
    axes[1].legend(
        *axes[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0, 0.07), fontsize=7
    )  # the right panel has room; the left one is full
    axes[0].text(8, 0.135, "noise floor 0.125", ha="right", va="bottom", fontsize=7, color="#5A5A5A")
    fold = b_in.loc[1, "ridge"] / b_in.loc[8, "ridge"]
    sup(
        fig,
        f"Ridge learns from the examples fast: its error falls {fold:.0f}-fold from the first position to the eighth",
    )
    return fig


fig = plot_baselines()
save_fig_tidy(
    fig,
    "task_baselines",
    "Two line charts of average squared error on a log scale against position in the input, 1 to 8. Guess zero is "
    f"flat near {b_in.loc[1, 'zero']:.1f}. Ridge regression, the best possible predictor, falls from "
    f"{b_in.loc[1, 'ridge']:.1f} at position 1 "
    f"to {b_in.loc[8, 'ridge']:.2f} at position 8. Least squares starts at or above ridge and falls. A grey line "
    f"marks the noise floor "
    "0.125. The right chart shows guess zero and ridge for inputs four times as wide; least squares is not drawn there.",
    NB,
    stamp=STAMP,
)
plt.show()

# %% [markdown]
# *Reading it.* Ridge (green, dotted) is the target: its error falls as it sees more examples and gets close to the noise floor, the error no predictor can beat. Guessing zero (blue) never improves. Least squares (orange) spikes at position 5, where it has exactly four examples for four unknowns and fits their noise perfectly. A model that learns in context should move from the blue line towards the green one.
#
# ## 8. Does the pipeline work?
#
# Before spending hours on the real run I test the machinery on cases where I know the answer. Section 5 already tested the stage rule on made-up curves. Here there are two more tests: the first checks the sampler, and the second runs the whole pipeline on a tiny model.
#
# <a id="concept-known-answer-test"></a>
#
# #### Concept: known-answer test
#
# > **What it is:** running a tool on a case where the right answer is known in advance, so a wrong answer shows up as an error and not as a finding.
# >
# > **How I use it:** a four-weight toy "landscape" whose learning coefficient I can write down: two weights where the loss is the weight squared (each is worth 1/2) and two where it is the weight to the fourth power, which has a flat floor (each is worth 1/4). The true value is 1/2 + 1/2 + 1/4 + 1/4 = 1.5. I run the same sampler and the same formula on it.
# >
# > **Why it matters:** if the estimator cannot find 1.5 here, no number it gives me for the transformer can be trusted. I set the bar before the run: within 20%. The toy runs with its own sampler settings, chosen for a four-weight bowl: step size 0.002, localisation 0.01, inverse temperature 100, 4 chains of 6,000 steps with the first 1,500 discarded. They are not the real run's settings.
#
# **What this cell does:** shows the toy's four chain estimates against the true value.


# %% tags=["analyse"]
def plot_toy_check(t: dict):
    """The toy's four chain estimates against its true learning coefficient."""
    fig, ax = new_fig("half")
    chains = np.array(t["per_chain"])
    ax.axhspan(t["true"] * 0.8, t["true"] * 1.2, color="grey", alpha=0.15, label="within 20% of the truth")
    ax.axhline(t["true"], color="black", lw=1.2, label=f"true value {t['true']}")
    ax.plot(np.arange(len(chains)) + 1, chains, "o", color=SERIES[0], label="one chain")
    ax.axhline(t["estimate"], color=SERIES[1], ls="--", lw=1.6, label=f"estimate {t['estimate']:.2f}")
    ax.set_xticks(np.arange(len(chains)) + 1)
    ax.set_xlabel("chain")
    ax.set_ylabel("LLC estimate")
    ax.set_ylim(1.1, 1.9)
    ax.legend(fontsize=6.5, loc="upper left", ncols=1)
    ax.set_title(f"Toy with true value 1.5: estimate off by {t['rel_error']:.0%}", loc="left", fontsize=9)
    return fig


fig = plot_toy_check(toy)
save_fig_tidy(
    fig,
    "toy_check",
    f"Dot chart of the four chain estimates of a toy model's learning coefficient. The true value is {toy['true']}, a "
    f"black "
    f"line, with a grey band for within 20%. The four chains and their average ({toy['estimate']:.2f}, dashed) all "
    f"sit inside the band.",
    NB,
    stamp="PLUMBING TEST,\nNOT A RESULT" if PLUMBING else STAMP,
)
plt.show()
print(
    f"estimate {toy['estimate']:.3f} against true {toy['true']}: relative error {toy['rel_error']:.1%} (bar: 20%); "
    f"R-hat {toy['rhat']:.3f}"
)
assert toy["rel_error"] < 0.20

# %% [markdown]
# *Reading it.* The estimate lands well inside the bar. This shows that the sampler and the formula give the right answer for a known case, at the toy's own settings. It does not show that the real run's settings, which are the paper's, give the right answer for a transformer.
#
# **What this cell does:** loads the plumbing run, the whole pipeline on a model of 1 layer and width 16, trained for 500 steps with 5 checkpoints, and draws its LLC curve and loss. These are from `data/14/plumbing/`.

# %% tags=["collect"]
PLUMB = ROOT / "data/14/plumbing"
plumb_llc = pd.read_parquet(PLUMB / "llc_seed0_main.parquet")
plumb_beh = pd.read_parquet(PLUMB / "behaviour_seed0.parquet")
print(
    f"loaded {len(plumb_llc)} LLC rows (sha256 {file_hash(PLUMB / 'llc_seed0_main.parquet')}) and {len(plumb_beh)} "
    f"behaviour rows "
    f"(sha256 {file_hash(PLUMB / 'behaviour_seed0.parquet')})"
)


# %% tags=["analyse"]
# What this cell does: draws the plumbing run's LLC curve and loss from the tables loaded above.
def plot_plumbing_run(l: pd.DataFrame, b: pd.DataFrame):
    """LLC curve and loss of the tiny plumbing run."""
    fig, (a, c) = new_fig("full", ncols=2)
    l = l[l.step > 0]
    a.errorbar(l.step, l.llc_mean, yerr=l.llc_std, fmt="o-", color=SERIES[0], capsize=3)
    a.set_xscale("log")
    a.set_xlabel("training step")
    a.set_ylabel("LLC estimate (4 chains, mean and spread)")
    a.set_title("LLC at 5 checkpoints", loc="left", fontsize=9)
    c.plot(b.step[b.step > 0], b.loss[b.step > 0], "o-", color=SERIES[1])
    c.axhline(b.loss_ridge.iloc[0], color="grey", ls="--")
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlabel("training step")
    c.set_ylabel("loss")
    plain_log_ticks(c.yaxis)
    c.set_title("Loss, with ridge (dashed)", loc="left", fontsize=9)
    sup(fig, "Plumbing test: every step ran on a 1-layer, 16-wide model; none of these numbers is a result")
    return fig


fig = plot_plumbing_run(plumb_llc, plumb_beh)
save_fig_tidy(
    fig,
    "plumbing_run",
    "Two small charts from the plumbing test on a tiny model, trained for 500 steps with 5 checkpoints. Left: the "
    "LLC estimate with its spread over four chains against training step. Right: loss against step with the ridge "
    "baseline dashed.",
    NB,
    stamp="PLUMBING TEST, NOT A RESULT",
)
plt.show()

# %% [markdown]
# *Reading it.* The curve is noisy and the model is far too small to show anything. What matters is that every table was written, every chart was drawn, and the LLC estimate came out for every checkpoint. The early values are negative: a checkpoint that is not yet at the bottom of a valley lets the sampler slide downhill, so the walk's loss ends *below* the starting loss. The LLC is only meaningful near a minimum, and I keep that in mind for the first checkpoints of the real run.
#
# The same plumbing run is exercised by the test `tests/test_14_icl.py`, which also runs this whole notebook on the tiny model's tables (`NB14_PLUMBING=1`), so every chart in it is drawn once at toy size. Those figures are in `figures/14/plumbing/`, each stamped.
#
# **The planted test for the grokking part (section 12).** The grokking part uses the same sampler on a different model, through `scripts/grok_llc_14.py`. Before running it on notebook 15's checkpoints I ran that script, unchanged, on a planted model whose answer I know: a linear model on 16 inputs. Its loss is a smooth bowl, so the LLC has a closed form (a formula I can compute exactly): about half the number of weights that the loss depends on. I planted two checkpoints. The "memorising" one uses all 16 weights, so its LLC should be about 8, half of 16. The exact value is 7.3, because the sampler is pulled gently back to its start. The "last" one uses only 4 weights, so its LLC should be about 2 (exactly 1.8). The test passes if the prediction-3 rule finds that fall, and finds no fall when the last checkpoint is the same 16-weight model again. It is saved in `data/14/plumbing/` and kept as `tests/test_14_grok.py`.
#
# **What this cell does:** reads the saved planted test and shows each estimate beside its closed form, and what the prediction-3 rule decided in each case.

# %% tags=["analyse"]
display(Markdown("**PLUMBING TEST, NOT A RESULT.** Planted models, not notebook 15's run."))
gp = json.loads((ROOT / "data/14/plumbing/grok_plumbing.json").read_text())
rows = []
for case, label in (
    ("planted_fall", "fall planted (16 weights, then 4)"),
    ("planted_none", "nothing planted (16, then 16)"),
):
    for e, v in gp[case]["estimate_vs_closed_form"].items():
        rows.append(
            {
                "case": label,
                "checkpoint": {"10": "memorising", "20": "last"}[e],
                "closed form": round(v["closed_form"], 2),
                "estimate": round(v["estimate"], 2),
                "error": f"{v['rel_error']:.0%}",
            }
        )
display(pd.DataFrame(rows))
for case, label in (("planted_fall", "fall planted"), ("planted_none", "nothing planted")):
    h = gp[case]["h3"]
    print(
        f"{label}: fall {h['gap']:.2f} against the bar {h['bar (3 x larger SD)']:.2f}, so the rule says "
        f"{'a fall' if h['held'] else 'no fall'}"
    )
start = pd.read_parquet(ROOT / "data/14/plumbing/grok_llc.parquet").set_index("step").llc_mean[0]
print(
    f"step-size rule picked {gp['step_size_rule_picked']:g}; rejected {gp['rejected']} (1e-2 was planted to diverge). "
    f"Random starting weights, far from a minimum: {start:,.0f}"
)

# %% [markdown]
# *Reading it.* PLUMBING TEST, NOT A RESULT. The estimates sit 8 to 9% above the closed form, which is the size of bias I expect from the sampler's step size, and within the 20% bar of the toy check. The rule finds the planted fall and finds nothing when nothing is planted. The last line is the warning for the real run: at random weights, far from any minimum, the "LLC" is a large negative number with no meaning.
#
# ## 9. The real run
#
# **What I ran.**
#
# - Two training runs of the paper's model (2 layers, 4 heads, width 64, 51,717 weights), seeds 0 and 1, 100,000 steps each.
# - I saved 60 checkpoints, evenly spaced on a log scale, plus the untrained model at step 0, and measured the behaviour of each.
# - I estimated the LLC at every second one (30, plus step 0), with 4 chains each. I halved the LLC checkpoints because the shared machine was slow and the projected total passed four hours.
# - The primary curve uses the paper's step size, 0.0003. As the step-size check, seed 0 also has step size 0.001 at every second checkpoint and 0.0001 at every fourth.
# - All of it ran in `scripts/run_14.py`, on one PC, CPU only, with no paid service.
#
# The first collection ran on my Mac. Its checkpoints stayed there when the work moved to the PC, so I trained both seeds again on the PC and re-collected there every table the predictions use (pre-registration, deviation 5). Two tables below are Mac data and are labelled so where they appear: the spare-model calibration, and the seed-1 curve at step size 0.001. The PC tables match the Mac's closely: training loss differs by at most 0.005% and the behaviour measures by at most 0.4%, at any checkpoint; the LLC estimates differ by at most 0.4, less than the spread between chains at that checkpoint (the cell below). The step size 0.001 diverged at the same 5 checkpoints of seed 0 on both machines.
#
# **What this cell does:** draws where the main run's tables in `data/14/` come from.

# %% tags=["analyse"]
flow = {
    "train": f"scripts.run_14 train\n{len(SEEDS)} seeds, {cfg['steps']:,}\nsteps",
    "ckpt": f"runs/14/ckpt\n{cfg['n_ckpt'] + 1} checkpoints per seed\n(not in git)",
    "beh": "behaviour_seed*.parquet\nloss_by_k, demo,\ntrain_log",
    "llc": f"scripts.run_14 llc\n{smp['chains']} chains per checkpoint",
    "tab": "llc_seed*.parquet\nllc_traces_seed*.parquet",
    "nb": "This notebook\nfinds stages and\ndraws charts",
    "figs": "figures/14\nand alt.json",
}
fig = concept_map(
    nodes={
        flow["train"]: (11.5, 35),
        flow["ckpt"]: (39, 35),
        flow["beh"]: (39, 54),
        flow["llc"]: (39, 15),
        flow["tab"]: (64, 15),
        flow["nb"]: (88, 35),
        flow["figs"]: (88, 11),
    },
    edges=[
        (flow["train"], flow["ckpt"], "saves"),
        (flow["ckpt"], flow["beh"], "measured"),
        (flow["ckpt"], flow["llc"], "start points"),
        (flow["llc"], flow["tab"], ""),
        (flow["beh"], flow["nb"], "saved tables"),
        (flow["tab"], flow["nb"], "saved tables"),
        (flow["nb"], flow["figs"], ""),
    ],
    highlight=[flow["nb"]],
    title="Where the main run's tables in data/14 come from (the rest: appendix)",
    nb=NB,
    name="data_flow",
    box_w=21,
    alt=f"Data flow diagram for the main tables. Training ({len(SEEDS)} seeds, {cfg['steps']:,} steps) saves "
        f"checkpoints. Checkpoints are measured "
    "for behaviour and are also the start points for the LLC sampler. Both write saved tables. This notebook reads "
    "the tables, finds stages and "
    "draws the figures. The grokking, calibration, toy and Mac tables are listed in the appendix.",
)
plt.show()

# %% [markdown]
# *How to read this picture.* Follow the arrows from left to right. The checkpoints stay out of git. Everything to the right of the saved tables runs on an ordinary computer in minutes.
#
# **What this cell does:** compares the PC tables with the Mac tables kept in `data/14/mac/` (a different machine and different model weights; they score no prediction). It prints the largest difference at any shared checkpoint.

# %% tags=["analyse"]
MAC = ROOT / "data/14/mac"
if not PLUMBING and MAC.exists():
    rows = []
    for s in SEEDS:
        t = train_log[train_log.seed == s].merge(
            pd.read_parquet(MAC / f"train_log_seed{s}.parquet"), on="step", suffixes=("", "_mac")
        )
        rows.append(
            {
                "table": f"training loss, seed {s}",
                "shared rows": len(t),
                "largest difference": f"{((t.train_loss - t.train_loss_mac).abs() / t.train_loss_mac).max():.4%}",
            }
        )
        b = beh[beh.seed == s].merge(
            pd.read_parquet(MAC / f"behaviour_seed{s}.parquet"), on="step", suffixes=("", "_mac")
        )
        worst = max(
            ((b[c] - b[f"{c}_mac"]).abs() / b[f"{c}_mac"].abs()).max()
            for c in ("loss", "mean_sq_prediction", "icl_score", "dist_to_ridge", "ood_excess")
        )
        rows.append(
            {"table": f"behaviour measures, seed {s}", "shared rows": len(b), "largest difference": f"{worst:.2%}"}
        )
    for f in sorted(MAC.glob("llc_seed*_*.parquet")):
        if not (DATA / f.name).exists():
            continue
        j = (
            pd.read_parquet(DATA / f.name)
            .merge(pd.read_parquet(f), on="step", suffixes=("", "_mac"))
            .dropna(subset=["llc_mean", "llc_mean_mac"])
        )
        d = (j.llc_mean - j.llc_mean_mac).abs()
        rows.append(
            {
                "table": f"LLC {f.stem[4:]}",
                "shared rows": len(j),
                "largest difference": f"{d.max():.2f} LLC (chain SD there {j.llc_std[d.idxmax()]:.2f})",
            }
        )
    display(pd.DataFrame(rows))
    print(
        "diverged at step size 0.001, seed 0: PC",
        sorted(sens[sens.llc_mean.isna() & np.isclose(sens.lr, 1e-3)].step.tolist()),
        "Mac",
        sorted(pd.read_parquet(MAC / "llc_seed0_main.parquet").query("llc_mean != llc_mean").step.tolist()),
    )

# %% [markdown]
# *Reading it.* Training on one thread per run is close to deterministic, so the PC models are almost the Mac models: the differences are rounding, far below the spread between sampler chains. The predictions are scored on the PC tables only.
#
# **Which part of `devinterp`.** The `devinterp` library (version 2.0.1, from Timaeus) has a high-level `llc()` function. It expects a language model and token data, not a regression model with numbers as input, and it is documented for large language models. It also has no calibration routine: its documentation only says that sampling is sensitive to its settings. I therefore use the library's own SGLD sampler, `SGMCMC.sgld`, which is the replacement for the deprecated `SGLD` class, inside a short loop that I wrote. The library does the sampling step, including the pull back to the start. I do the bookkeeping: the small random batches, the loss at the checkpoint, and the formula in box 5 of the picture above.
#
# **How I chose the sampler settings.** Not on the real runs. I started from the paper's own values (step size 0.0003, localisation 13.3, inverse temperature 66.7), because this is a replication, and checked them on my model. I trained a spare model (seed 99, 20,000 steps; Mac data, collected before the move to the PC) and tried four step sizes on three of its checkpoints (early, middle, late). The rule, written in the pre-registration, works like this. A step size passes if the four chains settle at all three checkpoints. Settled means three things. The chains agree: the R-hat score is under 1.1. The loss never becomes infinite. And the loss has stopped climbing by the end of the walk: the drift is under 10% of the loss rise, with the real run's chain length and burn-in. If the paper's step size passes, I keep it. If not, I take the largest one I tried that does. I also tried three higher inverse temperatures on the late checkpoint, as a check on that choice. The cell below applies the rule to the saved traces.
#
# **What the rule said, and what I did.** Applied to the spare model's traces, the rule rejects the paper's 0.0003 (at the early checkpoint the walk was still drifting) and picks 0.001. I ran 0.001 first. On the real runs it diverged, with a non-finite loss, at checkpoints in the middle of training (about steps 2,000 to 15,000), where the learning rate is highest: 5 of 30 in seed 0 on the PC, and 7 of 30 in seed 1 on the Mac (Mac data: that curve was not re-collected on the PC, because no prediction uses it). So that curve has a hole. I then ran 0.0003, which gave finite estimates everywhere. I decided that before applying the stage rule to any curve, and wrote it in the pre-registration (deviation 4). The primary curve is therefore the 0.0003 one, and 0.001 is a sensitivity run.
#
# **What this cell does:** loads the calibration traces (Mac data) and applies the rule to them.


# %% tags=["analyse"]
def calibration_summary(c: pd.DataFrame, tr: pd.DataFrame) -> pd.DataFrame:
    """Per calibration trial: R-hat, drift and loss rise, from its saved trace cut to the real run's chain length and burn-in."""
    rows = []
    every = int(tr.groupby(["tag", "step", "chain"]).t.diff().dropna().min())
    n_keep, n_burn = smp["steps"] // every, smp["burn_in"] // every
    for (tag, step), g in tr.groupby(["tag", "step"]):
        x = np.stack([v.sort_values("t").loss.to_numpy()[:n_keep] for _, v in g.groupby("chain")])[:, n_burn:].astype(
            float
        )
        meta = c[(c.tag == tag) & (c.step == step)].iloc[0]
        n = x.shape[1]
        within, between = x.var(1, ddof=1).mean(), n * x.mean(1).var(ddof=1)
        rhat = float(np.sqrt(((n - 1) / n * within + between / n) / within)) if np.isfinite(x).all() else np.nan
        drift = float((x[:, n // 2 :].mean(1) - x[:, : n // 2].mean(1)).mean())
        rise = float(x.mean() - meta.init_loss)
        rows.append(
            {
                "nbeta": meta.nbeta,
                "lr": meta.lr,
                "step": int(step),
                "rhat": rhat,
                "drift": drift,
                "rise": rise,
                "llc": meta.nbeta * rise if np.isfinite(rise) else np.nan,
                "llc_sd": meta.llc_std,
            }
        )
    out = pd.DataFrame(rows)
    out["ok"] = (out.rhat < 1.1) & (out.drift.abs() < 0.10 * out.rise.abs().clip(lower=1e-9))
    return out


if len(calib):
    cal = calibration_summary(calib, read_tables("calibration/calibration_traces.parquet"))
    paper = cal[np.isclose(cal.nbeta, smp["nbeta"])]
    by_lr = paper.groupby("lr").ok.all()
    display(
        paper.rename(columns={"lr": "step size", "llc": "LLC", "rhat": "R-hat", "step": "checkpoint step"})
        .pivot_table(index="step size", columns="checkpoint step", values=["LLC", "R-hat"])
        .round(2)
    )
    PAPER_LR = 3e-4
    chosen = PAPER_LR if by_lr.get(PAPER_LR, False) else float(by_lr[by_lr].index.max())
    bad = paper[(paper.lr == PAPER_LR) & ~paper.ok]
    print(
        f"step sizes that settle at every calibration checkpoint: {[f'{v:g}' for v in by_lr[by_lr].index]}; the paper's {PAPER_LR:g} passes: {bool(by_lr.get(PAPER_LR, False))}"
    )
    print(
        *[
            f"the paper's step size, spare model step {r.step}: drift {abs(r.drift):.3f} is "
            f"{abs(r.drift) / abs(r.rise):.0%} of the loss rise {r.rise:.3f} (bar 10%)"
            for r in bad.itertuples()
        ],
        sep="\n",
    )
    late = cal[cal.step == cal.step.max()].llc.dropna()
    print(
        f"late checkpoint: estimates run from {late.min():.0f} to {late.max():.0f} over all {len(late)} settings that "
        f"did not diverge"
    )
    print(
        f"the rule's outcome is {chosen:g}; the primary curve uses {smp['lr']:g} because {chosen:g} diverged at "
        f"mid-training checkpoints (section 12)"
    )
else:
    print("no calibration table in plumbing mode")


def plot_calibration(cal: pd.DataFrame):
    """Calibration LLC estimates against step size, one panel per spare-model checkpoint (Mac data)."""
    steps = sorted(cal.step.unique())
    fig, axes = new_fig("full", ncols=len(steps), sharey=False)
    for ax, st in zip(np.atleast_1d(axes), steps):
        d = cal[cal.step == st]
        for i, (nb, g) in enumerate(sorted(d.groupby("nbeta"))):
            g = g.sort_values("lr")
            ax.errorbar(
                g.lr, g.llc, yerr=g.llc_sd, label=f"inverse temp. {nb:g}", capsize=2, **series_style(i), ms=3.5, lw=1.2
            )
        main = d[np.isclose(d.nbeta, smp["nbeta"])].sort_values(
            "lr"
        )  # R-hat in the subtitle, so no label sits on the data
        ax.axvline(smp["lr"], color="grey", ls="--", lw=1.0)
        ax.set_xscale("log")
        ax.set_xlabel("step size")
        ok, bad = main[np.isfinite(main.rhat)], main[~np.isfinite(main.rhat)]
        ax.set_title(
            f"spare model, step {int(st):,}\nR-hat "
            + ", ".join(f"{v:.2f}" for v in ok.rhat)
            + ("".join(f"\n({v:g} diverged)" for v in bad.lr)),
            loc="left",
            fontsize=8.5,
        )
    np.atleast_1d(axes)[0].set_ylabel("LLC estimate (4 chains)")
    np.atleast_1d(axes)[-1].legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    sup(
        fig,
        "Mac data, spare model: the estimate rises with the step size, and 0.003 diverges at all three checkpoints "
        "(dashed: the step size I used)",
    )
    return fig


if len(calib):
    fig = plot_calibration(cal)
    save_fig_tidy(
        fig,
        "calibration",
        "Mac data. Three small charts, for an early, a middle and a late checkpoint of a spare 20,000-step model. "
        "Each shows the LLC "
        "estimate with its spread over four chains against sampler step size on a log axis, at the paper's inverse "
        "temperature and, on the late "
        "checkpoint, at three higher ones. Under each panel's title are the R-hat convergence scores at the paper's "
        "inverse temperature, from the "
        "smallest step size to the largest: all 1.00 except 1.11 at the smallest step size on the late checkpoint; "
        "0.003 diverged at all three. "
        f"A dashed line marks the step size used in the real run, {smp['lr']:g}. Points are missing where the chains "
        f"diverged.",
        NB,
        stamp=STAMP,
    )
    plt.show()

# %% [markdown]
# *Reading it.* Each point is one estimate. Where chains agree and the R-hat score is near 1, the walk has settled. Each panel's second line gives the R-hat scores at the paper's inverse temperature (66.7), from the smallest step size to the largest. A missing point means the chains diverged: the largest step size, 0.003, blew up at all three checkpoints, so it is not an option. The estimate itself rises with the step size, so the level of the LLC depends on this setting, and I cannot call any one level correct. That is why section 12 re-draws the real curve at other step sizes: I pre-registered that its shape should survive, not its level. Raising the inverse temperature gives estimates of the same order, and they still move with the step size.
#
# ## 10. Checking the grader
#
# There is no judge model or human grader here. The measuring tools are the LLC estimator and the behaviour measures, and the controls in sections 8 and 12 check them. So this section is empty on purpose.
#
# ## 11. Results
#
# **What this cell does:** reads each seed's LLC curve and applies the stage rule from section 5, with no change. It prints where the plateaus are, the boundaries between them and how the rule's noise floor compares with the size of the curve. Then it draws the training loss against steps for both seeds, with the two reference lines: the loss of guessing zero and the loss of ridge, the best possible predictor.

# %% tags=["analyse"]
STEP_MAX = cfg["steps"]
beh["progress"] = (beh.loss_zero - beh.loss) / (beh.loss_zero - beh.loss_ridge)  # 0 = guess zero, 1 = as good as ridge


def seed_stages(seed: int) -> dict:
    """The LLC curve of one seed (step 0 left out), its plateaus, boundaries and the stage ranges between boundaries."""
    c = (
        llc[(llc.seed == seed) & (llc.step > 0)].dropna(subset=["llc_mean", "llc_std"]).sort_values("step")
    )  # a diverged estimate is left out and counted
    steps, y, se = c.step.to_numpy(), c.llc_mean.to_numpy(), (c.llc_std / np.sqrt(CHAINS)).to_numpy()
    runs = stages14.plateaus(steps, y, se)
    bnds = stages14.boundaries(steps, runs)
    edges = [steps[0], *bnds, steps[-1]]
    slopes, slope_se = stages14.local_slopes(steps, y, se)
    return {
        "sd": c.llc_std.to_numpy(),
        "missing": int(((llc.seed == seed) & (llc.step > 0)).sum() - len(c)),
        "steps": steps,
        "llc": y,
        "se": se,
        "runs": runs,
        "bnds": bnds,
        "edges": edges,
        "floor": max(stages14.SLOPE_FRACTION * (y.max() - y.min()), stages14.NOISE_SIGMAS * float(np.median(slope_se))),
        "range": float(y.max() - y.min()),
    }


ST = {s: seed_stages(s) for s in SEEDS}
for s, d in ST.items():
    spans = [f"{d['steps'][a]:,}-{d['steps'][b]:,}" for a, b in d["runs"]]
    print(
        f"seed {s}: {len(d['runs'])} plateaus {spans}; {d['missing']} checkpoints with no estimate (diverged); "
        f"{('boundaries near steps ' + ', '.join(f'{round(b):,}' for b in d['bnds'])) if d['bnds'] else 'no boundaries'}; "
        f"LLC range {d['range']:.1f}; slope threshold {d['floor']:.1f} LLC per decade"
    )


def plot_loss_curves():
    """Training loss of each seed with the guess-zero and ridge reference lines."""
    fig, ax = new_fig("full")
    for i, s in enumerate(SEEDS):
        d = train_log[train_log.seed == s]
        ax.plot(
            d.step,
            d.train_loss,
            label=f"seed {s}",
            lw=1.4,
            **{k: v for k, v in series_style(i).items() if k != "marker"},
            marker="",
        )
    # the reference lines are named in the legend: a label on the line would sit on the curves when the loss stays near guess-zero
    ax.axhline(beh.loss_zero.mean(), color="grey", ls=":", lw=1.2, label="guess zero")
    ax.axhline(beh.loss_ridge.mean(), color="grey", ls="--", lw=1.2, label="ridge, the best possible")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("training loss (squared error, log scale)")
    plain_log_ticks(ax.yaxis)
    ax.legend(loc="center left", fontsize=7.5)
    takeaway_title(
        ax,
        f"Training loss {LOSS_VERB} ridge: {LOSS_END[SEEDS[0]]:.2f} and {LOSS_END[SEEDS[-1]]:.2f} at the end, against "
        f"ridge's {beh.loss_ridge.mean():.2f}",
    )
    return fig


LOSS_END = {s: train_log[train_log.seed == s].train_loss.iloc[-1] for s in SEEDS}
LOSS_VERB = "falls towards" if max(LOSS_END.values()) < 1.5 * beh.loss_ridge.mean() else "stays well above"


fig = plot_loss_curves()
save_fig_tidy(
    fig,
    "loss_vs_steps",
    f"Line chart of training loss against training step on log axes for seeds {' and '.join(map(str, SEEDS))}. The "
    f"loss starts near the "
    f"guess-zero level of {beh.loss_zero.mean():.1f} and {LOSS_VERB} the ridge level of {beh.loss_ridge.mean():.2f}, "
    f"which are marked by grey lines named in the legend.",
    NB,
    stamp=STAMP,
)
plt.show()

# %% [markdown]
# *Reading it.* This is the picture most people look at. It tells me that training works and roughly when the loss moves. It does not say whether the model is doing the same thing at step 1,000 as at step 10,000.
#
# **What this cell does:** draws the LLC curve for each seed. A labelled bar at the top marks each plateau the rule found. Step 0 cannot sit on a log axis, so its value is in the table below.


# %% tags=["analyse"]
def plot_llc_curves():
    """LLC curve of both seeds with a labelled bar for each plateau the rule found."""
    fig, ax = new_fig("full")
    for i, s in enumerate(SEEDS):
        d = ST[s]
        sd = d["sd"]
        ax.fill_between(d["steps"], d["llc"] - sd, d["llc"] + sd, color=SERIES[i], alpha=0.15, lw=0)
        ax.plot(d["steps"], d["llc"], label=f"seed {s}", **series_style(i), ms=3.5, lw=1.3)
        for a, b in d["runs"]:
            y_bar = d["llc"].max() * (1.06 + 0.05 * i)
            ax.hlines(y_bar, d["steps"][a], d["steps"][b], color=SERIES[i], lw=4, alpha=0.8)
            ax.text(
                d["steps"][b] * 1.15,
                y_bar,
                f"seed {s}: plateau, steps {d['steps'][a]:,} to {d['steps'][b]:,}",
                va="center",
                fontsize=7,
                color=INK,
            )
    ax.set_xscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("LLC estimate (mean of 4 chains, band = 1 SD)")
    ax.legend(loc="lower right", fontsize=7.5)
    counts = " and ".join(str(len(ST[s]["runs"])) for s in SEEDS)
    n_runs = {len(ST[s]["runs"]) for s in SEEDS}
    found = (
        f"{'one plateau' if n_runs == {1} else f'{n_runs.pop()} plateaus'} in each seed"
        if len(n_runs) == 1
        else f"{counts} plateaus in seeds {' and '.join(map(str, SEEDS))}"
    )
    short = not PLUMBING and any(len(ST[s]["runs"]) < 3 for s in SEEDS)
    at_start = all(len(ST[s]["runs"]) == 1 and ST[s]["runs"][0][0] == 0 for s in SEEDS)
    takeaway_title(
        ax,
        f"The rule finds "
        f"{found}{', at the very start' if at_start else ''}{', not the 3 or more predicted' if short else ''}",
    )
    return fig


fig = plot_llc_curves()
save_fig_tidy(
    fig,
    "llc_two_seeds",
    f"Line chart of the LLC estimate against training step on a log axis for seeds {' and '.join(map(str, SEEDS))}, "
    f"each with a band of one "
    "standard deviation over four chains. Thick labelled bars above the curves mark the plateaus found by the "
    "pre-registered rule: "
    + "; ".join(
        f"seed {s} has {len(ST[s]['runs'])}"
        + (
            " (steps " + ", ".join(f"{ST[s]['steps'][a]:,} to {ST[s]['steps'][b]:,}" for a, b in ST[s]["runs"]) + ")"
            if ST[s]["runs"]
            else ""
        )
        for s in SEEDS
    )
    + f". Seed {SEEDS[0]}'s LLC starts at about {ST[SEEDS[0]]['llc'][0]:.0f}, peaks at about "
      f"{ST[SEEDS[0]]['llc'].max():.0f} at step "
    f"{int(ST[SEEDS[0]]['steps'][ST[SEEDS[0]]['llc'].argmax()]):,} and ends at about {ST[SEEDS[0]]['llc'][-1]:.0f}.",
    NB,
    key=True,
    stamp=STAMP,
)
plt.show()

# %% [markdown]
# *Reading it.* The line is the mean of four chains. The band shows how much the chains disagree, which is the sampler's noise (one *standard deviation*, SD: the typical distance of values from their average). The rule finds one plateau per seed, and it is the flat start: steps 12 to 104 in seed 0 and 12 to 76 in seed 1, before the model has learned anything. After that the LLC climbs from about 18 to about 166 near steps 11,000 to 15,000, then dips. The top looks level, but only for 3 checkpoints in seed 0 and 4 in seed 1, and the rule needs 5. So by my rule there are no stages here.
#
# **What this cell does:** cuts each seed's training into stages at the boundaries and tabulates what the model could do at the end of each stage; with no boundary there is nothing to cut, and it says so. Then it draws the training curve of the first seed with the plateaus the rule found shaded, each labelled with the model's progress at its end.


# %% tags=["analyse"]
def stage_table(seed: int) -> pd.DataFrame:
    """What the model could do at the end of each stage of one seed (empty without boundaries)."""
    d, b = ST[seed], beh[(beh.seed == seed) & (beh.step > 0)].sort_values("step")
    rows = []
    for j, (lo, hi) in enumerate(zip(d["edges"][:-1], d["edges"][1:]), start=1):
        inside = (d["steps"] >= lo) & (d["steps"] <= hi)
        last = b[b.step <= hi].iloc[-1]
        rows.append(
            {
                "seed": seed,
                "stage": f"S{j}",
                "steps": f"{lo:,.0f} to {hi:,.0f}",
                "mean LLC": float(d["llc"][inside].mean()),
                "progress at end": float(last.progress),
                "loss at end": float(last.loss),
                "ICL score at end": float(last.icl_score),
                "wide-input excess at end": float(last.ood_excess),
            }
        )
    return pd.DataFrame(rows)


if any(ST[s]["bnds"] for s in SEEDS):
    display(pd.concat([stage_table(s) for s in SEEDS]).round(2).reset_index(drop=True))
else:
    display(Markdown("*No stage table: the rule found no boundary in either seed, so the run is not cut into stages.*"))


def plot_stage_curve(seed: int = SEEDS[0]):
    """Training loss with the plateaus the rule found shaded (from d["runs"]) and any boundaries dashed."""
    d = ST[seed]
    b = beh[(beh.seed == seed) & (beh.step > 0)].sort_values("step")
    fig, ax = new_fig("full")
    g = train_log[train_log.seed == seed]
    ax.plot(g.step, g.train_loss, color="black", lw=1.2, marker="")
    for j, (a, z) in enumerate(d["runs"]):
        lo, hi = d["steps"][a], d["steps"][z]
        ax.axvspan(lo, hi, color=SERIES[2], alpha=0.18, lw=0)
        ax.text(
            np.sqrt(lo * hi),
            0.06,
            f"plateau {j + 1}\nprogress {b[b.step <= hi].progress.iloc[-1]:.0%}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    for bd in d["bnds"]:
        ax.axvline(bd, color="grey", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("training loss (log scale)")
    plain_log_ticks(ax.yaxis)
    n, nb = len(d["runs"]), len(d["bnds"])
    takeaway_title(
        ax,
        f"Seed {seed}: the rule finds {n} plateau{'' if n == 1 else 's'}{' (shaded)' if n else ''} and {nb} "
        f"boundar{'y' if nb == 1 else 'ies'}"
        + (", so the run is not cut into stages" if nb == 0 else ""),
    )
    return fig


fig = plot_stage_curve()
_d0 = ST[SEEDS[0]]
save_fig_tidy(
    fig,
    "training_curve_stages",
    f"Training loss of seed {SEEDS[0]} against step on log axes. "
    + (
        f"The rule's {len(_d0['runs'])} plateau{'' if len(_d0['runs']) == 1 else 's'} "
        f"{'is' if len(_d0['runs']) == 1 else 'are'} shaded: "
        + "; ".join(f"steps {_d0['steps'][a]:,} to {_d0['steps'][z]:,}" for a, z in _d0["runs"])
        + ", each labelled with the share of the way from the guess-zero loss to the ridge loss reached at its end. "
        if _d0["runs"]
        else "The rule found no plateau, so nothing is shaded. "
    )
    + (
        f"{len(_d0['bnds'])} dashed lines mark the boundaries."
        if _d0["bnds"]
        else "There is no boundary, so the run is not cut into stages."
    ),
    NB,
    stamp=STAMP,
)
plt.show()

# %% [markdown]
# *Reading it.* The shaded strip is the one plateau the rule found in seed 0: the flat start, steps 12 to 104, where the loss has hardly moved (progress 1% at its end, the share of the way from the guess-zero loss to the ridge loss). The rule found no boundary, so the run is not cut into stages and there is no stage table. The unshaded strip on the far left is the steps before the first LLC estimate. Most of the fall in loss comes after the plateau, between about step 200 and step 5,000.
#
# **What this cell does:** prints the LLC at step 0 (the untrained model) for each seed, next to the loss there, and compares both with the later curve. This is the initialisation control.

# %% tags=["analyse"]
init = llc[llc.step == 0].set_index("seed")
init_tab = pd.DataFrame(
    {
        "LLC at step 0": init.llc_mean.round(1),
        "spread over chains": init.llc_std.round(1),
        "loss at step 0": init.init_loss.round(2),
        "highest LLC later": [ST[s]["llc"].max().round(1) for s in init.index],
        "lowest LLC later": [ST[s]["llc"].min().round(1) for s in init.index],
    }
)
display(init_tab)

# %% [markdown]
# *Reading it.* The untrained model is not at the bottom of any valley, so its LLC is not a proper learning coefficient. The sampler slides downhill from it, which pushes the estimate down, often below zero. I read the step-0 row only as a check that the estimator does not report a *high* number for a model that has learned nothing.
#
# **The behaviour measures.** Each is computed at every checkpoint on the same fixed inputs.
#
# | Name | What it measures | How to read it |
# |---|---|---|
# | ICL score | loss at the last position divided by loss at the first | below 1 means the model uses the examples |
# | size of guesses | average of the model's squared answers | near 0 means it guesses zero |
# | distance to ridge | how far its answers are from ridge's, at later positions | 0 means it answers as ridge does |
# | wide-input excess | its loss over ridge's loss on inputs four times as wide | 1 means it copes as well as ridge |
# | progress | share of the way from the guess-zero loss to the ridge loss | 0 is guess zero, 1 is ridge |
#
# With the loss itself these make six. The alignment test below uses the five that are not progress, which is only the loss rescaled.
#
# **What this cell does:** draws the LLC and the six behaviour measures one above the other for each seed, on the same log step axis, with any boundaries as dashed vertical lines.

# %% tags=["analyse"]
MEASURES = [
    ("loss", "loss (log)", True),
    ("progress", "progress to\nridge (0 to 1)", False),
    ("mean_sq_prediction", "size of guesses\n(0 = ignores)", False),
    ("icl_score", "ICL score\n(last / first)", False),
    ("dist_to_ridge", "distance to\nridge (log)", True),
    ("ood_excess", "wide-input error\n/ ridge's (log)", True),
]


def plot_llc_vs_behaviour(seed: int):
    """LLC above the six behaviour measures for one seed, on one log step axis."""
    d, b = ST[seed], beh[(beh.seed == seed) & (beh.step > 0)].sort_values("step")
    use_style()
    fig, axes = plt.subplots(len(MEASURES) + 1, 1, figsize=(7, 9.0), sharex=True, layout="constrained")
    axes[0].fill_between(d["steps"], d["llc"] - d["sd"], d["llc"] + d["sd"], color=SERIES[0], alpha=0.15, lw=0)
    axes[0].plot(d["steps"], d["llc"], **series_style(0), ms=3, lw=1.3)
    axes[0].set_ylabel("LLC", fontsize=8)
    for ax, (col, lab, logy) in zip(axes[1:], MEASURES):
        ax.plot(b.step, b[col], **series_style(1), ms=3, lw=1.3)
        ax.set_ylabel(lab, fontsize=7.5)
        if logy:
            ax.set_yscale("log")
            plain_log_ticks(ax.yaxis)
    for ax in axes:
        for bd in d["bnds"]:
            ax.axvline(bd, color="grey", ls="--", lw=0.9)
        ax.tick_params(labelsize=7)
    axes[-1].set_xscale("log")
    axes[-1].set_xlabel("training step")
    sup(
        fig,
        f"Seed {seed}: the LLC and six behaviour measures on one step axis; "
        + (
            f"dashed lines are the {len(d['bnds'])} stage boundaries"
            if d["bnds"]
            else "the rule found no stage boundaries, so there are no dashed lines"
        ),
    )
    return fig


for s in SEEDS:
    fig = plot_llc_vs_behaviour(s)
    save_fig_tidy(
        fig,
        f"llc_vs_behaviour_seed{s}",
        f"Seven stacked line charts sharing a log training-step axis for seed {s}. From the top: the LLC, then six "
        f"behaviour measures: the loss, "
        "progress from guessing zero to ridge, the size of the model's guesses, the in-context learning score, "
        "distance to ridge, and error on "
        "wider inputs. "
        + (
            f"{len(ST[s]['bnds'])} dashed vertical lines mark the stage boundaries."
            if ST[s]["bnds"]
            else "The rule found no stage boundaries, so there are no dashed lines."
        )
        + f" The LLC goes from {ST[s]['llc'][0]:.0f} to a peak of {ST[s]['llc'].max():.0f}; progress from guessing "
          f"zero to ridge reaches "
        f"{beh[beh.seed == s].sort_values('step').progress.iloc[-1]:.0%} by step "
        f"{int(beh[beh.seed == s].step.max()):,}.",
        NB,
        stamp=STAMP,
    )
    plt.show()

# %% [markdown]
# *Reading it.* The top panel is the LLC. The panels below are the behaviour measures, on the same step axis. There are no dashed boundary lines, because the rule found no boundaries. So this picture cannot test prediction 2. What it shows: the LLC and the behaviour measures do most of their moving between about step 200 and step 10,000, and the LLC panel is close to an upside-down copy of the loss panel (section 13 shows why). That is a description, not a test.
#
# **What this cell does:** for every boundary and every behaviour measure, applies the pre-registered alignment test: the biggest change within 3 checkpoints of the boundary must be at least 3 times the median change. It also prints the chance rate: how often a random place on the run passes the same test.


# %% tags=["analyse"]
def alignment_table() -> pd.DataFrame:
    """Prediction 2: does each boundary line up with a behaviour change, and how often would a random step."""
    rows = []
    for s in SEEDS:
        b = beh[(beh.seed == s) & (beh.step > 0)].sort_values("step")
        for bd in ST[s]["bnds"]:
            r = {"seed": s, "boundary (step)": round(bd)}
            for col, _, _ in MEASURES:
                if col == "progress":
                    continue
                res = stages14.behaviour_change_near(b.step.to_numpy(), b[col].to_numpy(), bd)
                r[col] = f"{res['ratio']:.1f}x" + (" *" if res["visible"] else "")
            r["any measure visible"] = any("*" in str(v) for k, v in r.items() if k not in ("seed", "boundary (step)"))
            rows.append(r)
    return pd.DataFrame(rows)


align = alignment_table()
chance = {
    col: np.mean(
        [
            stages14.chance_alignment(
                beh[(beh.seed == s) & (beh.step > 0)].sort_values("step").step.to_numpy(),
                beh[(beh.seed == s) & (beh.step > 0)].sort_values("step")[col].to_numpy(),
            )
            for s in SEEDS
        ]
    )
    for col, _, _ in MEASURES
    if col != "progress"
}
display(align if len(align) else Markdown("*No boundaries were found, so there is nothing to line up.*"))
_names = {col: label.replace("\n", " ") for col, label, _ in MEASURES}
print(
    "* = visible change (at least 3x the median). Chance rate for a random position, per measure: "
    + "; ".join(f"{_names[k]} {v:.0%}" for k, v in chance.items())
)

# %% [markdown]
# *Reading it.* No table appears, because the rule found no boundaries to test. Prediction 2 is not tested. The chance rates are printed for reference: they are the share of positions along the run that would pass the test by luck, between 15% and 39% for one measure.
#
# **What this cell does:** shows the model's answers on one fixed input just before and just after the first boundary found, next to the true answers and the ridge answers. With no boundary it shows the first and last checkpoints.


# %% tags=["analyse"]
def plot_before_after(seed: int = SEEDS[0], context: int = 0):
    """The model's answers on one fixed input before and after the first boundary (first and last checkpoint without one)."""
    d, b = ST[seed], beh[beh.seed == seed].sort_values("step")
    if d["runs"] and len(d["runs"]) >= 2:
        i0, i1 = d["runs"][0][1], d["runs"][1][0]  # last checkpoint of plateau 1, first checkpoint of plateau 2
        s0, s1 = int(d["steps"][i0]), int(d["steps"][i1])
        what = f"One input, across the first boundary (about step {round(d['bnds'][0]):,})"
    else:
        s0, s1 = int(b.step[b.step > 0].min()), int(b.step.max())
        what = "No boundary, so first and last checkpoint" + (
            "" if PLUMBING else ": from guessing zero to following ridge"
        )
    dm = demo[(demo.seed == seed) & (demo.context == context)]

    def draw(step):
        """Return a function that draws one panel of the before-and-after chart at this step."""

        def f(ax):
            """Plot the true answers, ridge and the model at this step on one axis."""
            e = dm[dm.step == step].sort_values("k")
            ax.plot(e.k, e.y, "o", color="black", label="true y")
            ax.plot(e.k, e.ridge, ls="--", color="grey", label="ridge")
            ax.plot(e.k, e.pred, color=SERIES[1], marker="s", ms=3.5, ls="-", label="model")
            ax.set_xlabel("position in the input")
            ax.set_ylim(dm.y.min() - 1, dm.y.max() + 1)

        return f

    fig = before_after(
        draw(s0),
        draw(s1),
        f"step {s0:,} ({'before' if d['bnds'] else 'first checkpoint'})",
        f"step {s1:,} ({'after' if d['bnds'] else 'last checkpoint'})",
        what,
    )
    fig.axes[0].set_ylabel("y")
    fig.axes[0].legend(fontsize=7, loc="best")
    return fig


from common.plots import before_after

fig = plot_before_after()
save_fig_tidy(
    fig,
    "before_after_prediction",
    "Two panels sharing axes for one fixed input: the model's answers (orange squares), the true answers (black "
    "dots) and ridge's answers (dashed grey) at positions 1 to 8, with the model drawn as a solid line, "
    + (
        "at a checkpoint just before and one just after the first stage boundary."
        if len(ST[SEEDS[0]]["runs"]) >= 2
        else "at the first and last checkpoints, because no stage boundary was found."
    ),
    NB,
    stamp=STAMP,
)
plt.show()

# %% [markdown]
# *Reading it.* Black dots are the right answers. The rule found no stage boundary, so the panels are the first and last checkpoints. At the first, the model's answers (orange) stay near zero: it ignores the examples. At the last, they track the dashed ridge line, the best possible, and like it they miss the first three dots. This is one input, chosen before looking. It shows what learning looks like here and is not evidence on its own.
#
# ## 12. Trying to break it
#
# **What this cell does:** tabulates R-hat and drift for each seed, then draws the raw loss traces of the four chains at two checkpoints of seed 0, the one with the median R-hat score and the one with the worst, so you can see what a settled and a badly settled walk look like.

# %% tags=["analyse"]
main_rows = llc[(llc.step > 0)]
diag = main_rows.groupby("seed").agg(
    checkpoints=("step", "size"),
    share_ok=("rhat", lambda r: (r < 1.1).mean()),
    worst=("rhat", "max"),
    median=("rhat", "median"),
    drift=("drift", lambda d: d.abs().median()),
)
display(
    diag.round(3).rename(
        columns={
            "checkpoints": "checkpoints",
            "share_ok": "share with R-hat under 1.1",
            "worst": "worst R-hat",
            "median": "median R-hat",
            "drift": "median drift (absolute)",
        }
    )
)


def plot_traces(seed: int = SEEDS[0]):
    """Raw chain traces at the median and worst R-hat checkpoints of seed 0."""
    r = main_rows[main_rows.seed == seed].sort_values("rhat")
    picks = {"median R-hat": r.iloc[len(r) // 2], "worst R-hat": r.iloc[-1]}
    fig, axes = new_fig("full", ncols=2, sharey=False)
    for ax, (name, row) in zip(axes, picks.items()):
        t = traces[(traces.seed == seed) & (traces.step == row.step) & (traces.tag == PRIMARY)]
        for ch, g in t.groupby("chain"):
            ax.plot(g.t, g.loss, lw=0.6, alpha=0.85, color=SERIES[int(ch) % 4], marker="", ls="-")
        ax.axvspan(0, smp["burn_in"], color="grey", alpha=0.15)
        ax.axhline(row.init_loss, color="black", ls="--", lw=1)
        ax.set_xlabel("sampler step")
        ax.set_title(f"{name}: checkpoint at step {int(row.step):,}, R-hat {row.rhat:.2f}", loc="left", fontsize=8.5)
    axes[0].set_ylabel("loss on the sampler's batch")
    axes[0].text(smp["burn_in"] / 2, axes[0].get_ylim()[1], "burn-in", ha="center", va="top", fontsize=7)
    sup(
        fig,
        f"Sampler traces: {diag.loc[seed, 'share_ok']:.0%} of seed {seed}'s checkpoints have R-hat under 1.1 (dashed "
        f"= loss at the checkpoint)",
    )
    return fig


fig = plot_traces()
save_fig_tidy(
    fig,
    "sampler_traces",
    f"Two line charts of the four sampler chains' loss against sampler step for two checkpoints of seed {SEEDS[0]}: "
    f"the "
    "one with the median convergence score and the one with the worst. A grey band marks the burn-in that is thrown "
    "away and a dashed line "
    "marks the loss at the checkpoint itself. "
    + " ".join(
        f"{k}: step {int(v.step):,}, R-hat {v.rhat:.2f}."
        for k, v in (
            (
                "Median",
                main_rows[main_rows.seed == SEEDS[0]]
                .sort_values("rhat")
                .iloc[len(main_rows[main_rows.seed == SEEDS[0]]) // 2],
            ),
            ("Worst", main_rows[main_rows.seed == SEEDS[0]].sort_values("rhat").iloc[-1]),
        )
    ),
    NB,
    stamp=STAMP,
)
plt.show()

# %% [markdown]
# *Reading it.* Left, step 1,264 (R-hat 1.00): the four lines overlap around one level, so the walk settled. Right, step 100,000 (R-hat 1.15, the worst): the lines are still climbing after the burn-in and one chain sits lower than the others late on, so that estimate is less sure. Four lines that overlap and wobble around one level mean the walk settled. Lines that trend, or sit at different levels, mean it did not. The dashed line is the checkpoint's own loss: the estimate is the gap between the walk's average and that line, times the inverse temperature.
#
# **What this cell does:** compares the LLC curve of seed 0 at three step sizes: the primary 0.0003, 0.001 at every second checkpoint and 0.0001 at every fourth. It tabulates how much the curve's shape and level depend on the step size, then draws the three curves. A *correlation* of 1 means two curves rise and fall together.


# %% tags=["analyse"]
def sensitivity_table() -> pd.DataFrame:
    """Each other step size against the primary curve over the checkpoints where both have an estimate. Diverged estimates are counted, not used."""
    if not len(sens):
        return pd.DataFrame()
    s0 = SEEDS[0]
    m = llc[(llc.seed == s0) & (llc.step > 0)].set_index("step").llc_mean
    rows = []
    for tag, g in sens[sens.seed == s0].groupby("tag"):
        g = g[g.step > 0].set_index("step").sort_index()
        ok = g.dropna(subset=["llc_mean"])
        shared = ok.index.intersection(m.index)
        rows.append(
            {
                "step size": g.lr.iloc[0],
                "checkpoints tried": len(g),
                "diverged": int(g.llc_mean.isna().sum()),
                "compared": len(shared),
                "correlation with primary curve": float(np.corrcoef(ok.llc_mean[shared], m[shared])[0, 1]),
                "level (median ratio to primary)": float((ok.llc_mean[shared] / m[shared]).median()),
                "share with R-hat < 1.1": float((ok.rhat < 1.1).mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("step size", ignore_index=True)


sens_tab = sensitivity_table()
display(
    sens_tab.round(3).assign(**{"step size": sens_tab["step size"].map(fmt_step)})
    if len(sens_tab)
    else Markdown("*No step-size sensitivity run is saved.*")
)


def plot_sensitivity():
    """Seed 0's LLC curve at the three step sizes."""
    s0 = SEEDS[0]
    fig, ax = new_fig("full")
    main = llc[(llc.seed == s0) & (llc.step > 0)]
    keep = sens[(sens.seed == s0) & (sens.step > 0)].step.unique()
    allr = pd.concat([main[main.step.isin(keep)].assign(tag="primary"), sens[(sens.seed == s0) & (sens.step > 0)]])
    for i, (tag, g) in enumerate(sorted(allr.groupby("tag"), key=lambda kv: kv[1].lr.iloc[0])):
        g = g.sort_values("step")
        ax.errorbar(
            g.step,
            g.llc_mean,
            yerr=g.llc_std,
            label=f"step size {fmt_step(g.lr.iloc[0])}" + (" (primary)" if tag == "primary" else ""),
            capsize=2,
            **series_style(i),
            ms=3.5,
            lw=1.2,
        )
    ax.set_xscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("LLC estimate (mean and SD of 4 chains)")
    ax.legend(fontsize=7.5, loc="best")
    rs = " and ".join(f"{r:.2f}" for r in sens_tab["correlation with primary curve"])
    takeaway_title(ax, f"Seed {s0}: the shape survives at other step sizes (correlation {rs}); the level moves")
    return fig


if len(sens_tab):
    fig = plot_sensitivity()
    save_fig_tidy(
        fig,
        "sensitivity_step_size",
        f"Line chart of the LLC estimate against step for seed {SEEDS[0]} at three sampler step sizes (0.0003, the "
        f"primary, and 0.001 at every "
        "second checkpoint, 0.0001 at every fourth), with error bars of one standard deviation over four chains. The "
        "three curves are drawn with different colours, markers and "
        "line styles. Correlation with the primary curve: "
        + ", ".join(
            f"{r:.2f} at step size {fmt_step(lr)}"
            for r, lr in zip(sens_tab["correlation with primary curve"], sens_tab["step size"])
        )
        + f". Where the sampler diverged ({int(sens_tab['diverged'].sum())} checkpoints) there is no point.",
        NB,
        stamp=STAMP,
    )
    plt.show()

# %% [markdown]
# *Reading it.* The shape survives: the correlation with the primary curve is 1.00 at step size 0.001 and 0.98 at 0.0001 (bar 0.9). The level moves. At 0.001 it is about double during the flat start, 13% to 20% higher from step 363 to step 20,991, and 6% to 33% higher after that. At 0.0001 it is within 6% up to step 28,683, then 23% lower at the last two checkpoints. The gap in the 0.001 curve is the 5 checkpoints where the sampler diverged. The level moves with the step size because the sampler is biased: a bigger step makes each move noisier, so the walk sits higher up the valley wall and the estimate comes out higher. I pre-registered the shape, not the level. Section 13 shows why the shape agrees so well: every curve mostly follows the same loss curve.
#
# **What this cell does:** checks whether the two seeds agree (a boundary in one seed is *matched* when the other seed has one within a factor of 3 in steps). Then an extra check that is *not* pre-registered, so I label it exploratory: it re-runs the stage rule with a shorter and a longer plateau requirement and a lower and a higher slope threshold, to see how much the stage count depends on my choices.


# %% tags=["analyse"]
def match_boundaries(a: list[float], b: list[float], factor: float = 3.0) -> int:
    """How many boundaries in a have one in b within `factor` in steps."""
    return sum(any(1 / factor <= x / y <= factor for y in b) for x in a)


if len(SEEDS) >= 2:
    s_a, s_b = SEEDS[0], SEEDS[1]
    matched_a, matched_b = (
        match_boundaries(ST[s_a]["bnds"], ST[s_b]["bnds"]),
        match_boundaries(ST[s_b]["bnds"], ST[s_a]["bnds"]),
    )
    if ST[s_a]["bnds"] or ST[s_b]["bnds"]:
        print(
            f"seed {s_a} boundaries {[round(x) for x in ST[s_a]['bnds']]}, seed {s_b} boundaries "
            f"{[round(x) for x in ST[s_b]['bnds']]}"
        )
        print(
            f"seed {s_a}: {matched_a} of {len(ST[s_a]['bnds'])} matched in seed {s_b}; seed {s_b}: {matched_b} of "
            f"{len(ST[s_b]['bnds'])} matched in seed {s_a}"
        )
    else:
        print("Neither seed has a boundary, so there is nothing to match.")


rows = []
for s in SEEDS:
    d = ST[s]
    for k in (4, 5, 6):
        for frac in (0.10, 0.15, 0.20):
            rows.append(
                {
                    "seed": s,
                    "plateau length k": k,
                    "slope threshold": f"{frac:.0%}",
                    "plateaus found": len(stages14.plateaus(d["steps"], d["llc"], d["se"], k=k, slope_fraction=frac)),
                }
            )
rule_sens = pd.DataFrame(rows).pivot_table(
    index=["seed", "plateau length k"], columns="slope threshold", values="plateaus found"
)
display(
    Markdown(
        "**Exploratory, not pre-registered: plateaus found under other rule settings** (the pre-registered setting is "
        "k = 5, 15%)."
    )
)
display(rule_sens)

# %% [markdown]
# *Reading it.* Exploratory. The count is 1 plateau in 8 of the 9 settings for seed 0 and 7 of the 9 for seed 1. It rises to 2 only with the shortest window (k = 4), at the pre-registered or a looser threshold. So one plateau does not hang on my exact rule.
#
# ### Second part: the LLC over a grokking run (notebook 15)
#
# <a id="concept-grokking"></a>
#
# #### Concept: grokking
#
# > **What it is:** a model first memorises its training examples, so training loss is near zero while *test loss* (the error on examples held back from training) stays high, and then, much later and suddenly, test loss falls too, as the model switches to a general rule. It is named for "grokking" in the sense of fully understanding.
# >
# > **How I use it:** notebook 15 trains a small transformer on addition modulo 113 and saves checkpoints through the memorising and general phases. The prediction is that the LLC falls as the model moves from memorising to the general solution, because the general rule is simpler.
# >
# > **Why it matters:** it is a known-answer test bed for 14's tool. Here I know when the change of solution happens, from the test loss, so I can check whether the LLC sees it. Source: [Nanda et al. 2023](https://arxiv.org/abs/2301.05217).
#
# **Where these checkpoints come from.** This part uses notebook 15's seed-0 run: a small transformer learning *addition modulo 113* (clock arithmetic with 113 hours), trained for 25,000 *epochs* (passes over the training data) with *weight decay* (a steady pull of the weights towards zero). The published run's checkpoints stayed on the Mac that trained them, so I trained the same recipe and seed again on one PC, CPU only. It is a second run of the same recipe, not a copy of the published one. The PC does the sums slightly differently from the Mac. It works out the loss with more decimal places and rounds extremely small numbers to zero. Over 25,000 epochs these differences add up, so the PC run ends in a different place:
#
# - It groks about 1,200 epochs earlier: test accuracy reaches 0.5 at epoch 9,690 (published run: 10,800) and 0.99 at epoch 10,690 (published: 11,900).
# - Its test loss differs from the published run's by up to 3.7 decades (a factor of about 5,000), at epoch 11,570, in the middle of the drop. Its training loss differs by at most 0.18 decades.
# - It memorises at the same checkpoint (epoch 200: training accuracy 1, test accuracy about 1%), and both runs end with training and test accuracy 1.0.
# - Its *key frequencies* (the few wave patterns the model uses to do the sum, notebook 15) are 9, 19, 36, 38, 41 and 54. The published run's are 8, 16, 19, 36, 41 and 54, so 4 of 6 are shared.
#
# So the loss curves under the LLC below are this PC run's, not the ones drawn in notebook 15. I recorded the switch, and every sampler setting, in the pre-registration (deviation 6) before estimating any LLC for this run. The sampler: 4 chains of 1,200 steps with the first 450 discarded, batches of 1,024 from the 3,830 training pairs, inverse temperature 464 (n / ln n for those 3,830 pairs), localisation 93, and step size 0.00003, picked by the same settling rule as the main run.
#
# **One caution, written before the result.** The memorising checkpoint is not the bottom of a valley: at epoch 200 the training loss is 0.032 and still falling. The LLC estimator assumes it starts at a local minimum, so the number there can be biased, even below zero. The planted test (section 8) showed this: a checkpoint far from a minimum gave a large negative value.
#
# **What this cell does:** reads notebook 15's own comparison of this PC run with the published Mac run (copied unchanged into `data/14/grok_source_pc_vs_mac.txt`) and shows the four lines the numbers above come from. Then it tests the pre-registered prediction for this part, the LLC at the last checkpoint against the LLC at the memorising checkpoint, and draws the LLC (top) and notebook 15's train and test loss (bottom) on one log epoch axis. If no grokking LLC is saved, it says so.

# %% tags=["analyse"]
import re

if not PLUMBING:
    src_txt = (ROOT / "data/14/grok_source_pc_vs_mac.txt").read_text()
    pick = [
        ("test accuracy first reaches 0.5 (epoch)", r"test_acc >= 0.5: Mac (\d+), PC (\d+)"),
        ("test accuracy first reaches 0.99 (epoch)", r"test_acc >= 0.99: Mac (\d+), PC (\d+)"),
        ("memorising checkpoint (epoch)", r"memorising checkpoint.*: Mac (\d+) PC (\d+)"),
        ("key frequencies", r"key freqs Mac (\[.*?\]) PC (\[.*?\])"),
    ]
    display(
        pd.DataFrame(
            [
                {
                    "measure": k,
                    "published run (Mac)": re.search(rx, src_txt).group(1),
                    "this run (PC)": re.search(rx, src_txt).group(2),
                }
                for k, rx in pick
            ]
        )
    )
    gaps = [
        ("train loss", r"^train_loss: max \|log10 PC/Mac\| ([\d.]+) at epoch (\d+)"),
        ("test loss", r"^test_loss: max \|log10 PC/Mac\| ([\d.]+) at epoch (\d+)"),
    ]
    display(
        pd.DataFrame(
            [
                {
                    "measure": k,
                    "largest difference (decades)": float(re.search(rx, src_txt, re.M).group(1)),
                    "at epoch": int(re.search(rx, src_txt, re.M).group(2)),
                }
                for k, rx in gaps
            ]
        )
    )


def grok_test():
    """Hypothesis 3: LLC at the last checkpoint is lower than at the memorising checkpoint by more than 3 times the larger chain SD.

    The rule itself is stages14.grok_h3 (printed below), the same function the planted plumbing test checks."""
    return stages14.grok_h3(grok, grok_curves) if len(grok) else None


print(inspect.getsource(stages14.grok_h3))
GROK = grok_test()
GROK_RUN = (
    "the planted plumbing model (a linear model, not notebook 15's run)" if PLUMBING else "notebook 15's seed-0 run"
)  # what CH6 shows
display(
    pd.DataFrame([{k: (round(v, 1) if isinstance(v, float) else v) for k, v in GROK.items()}])
    if GROK
    else Markdown("*No grokking LLC is saved in this data folder.*")
)
if len(grok_calib):
    display(
        grok_calib[["step", "lr", "llc_mean", "llc_std", "rhat", "drift", "init_loss"]]
        .assign(settles=stages14.grok_settles(grok_calib))
        .round(3)
        .assign(lr=grok_calib.lr.map(fmt_step))
        .rename(
            columns={
                "step": "epoch",
                "lr": "step size",
                "llc_mean": "LLC",
                "llc_std": "chain SD",
                "init_loss": "loss at checkpoint",
            }
        )
    )
    print(
        f"step size picked by the pre-registered rule (largest that settles at all three checkpoints): "
        f"{fmt_step(stages14.grok_step_size(grok_calib))}"
    )


def plot_grokking():
    """Grokking LLC (top) and notebook 15's train and test loss (bottom) on one log epoch axis."""
    g = grok[grok.step > 0].sort_values("step")
    c = grok_curves[grok_curves.epoch > 0]
    use_style()
    fig, (a, b) = plt.subplots(2, 1, figsize=(7, 5.2), sharex=True, layout="constrained")
    a.fill_between(g.step, g.llc_mean - g.llc_std, g.llc_mean + g.llc_std, color=SERIES[0], alpha=0.15, lw=0)
    a.plot(g.step, g.llc_mean, **series_style(0), ms=3.5, lw=1.3)
    a.set_ylabel("LLC (4 chains)")
    a.axvline(GROK["memorising epoch"], color="grey", ls="--", lw=0.9)
    a.annotate(
        "memorised",
        (GROK["memorising epoch"], g.llc_mean.min() + 0.35 * (g.llc_mean.max() - g.llc_mean.min())),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=7,
        va="center",
    )
    half = c.epoch[c.test_acc >= 0.5]
    if len(half) and not PLUMBING:
        for ax in (a, b):
            ax.axvline(int(half.iloc[0]), color="grey", ls=":", lw=0.9)
        a.annotate(
            "test accuracy\nreaches 0.5",
            (int(half.iloc[0]), g.llc_mean.min() + 0.12 * (g.llc_mean.max() - g.llc_mean.min())),
            xytext=(-4, 0),
            textcoords="offset points",
            fontsize=7,
            va="center",
            ha="right",
        )
    b.plot(
        c.epoch,
        c.train_loss,
        label="train loss",
        **{k: v for k, v in series_style(1).items() if k != "marker"},
        marker="",
        lw=1.3,
    )
    b.plot(
        c.epoch,
        c.test_loss,
        label="test loss",
        **{k: v for k, v in series_style(2).items() if k != "marker"},
        marker="",
        lw=1.3,
    )
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel("epoch")
    b.set_ylabel("loss (log scale)")
    b.legend(fontsize=7.5)
    sup(
        fig,
        f"{'Planted model' if PLUMBING else 'Grokking run'}: LLC {GROK['llc then']:.0f} when it memorised (epoch "
        f"{GROK['memorising epoch']}), {GROK['llc last']:.0f} at the end",
    )
    return fig


if GROK:
    fig = plot_grokking()
    save_fig_tidy(
        fig,
        "grokking_llc",
        f"Two stacked line charts on a shared log epoch axis for {GROK_RUN}. Top: the LLC with a band of "
        f"one standard deviation over four chains. It is {GROK['llc then']:.0f} at the memorising epoch (dashed line) "
        f"and {GROK['llc last']:.0f} at the last "
        "epoch. "
        + (
            "Bottom: the made-up train and test loss written for the planted model."
            if PLUMBING
            else "Bottom: train loss, which falls to near zero early, and test loss, which stays high for thousands "
                 "of epochs and then falls. "
            "A dotted line marks epoch 9,690, where test accuracy first reaches 0.5."
        ),
        NB,
        stamp=STAMP,
    )
    plt.show()

# %% [markdown]
# *Reading it.* Read the top panel against the bottom one. The LLC jumps as the model memorises its training pairs (training loss falls in the first few hundred epochs), stays high and drifts slowly down while the model is memorised and test loss is still high, then falls steeply while test loss falls (the dotted line is where test accuracy first reaches 0.5): the model switching to the general rule. The dashed line marks the memorising checkpoint that prediction 3 uses. The direction of the fall is solid. The size is not: section 13 shows that at the memorising checkpoint the walk climbs above the loss of guessing at random, so 2,749 measures how far the walk wanders, not the valley around the checkpoint.
#
# **What this cell does:** a check of the caution above, not pre-registered. It compares the end of the run with memorised checkpoints that *are* near a minimum (training loss under 1e-6, test accuracy still under 5%), and shows the calibration estimates at every step size tried, to see whether the fall depends on either choice.

# %% tags=["analyse"]
if GROK and GROK["held"] is not None and not PLUMBING:
    g, c = grok.set_index("step"), grok_curves.set_index("epoch")
    near_min = [e for e in g.index if e in c.index and c.train_loss[e] < 1e-6 and c.test_acc[e] < 0.05]
    print(
        f"memorised checkpoints with training loss under 1e-6 (epochs {near_min[0]:,} to {near_min[-1]:,}): LLC "
        f"{g.llc_mean[near_min].min():.0f} to "
        f"{g.llc_mean[near_min].max():.0f}, against {GROK['llc last']:.0f} at epoch {GROK['last epoch']:,}"
    )
    print(
        f"test accuracy first reaches 0.5 at epoch {int(c.index[c.test_acc >= 0.5][0]):,}; the LLC falls from "
        f"{g.llc_mean[6600]:.0f} (epoch 6,600) to {g.llc_mean[11700]:.0f} (epoch 11,700)"
    )
    print("calibration estimates (LLC) by step size and epoch:")
    display(
        grok_calib.pivot_table(index="lr", columns="step", values="llc_mean")
        .round(0)
        .rename_axis(index="step size", columns="epoch")
    )

# %% [markdown]
# *Reading it.* Exploratory. If the memorised checkpoints near a minimum also sit far above the end of the run, the fall is not an artefact of starting the sampler away from a minimum. The calibration table shows that the level of the LLC moves a lot with the step size (it is not a fixed property of the model at these settings), so only the direction and rough size of the change are worth reading, as in the first part.
#
#
# ## 13. What I found
#
# **What this cell does:** evaluates each pre-registered prediction on the saved tables and draws the scorecard: every prediction with its verdict, all at the same weight, and what each verdict can carry. A prediction that did not hold is reported as plainly as one that did.


# %% tags=["analyse"]
def n_plateaus(s):
    """Number of plateaus the rule found in one seed."""
    return len(ST[s]["runs"])


def prediction_results() -> dict:
    """Verdict of each pre-registered prediction from the saved tables."""
    out = {}
    out["H1"] = all(n_plateaus(s) >= 3 for s in SEEDS) and len(SEEDS) >= 2 and matched_a >= 2 and matched_b >= 2
    out["H2"] = stages14.h2_result(
        list(align["any measure visible"]) if len(align) else []
    )  # no boundaries: not tested (prereg note 7)
    cal_rows = init.llc_mean
    out["H4"] = all(init.llc_mean[s] < ST[s]["llc"][ST[s]["runs"][0][0]] for s in SEEDS if ST[s]["runs"]) and all(
        ST[s]["runs"] for s in SEEDS
    )
    out["H5"] = bool(len(sens_tab)) and bool((sens_tab["correlation with primary curve"] >= 0.9).all())
    out["H6"] = float((main_rows.rhat < 1.1).mean()) >= 0.9
    out["toy"] = toy["rel_error"] < 0.2
    out["H3"] = GROK["held"] if GROK else None
    return out


PRED = prediction_results()


def held(k: str) -> str:
    """Plain-text verdict: held, did not hold or not tested."""
    return "not tested" if PRED[k] is None else "held" if PRED[k] else "did not hold"


def plot_scorecard():
    """One row per prediction: what it said, the verdict, and the caveat. Verdicts are plain text at one weight, so none stands out."""
    rows = [
        (
            "1",
            "At least 3 plateaus per seed, boundaries matched across seeds",
            held("H1"),
            "by my rule, which is not the paper's",
        ),
        ("2", "Every boundary lines up with a change in behaviour", held("H2"), "no boundaries, so nothing to line up"),
        (
            "3",
            "Grokking: LLC lower at the end than when memorised",
            held("H3"),
            "the direction is solid, the size is not local",
        ),
        (
            "4",
            "Untrained model's LLC below the first plateau",
            held("H4"),
            "almost by construction (the walk-loss chart)",
        ),
        ("5", "Curve shape survives other step sizes", held("H5"), "almost by construction (the walk-loss chart)"),
        (
            "6",
            "At least 90% of checkpoints have R-hat under 1.1",
            held("H6"),
            "almost by construction (the walk-loss chart)",
        ),
        ("toy", "Known-answer toy within 20% of 1.5", held("toy"), "at the toy's own sampler settings"),
    ]
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, len(rows) + 1)
    for x, head in ((0, "Prediction"), (52, "Verdict"), (66, "What the verdict can carry")):
        ax.text(x, len(rows) + 0.4, head, fontsize=8, fontweight="bold", va="center")
    for i, (num, what, verdict, note) in enumerate(rows):
        y = len(rows) - i - 0.4
        ax.axhline(y + 0.5, color="#E4E1DA", lw=0.8)
        ax.text(0, y, f"{num}. {what}", fontsize=7.5, va="center")
        ax.text(52, y, verdict, fontsize=7.5, va="center")
        ax.text(66, y, "" if PLUMBING else note, fontsize=7.5, va="center", color="#3D3D3D")
    counts = {v: sum(r[2] == v for r in rows) for v in ("held", "did not hold", "not tested")}
    ax.set_title(
        "Plumbing test: the scorecard drawn from toy tables; no verdict here is a result"
        if PLUMBING
        else f"{counts['held']} held, {counts['did not hold']} did not hold, {counts['not tested']} not tested; "
        "the third column says what each verdict can carry",
        loc="left",
    )
    return fig


fig = plot_scorecard()
save_fig_tidy(
    fig,
    "scorecard",
    (
        "A table drawn as a picture, one row per pre-registered prediction, all in the same plain text. "
        + " ".join(
            f"Prediction {k}: {held(v)}."
            for k, v in (("1", "H1"), ("2", "H2"), ("3", "H3"), ("4", "H4"), ("5", "H5"), ("6", "H6"))
        )
        + f" Known-answer toy: {held('toy')}."
        + (
            ""
            if PLUMBING
            else " Notes: prediction 1 is by my rule, which is not the paper's; prediction 2 had no boundaries to "
                 "line up; prediction 3's direction "
            "is solid and its size is not local; predictions 4, 5 and 6 held almost by construction; the toy ran at "
            "its own sampler settings."
        )
    ),
    NB,
    stamp=STAMP,
)
plt.show()

# %% [markdown]
# *Reading it.* Held, did not hold and not tested are written the same way on purpose. Read the third column before the second: of the five that held, three (predictions 4, 5 and 6) would have held for almost any curve that follows the loss, which is what the next chart shows.
#
# **What this cell does:** writes each finding and the summary card text from the verdicts above, and prints the rule's noise floor.

# %% tags=["analyse"]
n_bnd = sum(len(ST[s]["bnds"]) for s in SEEDS)
n_aligned = int(align["any measure visible"].sum()) if len(align) else 0
findings = [
    f"**Stages.** The pre-registered rule finds {' and '.join(str(n_plateaus(s)) for s in SEEDS)} plateaus in seeds "
    f"{' and '.join(map(str, SEEDS))} "
    f"(section 11, figure `llc_two_seeds`). Prediction 1, at least three plateaus in each seed with at least two "
    f"boundaries matched across seeds ({matched_a} and {matched_b} matched): "
    f"**{held('H1')}**, by my rule, which is not the paper's (section 4). "
    + ("So stages did not appear at this scale, with these settings." if PRED["H1"] is False and not PLUMBING else ""),
    (
        f"**Behaviour.** {n_aligned} of {n_bnd} boundaries line up with a visible change in at least one of five "
        f"behaviour measures (the table in section 11). "
        f"The chance rate for one measure at a random place is {min(chance.values()):.0%} to "
        f"{max(chance.values()):.0%}, so passing is easier than it sounds. Prediction 2: **{held('H2')}**."
        if n_bnd
        else "**Behaviour.** The rule found no boundaries, so there was nothing to line up with the behaviour "
             "measures. Read literally, prediction 2 "
        '("every boundary lines up with a visible change") is then true by default, with nothing to check, which is '
        'not support for it. Prediction 2 depends on the '
        "boundaries of prediction 1, so it is **not tested**: it counts neither as held nor as failed "
        "(pre-registration, note 7, written after this result)."
    ),
    f"**Controls.** The toy model's LLC is off by {toy['rel_error']:.0%} (bar 20%): **{held('toy')}**. "
    f"The untrained model's LLC is {', '.join(f'{init.llc_mean[s]:.0f}' for s in SEEDS)} (seeds {', '.join(map(str, SEEDS))}). Prediction 4, below the first plateau in each seed: **{held('H4')}**"
    + (
        ", almost by construction: the untrained model's loss is higher than on the first plateau, and the walk ends "
        "at about the same loss from both (below)."
        if not PLUMBING
        else "."
    ),
    f"**Sampler.** {(main_rows.rhat < 1.1).mean():.0%} of checkpoints have R-hat under 1.1 (bar 90%): **{held('H6')}**"
    + (
        ", almost by construction: the chains end at about the same loss whatever the checkpoint, so they agree. "
        if not PLUMBING
        else ". "
    )
    + (
        "Step-size sensitivity: correlation with the primary curve "
        + " and ".join(
            f"{r:.2f} at {fmt_step(lr)}"
            for r, lr in zip(sens_tab["correlation with primary curve"], sens_tab["step size"])
        )
        + f" (bar 0.9); {int(sens_tab['diverged'].sum())} diverged estimates at the other step sizes. Prediction 5: "
          f"**{held('H5')}**"
        + (
            ", almost by construction: at every step size the curve mostly follows the same loss curve (below)."
            if not PLUMBING
            else "."
        )
        if len(sens_tab)
        else "No step-size sensitivity run is saved."
    ),
    (
        "**Grokking.** "
        + (
            f"The LLC of {GROK_RUN} is {GROK['llc then']:.0f} at epoch {GROK['memorising epoch']} (memorised) and "
            f"{GROK['llc last']:.0f} at the last epoch; "
            f"the fall of {GROK['gap']:.0f} is {'more' if GROK['held'] else 'not more'} than the bar of "
            f"{GROK['bar (3 x larger SD)']:.0f}. Prediction 3: **{held('H3')}**. "
            + ("The direction is solid; the size is not a local quantity (below)." if not PLUMBING else "")
            if GROK
            else "Not tested: no LLC is saved for notebook 15's grokking run (section 12)."
        )
    ),
]


for i, f in enumerate(findings, start=1):
    display(Markdown(f"{i}. {f}"))
_np = {n_plateaus(s) for s in SEEDS}
if PLUMBING:
    SUMMARY_FOUND = "Plumbing test on a toy model.\nNo prediction is scored."
else:
    SUMMARY_FOUND = (
        (
            f"No stages by my rule: {'one level stretch' if _np == {1} else f'{min(_np)} level stretches'} per seed, not 3 or more.\n"
            if len(_np) == 1
            else f"Plateaus: {' and '.join(str(n_plateaus(s)) for s in SEEDS)}, 3 or more predicted.\n"
        )
        + f"Stage-behaviour link: {held('H2')}.\nThe LLC mostly tracks the loss (checked after the results).\n"
        + (
            f"Grokking: LLC fell {GROK['llc then']:.0f} to {GROK['llc last']:.0f}, as predicted."
            if GROK and GROK["held"]
            else ""
        )
    )
print(
    "smallest slope the rule calls non-flat, per seed (LLC units per decade of steps): "
    + ", ".join(f"seed {s} {ST[s]['floor']:.1f} against a curve range of {ST[s]['range']:.1f}" for s in SEEDS)
)

# %% [markdown]
# **How big a change could the rule see?** The rule calls a stretch flat when its slope is under the larger of 15% of the curve's range per decade and three times the slope's sampler noise (printed above). In practice the 15% part sets the bar almost everywhere (at 27 of 30 checkpoints in seed 0 and 28 of 30 in seed 1). So a stretch counts as level only if the LLC changes by less than about 22 for each tenfold increase in steps. The sampler's noise alone would allow about 5 in seed 0 and 6 in seed 1. A level change smaller than that, spread over a few checkpoints, is invisible to it. The rule also has a length floor: a plateau needs 5 checkpoints in a row, which at every second checkpoint is 0.54 decades, a factor of 3.5 in steps. The top of the curve is level for only 3 checkpoints in seed 0 and 4 in seed 1, so it is not counted.
#
# ### The estimate follows the loss (added after the results)
#
# Predictions 4, 5 and 6 are about the estimate itself, so I looked at what the sampler's walk does. Box 5 of the recipe says LLC = inverse temperature x (walk loss minus the checkpoint's loss). So the *walk loss* is the checkpoint's loss plus LLC / 66.7. If the walk ended at the same loss from every checkpoint, the LLC would just be 66.7 times the gap between that level and the checkpoint's loss: a copy of the loss curve, upside down. This analysis was added after the results and after two separate checks (pre-registration, note 8). It changes no verdict.
#
# **What this cell does:** works out the walk loss at every checkpoint and fits the LLC against the checkpoint's loss, for both seeds at 0.0003 and for seed 0 at the two other step sizes, over steps 12 to 20,991. Then it draws the fit and the walk loss.

# %% tags=["analyse"]
WALK_LO, WALK_HI = 12, 20_991  # the fit range named in the pre-registration, note 8
walk_curves = {f"seed {s}, step size {fmt_step(smp['lr'])}": llc[llc.seed == s] for s in SEEDS}
walk_curves.update(
    {f"seed {SEEDS[0]}, step size {fmt_step(lr)}": g for lr, g in sens[sens.seed == SEEDS[0]].groupby("lr")}
)
walk_rows, walk_data = [], {}
for name, c in walk_curves.items():
    c = (
        c[c.step > 0]
        .sort_values("step")
        .assign(walk=lambda d: stages14.walk_loss(d.init_loss, d.llc_mean, d.nbeta.iloc[0]))
    )
    walk_data[name] = c
    r = c[(c.step >= WALK_LO) & (c.step <= WALK_HI) & np.isfinite(c.llc_mean)]
    f = stages14.loss_fit(r.init_loss, r.llc_mean)
    walk_rows.append(
        {
            "curve": name,
            "checkpoints in the fit": f["points"],
            "walk loss, mean": r.walk.mean(),
            "walk loss, SD": r.walk.std(),
            "checkpoint loss, first to last": f"{r.init_loss.iloc[0]:.2f} to {r.init_loss.iloc[-1]:.2f}",
            "fit: intercept": f["intercept"],
            "fit: slope": f["slope"],
            "correlation": f["correlation"],
            "residual SD": f["residual_sd"],
            "median chain SD": r.llc_std.median(),
        }
    )
walk_tab = pd.DataFrame(walk_rows)
display(
    walk_tab.round(
        {
            "walk loss, mean": 3,
            "walk loss, SD": 3,
            "fit: intercept": 1,
            "fit: slope": 1,
            "correlation": 5,
            "residual SD": 2,
            "median chain SD": 2,
        }
    )
)
WALK0 = walk_tab.iloc[0]
WALK_LAST = int(
    llc[(llc.step >= WALK_LO) & (llc.step <= WALK_HI)].step.max()
)  # the last checkpoint inside the fit range
print(
    f"guess-zero loss {beh.loss_zero.mean():.3f}; inverse temperature {smp['nbeta']}; intercept / -slope = "
    f"{WALK0['fit: intercept'] / -WALK0['fit: slope']:.2f}"
)


def plot_walk():
    """Left: LLC against checkpoint loss with the fit line. Right: the walk loss against step for every curve."""
    fig, (a, b) = new_fig("full", ncols=2)
    for i, s in enumerate(SEEDS):
        c = walk_data[f"seed {s}, step size {fmt_step(smp['lr'])}"]
        inr = (c.step >= WALK_LO) & (c.step <= WALK_HI)
        a.plot(
            c.init_loss[inr],
            c.llc_mean[inr],
            ls="",
            marker="os"[i % 2],
            ms=3.5,
            color=SERIES[i],
            label=f"seed {s}, steps {WALK_LO} to {WALK_LAST:,}",
        )
        a.plot(
            c.init_loss[~inr],
            c.llc_mean[~inr],
            ls="",
            marker="os"[i % 2],
            ms=4,
            mfc="white",
            color=SERIES[i],
            label=f"seed {s}, {'other' if PLUMBING else 'later'} steps",
        )
    xs = np.linspace(
        walk_data[next(iter(walk_data))].init_loss.min(), walk_data[next(iter(walk_data))].init_loss.max(), 50
    )
    a.plot(
        xs,
        WALK0["fit: intercept"] + WALK0["fit: slope"] * xs,
        color="grey",
        ls="--",
        lw=1,
        marker="",
        label="fit, seed " + str(SEEDS[0]),
    )
    a.set_xlabel("loss at the checkpoint")
    a.set_ylabel("LLC estimate")
    a.legend(fontsize=6.5, loc="upper right")
    a.set_title("LLC against the checkpoint's loss", loc="left", fontsize=9)
    for i, (name, c) in enumerate(walk_data.items()):
        b.plot(c.step, c.walk, label=name, **{k: v for k, v in series_style(i).items() if k != "ms"}, ms=3, lw=1.1)
    b.axhline(beh.loss_zero.mean(), color="grey", ls=":", lw=1, label="guess-zero loss")
    b.set_xscale("log")
    b.set_xlabel("training step")
    b.set_ylabel(f"walk loss (checkpoint loss + LLC / {smp['nbeta']:g})")
    b.legend(fontsize=6.5, loc="lower left")
    b.set_title("Where the walk ends", loc="left", fontsize=9)
    sup(
        fig,
        f"Up to step {WALK_LAST:,} the fitted slope is {WALK0['fit: slope']:.1f} (inverse temperature "
        f"{smp['nbeta']:g}) and the walk ends near "
        f"{WALK0['walk loss, mean']:.2f} (the mean walk loss) whatever the checkpoint (correlation "
        f"{WALK0['correlation']:.4f})",
    )
    return fig


fig = plot_walk()
save_fig_tidy(
    fig,
    "llc_tracks_loss",
    f"Two panels. Left: the LLC estimate against the loss at the checkpoint, for seeds "
    f"{' and '.join(map(str, SEEDS))} at step size "
    f"{fmt_step(smp['lr'])}. Points from steps {WALK_LO} to {WALK_LAST:,} are filled and lie on one straight line, "
    f"LLC = {WALK0['fit: intercept']:.1f} "
    f"{WALK0['fit: slope']:+.1f} x loss (correlation {WALK0['correlation']:.4f}, residual SD "
    f"{WALK0['residual SD']:.2f} against a median chain SD of "
    f"{WALK0['median chain SD']:.2f})"
    + ("; later points are hollow and fall below it" if (llc.step > WALK_HI).any() else "")
    + f". Right: the walk loss against training step for each curve; at step size {fmt_step(smp['lr'])} it stays near "
    f"{WALK0['walk loss, mean']:.2f} up to step {WALK_LAST:,}. The guess-zero loss, {beh.loss_zero.mean():.2f}, is "
    f"dotted.",
    NB,
    stamp="EXPLORATORY,\nADDED AFTER THE RESULTS" if not PLUMBING else STAMP,
)
plt.show()

# %% [markdown]
# *Reading it.* Left: the filled points, steps 12 to 20,991, lie on one straight line with a slope of about -67 (the fitted slope, -66.9), close to the inverse temperature, 66.7. The leftover scatter about the line (residual SD 1.1 in seed 0, 1.5 in seed 1) is about the size of the spread between single chains (median chain SD 1.1 and 1.4). Each plotted point is a mean of 4 chains, so its own noise is smaller than that. Right: up to step 20,991 the walk ends at about 4.38 (the mean walk loss) whatever the checkpoint, just above the loss of guessing zero, 4.18, while the checkpoint's own loss falls from 4.10 to 1.87. That level is worse than guessing zero: the walk climbs out of the valley and loses what the model learned. So, as with the grokking model below, at these settings the number mostly says how far the walk climbs, not how the valley is shaped. The same holds at step size 0.0001 (4.36) and 0.001 (4.64). So for 25 of the 30 checkpoints the LLC curve is the loss curve upside down, times 66.7. Only the last five checkpoints, from step 28,683, sit off the line (the hollow points), and the worst R-hat and drift values are among them. What follows:
#
# - Up to step 20,991 the LLC curve carries little information beyond the loss curve.
# - Predictions 4, 5 and 6 pass almost by construction. Their verdicts stay "held", because the pre-registered rule says so.
# - The paper's own numbers show the same ratio: its first two stages change the LLC by 21.4 and 149 while the loss falls by 0.32 and 2.21, ratios of 66.9 and 67.4 (the table below). So this looks like the method at these settings, not a bug in this notebook.
#
# **What this cell does:** the same check on the grokking run, where the inverse temperature is 464: the walk loss at each checkpoint, against the loss of guessing at random among 113 answers (ln 113).

# %% tags=["analyse"]
if GROK and not PLUMBING:
    gw = grok.sort_values("step").assign(walk=lambda d: stages14.walk_loss(d.init_loss, d.llc_mean, d.nbeta))
    cc = grok_curves.set_index("epoch")
    mem_epochs = [
        e for e in gw.step if e in cc.index and cc.train_acc[e] >= 1 and cc.test_acc[e] < 0.05
    ]  # memorised: as in the prereg addendum
    memorised = gw[gw.step.isin(mem_epochs)]
    after = gw[gw.step >= int(cc.index[cc.test_acc >= 0.99][0])]  # after test accuracy first reaches 0.99
    print(
        f"memorising checkpoint (epoch {GROK['memorising epoch']}): walk loss "
        f"{gw.set_index('step').walk[GROK['memorising epoch']]:.2f}"
    )
    display(
        pd.DataFrame(
            [
                {
                    "checkpoints": f"memorised, epochs {memorised.step.min():,} to {memorised.step.max():,}",
                    "walk loss": f"{memorised.walk.min():.2f} to {memorised.walk.max():.2f}",
                    "checkpoint loss": f"under {memorised.init_loss.max():.3f}",
                    "LLC": f"{memorised.llc_mean.min():,.0f} to {memorised.llc_mean.max():,.0f}",
                },
                {
                    "checkpoints": f"after grokking, epochs {after.step.min():,} to {after.step.max():,}",
                    "walk loss": f"{after.walk.min():.2f} to {after.walk.max():.2f}",
                    "checkpoint loss": f"under {after.init_loss.max():.1e}",
                    "LLC": f"{after.llc_mean.min():,.0f} to {after.llc_mean.max():,.0f}",
                },
            ]
        )
    )
    print(f"loss of guessing at random among 113 answers: ln 113 = {np.log(113):.2f}")

# %% [markdown]
# *Reading it.* At the memorising checkpoint (epoch 200) the walk climbs to a loss of 5.96, above the 4.73 of guessing at random among 113 answers. It wanders far enough to lose what the model memorised, so the LLC there, 2,749 (464 times that climb), measures how far the walk goes, not the valley around the checkpoint. Over all the memorised checkpoints (epochs 200 to 6,600) the walk loss is 3.98 to 5.96, falling as grokking nears. After grokking the walk stays near the bottom (0.35 to 0.42). The direction of the fall is solid. Its size, and the level 2,749, are not local quantities.
#
# ### The paper's numbers beside mine
#
# The paper's Figure 1(b) gives, for each of its five stages of the regression model, the change in loss and the change in LLC over the stage. Its stages are the rises and falls between critical points of its LLC curve, at 500,000 steps.
#
# | Paper's stage | Ends at step | Change in loss | Change in LLC | LLC change / loss change |
# |---|---|---|---|---|
# | LR1 | 1,000 | -0.32 | +21.4 | -66.9 |
# | LR2 | 40,000 | -2.21 | +149 | -67.4 |
# | LR3 | 126,000 | -0.07 | -12.3 | +176 |
# | LR4 | 320,000 | -0.05 | -44.1 | +882 |
# | LR5 | 500,000 | -0.029 | +3.56 | -123 |
#
# Mine, at 100,000 steps: seed 0 starts at 18.0 (step 12), peaks at 165.9 (step 15,362) and ends at 142.0; seed 1 starts at 17.1, peaks at 166.0 (step 11,242) and ends at 127.9. My climb of about 148 is close to the paper's first two stages together (21.4 + 149 = 170) in size and in its ratio to the loss. The paper's later stages, where the LLC falls while the loss hardly moves, are the part that is not a copy of the loss. My run is a fifth as long and reaches only the start of that part.
#
# ### Exploratory, added after the results: the paper's definition of a stage
#
# This look was named, with its exact rule, in the pre-registration (note 8) before I computed it. It changes no verdict. A *critical point* is where the LLC curve's slope changes sign, using the same 5-point slope as my rule. The stages are the stretches between critical points; a stage that changes the LLC by less than 3 times the median chain SD is merged into its neighbour.
#
# **What this cell does:** applies that rule to each seed's primary curve, prints each stage, and draws the curves with the stage boundaries.

# %% tags=["analyse"]
cp_rows, CP = [], {}
for s in SEEDS:
    d = ST[s]
    st_ = stages14.critical_point_stages(d["steps"], d["llc"], d["sd"])
    CP[s] = st_
    c = llc[(llc.seed == s) & (llc.step > 0)].dropna(subset=["llc_mean"]).sort_values("step")
    for j, (a, z) in enumerate(st_, start=1):
        dl, dloss = d["llc"][z] - d["llc"][a], c.init_loss.iloc[z] - c.init_loss.iloc[a]
        cp_rows.append(
            {
                "seed": s,
                "stage": j,
                "steps": f"{d['steps'][a]:,} to {d['steps'][z]:,}",
                "LLC change": round(dl, 1),
                "loss change": round(dloss, 2),
                "rise or fall": "rise" if dl > 0 else "fall",
                "LLC change / loss change": round(dl / dloss, 1) if dloss else np.nan,
            }
        )
display(
    Markdown(
        "**Exploratory, added after the results.** Stages by the paper's definition (critical points), my "
        "implementation."
    )
)
display(pd.DataFrame(cp_rows))


def plot_critical_points():
    """Each seed's primary LLC curve with the critical-point stage boundaries as dashed lines."""
    fig, axes = new_fig("full", ncols=len(SEEDS), sharey=True)
    for ax, (i, s) in zip(np.atleast_1d(axes), enumerate(SEEDS)):
        d = ST[s]
        ax.plot(d["steps"], d["llc"], **series_style(i), ms=3, lw=1.2)
        for a, z in CP[s][:-1]:
            ax.axvline(d["steps"][z], color="grey", ls="--", lw=0.9)
        for j, (a, z) in enumerate(CP[s], start=1):
            dl = d["llc"][z] - d["llc"][a]
            ax.text(
                np.sqrt(d["steps"][a] * d["steps"][z]),
                0.04,
                f"{'rise' if dl > 0 else 'fall'}\n{dl:+.0f}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=7,
            )
        ax.set_xscale("log")
        ax.set_xlabel("training step")
        ax.set_title(f"seed {s}: {len(CP[s])} stage{'' if len(CP[s]) == 1 else 's'}", loc="left", fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("LLC estimate")
    counts = " and ".join(str(len(CP[s])) for s in SEEDS)
    sup(
        fig,
        f"Exploratory, with the paper's definition: {counts} stages in seeds {' and '.join(map(str, SEEDS))}"
        + ("" if PLUMBING else f", against the paper's 5 at {500_000 // cfg['steps']} times the length"),
    )
    return fig


fig = plot_critical_points()
save_fig_tidy(
    fig,
    "critical_points",
    "One panel per seed: the LLC curve on a log step axis, with dashed lines at the stage boundaries "
    "given by the paper's definition (critical points, where the slope changes sign, after merging stages smaller "
    "than 3 chain SDs). "
    + " ".join(
        f"Seed {s}: "
        + "; ".join(
            f"{ST[s]['steps'][a]:,} to {ST[s]['steps'][z]:,}, {ST[s]['llc'][z] - ST[s]['llc'][a]:+.0f}"
            for a, z in CP[s]
        )
        + "."
        for s in SEEDS
    ),
    NB,
    stamp="EXPLORATORY,\nADDED AFTER THE RESULTS" if not PLUMBING else STAMP,
)
plt.show()

# %% [markdown]
# *Reading it.* Exploratory. With the paper's definition, seed 0 has three stages: a rise of 147 to step 11,242 (with the loss falling by 2.19, a ratio of -67 again), a fall of 45 to step 73,182, and a rise of 22 at the very end. Seed 1 has two: the same rise of 149, then a fall of 38 to the end. So the shape is rise then fall, like the paper's first four stages run together, and the fall is the one part that is not a copy of the loss. Two seeds, one rule written after seeing the curves' general shape, and a fall that sits where R-hat is worst: this is a lead, not a result.
#
# ## 14. What this does not show
#
# - **That this holds for large language models.** My model has 51,717 weights and one synthetic task. The paper's language-model result is a different experiment, which I did not replicate.
# - **That anything causes the changes.** The rule found no stage boundaries, so I could not test whether LLC changes line up with behaviour changes, let alone whether one drives the other.
# - **That training has no stages.** My rule is not the paper's, my run is a fifth as long, and the exploratory look with the paper's definition finds a rise then a fall. Stages did not appear at this scale, with these settings, by my rule; that is all.
# - **That the stage count is exact.** It depends on a rule I wrote, on four chains, on one sampler setting and on two seeds. The exploratory table in section 12 shows it is 1 in 8 of 9 settings for seed 0 and 7 of 9 for seed 1.
# - **That the LLC saw more than the loss.** Up to step 20,991 it is the loss curve upside down, times the inverse temperature (section 13). Only the last five checkpoints carry their own information, and they are the least settled.
# - **That the numbers match the paper's.** I trained for 100,000 steps with one-cycle learning-rate decay, not 500,000, and my sampler is shorter. The *learning rate* is how big each training adjustment is; *one-cycle* means it rises then falls over the run, and *Adam* is the standard rule for making the adjustments. So a change in the LLC may follow the schedule as much as the model's structure. I cannot separate the two here.
# - **That the early values mean anything.** Near the start the model is not at the bottom of a valley and the LLC estimate is not a proper learning coefficient.
# - **That the grokking result is general, or its size.** It is one run of one seed, a second run of notebook 15's recipe on another machine, at one sampler setting. At the memorising checkpoint the walk leaves the valley, so 2,749 is not a local quantity; only the direction is pre-registered and only the direction is solid.
#
# ## 15. What I would do next, and how to re-run
#
# **Next.** The experiments that follow from the open questions are in section 16. Beyond them: more seeds, so the stage count has an interval.
#
# **Cost and time.** 0 USD. Training and sampling ran on one PC, CPU only (the status box and the appendix); the spare-model calibration ran earlier on my Mac. Re-running the notebook from the saved tables takes under three minutes.
#
# **Commands.** `make nb N=14` runs this notebook from the saved tables. The commands that build the tables are in the appendix.
#
# ## 16. What this means for AI safety
#
# **What it implies.** A loss curve can sit still while a model changes inside, so a number that sees such a change would help anyone who trains models. The LLC is one candidate. Here, by my rule, which is not the paper's, and on a run a fifth as long as the paper's, it showed one level stretch per seed, not the three or more I predicted. And a check I added after the results showed that the estimate mostly followed the loss: at 25 of 30 checkpoints the LLC was 66.7 times the gap between one fixed walk loss and the checkpoint's loss, and its level moved with the sampler's step size. On the grokking model it fell from 2,749 to 178, as predicted; only the direction is solid.
#
# **What it lets me do.** Estimate the LLC over saved checkpoints on a CPU, with a known-answer test and a settling check beside each estimate, then check whether it says more than the loss. That check is cheap and should come first.
#
# **Open questions.**
#
# - Does the LLC say more than the loss at the paper's settings? Its first two stages show my ratio, about 67 ([Hoogland et al. 2024](https://arxiv.org/abs/2402.02364)). Next experiment: the same fit with 10 chains of 5,000 steps.
# - Which sampler settings keep the walk local ([Lau et al. 2023](https://arxiv.org/abs/2308.12108))? Next experiment: a grid of step size and localisation, keeping settings where the walk's end depends on the checkpoint.
# - Do stages appear with the paper's definition at full length ([Hoogland et al. 2024](https://arxiv.org/abs/2402.02364))? Next experiment: 500,000 steps at a constant learning rate, with the critical-point rule fixed beforehand.
# - Does the LLC fall when circuits form, beyond what the loss shows ([Nanda et al. 2023](https://arxiv.org/abs/2301.05217))? Next experiment: the walk-loss check on notebook 15's other seeds.
# - Does the LLC flag what fine-tuning changes, beyond the loss ([Lau et al. 2023](https://arxiv.org/abs/2308.12108))? Next experiment: the LLC, with the walk-loss check, across the fine-tuning checkpoints of notebook 19 (a narrow lesson, a broad change), which is not yet published.
#
# Nothing here was run on a frontier system. My model has 51,717 weights.
#
# **What this cell does:** draws the safety map.

# %% tags=["analyse"]
approaches = {
    "Understand the\nmodel's internals": (20, 42),
    "Shape it in\ntraining": (80, 42),
    "Measure its\nbehaviour": (20, 14),
    "Oversee and control\nit at run time": (80, 14),
}
fig = concept_map(
    approaches,
    [("Understand the\nmodel's internals", "Shape it in\ntraining", "could flag training changes (not shown here)")],
    highlight=["Understand the\nmodel's internals"],
    title="Where this notebook sits: understanding internals, aimed at training",
    nb=NB,
    name="safety_map",
    box_w=24,
    alt="A map of four families of AI safety work: understand the model's internals, measure its behaviour, shape it "
        "in training, and oversee and "
    "control it at run time. The internals box is highlighted as this notebook's place. One "
    "arrow runs from it to "
    "shaping the model in training, labelled: could flag training changes (not shown here).",
)
plt.show()

# %% [markdown]
# *How to read this picture.* The dark box is this notebook's place. The arrow is what a tool like this might offer work on training: a number that flags when a model changes. This notebook does not show that it can; here the number mostly followed the loss.

# %% [markdown]
# ## Glossary
#
# Each term links to the box where I first explain it.
#
# - [Checkpoint](#concept-checkpoint): a saved copy of a model's weights at one moment in training.
# - [Developmental stage](#concept-developmental-stage): a stretch of training where the model's internal structure stays much the same.
# - [Log scale](#concept-log-scale): an axis where each equal step means ten times bigger.
# - [In-context learning](#concept-in-context-learning): getting better at a task from examples in the input, with no change to the weights.
# - [Loss and the loss landscape](#concept-loss-landscape): how wrong the model is, and the map of that over every possible setting of its weights.
# - [Degeneracy](#concept-degeneracy): many different weight settings giving nearly the same loss.
# - [Local learning coefficient (LLC)](#concept-local-learning-coefficient): one number for how degenerate the landscape is around a checkpoint's weights.
# - [SGLD sampling](#concept-sgld): a random walk around a checkpoint that favours low loss, used to estimate the LLC.
# - [Plateau rule](#concept-plateau-rule): the written recipe for deciding where the LLC curve is level.
# - [Critical point](#concept-developmental-stage): a place where the LLC curve's slope is zero; the paper's stage boundaries.
# - Walk loss (section 13): the average loss along the sampler's walk; the LLC is the inverse temperature times the walk loss minus the checkpoint's loss.
# - [Baseline predictors](#concept-baseline-predictors): guess zero, least squares and ridge, the simple rules I measure the model against.
# - [Known-answer test](#concept-known-answer-test): running a tool where the right answer is known in advance.
# - [Sampler convergence (R-hat, drift)](#concept-rhat): checks on whether the random walk has settled.
# - [Grokking](#concept-grokking): memorising first, generalising much later.
#
# **Original paper:** Hoogland et al. 2024, [Loss Landscape Degeneracy and Stagewise Development in Transformers](https://arxiv.org/abs/2402.02364). **The estimator:** Lau et al. 2023, [The Local Learning Coefficient](https://arxiv.org/abs/2308.12108). **The library:** [devinterp](https://devinterp.timaeus.co/).
#
# ## One-page visual summary
#
# **What this cell does:** draws a one-page summary from the same saved tables as everything above. The middle is the LLC curve for both seeds.

# %% tags=["analyse"]
fig = summary_card(
    "Watching a model develop",
    left=[
        (
            "Question",
            "Does training happen in stages, and can one number, the local learning coefficient (LLC), see "
            "them?\nReplicates Hoogland et al. 2024.",
        ),
        (
            "What I did",
            f"Trained {'the paper' if not PLUMBING else 'a toy'}'s {cfg['layers']}-layer in-context regression model "
            f"(width {cfg['d_embed']}): "
            f"{len(SEEDS)} seeds, {cfg['steps']:,} steps.\n"
            f"LLC at {LLC_EVERY} checkpoint, {CHAINS} chains. Stage rule fixed beforehand.",
        ),
    ],
    right=[
        ("What I found", SUMMARY_FOUND),
        (
            "What it does not show",
            "Anything about large language models.\nThat training has no stages: my rule and short run may miss them."
            + ("" if PLUMBING else "\n")
            + ("" if PLUMBING else "The size of the grokking fall, only its direction."),
        ),
    ],
    image=ROOT / f"figures/{NB}/llc_two_seeds.png",
    footer="AI Safety Replications, part 14. Study scale. Original paper: arxiv.org/abs/2402.02364",
    nb=NB,
    name="visual_summary",
    stamp=STAMP,
    alt="One-page summary card. Left: the question and what I did. Middle: the LLC curves for both seeds. Right: what "
        "I found ("
    + SUMMARY_FOUND.replace("\n", " ")
    + ") and what it does not show.",
)
plt.show()

# %% [markdown]
# *How to read this picture.* One page for a reader with a minute: the question and method on the left, the main curve in the middle, the findings and limits on the right. Every number on it comes from the cells above.
#
# ## Appendix: reproduce
#
# Nothing here is needed to read the notebook. It is for anyone who wants to rebuild the tables.
#
# **Cost.** 0 USD: no paid service is used. The budget guard in `common/budget.py` is not involved.
#
# **Versions.** Python 3.12.3, `torch` 2.15.0, `devinterp` 2.0.1, `numpy` 2.5.5, `pandas` 3.1.2 (pinned in `pyproject.toml` and `uv.lock`, unchanged since before the runs). The checkpoints are not in git (about 0.2 MB each, 61 per seed). They are rebuilt by the training command. The PC tables were committed in `ea4a730` (main run, code at `e3b2421`) and `a32cbcb` (grokking, code at `39b1a00`).
#
# **Threads.** On the PC: one thread per training run and per sampler chain, as on the Mac, with 4 sampler worker processes for the grokking part. I measured 1 thread against 4 threads for a single process on this model size: the 1-thread run was no slower.
#
# **Every table in `data/14/`.** Main run (PC): `behaviour_seed*`, `loss_by_k_seed*`, `demo_seed*`, `train_log_seed*`, `baselines`, `llc_seed*_eps_0p3` (primary), `llc_seed0_main` (step size 0.001), `llc_seed0_eps_0p1` (0.0001) and their traces, `toy_known_answer.json`. Grokking (PC): `grok_llc`, `grok_llc_traces`, `grok_calibration_*`, `grok_curves`, `grok_source_pc_vs_mac.txt`. Mac data: `calibration/` (the spare seed-99 model) and `mac/` (the first collection, used only for the PC against Mac comparison and the seed-1 count at 0.001). Plumbing test: `plumbing/`.
#
# **Commands.**
#
# ```
# uv sync                                                         # to run this notebook
# uv sync --extra devinterp                                       # to collect the data again
# make nb N=14                                                    # run this notebook from the saved tables, no keys
# uv run python -m scripts.run_14 toy                             # known-answer check
# uv run python -m scripts.run_14 train --seed 0                  # about 50 minutes of training per seed (train_info_seed*.json)
# uv run python -m scripts.run_14 train --seed 1
# uv run python -m scripts.run_14 llc --seeds 0 1 --tag eps_0p3 --every 2   # the primary LLC curve (step size 0.0003), 4 worker processes
# uv run python -m scripts.run_14 llc --seeds 0 1 --every 2                 # step size 0.001 (diverges mid-training)
# uv run python -m scripts.run_14 llc --seeds 0 --tag eps_0p1 --every 4   # step size 0.0001
# uv run python -m scripts.run_14 train --seed 99 --steps 20000 --calib && uv run python -m scripts.run_14 calib   # sampler calibration
# uv run python -m scripts.run_14 train --seed 0 --plumbing       # the plumbing test; also: llc / toy with --plumbing
# uv run python -m scripts.grok_llc_14 plumbing                   # the planted grokking test (section 8)
# uv run python -m scripts.grok_llc_14 extract                    # copy the 27 checkpoints from notebook 15's PC run (my own file, checked by hash; it is not in this repository, so this step and the next two cannot be re-run from a clone)
# uv run python -m scripts.grok_llc_14 calib                      # the grokking step-size rule
# uv run python -m scripts.grok_llc_14 run                        # the grokking LLC at every checkpoint, 4 worker processes
# uv run pytest tests/test_14_icl.py                              # tests, including the plumbing run
# ```
