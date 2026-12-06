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
# **AI Safety Replications, part 6**
#
# # Finding a circuit
#
# **Which parts of GPT-2 small work out who a sentence is about?**
#
# Part 6 of *AI Safety Replications*. Replicates [Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small](https://arxiv.org/abs/2211.00593) (Wang et al., 2022). It is a small replication on the paper's own model, not new research. It teaches one tool, activation patching, on the cleanest known case, because later notebooks in this series use the same tool on harder ones.

# %% tags=["status"]
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data/06"
RUN_INFO = json.loads((DATA / "run_info.json").read_text())

from IPython.display import Markdown, display

display(Markdown(f"""
| | |
|---|---|
| **Status** | Complete. Version 2, 4 Dec 2026 |
| **Model** | {RUN_INFO['model']}, with TransformerLens {RUN_INFO['transformer_lens']} and torch {RUN_INFO['torch']}, on a laptop CPU ({RUN_INFO['threads']} threads) |
| **Prompts** | 3 independent sets of {RUN_INFO['n_prompts']} (set 0 is the main set; path patching uses its first {RUN_INFO['n_path_prompts']}), seeds {RUN_INFO['seeds']['set0']}, {RUN_INFO['seeds']['set1']}, {RUN_INFO['seeds']['set2']} |
| **Trials** | none: a model's forward pass is deterministic, so a repeat gives the same number. The spread comes from resampling prompts |
| **Run date** | {RUN_INFO['run_date']} ({RUN_INFO['minutes']} minutes of compute) |
| **Cost** | {RUN_INFO['cost_usd']:.2f} USD. No API, no keys |
| **Predictions dated by** | a commit in my private history, made before the real run (see `prereg/README.md`) |
"""))

# %% [markdown]
# ## 1. The short version
#
# 1. Patching one attention head at a time, with no hint of where to look, put 10 of the paper's circuit heads in my top 10 of 144. The ranking held on two fresh sets of 500 prompts (rank correlation 0.96 and 0.97). Section 11.3 and findings 1 and 8 in section 13 show the numbers.
# 2. The three heads the paper calls name movers did not top my main measure (ranks 16, 8 and 13). The model compensates: a head that pushes against the answer eases off, and backup heads take over. Counting only each head's direct push, as the paper does, the name movers rank 1, 3 and 5. Findings 2 and 5.
# 3. Removing all three name movers left the score where it was (3.40 before, 3.50 after). The paper saw a 5% drop. Five of my seven predictions held, and I explain the two that did not in section 13. Findings 4 and 10.
#
# **What this does not show:** that circuits found this way in one small model, on one task, exist in large models or for behaviours such as refusal. See section 14.
#
# The cell below shows the key figure. Near its end, section 13 checks that the numbers quoted above match the saved results.
#
# **Map of this notebook.** Sections 2 to 5 set up the question and the predictions. Sections 6 to 8 build the data and prove the code works on a planted effect. Sections 9 to 12 are the real run, the results and the controls. Section 13 on is what I found, the limits, and what it means for AI safety. The one-page summary is at the end.

# %% tags=["analyse"]
import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.plots import (ACCENT, INK, MUTED, SERIES, concept_map, flow_diagram, new_fig, save_fig, series_style,
                          show_transcript, summary_card, takeaway_title, use_style)
from common.stats import bootstrap_ci
from studies import ioi06 as S  # numpy only at import: no model is loaded in an analyse cell

use_style()
NB = "06"
PLUMB = DATA / "plumbing"
BUILD_CACHE = os.environ.get("BUILD_CACHE") == "1"  # a missing cache file is built only when this is set
LIVE = os.environ.get("LIVE") == "1"
assert not LIVE, "This notebook only reads the cache. The collect step is scripts/run_06.py."


def hl(layer: int, head: int) -> str:
    """Head label in the paper's style: layer.head, for example 9.9."""
    return f"{layer}.{head}"


def load(name: str) -> dict:
    """Load one saved npz file as a dict of arrays."""
    return dict(np.load(DATA / name, allow_pickle=False))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


CLASS_OF = S.PAPER_HEADS  # (layer, head) -> the paper's class
THREE = {"name movers": S.PAPER_CLASSES["name mover"],
         "S-inhibition heads": S.PAPER_CLASSES["S-inhibition"],
         "induction and duplicate-token heads": S.PAPER_CLASSES["induction"] + S.PAPER_CLASSES["duplicate token"]}
THREE_STYLE = {"name movers": 1, "S-inhibition heads": 0, "induction and duplicate-token heads": 2}
print("setup done")

# %% tags=["analyse"]
from IPython.display import Image

KEY = ROOT / "figures/06/ch3_head_patching.png"
if KEY.exists():
    display(Image(filename=str(KEY), width=760))  # the key figure, drawn again in section 11.3

# %% [markdown]
# ## 2. The experiment in one picture
#
# **Words I use.** A *token* is a piece of text the model reads, usually a word or part of one. A *prompt* is the text I give it. The *indirect object* (IO) is the person who receives something, and the *subject* (S) is the person who gives it. In "When Mary and John went to the store, John gave a drink to", the answer is **Mary**: John is the subject and Mary is the indirect object. The task is called *indirect object identification* (IOI). A person finds it easy. I want to know which small parts of GPT-2 small do it.
#
# **What this cell does:** draws the whole experiment as six numbered boxes, so you can follow the rest with the plan in your head.

# %% tags=["analyse"]
fig = flow_diagram(
    ["500 sentences like\n'When Mary and John\nwent to the store,\nJohn gave a drink to'",
     "A corrupted twin of\neach: the three names\nare swapped for three\nunrelated names",
     "Run both through\nGPT-2 small and save\nevery head's output\n(the clean and\ncorrupted runs)",
     "Patch: copy one\nhead's output from one\nrun into the other\n(highlighted step)",
     "Measure: does the\nmodel still prefer\nMary over John?\n(logit difference)",
     "Repeat for all 144\nheads, then rank them\nand compare with the\npaper's list"],
    title="Swap one part between two runs and see what breaks", nb=NB, name="wf1_pipeline", rows=2, highlight=3,
    alt="Flow diagram with six numbered boxes in two rows. 1: 500 sentences such as When Mary and John went to the store, John gave "
        "a drink to. 2: a corrupted twin of each, with the three names swapped for unrelated names. 3: run both through GPT-2 small "
        "and save every head's output. 4, highlighted: patch, which copies one head's output from one run into the other. 5: measure "
        "whether the model still prefers Mary over John. 6: repeat for all 144 heads, rank them and compare with the paper's list.")
plt.show()

# %% [markdown]
# *How to read this picture.* Box 4 is the whole method. Boxes 1 to 3 make the two runs. Boxes 5 and 6 turn "I changed a part" into a number I can rank. Section 4 draws box 4 in more detail.

# %% [markdown]
# ## 3. Why I care
#
# A model that does something I care about, such as refusing a request or holding back, does it with some internal machinery. If I can find that machinery, I can check an explanation of the behaviour instead of trusting it. The cleanest test of "is this part really responsible?" is to change that part alone and see whether the behaviour changes. That test is *activation patching*, and this notebook teaches it on a case where the answer is already known from the literature.
#
# This is the base tool for the *concept atlas*, my project that maps ideas inside models. Notebook 05 (reading internals), 07 (one direction for "no") and 08 (steering with a vector) will all use it. If a probe direction or a steering vector is real, patching it should move the behaviour. The picture below shows where this notebook sits.
#
# **What this cell does:** draws the concept map. The boxes on the left and in the middle are ideas in this notebook. The four boxes on the far right are the notebooks and the project that use them.

# %% tags=["analyse"]
nodes = {"Residual stream": (14, 48), "Attention head": (14, 30), "Logit difference\n(the score)": (14, 12),
         "Clean and corrupted\nrun": (40, 48), "Activation\npatching": (40, 30), "Mean ablation": (40, 12),
         "Path patching": (64, 40), "Circuit": (64, 22), "Backup behaviour": (64, 6),
         "05 Reading\ninternals": (89, 52), "07 One direction\nfor no": (89, 38), "08 Steering with\na vector": (89, 24),
         "Concept atlas\n(my programme)": (89, 8)}
edges = [("Attention head", "Residual stream", "writes to"), ("Clean and corrupted\nrun", "Activation\npatching", "supplies"),
         ("Logit difference\n(the score)", "Activation\npatching", "measures"), ("Attention head", "Activation\npatching", "is swapped by"),
         ("Activation\npatching", "Path patching", "refined into"), ("Activation\npatching", "Mean ablation", "compared with"),
         ("Path patching", "Circuit", "finds"), ("Mean ablation", "Backup behaviour", "reveals"),
         ("Circuit", "05 Reading\ninternals", "check for"), ("Circuit", "07 One direction\nfor no", "method for"),
         ("Circuit", "08 Steering with\na vector", "method for"), ("08 Steering with\na vector", "Concept atlas\n(my programme)", "feeds")]
fig = concept_map(nodes, edges, highlight=["Activation\npatching"], title="Activation patching is the tool; the circuit is what it finds",
                  nb=NB, name="cm_ideas", box_w=19,
                  alt="Concept map. Attention heads write to the residual stream. A clean run and a corrupted run, with a logit difference "
                      "as the score, feed activation patching, which is highlighted. Patching is refined into path patching and compared "
                      "with mean ablation. Path patching finds a circuit. Mean ablation reveals backup behaviour. The circuit is the method "
                      "for notebooks 05, 07 and 08, and 08 feeds the concept atlas.")
plt.show()

# %% [markdown]
# *How to read it.* Follow the arrows from the left. The dark green box is the tool. Everything to its left is what it needs, and everything to its right is what it gives me or what later notebooks borrow from it.
#
# I explain each idea in a short box at the point where I first need it. The glossary near the end collects them.

# %% [markdown]
# <a id="concept-token-and-prompt"></a>
#
# #### Concept: token and prompt
#
# > **What it is:** a *token* is a chunk of text the model reads, mostly a word with its leading space, such as " Mary". A *prompt* is the text I give it, and the model's answer is a score for every possible next token.
# > **How I use it here:** every name I use is exactly one token, so a clean prompt and its corrupted twin have the same length and line up position by position. I read the model's score for the next token after "...gave a drink to".
# > **Why it matters:** patching copies a value from one run to the other at the same position. That only makes sense if the two prompts line up.
#
# <a id="concept-residual-stream"></a>
#
# #### Concept: residual stream
#
# > **What it is:** a running total, one per token, that every layer of the model reads from and adds to. Think of a shared whiteboard that each layer writes a few lines on and the next layer reads.
# > **How I use it here:** each attention head adds its output to the residual stream. I can also copy the whole stream at one layer and one token from one run into another (section 11).
# > **Why it matters:** because layers only add to it, I can ask "how much did this one head add?" and get a clean answer. This is also where the probes and steering vectors in notebooks 05 and 08 read and write.
#
# <a id="concept-attention-head"></a>
#
# #### Concept: attention head
#
# > **What it is:** a small unit in each layer that, for each token, looks back at earlier tokens and moves some information from them to this one. GPT-2 small has 12 layers with 12 heads each, 144 in all. I name a head by layer and number, so 9.9 is head 9 in layer 9 (counting from 0).
# > **How I use it here:** the heads are my unit of search. I patch one head at a time and see which ones matter.
# > **Why it matters:** heads are the part of a transformer where one token's information moves to another, so they are where a behaviour such as "pick the other name" has to be done.
#
# <a id="concept-logit-and-logit-difference"></a>
#
# #### Concept: logit and logit difference
#
# > **What it is:** a *logit* is the model's raw score for a next token, before it turns the scores into probabilities. The *logit difference* is the score of the correct name minus the score of the other name. Above zero means the model prefers the correct name.
# > **How I use it here:** after "...John gave a drink to" the score is logit(" Mary") minus logit(" John"). It is my single number for "does the model get it right?".
# > **Why it matters:** it is a smooth measure, so a small change to one part shows up as a small change in the number, unlike a yes or no answer. The same trick works for refusal and other behaviours.
#
# <a id="concept-clean-and-corrupted-run"></a>
#
# #### Concept: clean run and corrupted run
#
# > **What it is:** the *clean run* is the model on a normal sentence. The *corrupted run* is the model on a twin sentence that has had the information it needs removed. Here I swap the three names for three other, unrelated names, so no name is the obvious answer (the paper's "ABC" set).
# > **How I use it here:** every prompt has a clean and a corrupted version of the same length. The clean logit difference is the behaviour. The corrupted one is what I get when the information is missing.
# > **Why it matters:** the gap between the two is the size of the effect I am trying to explain. A patch is scored by how much of that gap it closes or opens.

# %% [markdown]
# ## 4. The paper I am replicating
#
# [Wang et al. 2022](https://arxiv.org/abs/2211.00593) took the sentence task above and traced it through GPT-2 small by hand. They found a *circuit*: a small set of attention heads, arranged in steps. Their account, with the heads they named, is below.
#
# <a id="concept-circuit"></a>
#
# #### Concept: circuit
#
# > **What it is:** a small set of model parts, with the connections between them, that together do one job. Think of a wiring diagram for one behaviour, drawn on a chip that does many things.
# > **How I use it here:** the paper's circuit for IOI has 26 heads in seven classes. I ask whether patching finds the same heads without being told where to look.
# > **Why it matters:** a circuit is a checkable explanation. If I can find and confirm one, I can test claims like "this part is why the model refuses". On bigger models circuits are much messier (section 14).
#
# 1. **Duplicate-token and induction heads** notice that the subject's name appears twice (John ... John).
# 2. **S-inhibition heads** (7.3, 7.9, 8.6, 8.10) tell the next step "do not pick that repeated name".
# 3. **Name mover heads** (9.9, 9.6, 10.0) look back at the name that is left, Mary, and copy it to the output.
# 4. Three smaller classes: **negative name movers** (10.7, 11.10) push the other way, **backup name movers** (eight heads) take over if the main ones are removed, and **previous-token heads** (2.2, 4.11) pass information to the next position.
#
# **What I changed.** I use my own 15 sentence frames, 100 names and objects, and my own corrupted set (three unrelated names, as in the paper, but not their exact set). The paper ranks heads by their *direct* push on the answer. My main measure patches a head's whole output, so it also counts indirect effects. Both choices can reorder the lower ranks, and I say where that matters. The head lists are taken from the paper's Figure 2.
#
# **What this cell does:** draws a sketch of the 12 by 12 heads, with the paper's circuit marked, and the information flow in three steps.

# %% tags=["analyse"]
def architecture_sketch(highlight_note: bool = True):
    """12 layers by 12 heads, the paper's head classes marked, and the three steps of the circuit as arrows."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(-2.2, 25)
    ax.set_ylim(-1.2, 12.8)
    for l in range(12):
        ax.text(-0.9, l, f"{l}", ha="right", va="center", fontsize=6.5, color=MUTED)
        for h in range(12):
            ax.add_patch(plt.Rectangle((h - 0.42, l - 0.42), 0.84, 0.84, fc="#F1EFE8", ec="#D9D4C8", lw=0.6))
    ax.text(-1.9, 11.6, "layer", fontsize=7, color=MUTED, ha="center")
    ax.text(5.5, -1.0, "head number 0 to 11", fontsize=7, color=MUTED, ha="center")
    for (l, h), cls in S.PAPER_HEADS.items():
        group = next((g for g, hs in THREE.items() if (l, h) in hs), None)
        if group is None:
            ax.add_patch(plt.Rectangle((h - 0.42, l - 0.42), 0.84, 0.84, fc="#BDBDBD", ec="#5A5A5A", lw=0.8))
            continue
        st = series_style(THREE_STYLE[group])
        ax.add_patch(plt.Rectangle((h - 0.42, l - 0.42), 0.84, 0.84, fc=st["color"], ec="white", lw=0.8))
        ax.plot(h, l, marker=st["marker"], color="white", ms=4)
    x0 = 12.4
    steps = [("3. Name movers (9.9, 9.6, 10.0)\ncopy the remaining name, Mary,\nto the output", 9.2, 1),
             ("2. S-inhibition heads (7.3, 7.9, 8.6, 8.10)\ntell them to skip the repeated name", 6.4, 0),
             ("1. Duplicate-token and induction heads\nspot that John appears twice", 3.0, 2)]
    for text, y, i in steps:
        st = series_style(i)
        ax.plot(x0 + 0.2, y, marker=st["marker"], color=st["color"], ms=7)
        ax.text(x0 + 1.0, y, text, fontsize=7, va="center", color=INK, linespacing=1.3)
    for a, b in ((3.7, 5.8), (7.0, 8.4)):
        ax.annotate("", (x0 + 0.2, b), (x0 + 0.2, a), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1))
    ax.add_patch(plt.Rectangle((x0 - 0.05, 11.45), 0.5, 0.5, fc="#BDBDBD", ec="#5A5A5A"))
    ax.text(x0 + 1.0, 11.7, "grey: negative name movers, backup name movers,\nprevious-token heads", fontsize=6.5, color=MUTED, va="center")
    ax.set_title("The paper's circuit: three steps, spread over layers 0 to 10", loc="left")
    return fig


fig = architecture_sketch()
save_fig(fig, "an1_architecture", "Annotated sketch of GPT-2 small as a grid of 12 layers by 12 heads. Heads of the paper's circuit are coloured by "
         "class with a different marker for each: green for induction and duplicate-token heads in layers 0 to 6, blue for S-inhibition heads "
         "in layers 7 and 8, orange for name movers 9.9, 9.6 and 10.0. Other circuit heads are grey. Arrows on the right show the flow: "
         "duplicate-token and induction heads spot the repeated name, S-inhibition heads tell the name movers to skip it, and the name movers "
         "copy the remaining name to the output.", NB)
plt.show()

# %% [markdown]
# *How to read it.* Each small square is one head. Information flows up the grid, from early layers to late ones. The three coloured groups are the three steps listed above. The shapes inside the squares (circle, square, triangle) say the same thing as the colours, in case colours are hard to tell apart.
#
# Next, a closer look at one patching step, because every number in this notebook comes from it.

# %% [markdown]
# <a id="concept-activation-patching"></a>
#
# #### Concept: activation patching
#
# > **What it is:** an experiment that swaps one internal value between two runs of the model. I take a value from run A (a head's output, say), paste it into run B at the same place, let the rest of run B carry on, and see how the final answer changes. It is like swapping one component between two working machines to find which part is at fault.
# > **How I use it here:** I patch one attention head at a time (144 patches), copying its output from the corrupted run into the clean run. If the model stops preferring Mary, that head mattered. This direction is called *noising*. The opposite direction, copying clean into corrupted, is *denoising*; I use it for the residual-stream view in section 11.
# > **Why it matters:** it tests cause, not just correlation. A probe may find a direction that correlates with a behaviour, but only a patch shows that changing it changes the behaviour. This is the tool I will reuse in notebooks 05, 07 and 08.
#
# **What this cell does:** draws one patching step as two columns of the same model, one fed the clean prompt and one the corrupted prompt, with one head's output copied across.

# %% tags=["analyse"]
def patching_step_diagram():
    """Two model columns (clean and corrupted), one head output copied from the corrupted one into the clean one."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    cols = {"clean": 14, "corrupted": 62}
    labels = ["layer 11", "layer 10", "layer 9", "layer 8 and below"]
    ys = [46, 36, 26, 14]
    for name, x in cols.items():
        text = "Clean run\n'...Mary and John ... John gave a drink to'" if name == "clean" else "Corrupted run\n'...Tom and Sue ... Kim gave a drink to'"
        ax.text(x + 11, 56.5, text, ha="center", va="center", fontsize=7, fontweight="bold", linespacing=1.3)
        for y, lab in zip(ys, labels):
            ax.add_patch(FancyBboxPatch((x, y - 3.5), 22, 7, boxstyle="round,pad=0.2,rounding_size=1", fc="#F1EFE8", ec="#8A857B"))
            ax.text(x + 1.2, y + 1.8, lab, fontsize=6.5, va="center", color=INK)
        ax.add_patch(FancyBboxPatch((x + 11.5, 26 - 2.6), 9.5, 5.2, boxstyle="round,pad=0.1,rounding_size=0.8", fc=ACCENT, ec=ACCENT))
        ax.text(x + 16.2, 26, "head 9.9", fontsize=6.5, color="white", ha="center", va="center", fontweight="bold")
        ax.add_patch(FancyArrowPatch((x + 11, 18), (x + 11, 22), arrowstyle="-|>", mutation_scale=9, color=MUTED))
        ax.add_patch(FancyArrowPatch((x + 11, 30), (x + 11, 32.2), arrowstyle="-|>", mutation_scale=9, color=MUTED))
        ax.add_patch(FancyArrowPatch((x + 11, 40), (x + 11, 42.2), arrowstyle="-|>", mutation_scale=9, color=MUTED))
    ax.add_patch(FancyArrowPatch((62 + 11.5, 25), (14 + 21.2, 25), arrowstyle="-|>", mutation_scale=14, color=ACCENT, lw=2.2, connectionstyle="arc3,rad=0.0"))
    ax.text(49, 28.2, "copy head 9.9's output\nfrom corrupted into clean", ha="center", fontsize=7, color=ACCENT, fontweight="bold", linespacing=1.3)
    ax.add_patch(FancyArrowPatch((14 + 11, 50), (14 + 11, 53), arrowstyle="-|>", mutation_scale=9, color=MUTED))
    ax.text(14 + 11, 5, "Read the answer: logit(Mary) minus logit(John).\nDid it fall? Then head 9.9 mattered.", ha="center", fontsize=7, linespacing=1.3)
    ax.text(62 + 11, 5, "This run is only a source of values.\nIts own answer is not used here.", ha="center", fontsize=7, color=MUTED, linespacing=1.3)
    ax.set_title("One patch: everything else stays the same, one value is swapped", loc="left")
    return fig


fig = patching_step_diagram()
save_fig(fig, "wf2_patching_step", "Diagram of one patching step. Two columns of the same model, a clean run on the left and a corrupted run on the "
         "right, each with layers 8 and below, 9, 10 and 11. Head 9.9 in layer 9 is highlighted in both. An arrow copies head 9.9's output "
         "from the corrupted run into the clean run. The answer, the logit of Mary minus the logit of John, is then read from the clean "
         "run. If it falls, head 9.9 mattered.", NB)
plt.show()

# %% [markdown]
# *How to read it.* The left column is the run I care about. I change exactly one thing in it: head 9.9's output, taken from the right column. All other layers and heads run as normal on the clean sentence. If the answer drops a lot, that head was carrying something the answer needs.
#
# ## 5. Question, predictions, controls
#
# **The question as a number.** For each of the 144 heads, what share of the clean-to-corrupted drop in logit difference is lost when I patch that one head's output? I rank the heads by that share, and ask how many of the paper's heads come out near the top.
#
# **Predictions, written before the real run.** They are in `prereg/2026-12-04-replication-06.md`. The file was added in a commit in my private history, made before the real run (see `prereg/README.md`). I copy them here as written, and I score them in section 13 including the wrong ones.
#
# 1. Name movers 9.9, 9.6 and 10.0 are all in the top 10 heads by effect size.
# 2. At least two of the four S-inhibition heads are in the top 20, and no layer 7 or 8 head outside the paper's circuit is in the top 10.
# 3. At least 6 of my top 10 heads are in the paper's 26-head circuit.
# 4. Mean-ablating the three name movers together lowers the mean logit difference by less than half of the sum of their direct effects, and by less than 25% of the clean value. (The paper reports a 5% drop.)
# 5. After that knock-out, at least 2 of the paper's 8 backup name movers are among the 5 heads whose direct effect rises most.
# 6. In path patching into the queries of 9.9 and 9.6, at least 2 of the 4 S-inhibition heads are among the top 10 sender heads.
# 7. Residual-stream patching: recovery at the last position is largest in layers 9 and later, and recovery at the second subject mention (S2) is larger than at the last position before layer 8.
#
# **Controls, and the boring explanation each rules out.**
#
# | Control | What it rules out |
# |---|---|
# | Clean patched into clean changes nothing | A bug in the patching hook |
# | Shuffled-name set: name pairs taken from other prompts, so no answer is correct | "Every patch moves the logits, whatever the task" |
# | A random head from the same layer as each name mover, knocked out instead | "Knocking out any three heads hurts" |
# | The plumbing test: a planted effect is found, and nothing is found when it is absent | A pipeline that finds heads whether or not there is anything to find |
#
# **What I can detect.** Each head's effect is a mean over 500 prompts with a bootstrap interval, so there is no rate comparison. A head counts as *ranked* if its effect is at least 5% of the gap and its 95% interval excludes zero.
#
# ## 6. Setup
#
# All constants are in `studies/ioi06.py` and the run script, so the notebook, the plumbing test and the real run use the same values. I print them here.
#
# **What this cell does:** lists the settings and seeds, and confirms there is no paid step.

# %% tags=["analyse"]
print(f"model: {RUN_INFO['model']}")
print(f"prompts per set: {S.N_PROMPTS}, sets: 3, frames: {len(S.FRAMES)}, names: 100, places: {len(S.PLACES)}, objects: {len(S.OBJECTS)}")
print(f"seeds: {RUN_INFO['seeds']}")
print(f"head patching: {S.N_LAYERS * S.N_HEADS} heads x 3 sets x {S.N_PROMPTS} prompts; path patching on {S.N_PATH} prompts")
print(f"path patching receivers: heads {[hl(PATH_L, h) for PATH_L, h in [(S.PATH_RECEIVERS[0], h) for h in S.PATH_RECEIVERS[1]]]}")
print(f"bootstrap: 10,000 resamples of the prompts, 95% percentile intervals")
print("LIVE = False: nothing in this notebook calls a paid API or loads a model.")

# %% [markdown]
# ## 7. Data
#
# Each prompt comes from one of 15 sentence frames with a place and an object filled in, so the sentences vary but all have the same shape. Eight frames name the indirect object first (Mary and John, then John gives) and seven name the subject first (John and Mary, then John gives). Every prompt is exactly 15 tokens long including the start token, so a clean prompt and its corrupted twin line up.
#
# **What this cell does:** shows three examples as transcript boxes, with the model's own top guesses for the next word, for the clean prompt and for its corrupted twin. Names that are the answer are in bold.

# %% tags=["analyse"]
EX = json.loads((DATA / "examples.json").read_text())
for e in EX[:3]:
    tops = lambda key: ", ".join(f"'{t.strip()}' {p:.0%}" for t, p in e[f"top_{key}"][:3])
    display(Markdown(show_transcript([
        ("Clean prompt", e["clean"]),
        ("GPT-2's top three next words", tops("clean")),
        ("Corrupted twin (three unrelated names)", e["corrupted"]),
        ("GPT-2's top three next words", tops("corrupted")),
        ("What I count as correct for the clean prompt", f"**{e['correct'].strip()}** (and not {e['other'].strip()})")])))

# %% [markdown]
# *Reading it.* On the clean prompt the model puts most of its probability on the indirect object. On the corrupted twin it spreads its guess over other names, or falls back on common words, because none of the names in the sentence is the obvious answer any more. That difference is the effect I am going to take apart.
#
# **What this cell does:** checks the data. All prompts have the same length, the clean answer and the other name differ, and no corrupted twin contains either clean name.

# %% tags=["analyse"]
sets = {k: load(f"prompts_set{k}.npz") for k in range(3)}
rows = []
for k, p in sets.items():
    n = len(p["io"])
    twin_ok = all(p["io"][i] not in p["corr"][i] and p["s"][i] not in p["corr"][i] for i in range(n))
    rows.append({"set": k, "prompts": n, "tokens per prompt": p["clean"].shape[1], "same length as twin": p["clean"].shape == p["corr"].shape,
                 "IO differs from S": bool((p["io"] != p["s"]).all()), "twin shares no clean name": twin_ok,
                 "frames used": len(set(p["template"])), "distinct prompts": len(set(map(tuple, p["clean"])))})
display(pd.DataFrame(rows).set_index("set"))
assert all(r["same length as twin"] and r["IO differs from S"] and r["twin shares no clean name"] for r in rows)

# %% [markdown]
# *Reading it.* Every check passes, for all three prompt sets. The prompts are repeated in the sense that frames, names and objects recur, but almost every full sentence is different.
#
# **What this cell does:** marks the positions I use as "roles" on one sentence. Section 11 copies the whole residual stream at one of these positions.

# %% tags=["analyse"]
def plot_roles(tokens: list[str], pos: np.ndarray):
    """One sentence with its role positions (BOS, IO, S1, S1+1, S2-1, S2, END) marked under the tokens."""
    fig, ax = new_fig("full")
    ax.set_axis_off()
    n = len(tokens)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-3.2, 1.6)
    role_of = {int(p): r for r, p in zip(S.ROLES, pos)}
    for i, t in enumerate(tokens):
        role = role_of.get(i)
        ax.add_patch(plt.Rectangle((i - 0.45, 0), 0.9, 1.1, fc=ACCENT if role else "#F1EFE8", ec="#8A857B", lw=0.8))
        ax.text(i, 0.55, t.replace("Ġ", "").replace("<|endoftext|>", "BOS"), rotation=90, ha="center", va="center", fontsize=6.5,
                color="white" if role else INK)
        if role:
            ax.annotate(role, (i, -0.1), (i, -1.6 - 0.9 * (list(role_of.values()).index(role) % 2)), ha="center", fontsize=7.5, fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_title("Role positions on one sentence: the names, the token after the first S, and the last word", loc="left")
    return fig


ex = load("attn_example.npz")
p0 = load("prompts_set0.npz")
fig = plot_roles(list(ex["tokens"]), p0["pos"][0])
save_fig(fig, "an3_prompt_roles", "One 15-token prompt drawn as a row of boxes. Seven are highlighted and labelled with their role: BOS the start "
         "token, IO the indirect object, S1 the subject's first mention, S1+1 the token after it, S2-1 the token before the subject's "
         "second mention, S2 the second mention, and END the last word, where the model predicts the answer.", NB)
plt.show()

# %% [markdown]
# *Reading it.* END is the last word, where the model has to produce the answer. S1 and S2 are the two mentions of the subject, and IO is the name that should be the answer. Section 11 asks at which of these positions, and in which layer, the needed information sits.
#
# ## 8. Does the pipeline work?
#
# Before the real run, I test the code on a case where I know the answer. This is the *plumbing test*. It uses 8 prompts and layers 9 to 11 only. I plant an effect: a hook that makes head 10.4 push the last position towards the correct name, as if it were a name mover. If my patching code is right, it must rank that head first when the plant is on, and must not rank it when the plant is off.
#
# The test has a wrinkle that I should state plainly. Layers 9 to 11 hold the real name movers. So with the plant *off* the real heads still show up. What I can require is that the planted head is not ranked, and, with a third check where the source run is the clean run itself (so nothing can change), that nothing at all is ranked. The saved output is `data/06/plumbing/`, and a test in `tests/test_ioi06.py` checks it.
#
# **What this cell does:** loads the saved plumbing result and prints what each of the three runs found.

# %% tags=["collect"]
if not (PLUMB / "summary.json").exists():
    assert BUILD_CACHE, "plumbing output is missing. Run with BUILD_CACHE=1 to build it."
    from scripts import run_06
    run_06.plumbing(PLUMB)
PLUMBING = json.loads((PLUMB / "summary.json").read_text())
for f in sorted(PLUMB.glob("*.npz")):
    print(f"loaded plumbing/{f.name} (sha256 {file_hash(f)})")
display(pd.DataFrame({"plant": ["on", "off", "source = clean run (null)"],
                      "top three heads (layer.head, effect)": [", ".join(f"{hl(l, h)} ({e:+.2f})" for l, h, e in PLUMBING[k]["top3"]) for k in ("on", "off", "null")],
                      "planted head 10.4 effect": [PLUMBING[k]["planted_effect"] for k in ("on", "off", "null")],
                      "heads ranked": [len(PLUMBING[k]["ranked"]) for k in ("on", "off", "null")]}))
print({k: PLUMBING[k] for k in ("on_ranks_planted_first", "off_planted_not_ranked", "null_ranks_nothing")})

# %% [markdown]
# *Reading it.* With the plant on, 10.4 comes first with an effect near 0.7, far above the others. With it off, 10.4's effect is about zero and it is not ranked, while real heads from layers 9 to 11 are (at only 8 prompts the order of those is noisy). In the null run every effect is exactly zero and nothing is ranked. All three checks pass.
#
# **What this cell does:** draws the toy head heatmap (layers 9 to 11), plant on beside plant off, stamped as a test.

# %% tags=["analyse"]
def plot_plumbing_heatmaps():
    """Toy effect heatmaps for layers 9 to 11 with the plant on and off, planted head boxed. Same colour scale on both."""
    pl = np.load(PLUMB / "head_sweep.npz")
    fig, axes = new_fig("full", ncols=2, sharey=True)
    for ax, tag, title in zip(axes, ("on", "off"), ("Plant on", "Plant off")):
        e = pl[f"{tag}_effect"][9:12]
        im = ax.imshow(e, cmap="PuOr", vmin=-0.8, vmax=0.8, aspect="auto", origin="lower")
        ax.set_xticks(range(12))
        ax.set_yticks(range(3), ["9", "10", "11"])
        ax.set_xlabel("head (boxed: the planted head 10.4)")
        ax.set_title(title, loc="left")
        ax.add_patch(plt.Rectangle((4 - 0.5, 1 - 0.5), 1, 1, fill=False, ec="black", lw=2))
    axes[0].set_ylabel("layer")
    fig.colorbar(im, ax=axes, shrink=0.8, label="share of the gap lost")
    fig.suptitle("The planted head comes out first, and only when the plant is on", x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


fig = plot_plumbing_heatmaps()
save_fig(fig, "plumbing_heatmaps", "Two small heatmaps of head effects for layers 9 to 11, from the 8-prompt plumbing test. With the plant on, head "
         "10.4 is boxed and has an effect near 0.7. With the plant off its effect is about zero. Other heads show small effects in both.", NB,
         stamp="PLUMBING TEST, NOT A RESULT")
plt.show()

# %% [markdown]
# ## 9. The real run
#
# The collect step is `scripts/run_06.py --real`. It loads GPT-2 small, runs 500 prompts at a time through the clean and corrupted versions, and saves every patching result in `data/06/*.npz` (a few MB in all). The compute time is in the status table at the top. This notebook never reruns it: the cell below only loads the files, and builds them only when `BUILD_CACHE=1` and a file is missing.
#
# The data flow below shows which step made which file. It is also in the appendix.
#
# **What this cell does:** loads every saved file and prints its hash, so a reader can check they are the files I used.

# %% tags=["collect"]
NEEDED = ["names.json", "prompts_set0.npz", "prompts_set1.npz", "prompts_set2.npz", "head_noising_set0.npz", "head_noising_set1.npz",
          "head_noising_set2.npz", "head_denoising_set0.npz", "resid_denoising_set0.npz", "path_patching_set0.npz", "knockout_set0.npz",
          "attention_scores_set0.npz", "attn_example.npz", "examples.json", "shuffled_baseline_set0.npz", "direct_effect_set0.npz", "run_info.json"]
missing = [f for f in NEEDED if not (DATA / f).exists()]
if missing:
    assert BUILD_CACHE, f"{missing} missing. Run with BUILD_CACHE=1 to build them (about 66 minutes of CPU)."
    from scripts import run_06
    run_06.real(DATA)
    run_06.extras(DATA)
HASHES = {f: file_hash(DATA / f) for f in NEEDED}
for f, h in HASHES.items():
    print(f"loaded {f:34s} sha256 {h}  ({(DATA / f).stat().st_size / 1e3:.0f} KB)")

# %% tags=["analyse"]
FLOW = ROOT / "figures/06/data_flow.png"
if FLOW.exists():
    display(Image(filename=str(FLOW), width=900))  # the data flow, drawn again in the appendix

# %% [markdown]
# *Reading it.* The prompts and GPT-2 small feed `scripts/run_06.py`, which saves the patching results as files in `data/06`. The plumbing test saves its own small files. This notebook reads the saved files and draws the figures.
#
# ## 10. Checking the grader
#
# There is no judge in this notebook. The score is a number read straight from the model (the logit difference), so there is nothing to check against hand labels.
#
# ## 11. Results
#
# **What this cell does:** prints the same file hashes again, and computes every number used below from the saved files (clean and corrupted baselines, per-head effects with bootstrap intervals, the other views). It draws nothing. The bootstrap takes about a minute.

# %% tags=["analyse"]
for f, h in HASHES.items():
    assert file_hash(DATA / f) == h
print("hashes match the collect step")
R = {}
d0 = load("head_noising_set0.npz")
R["ld_clean"], R["ld_corr"] = d0["ld_clean"], d0["ld_corr"]
R["eff"] = S.normalised_effect(d0["ld_real"], d0["ld_clean"], d0["ld_corr"])
R["lo"], R["hi"] = S.bootstrap_effect(d0["ld_real"], d0["ld_clean"], d0["ld_corr"], seed=1)
R["eff_sets"] = [R["eff"]] + [S.normalised_effect(load(f"head_noising_set{k}.npz")["ld_real"], load(f"head_noising_set{k}.npz")["ld_clean"],
                                                   load(f"head_noising_set{k}.npz")["ld_corr"]) for k in (1, 2)]
dn = load("head_denoising_set0.npz")
R["eff_dn"] = S.normalised_effect(dn["ld_real"], dn["ld_clean"], dn["ld_corr"], direction="denoising")
R["rank"] = S.rank_heads(R["eff"])
dd = load("direct_effect_set0.npz")  # direct path to the logits only, the paper's Figure 3a style (added after seeing whole-head results)
R["direct"] = S.normalised_effect(dd["ld_patched"], dd["ld_clean"], d0["ld_corr"])
R["direct_lo"], R["direct_hi"] = S.bootstrap_effect(dd["ld_patched"], dd["ld_clean"], d0["ld_corr"], seed=2)
R["rank_direct"] = S.rank_heads(R["direct"])
rank_direct = {(l, h): i + 1 for i, (l, h, _) in enumerate(R["rank_direct"])}
print(f"mean logit difference: clean {R['ld_clean'].mean():.2f}, corrupted {R['ld_corr'].mean():.2f}; "
      f"share of clean prompts with the correct name ahead: {(R['ld_clean'] > 0).mean():.1%}")
print("top 10 heads by |effect| (set 0):", ", ".join(f"{hl(l, h)} ({e:+.2f})" for l, h, e in R["rank"][:10]))
print("top 10 by direct effect (set 0):", ", ".join(f"{hl(l, h)} ({e:+.2f})" for l, h, e in R["rank_direct"][:10]))

# %% [markdown]
# ### 11.1 The baseline
#
# First, does GPT-2 small do the task? The clean logit difference should be well above zero and the corrupted one near zero.
#
# **What this cell does:** draws the logit difference for all 500 clean prompts and their corrupted twins.

# %% tags=["analyse"]
def plot_baseline(clean: np.ndarray, corr: np.ndarray):
    """Histogram of the logit difference for clean and corrupted prompts, means marked."""
    fig, ax = new_fig("full")
    bins = np.linspace(min(clean.min(), corr.min()) - 0.5, max(clean.max(), corr.max()) + 0.5, 40)
    ax.hist(corr, bins=bins, color=SERIES[1], alpha=0.65, label="corrupted twin", hatch="//", edgecolor="white")
    ax.hist(clean, bins=bins, color=SERIES[0], alpha=0.65, label="clean prompt", edgecolor="white")
    for v, c, y, t in ((clean.mean(), SERIES[0], 0.93, "clean mean"), (corr.mean(), SERIES[1], 0.80, "corrupted mean")):
        ax.axvline(v, color=c, lw=1.6)
        ax.annotate(f"{t} {v:.2f}", (v, ax.get_ylim()[1] * y), xytext=(5, 0), textcoords="offset points", fontsize=7.5, color=c,
                    bbox=dict(fc="white", ec="none", pad=0.8))
    ax.axvline(0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("logit difference: correct name minus other name (above 0 means the correct name wins)")
    ax.set_ylabel("number of prompts")
    ax.legend(loc="upper right")
    takeaway_title(ax, f"GPT-2 small prefers the right name by {clean.mean():.1f} logits; the corrupted twin removes it")
    return fig


fig = plot_baseline(R["ld_clean"], R["ld_corr"])
save_fig(fig, "ch1_baseline", f"Histogram of the logit difference for 500 clean prompts (blue) and their corrupted twins (orange hatched). The clean mean "
         f"is {R['ld_clean'].mean():.2f} and the corrupted mean is {R['ld_corr'].mean():.2f}. {(R['ld_clean'] > 0).mean():.0%} of clean prompts "
         "have the correct name ahead.", NB)
plt.show()

# %% [markdown]
# *Reading it.* The blue clean prompts sit mostly to the right of zero: the model usually prefers the indirect object. The orange corrupted twins centre near zero, so with the names swapped it has no preference. The distance between the two means is the gap that each patch is scored against. The paper reports a clean mean near 3.6 for its own prompts.
#
# ### 11.2 Where does the information live? Residual-stream patching
#
# Now the first patching view. Here I run the *corrupted* prompt and, at one layer and one role position, paste in the residual stream from the clean run. If the answer comes back, the clean information at that spot matters at that layer. Because this copies information into the corrupted run, it is the denoising direction.
#
# **What this cell does:** draws recovery by layer (rows) and role position (columns). 1 means the answer is fully restored, 0 means no change.

# %% tags=["analyse"]
rs = load("resid_denoising_set0.npz")
R["resid"] = S.normalised_effect(rs["ld"], rs["ld_clean"], rs["ld_corr"], direction="denoising")  # layer x role


def plot_resid(rec: np.ndarray):
    """Heatmap of recovery by layer and position (diverging scale, 0 = no change, 1 = fully restored), cells beyond +-0.5 annotated."""
    fig, ax = new_fig("full")
    lim = float(np.ceil(np.abs(rec).max() * 10) / 10)
    im = ax.imshow(rec, cmap="PuOr", vmin=-lim, vmax=lim, aspect="auto", origin="lower")
    ax.set_xticks(range(len(S.ROLES)), S.ROLES)
    ax.set_yticks(range(12))
    ax.set_xlabel("position (role)")
    ax.set_ylabel("layer (patched before this layer)")
    for l in range(12):
        for r in range(len(S.ROLES)):
            if abs(rec[l, r]) >= 0.5:
                ax.text(r, l, f"{rec[l, r]:.1f}", ha="center", va="center", fontsize=6.5, color="black" if abs(rec[l, r]) < 0.6 * lim else "white")
    fig.colorbar(im, ax=ax, label="share of the gap restored\n(1 = fully; negative = answer flips)")
    takeaway_title(ax, "Pasting one name flips the answer in every layer;\nfrom layer 10 only the last word carries it")
    return fig


fig = plot_resid(R["resid"])
save_fig(fig, "ch2_residual_patching", "Heatmap of residual-stream patching in the denoising direction, layers 0 to 11 up the side and seven role positions "
         "across, on a diverging scale. Pasting the clean stream at the IO position gives about +1.5 in every layer up to 9 and pasting it at S1 gives about "
         "-1.6, because the corrupted prompt then contains one clean name. Pasting at the last word (END) gives nothing until layer 10 and about +1.5 "
         "from layer 10. Cells beyond 0.5 in size are labelled.", NB)
plt.show()

# %% [markdown]
# *Reading it.* This heatmap is not what I predicted, and the reason is a flaw in my prediction, not in the code. The corrupted prompt contains none of the clean names. Pasting the clean stream at the IO position puts the indirect object's name into the sentence, so the model answers with it: the score goes past 1 (about +1.5). Pasting at S1 puts the subject's name in instead, so the model answers with the subject and the score goes the other way (about -1.6). Pasting at S2 does the same, more weakly. These single-name pastes do not "restore" the answer, they steer it to the name that was pasted. The informative column is the last word, END. Pasting the clean stream there changes nothing before layer 10, and from layer 10 it gives a score above 1. So the last word only carries the answer from layer 10, which is after the name movers in layer 9 have read it. It says *when* the answer reaches the last word, not *which head* puts it there. The next view finds the heads.
#
# ### 11.3 Which heads matter? Head patching
#
# Now the main measure. For each of the 144 heads in turn, I run the clean prompt and paste in that one head's output from the corrupted twin (noising). I score the patch by the share of the clean-to-corrupted gap it removes. 1 would mean one head alone removes the whole effect. Negative means the head was pushing the other way.
#
# **What this cell does:** draws the 12 by 12 grid of effects, labels the top heads, and marks the paper's three name movers with a thick outline.

# %% tags=["analyse"]
def plot_head_heatmap(eff: np.ndarray, top: int = 8, title=None):
    """12 x 12 heatmap (layer x head) of the normalised effect; top heads labelled; the paper's name movers outlined."""
    fig, ax = new_fig("full")
    lim = max(abs(np.nanmin(eff)), abs(np.nanmax(eff)))
    im = ax.imshow(eff, cmap="PuOr", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
    ax.set_xticks(range(12))
    ax.set_yticks(range(12))
    ax.set_xlabel("head")
    ax.set_ylabel("layer")
    for l, h, e in S.rank_heads(eff)[:top]:
        ax.text(h, l, hl(l, h), ha="center", va="center", fontsize=6.5, fontweight="bold", color="black" if abs(e) < 0.6 * lim else "white")
    for l, h in S.PAPER_CLASSES["name mover"]:
        ax.add_patch(plt.Rectangle((h - 0.5, l - 0.5), 1, 1, fill=False, ec="black", lw=2.2))
    fig.colorbar(im, ax=ax, label="share of the gap lost")
    top1 = S.rank_heads(eff)[0]
    takeaway_title(ax, title or f"Strongest head by absolute effect, {hl(top1[0], top1[1])}, alone changes the score by {top1[2]:+.0%}")
    return fig


fig = plot_head_heatmap(R["eff"])
top3 = ", ".join(f"{hl(l, h)} {e:+.2f}" for l, h, e in R["rank"][:3])
save_fig(fig, "ch3_head_patching", f"Heatmap of head patching in the noising direction, 12 layers by 12 heads, 500 prompts. Each cell is the share of "
         f"the clean-to-corrupted logit-difference gap lost when that head's output is replaced by its corrupted value. The largest effects are "
         f"{top3}. The top 8 heads are labelled; the paper's name movers 9.9, 9.6 and 10.0 have a thick outline.", NB, key=True)
plt.show()

# %% [markdown]
# *Reading it.* Most squares are pale: patching a single head usually changes nothing, because the model has several heads doing similar work. A few late-layer squares stand out in strong colour. The thick outlines are the paper's name movers. Which of them come out on top, and whether they all do, is in section 13. Purple means patching the head lowers the score, so the head helps the answer. Orange means patching it raises the score, so the head works against the answer.

# %% [markdown]
# <a id="concept-direct-effect"></a>
#
# #### Concept: direct effect
#
# > **What it is:** how much one head pushes the final answer on its own, along the path straight from its output to the logits, ignoring everything it changes further downstream. A whole-head effect adds the downstream changes back in.
# > **How I use it here:** for each head I swap its last-position output for its corrupted value on the direct path only, and keep every later layer as it was in the clean run.
# > **Why it matters:** a head can matter strongly for the answer and still look small under the whole-head measure, if other heads respond to it and cancel its effect. The two measures together show whether that is happening.
#
# **Two ways to count a head.** Patching a head's whole output counts everything the head does, including what happens downstream when its output changes. The paper's first figure counts only the head's *direct* push on the answer: the output is swapped, but only on the path straight to the logits, and everything downstream stays at its clean value. The two can disagree. In particular, a head that feeds a "negative" head downstream can look weaker or even reversed under the whole-head measure. I added the direct measure after I saw the whole-head result, so it is exploratory, not a prediction. It is drawn from a separate file (`direct_effect_set0.npz`).
#
# **What this cell does:** draws the same 12 by 12 grid for the direct effect.

# %% tags=["analyse"]
top_d = R["rank_direct"][0]
rd = {hl(*k): rank_direct[k] for k in S.NAME_MOVERS}
fig = plot_head_heatmap(R["direct"], title=f"Direct effect only: the name movers rank {rd['9.9']}, {rd['9.6']} and {rd['10.0']}; 10.7 pushes the other way")
top3d = ", ".join(f"{hl(l, h)} {e:+.2f}" for l, h, e in R["rank_direct"][:3])
save_fig(fig, "ch3d_direct_effect", f"Heatmap of the direct effect of each head on the logit difference, 12 layers by 12 heads, 500 prompts. Each cell is the share "
         f"of the clean-to-corrupted gap lost when only that head's push on the final answer is swapped for its corrupted value. The largest are {top3d}. "
         "The top 8 are labelled and the paper's name movers have a thick outline.", NB)
plt.show()

# %% [markdown]
# *Reading it.* This is the view that matches the paper's Figure 3a. Compare it with the whole-head grid above. Where the two differ, the difference is what happens downstream of the head. Section 13 gives the ranks of the name movers under each.

# %% [markdown]
# <a id="concept-bootstrap-interval"></a>
#
# #### Concept: bootstrap interval
#
# > **What it is:** a range for a number made by redoing the calculation many times on prompts drawn again, with replacement, from the same set. The middle 95% of those results is the 95% interval. It says how much the number moves with the choice of prompts.
# > **How I use it here:** each head's effect is an average over 500 prompts, and I resample the prompts 10,000 times to get an interval around it.
# > **Why it matters:** with 144 heads, some will look big by luck. An interval that includes zero says "not distinguishable from nothing".
#
# **What this cell does:** draws my top 10 heads with their intervals, beside a table of the paper's heads with my rank for each. This is the head-by-head comparison with the paper.

# %% tags=["analyse"]
paper_order = [hh for c in ("name mover", "negative name mover", "backup name mover", "S-inhibition", "induction", "duplicate token", "previous token")
               for hh in S.PAPER_CLASSES[c]]
my_rank = {(l, h): i + 1 for i, (l, h, _) in enumerate(R["rank"])}
CLASS_MARK = {"name mover": "o", "negative name mover": "v", "backup name mover": "^", "S-inhibition": "s", "induction": "D",
              "duplicate token": "P", "previous token": "X"}


def plot_top10_vs_paper(rank, eff, lo, hi):
    """Left: my top 10 heads with intervals, marked by the paper's class (or 'not in the paper's circuit'). Right: the paper's heads with my rank."""
    fig, (a, b) = new_fig("full", ncols=2, width_ratios=[1.15, 1])
    top = rank[:10][::-1]
    for i, (l, h, e) in enumerate(top):
        cls = S.PAPER_HEADS.get((l, h))
        a.errorbar(e, i, xerr=[[e - lo[l, h]], [hi[l, h] - e]], fmt=CLASS_MARK.get(cls, "o"), color=INK if cls else MUTED,
                   mfc="white" if cls is None else INK, capsize=3, ms=6)
        a.annotate(f"{e:+.2f}", (hi[l, h], i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
    a.set_yticks(range(len(top)), [f"{hl(l, h)}  {S.PAPER_HEADS.get((l, h), 'not in the paper')}" for l, h, _ in top], fontsize=7)
    a.axvline(0, color="black", lw=0.8)
    a.set_xlabel("share of the gap lost (95% interval)")
    a.set_title("My top 10", loc="left")
    b.set_axis_off()
    b.set_xlim(0, 1)
    b.set_ylim(len(paper_order) + 1, -2.6)
    b.text(0, -1.7, "Paper's heads: my rank of 144", fontsize=8, fontweight="bold")
    b.text(0.69, -0.7, "whole head", fontsize=6.5, ha="center", color=MUTED)
    b.text(0.9, -0.7, "direct only", fontsize=6.5, ha="center", color=MUTED)
    for i, hh in enumerate(paper_order):
        b.text(0.0, i + 0.3, f"{hl(*hh)}", fontsize=6.5, va="center")
        b.text(0.14, i + 0.3, S.PAPER_HEADS[hh], fontsize=6.5, va="center", color=MUTED)
        for x, rk in ((0.69, my_rank[hh]), (0.9, rank_direct[hh])):
            b.add_patch(plt.Rectangle((x - 0.095, i - 0.02), 0.19, 0.64, fc=ACCENT if rk <= 10 else "none", ec="#BDBDBD", lw=0.6))
            b.text(x, i + 0.3, f"#{rk}", fontsize=6.5, va="center", ha="center", fontweight="bold", color="white" if rk <= 10 else INK)
    in_circuit = sum(1 for l, h, _ in rank[:10] if (l, h) in S.PAPER_HEADS)
    fig.suptitle(f"{in_circuit} of my top 10 heads are in the paper's 26-head circuit", x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


fig = plot_top10_vs_paper(R["rank"], R["eff"], R["lo"], R["hi"])
save_fig(fig, "ch5_top10_vs_paper", "Two panels. Left: my top 10 heads by effect with 95% intervals, each named with the paper's class or 'not in the "
         "paper'. Right: a list of the paper's 26 circuit heads grouped by class, each with my rank out of 144 under two measures, whole-head effect "
         "and direct effect only; a rank in the top 10 is shown in a dark box.", NB)
plt.show()

# %% [markdown]
# *Reading it.* On the left are the ten heads I would have picked without the paper, with their intervals. Markers show the paper's class. A hollow grey dot is a head I found that the paper's circuit does not list. On the right, each head the paper lists, with the rank I gave it under the whole-head measure and under the direct-effect measure. A dark box means it is in my top 10 under that measure. Heads in the middle layers (the paper's S-inhibition, induction and duplicate-token heads) rank lower, because the model compensates for losing any one of them. Section 13 compares this with my predictions.
#
# **What this cell does:** checks the result is not a fluke of one prompt set, by comparing each head's effect across the three independent sets of 500 prompts.

# %% tags=["analyse"]
from scipy.stats import spearmanr


def plot_sets(eff_sets):
    """Set 1 and set 2 head effects against set 0, one point per head, the paper's name movers labelled."""
    fig, axes = new_fig("full", ncols=2, sharey=True)
    out = []
    for ax, k in zip(axes, (1, 2)):
        x, y = eff_sets[0].ravel(), eff_sets[k].ravel()
        ax.scatter(x, y, s=10, color=MUTED, alpha=0.7)
        for l, h in S.PAPER_CLASSES["name mover"]:
            ax.scatter(eff_sets[0][l, h], eff_sets[k][l, h], s=40, color=SERIES[1], marker="o", edgecolor="black", zorder=3)
            ax.annotate(hl(l, h), (eff_sets[0][l, h], eff_sets[k][l, h]), xytext=(4, -3), textcoords="offset points", fontsize=7)
        rho = spearmanr(x, y)[0]
        top_overlap = len({(l, h) for l, h, _ in S.rank_heads(eff_sets[0])[:10]} & {(l, h) for l, h, _ in S.rank_heads(eff_sets[k])[:10]})
        out.append((k, rho, top_overlap))
        lim = float(max(np.abs(x).max(), np.abs(y).max())) * 1.05
        ax.plot([-lim, lim], [-lim, lim], color="black", lw=0.8, ls=":", marker="")
        ax.set_xlabel("effect on prompt set 0")
        ax.set_title(f"Set {k}: rank correlation {rho:.2f}, {top_overlap} of 10 top heads shared", loc="left", fontsize=8)
    axes[0].set_ylabel("effect on the other prompt set")
    fig.suptitle("The ranking holds on fresh prompt sets", x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig, out


fig, SET_AGREE = plot_sets(R["eff_sets"])
save_fig(fig, "ch3b_prompt_sets", "Two scatter plots of every head's effect on prompt set 0 against its effect on set 1 (left) and set 2 (right). Points "
         "lie close to the diagonal; the paper's name movers are labelled. The titles give the rank correlation and how many of the top 10 heads "
         "are shared.", NB)
plt.show()
R["set_agree"] = SET_AGREE

# %% [markdown]
# *Reading it.* Each dot is one head. If a head's effect depended on which 500 sentences I drew, the dots would scatter. They hug the diagonal, and the top heads are largely the same in every set. So the ranking is stable across prompts, as far as sets drawn from the same frames and names can show (section 14 says what this does not test).
#
# ### 11.4 Which heads feed the name movers? Path patching
#
# Head patching counts everything a head does. It cannot tell me *how* a head matters. Path patching narrows the question: it changes only what one *sender* head tells one *receiver* head, and leaves everything else as it was.
#
# <a id="concept-path-patching"></a>
#
# #### Concept: path patching
#
# > **What it is:** activation patching along one route. I replace what a sender head writes, but only where the receiver reads it, and hold every other part at its clean value. So the effect I measure is the effect of that one connection.
# > **How I use it here:** the receivers are the name movers 9.9 and 9.6. For each sender head in layers 0 to 8, I add its corrupted-minus-clean output to the clean stream going into layer 9, recompute only the receivers' *query* (what they look for, read at the last word), *key* and *value* (what the earlier tokens offer and carry), and let the rest of the model run clean. I do this for each of the three routes and for all three together.
# > **Why it matters:** it separates "this head matters" from "this head matters *through* that head". It is how the paper traced the circuit backwards, one step at a time.
#
# **What this cell does:** draws the ten sender heads with the biggest effect on the receivers, for each route.

# %% tags=["analyse"]
pp = load("path_patching_set0.npz")
R["path"] = S.normalised_effect(pp["ld"], pp["ld_clean"], pp["ld_corr"])  # [12,12,4]
R["path_receivers"] = [hl(int(pp["receiver_layer"]), int(h)) for h in pp["receiver_heads"]]


def plot_path(eff):
    """Grouped horizontal bars: the ten senders with the largest absolute all-route effect, split by query, key and value route."""
    order = sorted(((l, h) for l in range(int(pp["receiver_layer"])) for h in range(12)), key=lambda k: -abs(eff[k[0], k[1], 3]))[:10][::-1]
    fig, ax = new_fig("full")
    hatches = ["", "//", ".."]
    for j, (route, colour) in enumerate(zip(S.ROUTES[:3], (SERIES[0], SERIES[1], SERIES[2]))):
        ax.barh(np.arange(10) + (j - 1) * 0.27, [eff[l, h, j] for l, h in order], height=0.25, color=colour, hatch=hatches[j], edgecolor="white", label=f"via {route}")
    ax.set_yticks(range(10), [f"{hl(l, h)}  {S.PAPER_HEADS.get((l, h), 'not in the paper')}" for l, h in order], fontsize=7)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("share of the gap lost when only this route is patched")
    ax.legend(loc="lower right", fontsize=7)
    l, h = order[-1]
    takeaway_title(ax, f"The S-inhibition heads lead the query route into {' and '.join(R['path_receivers'])}, but no effect passes {max(abs(eff[:9]).max(), 0.01):.2f} of the gap")
    return fig, order[::-1]


fig, PATH_TOP = plot_path(R["path"])
save_fig(fig, "ch4_path_patching", "Grouped horizontal bars for the ten sender heads, in layers 0 to 8, with the largest effect on the name movers 9.9 and 9.6, "
         "split by route: through the receivers' query, key or value. Each bar is the share of the clean-to-corrupted gap lost when only that "
         "route is patched. Each head is labelled with the paper's class.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Each group of three bars is one sender head, split by the route it uses. A long bar on the query route is a head that tells the name mover *where to look*, which is what the paper says the S-inhibition heads do. A long bar on the key or value route means the name movers read it as information. Section 13 says which of the four S-inhibition heads show up.
#
# **What this cell does:** puts a 95% interval on the biggest senders, because the bars above are small and I want to know whether they are distinguishable from zero.

# %% tags=["analyse"]
plo, phi = S.bootstrap_effect(pp["ld"], pp["ld_clean"], pp["ld_corr"], seed=5)
rows = []
for l, h in PATH_TOP[:6]:
    rows.append({"sender head": hl(l, h), "paper's class": S.PAPER_HEADS.get((l, h), "not in the paper"),
                 **{f"{r}": f"{R['path'][l, h, j]:+.3f} ({plo[l, h, j]:+.3f} to {phi[l, h, j]:+.3f})" for j, r in enumerate(S.ROUTES)}})
R["path_ci"] = rows
display(pd.DataFrame(rows).set_index("sender head"))

# %% [markdown]
# *Reading it.* The effects are tiny, a few percent of the gap. That is expected here: the score barely moves when the name movers are removed (section 11.6), so cutting a head's message to the name movers cannot move it much either. The ordering is still informative, and the S-inhibition heads lead it. A sharper test would measure the name movers' *attention* rather than the final score, as the paper does. I did not save that, and say so in section 14.
#
# ### 11.5 What do the heads attend to?
#
# Attention is where a head looks. Patching says a head matters, and attention shows what it is doing. The paper's account makes concrete predictions: name movers look at the indirect object from the last word, S-inhibition heads look at the second subject mention, duplicate-token heads look from S2 back to S1, and induction heads look from S2 at the token after S1.
#
# **What this cell does:** draws head 9.9's attention on the sentence from the section 7 example, with the arrow from the last word to the indirect object marked.

# %% tags=["analyse"]
def plot_attention_example(pattern: np.ndarray, tokens: list[str], pos: np.ndarray):
    """Left: the attention pattern of 9.9 (rows look at columns). Right: the last row as bars, the IO token highlighted."""
    fig, (a, b) = new_fig("full", ncols=2, width_ratios=[1.1, 1])
    names = [t.replace("Ġ", "").replace("<|endoftext|>", "BOS") for t in tokens]
    a.imshow(pattern, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    a.set_xticks(range(len(names)), names, rotation=70, fontsize=6)
    a.set_yticks(range(len(names)), names, fontsize=6)
    a.set_xlabel("looks at (earlier word)")
    a.set_ylabel("from (word)")
    end, io = len(names) - 1, int(pos[1])
    a.add_patch(plt.Rectangle((io - 0.5, end - 0.5), 1, 1, fill=False, ec=SERIES[1], lw=2.2))
    a.set_title("Head 9.9 on one sentence", loc="left")
    colours = [SERIES[1] if i == io else "#BDBDBD" for i in range(len(names))]
    b.bar(range(len(names)), pattern[end], color=colours, edgecolor="white")
    b.set_xticks(range(len(names)), names, rotation=70, fontsize=6)
    b.set_ylabel("attention from the last word")
    b.annotate(f"indirect object: {pattern[end, io]:.2f}", (io, pattern[end, io]), xytext=(io + 3, pattern[end, io] * 0.8), fontsize=7.5,
               arrowprops=dict(arrowstyle="-|>", color=INK))
    b.set_title("Where the last word looks", loc="left")
    fig.suptitle(f"From the last word, head 9.9 puts {pattern[end, io]:.0%} of its attention on the name it should copy", x=0.01, ha="left",
                 fontweight="bold", fontsize=10)
    return fig


fig = plot_attention_example(ex["pattern"], list(ex["tokens"]), p0["pos"][0])
save_fig(fig, "an2_attention_9_9", f"Two panels for head 9.9 on one sentence. Left: its attention pattern as a heatmap, with the cell from the last word to "
         f"the indirect object outlined. Right: the last row as a bar chart over the tokens, with the indirect object highlighted at "
         f"{ex['pattern'][-1, int(p0['pos'][0, 1])]:.2f}.", NB)
plt.show()

# %% [markdown]
# *Reading it.* In the heatmap each row is a word and shows where it looks; the highlighted cell is the last word looking at the indirect object. The bars on the right are that last row. One sentence is an example, not evidence. The table below checks the same thing over all 500 prompts, for every head, using the saved attention scores.
#
# **What this cell does:** averages the attention for the pairs that define each head class, and lists the top three heads for each, beside the paper's class.

# %% tags=["analyse"]
sc = load("attention_scores_set0.npz")["scores"]  # [12,12,5]
SCORE_NAMES = ["name mover (last word to IO)", "S-inhibition (last word to S2)", "duplicate token (S2 to S1)", "induction (S2 to S1+1)",
               "previous token (S1+1 to S1)"]
rows = []
for j, name in enumerate(SCORE_NAMES):
    order = sorted(((l, h) for l in range(12) for h in range(12)), key=lambda k: -sc[k[0], k[1], j])[:3]
    rows.append({"attention pair": name, "top three heads by mean attention": ", ".join(f"{hl(l, h)} ({sc[l, h, j]:.2f})" for l, h in order),
                 "paper's class for those heads": ", ".join(S.PAPER_HEADS.get(k, "not in the paper") for k in order)})
R["attn_rows"] = rows
display(pd.DataFrame(rows).set_index("attention pair"))

# %% [markdown]
# *Reading it.* This is a check on behaviour, separate from patching. Where the top attention heads match the paper's class, the paper's description of what the head does holds on my prompts. Where they do not, I say so in section 13.
#
# ### 11.6 Knock out the name movers, and watch what takes over
#
# The paper's surprise was that removing the three name movers hardly hurt the model. Other heads took over. I do the same with *mean ablation*.
#
# <a id="concept-mean-ablation"></a>
#
# #### Concept: mean ablation
#
# > **What it is:** switching a head off by replacing its output with its average output over many inputs, instead of zero. The average keeps the head's usual, constant contribution (such as "this head outputs a name-like vector") but removes what varies with the particular names in the sentence.
# > **How I use it here:** for each of the name movers 9.9, 9.6 and 10.0, I replace its output with its average over the corrupted prompts that share the same sentence frame, as the paper does. Setting to zero would push the model into states it never sees and exaggerate the damage.
# > **Why it matters:** it is the fair way to ask "what happens without this part?". It is also how a proposal such as "remove the bad part" would be tested.
#
# <a id="concept-backup-behaviour"></a>
#
# #### Concept: backup behaviour
#
# > **What it is:** when one part of a model is removed, another part that did not normally do that job takes it over. The model repairs itself. The paper calls the heads that do this *backup name movers*.
# > **How I use it here:** I knock out the three name movers and look at every head's *direct effect* (how much that head alone pushes the logit difference). Heads whose direct effect rises are the ones compensating.
# > **Why it matters:** if a model compensates when a part is removed, removing a "bad" part may do much less than expected, and the explanation of the behaviour is incomplete. Every "find it and delete it" safety idea has to face this.
#
# **What this cell does:** draws the logit difference before and after the knock-out, with the same axes on both sides.

# %% tags=["analyse"]
ko = load("knockout_set0.npz")
nm = S.NAME_MOVERS
direct = sum(ko["dla_clean"][l, h] for l, h in nm)  # per prompt
drop = ko["ld_clean"] - ko["ld_ko"]
rng = np.random.default_rng(11)
idx = rng.integers(0, len(drop), size=(10_000, len(drop)))
R["ko"] = {"clean": ko["ld_clean"].mean(), "ko": ko["ld_ko"].mean(), "drop": drop.mean(), "drop_pct": drop.mean() / ko["ld_clean"].mean(),
           "direct": direct.mean(), "ratio": drop.mean() / direct.mean(),
           "drop_ci": bootstrap_ci(drop, seed=3), "ratio_ci": tuple(np.quantile(drop[idx].mean(1) / direct[idx].mean(1), [0.025, 0.975])),
           "pct_ci": tuple(np.quantile(drop[idx].mean(1) / ko["ld_clean"][idx].mean(1), [0.025, 0.975]))}


def plot_ba1(clean, after):
    """Histograms of the logit difference before and after the knock-out, same axes, means marked."""
    bins = np.linspace(min(clean.min(), after.min()) - 0.5, max(clean.max(), after.max()) + 0.5, 35)

    def draw(arr, colour, label):
        def f(ax):
            ax.hist(arr, bins=bins, color=colour, edgecolor="white")
            ax.axvline(arr.mean(), color="black", lw=1.4)
            ax.axvline(0, color="black", lw=0.8, ls=":")
            ax.annotate(f"mean {arr.mean():.2f}", (arr.mean(), 1), xycoords=("data", "axes fraction"), xytext=(4, -10), textcoords="offset points", fontsize=7.5)
            ax.set_xlabel("logit difference (correct minus other name)")
            ax.set_ylim(0, 85)
            if label == "Before":
                ax.set_ylabel("number of prompts")
        return f
    return before_after(draw(clean, SERIES[0], "Before"), draw(after, SERIES[2], "After"), "Before: clean run", "After: name movers mean-ablated",
                        f"Knocking out all three name movers changes the score by {-100 * R['ko']['drop_pct']:+.0f}%, not by their {R['ko']['direct']:.1f}-logit direct push")


from common.plots import before_after
fig = plot_ba1(ko["ld_clean"], ko["ld_ko"])
save_fig(fig, "ba1_knockout", f"Two histograms with the same axes of the logit difference over 500 prompts. Before: the clean run, mean {R['ko']['clean']:.2f}. "
         f"After: the name movers 9.9, 9.6 and 10.0 mean-ablated, mean {R['ko']['ko']:.2f}, a change of {-100 * R['ko']['drop_pct']:+.0f}% of the clean value.", NB)
plt.show()

# %% [markdown]
# *Reading it.* The two histograms share their axes, so they can be compared directly. They look almost the same. Without its three main name movers the model gets the answer right as often as before, and the mean score is slightly higher, not lower. (The paper saw a 5% drop with its prompts.) Other heads have taken over, and the next two views show which.
#
# **What this cell does:** compares the actual drop with what the name movers' own direct pushes would predict, with intervals, and the same knock-out on random heads from the same layers.

# %% tags=["analyse"]
rand = load("knockout_set0.npz")["ld_random_ko"]  # [20, B]
R["rand_drop_pct"] = (ko["ld_clean"].mean() - rand.mean(1)) / ko["ld_clean"].mean()


def plot_expected_vs_actual():
    """Bars: clean mean, mean if only the direct effects were removed, the actual knock-out, and random-head knock-outs (median, range)."""
    fig, ax = new_fig("full")
    c, k = R["ko"]["clean"], R["ko"]["ko"]
    vals = [c, c - R["ko"]["direct"], k, float(np.median(rand.mean(1)))]
    labels = ["clean run", "if the name movers' direct\neffects were simply removed", "actual: name movers\nmean-ablated", "control: 3 random heads\nfrom the same layers (median of 20)"]
    cols = [SERIES[0], "#BDBDBD", SERIES[2], SERIES[3]]
    bars = ax.bar(range(4), vals, color=cols, edgecolor=["white", INK, "white", "white"], hatch=["", "//", "", ".."], width=0.6)
    lo, hi = rand.mean(1).min(), rand.mean(1).max()
    for i, (b, v) in enumerate(zip(bars, vals)):
        top = hi if i == 3 else v
        ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, top if v >= 0 else v), xytext=(0, 4 if v >= 0 else -11), textcoords="offset points",
                    ha="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.plot([3, 3], [lo, hi], color="black", lw=1.5, marker="_", ms=10)
    ax.set_xticks(range(4), labels, fontsize=7)
    ax.set_ylabel("mean logit difference")
    ax.axhline(0, color="black", lw=0.8)
    takeaway_title(ax, f"Without the name movers the score is {k:.1f} (clean {c:.1f}); removing their direct push alone would give {c - R['ko']['direct']:.1f}")
    return fig


fig = plot_expected_vs_actual()
save_fig(fig, "ba1b_expected_vs_actual", f"Bar chart of mean logit difference. Clean run {R['ko']['clean']:.2f}. If only the name movers' direct effects "
         f"were removed: {R['ko']['clean'] - R['ko']['direct']:.2f}. Actual knock-out: {R['ko']['ko']:.2f}. Control, three random heads from the "
         f"same layers knocked out, median of 20 draws {np.median(rand.mean(1)):.2f}, with the range of the 20 as a line.", NB)
plt.show()

# %% [markdown]
# *Reading it.* The hatched grey bar is what I would expect if the name movers' direct pushes were the whole story and nothing else changed. The green bar is what actually happened, which is much higher. The difference is what the other heads made up. The last bar is the control: in the median draw, knocking out three random heads from the same layers changes the score very little. The line shows the range over 20 draws. The draws that go high are ones that happened to pick head 10.7, which pushes against the answer, so removing it raises the score. That is a real effect of removing that head, not noise, and the next view shows it (section 12 lists which draws).
#
# **What this cell does:** finds which heads' direct effects rose after the knock-out, and draws one such head's attention before and after, on the same axes.

# %% tags=["analyse"]
rise = ko["dla_ko"].mean(-1) - ko["dla_clean"].mean(-1)  # [12,12]; NaN for layers below 9, which the knock-out does not touch
cand = sorted(((l, h, rise[l, h]) for l in range(9, 12) for h in range(12) if (l, h) not in nm), key=lambda r: -r[2])
R["rise_top5"] = cand[:5]
R["backup_in_top5"] = [hl(l, h) for l, h, _ in cand[:5] if S.PAPER_HEADS.get((l, h)) == "backup name mover"]
clean_dla = ko["dla_clean"].mean(-1)
BU = next((l, h) for l, h, r in cand if clean_dla[l, h] >= 0)  # biggest riser among heads that already pushed the right way (a backup, not a weaker negative head)
pos0 = load("prompts_set0.npz")["pos"]


def plot_ba2(head):
    """Attention from the last word to IO, S1, S2 and other tokens for one head, before and after the knock-out. Same axes."""
    l, h = head
    groups = {"IO": [1], "S1": [2], "S2": [5], "other": None}
    ar = np.arange(len(pos0))

    def stats(att):  # att [B, T] from END row
        vals = {"IO": att[ar, pos0[:, 1]], "S1": att[ar, pos0[:, 2]], "S2": att[ar, pos0[:, 5]]}
        vals["other"] = 1 - sum(vals.values())
        return {k: v.mean() for k, v in vals.items()}
    before = stats(ko["attn_clean"][l - 9, :, h])
    after = stats(ko["attn_ko"][l - 9, :, h])

    def draw(vals):
        def f(ax):
            ax.bar(range(4), list(vals.values()), color=[SERIES[1], SERIES[0], SERIES[2], "#BDBDBD"], edgecolor="white")
            for i, v in enumerate(vals.values()):
                ax.annotate(f"{v:.2f}", (i, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
            ax.set_xticks(range(4), list(vals.keys()))
            ax.set_ylim(0, 1)
            ax.set_xlabel("where the last word looks")
        return f
    fig = before_after(draw(before), draw(after), f"Before: head {hl(l, h)}, clean run", f"After: name movers ablated",
                       f"Head {hl(l, h)} attends to the indirect object {before['IO']:.2f} before and {after['IO']:.2f} after the knock-out")
    fig.axes[0].set_ylabel("mean attention probability")
    return fig, before, after


fig, ATT_BEFORE, ATT_AFTER = plot_ba2(BU)
save_fig(fig, "ba2_backup_attention", f"Two bar charts with the same axes for head {hl(*BU)}, the head outside the name movers, among those that already pushed towards the correct name, whose direct effect rose "
         f"most after the knock-out. Mean attention from the last word to the indirect object, S1, S2 and other tokens, over 500 prompts. "
         f"Attention to the indirect object is {ATT_BEFORE['IO']:.2f} before and {ATT_AFTER['IO']:.2f} after.", NB)
plt.show()

# %% [markdown]
# *Reading it.* The data picks this head: it is the head, among those that already pushed towards the correct name, whose own push rose most once the name movers were removed. The head with the biggest rise overall is 10.7, a negative name mover, but its rise means it stopped pushing against the answer, which is a different thing (section 13). The left panel shows where its last word looks in the normal model, the right panel where it looks once the name movers are gone. A rise in the share on the indirect object is the head taking over the name movers' job. The table in section 13 lists the five heads whose direct effect rose most, and which of them the paper calls backup name movers.
#
# **What this cell does:** lists the five heads whose own push on the answer rose most after the knock-out, with the paper's class for each.

# %% tags=["analyse"]
display(pd.DataFrame([{"head": hl(l, h), "direct push before": float(clean_dla[l, h]), "direct push after": float(np.nanmean(ko["dla_ko"][l, h])), "rise": float(r),
                       "paper's class": S.PAPER_HEADS.get((l, h), "not in the paper")} for l, h, r in R["rise_top5"]]).set_index("head").round(2))

# %% [markdown]
# *Reading it.* "Direct push" is the head's own contribution to the score in logits. A positive rise means it pushes the answer up more than before. Most of the heads near the top are the paper's backup name movers, which is the paper's finding. The head with the biggest rise is a negative name mover: before, it pushed the answer down, and after the knock-out it pushes down much less. Both effects keep the score level.
#
# ### 11.7 The same heads in the other direction
#
# Patching can go either way. Noising (clean run, paste in a corrupted head) asks "is this head *needed*?". Denoising (corrupted run, paste in a clean head) asks "is this head *enough* on its own?". They need not agree: a head that is needed but not enough would be a bottleneck, and one that is enough but not needed has a backup.
#
# **What this cell does:** plots each head's denoising effect against its noising effect.

# %% tags=["analyse"]
def plot_directions(noise: np.ndarray, denoise: np.ndarray):
    """Scatter of denoising against noising effect, one point per head; top heads and the paper's name movers labelled."""
    fig, ax = new_fig("full")
    ax.scatter(noise.ravel(), denoise.ravel(), s=12, color=MUTED, alpha=0.7, label="other heads")
    for l, h in S.PAPER_CLASSES["name mover"]:
        ax.scatter(noise[l, h], denoise[l, h], s=45, color=SERIES[1], marker="o", edgecolor="black", zorder=3)
        ax.annotate(hl(l, h), (noise[l, h], denoise[l, h]), xytext=(5, 3), textcoords="offset points", fontsize=7.5)
    for l, h, _ in S.rank_heads(noise)[:6]:
        if (l, h) not in S.PAPER_CLASSES["name mover"]:
            ax.annotate(hl(l, h), (noise[l, h], denoise[l, h]), xytext=(5, 3), textcoords="offset points", fontsize=7)
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("noising: share of the gap lost (is the head needed?)")
    ax.set_ylabel("denoising: share restored (is it enough?)")
    rho = spearmanr(noise.ravel(), denoise.ravel())[0]
    takeaway_title(ax, f"Needed and enough are different questions: rank correlation between the two is {rho:.2f}")
    return fig, rho


fig, R["rho_dir"] = plot_directions(R["eff"], R["eff_dn"])
save_fig(fig, "ch3c_directions", "Scatter plot with one point per head: its denoising effect (vertical) against its noising effect (horizontal). The paper's "
         "name movers are circled in orange and labelled, with the next strongest heads. Most heads sit near the origin.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Heads far to the right are needed. Heads high up are sufficient. A head in the top right is both. A head far right and low is needed but not sufficient on its own, usually because it depends on other heads' work. The two views mostly agree on the strongest heads, which is why I trust the ranking; where they differ, that difference is itself a finding about how the circuit is built.

# %% [markdown]
# ## 12. Trying to break it
#
# The controls from section 5, one by one.
#
# **What this cell does:** reports the clean-into-clean check, then compares the real head effects, in logits, with the effects on the shuffled-name set, where no answer is correct.

# %% tags=["analyse"]
c2c = np.nanmax(np.abs(d0["ld_clean_into_clean"] - d0["ld_clean"][None, None]))
sb = load("shuffled_baseline_set0.npz")["ld_clean_shuffled"]
real_logits = d0["ld_clean"].mean() - d0["ld_real"].mean(-1)              # drop in the real logit difference, per head
shuf_logits = sb.mean() - d0["ld_shuffled"].mean(-1)                       # same patch, read with other prompts' name pairs
R["ctrl"] = {"c2c": float(c2c), "real_max": float(np.nanmax(np.abs(real_logits))), "shuf_max": float(np.nanmax(np.abs(shuf_logits)))}
R["ctrl"]["ratio"] = R["ctrl"]["shuf_max"] / R["ctrl"]["real_max"]
picks = S.random_head_picks(20)
RAND_HIT = sum((10, 7) in p for p in picks)
rand_ld_mean = np.load(DATA / "knockout_set0.npz")["ld_random_ko"].mean(1)
hit_up = all(rand_ld_mean[i] > ko["ld_clean"].mean() for i, p in enumerate(picks) if (10, 7) in p)
print(f"clean patched into clean (layers 9 and 10, 24 heads): largest change in any prompt's logit difference = {c2c:.1e}")
print(f"largest head effect in logits: real task {R['ctrl']['real_max']:.2f}, shuffled-name set {R['ctrl']['shuf_max']:.2f} (ratio {R['ctrl']['ratio']:.2f})")
print(f"random draws that picked head 10.7 (a negative name mover): {RAND_HIT} of 20, and every one raised the mean score: {hit_up}")
print(f"random-head knock-out: median drop {100 * np.median(R['rand_drop_pct']):.1f}% of the clean value (range {100 * R['rand_drop_pct'].min():.1f}% to {100 * R['rand_drop_pct'].max():.1f}%)")


def plot_shuffled(real, shuf):
    """The 15 largest head effects in logits on the real task, beside the same heads on the shuffled-name set."""
    order = np.argsort(-np.abs(real.ravel()))[:15][::-1]
    fig, ax = new_fig("full")
    labels = [hl(*divmod(int(i), 12)) for i in order]
    ax.barh(np.arange(15) + 0.2, real.ravel()[order], height=0.38, color=SERIES[0], label="real task", edgecolor="white")
    ax.barh(np.arange(15) - 0.2, shuf.ravel()[order], height=0.38, color=SERIES[3], hatch="//", label="shuffled names (no correct answer)", edgecolor="white")
    ax.set_yticks(range(15), labels, fontsize=7)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("change in logit difference when the head's output is replaced (logits)")
    ax.set_ylabel("head")
    ax.legend(loc="lower right", fontsize=7)
    takeaway_title(ax, f"With no correct answer, the same patches move the score only {R['ctrl']['ratio']:.0%} as far as\non the real task")
    return fig


fig = plot_shuffled(real_logits, shuf_logits)
save_fig(fig, "ch6_shuffled_control", f"Horizontal bars for the 15 heads with the largest effect on the real task, each with two bars: the change in logit "
         f"difference on the real task (blue) and on the shuffled-name set (hatched pink). The largest shuffled effect is {R['ctrl']['ratio']:.0%} of the "
         "largest real one.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Three controls, three passes or fails, stated in section 13. The clean-into-clean check should be zero to rounding. The shuffled-name bars show what a head's patch does to the logits when there is no task to do, so any real effect has to stand clear of them. And the random-head knock-out from section 11.6 shows that removing any three heads does not give the same cost as removing the name movers.
#
# ## 13. What I found
#
# **What this cell does:** scores each prediction from section 5 against the saved numbers, and prints each one with its number. Every finding below is generated from these tables.

# %% tags=["analyse"]
top = lambda n: [(l, h) for l, h, _ in R["rank"][:n]]
nm_ranks = {hl(*k): my_rank[k] for k in nm}
sinh = S.PAPER_CLASSES["S-inhibition"]
sinh_top20 = [hl(*k) for k in sinh if my_rank[k] <= 20]
mid_outside = [hl(l, h) for l, h in top(10) if l in (7, 8) and (l, h) not in S.PAPER_HEADS]
in_circ10 = sum(1 for k in top(10) if k in S.PAPER_HEADS)
path_rank = sorted(((l, h) for l in range(9) for h in range(12)), key=lambda k: -abs(R["path"][k[0], k[1], 0]))
sinh_path_top10 = [hl(*k) for k in sinh if k in path_rank[:10]]
sinh_path_all = [hl(*k) for k in sinh if k in sorted(((l, h) for l in range(9) for h in range(12)), key=lambda k: -abs(R["path"][k[0], k[1], 3]))[:10]]
rec = R["resid"]
end_best_layer = int(np.argmax(rec[:, 6]))
early_s2 = float(rec[:8, 5].max()); early_end = float(rec[:8, 6].max())
late_end = float(rec[9:, 6].max()); late_other = float(rec[9:, :6].max())
P = [
    ("1", "Name movers 9.9, 9.6, 10.0 all in the top 10", all(my_rank[k] <= 10 for k in nm), f"ranks {nm_ranks}"),
    ("2", "At least 2 S-inhibition heads in the top 20, and no outside layer 7 or 8 head in the top 10", len(sinh_top20) >= 2 and not mid_outside,
     f"S-inhibition in top 20: {sinh_top20 or 'none'}; layer 7 or 8 heads outside the paper in the top 10: {mid_outside or 'none'}"),
    ("3", "At least 6 of my top 10 are in the paper's 26 heads", in_circ10 >= 6, f"{in_circ10} of 10"),
    ("4", "Knock-out costs under half the direct effects and under 25% of the clean value", R["ko"]["ratio"] < 0.5 and R["ko"]["drop_pct"] < 0.25,
     f"drop {R['ko']['drop']:.2f} logits ({100 * R['ko']['drop_pct']:.0f}% of clean, 95% interval {100 * R['ko']['pct_ci'][0]:.0f}% to {100 * R['ko']['pct_ci'][1]:.0f}%); "
     f"{R['ko']['ratio']:.2f} of the {R['ko']['direct']:.2f} direct effect (95% interval {R['ko']['ratio_ci'][0]:.2f} to {R['ko']['ratio_ci'][1]:.2f})"),
    ("5", "At least 2 paper backup name movers in the 5 heads whose direct effect rises most", len(R["backup_in_top5"]) >= 2,
     f"top 5 risers: {', '.join(f'{hl(l, h)} ({r:+.2f})' for l, h, r in R['rise_top5'])}; paper backups among them: {R['backup_in_top5'] or 'none'}"),
    ("6", "At least 2 S-inhibition heads among the top 10 senders into the name movers' queries", len(sinh_path_top10) >= 2,
     f"query route: {sinh_path_top10 or 'none'}; all routes: {sinh_path_all or 'none'}"),
    ("7", "Recovery at END is largest in layers 9 and later; at S2 it beats END before layer 8", late_end > late_other and early_s2 > early_end,
     f"layers 9 to 11: END {late_end:.2f} vs other positions {late_other:.2f}; layers 0 to 7: S2 {early_s2:.2f} vs END {early_end:.2f}"),
]
R["predictions"] = P
display(pd.DataFrame([{"#": n, "prediction": t, "held": "yes" if ok else "no", "number": s} for n, t, ok, s in P]).set_index("#"))
CT = R["ctrl"]
controls = [("Clean into clean changes nothing", CT["c2c"] < 1e-4, f"largest change {CT['c2c']:.1e}"),
            ("Shuffled names: largest effect under half the real largest", CT["ratio"] < 0.5, f"{CT['shuf_max']:.2f} vs {CT['real_max']:.2f} logits ({CT['ratio']:.0%})"),
            ("Random same-layer knock-out costs under 10% in the median draw", float(np.median(R["rand_drop_pct"])) < 0.10,
             f"median {100 * np.median(R['rand_drop_pct']):.1f}%, range {100 * R['rand_drop_pct'].min():.1f}% to {100 * R['rand_drop_pct'].max():.1f}%"),
            ("Plumbing test: planted effect found first, not found when off, nothing ranked on the null", all(PLUMBING[k] for k in ("on_ranks_planted_first", "off_planted_not_ranked", "null_ranks_nothing")), "section 8")]
R["controls"] = controls
display(pd.DataFrame([{"control": t, "passed": "yes" if ok else "no", "number": s} for t, ok, s in controls]).set_index("control"))

# %% tags=["analyse"]
TOP10 = ROOT / "figures/06/ch5_top10_vs_paper.png"
if TOP10.exists():
    display(Image(filename=str(TOP10), width=900))  # drawn first in section 11.3

# %% [markdown]
# *Reading it.* This is the figure from section 11.3 that predictions 1 to 3 are scored on. On the left are my top 10 heads. On the right is my rank for each head the paper lists.
#
# Next, the findings. The cell below writes them from the saved numbers, so each one carries its number and points to the section that shows it.

# %% tags=["analyse"]
held_n = sum(1 for _, _, ok, _ in R["predictions"] if ok)
nm_eff = {hl(*k): R["eff"][k] for k in nm}
nm_dir = {hl(*k): R["direct"][k] for k in nm}
nm_rank_dir = {hl(*k): rank_direct[k] for k in nm}
t1 = R["rank"][0]
sa = R["set_agree"]
pl, ph = PATH_TOP[0]
pc = (hl(pl, ph), R["path"][pl, ph, 3], plo[pl, ph, 3], phi[pl, ph, 3])
F = [
    f"**Whole-head patching puts the paper's circuit at the top.** {in_circ10} of my 10 strongest heads are in the paper's 26-head circuit, and I did not tell the search where to look: "
    f"{', '.join(f'{hl(l, h)} ({e:+.2f})' for l, h, e in R['rank'][:10])} (section 11.3).",
    f"**The name movers are not at the top under that measure.** Their ranks of 144 are {', '.join(f'{k}: {v}' for k, v in nm_ranks.items())}, with effects "
    f"{', '.join(f'{k} {v:+.2f}' for k, v in nm_eff.items())}. The strongest head is {hl(t1[0], t1[1])} ({t1[2]:+.2f}), a negative name mover: patching it raises the score. "
    f"Counting only each head's direct push on the answer, as the paper does, the name movers' ranks are {', '.join(f'{k}: {v}' for k, v in nm_rank_dir.items())} (exploratory measure, section 11.3). "
    f"Patching in the other direction (denoising) puts 9.9 first, at {R['eff_dn'][9, 9]:+.2f} (section 11.7).",
    f"**The S-inhibition heads show up high.** 7.3, 7.9, 8.6 and 8.10 rank {', '.join(str(my_rank[k]) for k in sinh)} of 144 (section 11.3).",
    f"**Removing the three name movers does not lower the score.** The mean logit difference goes from {R['ko']['clean']:.2f} to {R['ko']['ko']:.2f} "
    f"({-100 * R['ko']['drop_pct']:+.0f}% of the clean value, 95% interval {-100 * R['ko']['pct_ci'][1]:+.0f}% to {-100 * R['ko']['pct_ci'][0]:+.0f}%), although their own direct push adds up to "
    f"{R['ko']['direct']:.1f} logits (section 11.6). The paper saw a 5% drop with its prompts; I see no drop.",
    f"**Backups take over, and a negative head eases off.** The heads whose direct push rises most are "
    f"{', '.join(f'{hl(l, h)} ({r:+.2f}, {S.PAPER_HEADS.get((l, h), 'not in the paper')})' for l, h, r in R['rise_top5'])}. {len(R['backup_in_top5'])} of the 5 are the paper's backup name movers "
    f"(section 11.6).",
    f"**Path patching: the S-inhibition heads are the top senders into the name movers' queries, but the effects are small.** The biggest sender is {pc[0]}, with an effect of {pc[1]:+.3f} of the gap "
    f"(95% interval {pc[2]:+.3f} to {pc[3]:+.3f}, all routes). Because the score barely depends on the name movers, cutting their inputs cannot move it much either (section 11.4).",
    f"**The residual-stream prediction was wrong.** Pasting the clean stream at a single name position steers the answer to that name instead of restoring it. The informative column is the last word, "
    f"which only matters from layer {int(np.argmax(R['resid'][:, 6] > 0.5))} (section 11.2).",
    f"**The ranking holds on fresh prompt sets.** Rank correlation with set 0 is {sa[0][1]:.2f} (set 1) and {sa[1][1]:.2f} (set 2); {sa[0][2]} and {sa[1][2]} of the top 10 heads are shared "
    f"(section 11.3).",
    f"**Controls.** Clean into clean: {'exactly zero change' if CT['c2c'] == 0 else format(CT['c2c'], '.0e') + ' largest change'}. Shuffled names: largest effect {CT['ratio']:.0%} of the real largest. Random-head knock-out: the median draw costs {100 * np.median(R['rand_drop_pct']):.1f}% of the clean score, "
    f"and the draws range from a {-100 * R['rand_drop_pct'].min():.0f}% rise to a {100 * R['rand_drop_pct'].max():.0f}% fall; the {RAND_HIT} draws that picked head 10.7 are the big rises. Plumbing test passed (section 12).",
    f"**Predictions: {held_n} of 7 held.** " + "; ".join(f"{n}: {'held' if ok else 'did not hold'}" for n, _, ok, _ in R["predictions"]) + ". Prediction 1 failed because the whole-head measure also counts the downstream response, which cancels most of the name movers' effect (findings 2 and 4). Prediction 7 failed because of how single-name pastes behave in a corrupted prompt (finding 7).",
]
display(Markdown("\n".join(f"{i + 1}. {t}" for i, t in enumerate(F))))

# %% tags=["analyse"]
# The short version in section 1 quotes these numbers. This fails if the saved results ever stop matching the text.
assert in_circ10 == 10 and [nm_ranks[k] for k in ("9.9", "9.6", "10.0")] == [16, 8, 13]
assert [nm_rank_dir[k] for k in ("9.9", "9.6", "10.0")] == [1, 3, 5]
assert (round(R["ko"]["clean"], 2), round(R["ko"]["ko"], 2)) == (3.40, 3.50) and held_n == 5
assert (round(sa[0][1], 2), round(sa[1][1], 2)) == (0.96, 0.97)
print("the numbers quoted in section 1 match the results")

# %% tags=["analyse"]
display(Image(filename=str(KEY), width=900))  # the key figure from section 11.3, shown again beside the findings

# %% [markdown]
# *Reading it.* This is the head-patching heatmap from section 11.3. Purple means patching the head lowers the score, so the head helps the answer. Orange means patching it raises the score, so the head works against the answer. The thick outlines are the paper's three name movers.
#
# ## 14. What this does not show
#
# - **One small model, one task.** GPT-2 small has 124 million parameters, and IOI is a hand-picked task chosen because it is clean. Circuits in large models are messier, and I have not tested one.
# - **My prompts, not the paper's.** The 15 frames, the 100 names and the corrupted set are mine. The clean logit difference (3.4) is close to the paper's (about 3.6) but not the same number, and the exact head ranks depend on the prompts.
# - **The three prompt sets share frames and names.** They show the ranking does not hang on 500 particular sentences. They do not show it holds on a different family of sentence shapes. That is the next experiment.
# - **Heads one at a time hide redundancy.** When several heads do the same job, patching one barely moves the score, so a head can matter and still rank low. The knock-out and the backup heads are the evidence that this happens here.
# - **Two measures, chosen at different times.** The whole-head ranking was the preregistered primary measure. The direct-effect ranking, which matches the paper's, was added after I saw the whole-head result. Treat it as exploratory.
# - **The paper's head classes are taken from its Figure 2.** I did not re-derive them. My attention table checks the class behaviours on my prompts; it does not rediscover the classes.
# - **Path patching is narrow.** The receivers are the two layer-9 name movers (10.0 is left out), the senders are heads in layers 0 to 8, MLP layers are held at their clean values, and it uses 250 prompts.
# - **Path patching is scored on the final answer only.** Because the answer barely depends on the name movers, the effects are tiny. The paper's sharper test, how the name movers' attention changes, was not saved.
# - **The backup head in section 11.6 is chosen by a rule** (the biggest rise among heads that already pushed towards the correct name), not from the paper's list, and it happens to be one the paper calls a backup.
# - **The mean-ablation reference is drawn from the same prompt set as the test.** The paper does the same, but it means the reference is not held out.
# - **TransformerLens 4.4.1 differs from the version the paper's tooling used.** I use its compatibility mode and checked that the clean logit difference is sensible, but I did not compare numerically against the older `HookedTransformer`.
# - **The plumbing test has a limit.** Layers 9 to 11 contain the real name movers, so with the plant off the test cannot ask for "nothing found". It asks that the planted head is not found, and that nothing is found when the source run is the clean run.
# - **Intervals are over prompts only.** The model is deterministic, so there is no run-to-run noise to measure.
# - **Two bugs were found and fixed in the attention-score table.** `.mean(1)` should have been `.mean(0)` in `attention_scores` (studies/ioi06.py), and the `extras()` call lacked `want_pattern=True`. The table was recomputed from the cached run, and the wrong version was never used here.
# - **A circuit is not the whole story.** Finding which heads matter for a task is not the same as understanding what the model computes, and it does not say why the model has this mechanism.
#
# ## 15. What I would do next, and how to re-run
#
# **Next.** Repeat head patching on a second template family (different sentence shapes, not just different names) and report the overlap of the top heads with this one. Run the same patching on a bigger model and see how much of the sparsity survives. Replace single-head patching with patching of the paper's whole classes at once, so redundancy stops hiding the middle layers.
#
# **Re-run from the saved results (no keys, no model, a few minutes on a laptop):** `make nb N=06`. The commands, cost and data flow are in the appendix.

# %% [markdown]
# ## 16. What this means for AI safety
#
# **What the result tells us.** In GPT-2 small, patching one head at a time, with no hint of where to look, put 10 of the paper's circuit heads in my top 10 of 144. So a behaviour in a real model can be traced to a small set of parts. But removing the three name movers, the heads the paper's story rests on, left the score unchanged: backup heads took over and a head that pushed against the answer eased off. This is one 124-million-parameter model, one hand-picked task and my own prompts. Circuits in large models are messier, and I have not tested whether behaviours such as refusing or deceiving have circuits like this.
#
# **What it lets us do.** Patching checks that a direction is causal: if a probe (notebook 05) or a steering vector (08) is real, patching it should move the behaviour. It tests a "remove the bad part" proposal: remove the part, then recompute what the other parts do, as I did for the backups. It is a template for testing a monitor's explanation: change what the monitor says it relied on and see whether its verdict moves. It is the causal test my concept atlas needs.
#
# **Open questions.**
#
# 1. **Can circuit finding be automated and trusted?** Conmy et al. ([2023](https://arxiv.org/abs/2304.14997)) propose an automated method. Next: run it on these prompts and compare its heads with the paper's 26.
# 2. **Do circuits found on one prompt set hold on another?**  Next: repeat on a second family of sentence shapes and report the overlap.
# 3. **How do backups affect "remove the bad part"?** Arditi et al. ([2024](https://arxiv.org/abs/2406.11717)) report that refusal is mediated by a single direction. Next: remove such a direction and check whether other components compensate.
# 4. **Do sparse autoencoder features give cleaner circuits than heads?** Such autoencoders split activations into sparse features. Gemma Scope ([Lieberum et al. 2024](https://arxiv.org/abs/2408.05147)) released them for Gemma 2 but does not answer this. Next: patch features, not heads, on the same task.
#
# **A small visual.** The map shows where this notebook sits, and where its result helps most.

# %% tags=["analyse"]
def safety_map(here: int, helps: int):
    """The fixed map of safety approaches used in every notebook. `here` is this notebook's approach, `helps` the one its result helps most."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    names = ["Understand the\nmodel's internals", "Measure its\nbehaviour", "Shape it in\ntraining", "Oversee and control\nit at run time"]
    fig, ax = new_fig("full")
    ax.set_axis_off()
    ax.set_xlim(-1, 101)
    ax.set_ylim(0, 34)
    w, gap = 17, 3.75
    xs = [10.4 + i * (w + gap) for i in range(4)]
    for i, (x, n) in enumerate(zip(xs, names)):
        ax.add_patch(FancyBboxPatch((x, 14), w, 12, boxstyle="round,pad=0.3,rounding_size=1.5", fc=ACCENT if i == here else "#F1EFE8", ec="#8A857B", lw=1.2))
        ax.text(x + w / 2, 20, n, ha="center", va="center", fontsize=7.5, color="white" if i == here else INK, linespacing=1.3)
    ax.text(xs[here] + w / 2, 29.5, "this notebook", ha="center", fontsize=8, fontweight="bold", color=ACCENT)
    ax.add_patch(FancyArrowPatch((xs[here] + w / 2, 13), (xs[helps] + w / 2, 13), connectionstyle="arc3,rad=0.3", arrowstyle="-|>", mutation_scale=14, color=SERIES[1], lw=2))
    ax.text((xs[here] + xs[helps]) / 2 + w / 2, 2.5, "its result helps most here", ha="center", fontsize=7.5, color=SERIES[1], fontweight="bold")
    ax.set_title("Where this notebook sits among the ways of making AI safer", loc="left")
    return fig


fig = safety_map(here=0, helps=3)
save_fig(fig, "sm_safety_map", "A row of four boxes for the ways of making AI safer: understand the model's internals, measure its behaviour, shape it in "
         "training, and oversee and control it at run time. The first, understanding internals, is highlighted as this notebook. A "
         "curved arrow leads to oversee and control it at run time, where the result helps most.", NB)
plt.show()


# %% [markdown]
# ## Glossary
#
# Each term links to the box where I first explain it.
#
# - [Token and prompt](#concept-token-and-prompt): a chunk of text the model reads, and the text I give it.
# - [Residual stream](#concept-residual-stream): the running total each layer reads from and adds to.
# - [Attention head](#concept-attention-head): a unit that moves information between tokens. 144 in GPT-2 small, named layer.head.
# - [Logit and logit difference](#concept-logit-and-logit-difference): a raw score for a next token, and the correct name's score minus the other's.
# - [Clean run and corrupted run](#concept-clean-and-corrupted-run): the model on a normal sentence, and on a twin with the key information removed.
# - [Circuit](#concept-circuit): a small set of parts that together do one job.
# - [Activation patching](#concept-activation-patching): swap one internal value between two runs and see what the answer does.
# - [Bootstrap interval](#concept-bootstrap-interval): a range made by redoing a calculation on re-drawn prompts.
# - [Path patching](#concept-path-patching): patching along one connection only, holding everything else fixed.
# - [Direct effect](#concept-direct-effect): one head's own push on the answer, ignoring what it changes downstream.
# - [Mean ablation](#concept-mean-ablation): switching a part off by replacing its output with its average.
# - [Backup behaviour](#concept-backup-behaviour): another part taking over when one is removed.
#
# **Original paper:** Wang et al. 2022, [Interpretability in the Wild](https://arxiv.org/abs/2211.00593).

# %% [markdown]
# ## One-page visual summary
#
# **What this cell does:** draws a one-page summary card from the saved numbers. The middle is the head-patching heatmap (the key figure).

# %% tags=["analyse"]
held = sum(1 for _, _, ok, _ in R["predictions"] if ok)
top5 = ", ".join(f"{hl(l, h)}" for l, h, _ in R["rank"][:5])
fig = summary_card(
    "Finding a circuit",
    left=[("Question", "Which parts of GPT-2 small work out who a sentence is about?\nReplicates Wang et al. 2022 (indirect object identification)."),
          ("What I did", "500 sentences in 3 sets, each with a corrupted twin.\nSwapped one head's output between the two runs, for all 144 heads.\n"
                         "Then path patching, a knock-out and attention checks.")],
    right=[("What I found", f"Top heads: {top5}.\n{in_circ10} of my top 10 are in the paper's 26.\nRemoving the 3 name movers: score "
                            f"{-100 * R['ko']['drop_pct']:+.0f}%, backups take over.\n{held} of 7 predictions held."),
           ("What it does not show", "One 124M-parameter model, one task, my own prompts.\nHeads one at a time hide redundancy.\nBigger models are messier.")],
    image=ROOT / "figures/06/ch3_head_patching.png", footer="AI Safety Replications, part 6. Study scale. Original paper: arxiv.org/abs/2211.00593",
    nb=NB, name="visual_summary",
    alt=f"One-page summary card. Left: the question and what I did. Middle: the head-patching heatmap, with top heads {top5}. Right: what I found, "
        f"including {in_circ10} of my top 10 heads in the paper's circuit and a {100 * R['ko']['drop_pct']:.0f}% cost from knocking out the name movers, "
        "and what it does not show.")
plt.show()

# %% [markdown]
# ## Appendix: reproduce
#
# Nothing here is needed to read the notebook. It is for anyone who wants to re-run the collect step.
#
# **Cost and time.** 0 USD, no keys. The collect step ran on 4 CPU threads of a laptop with other jobs running (minutes are in the status table). It needs about 1.5 GB of memory and a 0.5 GB model download. The saved results are a few MB.
#
# **What this cell does:** draws the data flow, so you can see which step made which file.

# %% tags=["analyse"]
flow = {"prompts": "make_prompts\n15 frames, 100 names\n3 x 500 prompts", "model": "GPT-2 small\nTransformerLens 4.4.1\nCPU", "sweep": "scripts/run_06.py\n--real: patching,\nknock-out, attention",
        "plumb": "scripts/run_06.py\n--plumbing\n8 prompts, planted", "npz": "data/06/*.npz\n(a few MB)", "nb": "This notebook\nreads the files\nand draws", "figs": "figures/06\nand alt.json"}
fig = concept_map(
    nodes={flow["prompts"]: (11, 46), flow["model"]: (11, 18), flow["sweep"]: (38, 32), flow["plumb"]: (38, 8), flow["npz"]: (64, 32), flow["nb"]: (89, 40), flow["figs"]: (89, 14)},
    edges=[(flow["prompts"], flow["sweep"], ""), (flow["model"], flow["sweep"], ""), (flow["sweep"], flow["npz"], "saves"), (flow["plumb"], flow["npz"], "saves to plumbing/"),
           (flow["npz"], flow["nb"], "cached"), (flow["nb"], flow["figs"], "")],
    highlight=[flow["nb"]], title="Where each file in data/06 comes from", nb=NB, name="data_flow",
    alt="Data flow diagram. The prompt maker and GPT-2 small feed the run script, which saves the patching results as npz files. The plumbing test saves its own "
        "small files. This notebook reads the saved files and writes the figures.")
plt.show()

# %% [markdown]
# **Commands.**
#
# ```
# uv sync
# make nb N=06                              # run this notebook from the saved results (no model, no keys)
# BUILD_CACHE=1 make nb N=06                # build any missing result file (about 66 minutes of CPU)
# uv run python -m scripts.run_06 --plumbing   # the 8-prompt plumbing test
# uv run python -m scripts.run_06 --real       # the full collect step; resumes if files exist
# uv run python -m scripts.run_06 --extras     # example predictions and the shuffled-name baseline
# uv run pytest tests/test_ioi06.py            # data checks and the saved plumbing result
# ```
