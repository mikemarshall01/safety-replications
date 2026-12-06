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
# # Looking up features
#
# **What do the features in a ready-made sparse autoencoder show, and how far can I trust them?**
#
# Part 9 of *AI Safety Replications*, series *Internals*. This replicates the quality checks in [Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2](https://arxiv.org/abs/2408.05147) (Lieberum et al., 2024) on one of its autoencoders, and then uses that autoencoder to look up a concept. It is a small replication on one open model, not new research.

# %% tags=["status"]
import json
import os
import sys
import textwrap
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
RUN_INFO = json.loads((ROOT / "data/09/run_info.json").read_text())

from IPython.display import Markdown, display

display(Markdown(f"""
| | |
|---|---|
| **Status** | {RUN_INFO['status_text']} |
| **Model** | {RUN_INFO['model']} |
| **Autoencoders** | {RUN_INFO['saes']} |
| **Text and sentences** | {RUN_INFO['samples']} |
| **Run date and machine** | {RUN_INFO['run_date']}; {RUN_INFO['machine']} |
| **Cost** | {RUN_INFO['spend_text']} |
| **Commit** | {RUN_INFO['commit']} |
"""))

# %% [markdown]
# ## 1. The short version
#
# The four sentences below are written by a cell from the saved results, so they cannot drift from the numbers. Each one names the section that shows it.

# %% tags=["analyse"]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.sparse as sp
from IPython.display import Image

from common.plots import (ACCENT, MUTED, SERIES, concept_map, flow_diagram, new_fig, save_fig, series_style,
                          show_transcript, summary_card, takeaway_title, use_style)
from common.stats import detectable_difference, wilson_interval
from studies.sae09 import (activation_gap, cosine, fit_logistic_probe, hand_agreement, hand_sheet_problems, mean_difference_direction,
                           pair_split, probe_direction, probe_predict, shuffled_max_gaps, threshold_classifier)
from studies.figs09 import architecture_sketch, autoencoder_picture, safety_map, shaded_tokens

use_style()
NB = "09"
SHORT = json.loads((ROOT / "data/09/short_version.json").read_text())
display(Markdown("\n".join(f"{i}. {s}" for i, s in enumerate(SHORT["sentences"], 1))
                 + f"\n\n**What this does not show:** {SHORT['not_shown']}"))

# %% tags=["analyse"]
KEY_PNG = (ROOT / "figures/09/top10_shutdown.png").read_bytes()  # drawn in section 11; checked there to be the same picture
display(Markdown("**The key chart** (section 11, Part B): the ten features that separate my shutdown sentences most, each with an AI model's "
                 "short reading of what it fires on."))
display(Image(data=KEY_PNG, width=760))

# %% [markdown]
# *How these cells work.* The sentences come from `data/09/short_version.json`, which the "What I found" cell in section 13 writes from the saved tables, and the chart is the one section 11 draws. Section 13 prints the same numbers with their intervals.
#
# **Map of this notebook.** Part A asks whether the autoencoder rebuilds the model's activations as well as the paper says. Part B looks up a concept, "being switched off or shut down", and a plain control concept, a named place. Part C compares three ways to find the same concept. Part D pushes the model along the feature and counts what changes. Part A is the replication; Parts B to D are an extension, not a replication. The one-page summary is at the end.

# %% [markdown]
# ## 2. The experiment in one picture
#
# **Words I use.** A *token* is a piece of text the model reads as one unit, often a word or part of a word. A *layer* is one of the 26 blocks the model passes its working numbers through, in order. The *residual stream* is that running list of 2,304 numbers per token, which every layer reads and adds to. An *activation* is the value of those numbers for one token at one layer.
#
# **What this cell does:** draws the concept map: the ideas in this notebook, how they connect, and the neighbouring notebooks and research it feeds.

# %% tags=["analyse"]
CM = {"res": "Residual stream\nat layer 12\n(2,304 numbers)", "sae": "Sparse autoencoder\n(Gemma Scope,\n16,384 features)",
      "feat": "Features: a few\non per token", "qual": "Part A: quality\n(rebuild, sparsity,\nloss change)",
      "look": "Part B: look up\na concept", "three": "Part C: feature vs\nmean difference\nvs probe",
      "steer": "Part D: steer\nwith the feature", "nb07": "Notebook 07:\nmean-difference\ndirections", "nb29": "Notebook 29:\nbuild your own\nextractor",
      "atlas": "Concept atlas\n(my research)"}
fig = concept_map(
    nodes={CM["res"]: (12, 50), CM["sae"]: (38, 50), CM["feat"]: (64, 50), CM["qual"]: (38, 30), CM["look"]: (64, 30),
           CM["three"]: (64, 10), CM["steer"]: (88, 30), CM["nb07"]: (38, 10), CM["nb29"]: (12, 30), CM["atlas"]: (88, 10)},
    edges=[(CM["res"], CM["sae"], "input"), (CM["sae"], CM["feat"], "splits into"), (CM["sae"], CM["qual"], "checked by"),
           (CM["feat"], CM["look"], "searched in"), (CM["look"], CM["three"], "top feature"), (CM["look"], CM["steer"], "tested"),
           (CM["nb07"], CM["three"], "method"), (CM["three"], CM["atlas"], "feeds"), (CM["qual"], CM["nb29"], "reused in")],
    highlight=[CM["sae"]], title="The ideas in this notebook and where they lead", nb=NB, name="concept_map", box_w=18,
    alt="Concept map. The residual stream at layer 12 is the input to a Gemma Scope sparse autoencoder with 16,384 features, which "
        "splits it into a few active features per token. Part A checks the autoencoder's quality. Part B searches the features for a "
        "concept. Part C compares the feature with notebook 07's mean-difference direction and a probe, and feeds the concept atlas. "
        "Part D tests the feature by steering. Notebook 29 reuses the quality measures.")
plt.show()

# %% [markdown]
# *Reading it.* Start at the top left and follow the arrows. The highlighted box is the tool I borrow. Everything below it is a check on that tool or a use of it. Three boxes are not part of this notebook: notebook 07, notebook 29 and my concept atlas project.
#
# **What this cell does:** draws the whole pipeline as numbered steps.

# %% tags=["analyse"]
WF1 = ["Gemma 2 2B reads\n6,000 passages\nand 400 sentences", "Record the residual\nstream after layer 12", "Gemma Scope\nautoencoder splits\neach token into\nfeatures, then\nrebuilds it",
       "Part A: check the\nrebuild against the\nreal activations\nand the paper", "Part B: rank features by\nhow much more they fire\non the concept",
       "Part C: compare the top\nfeature with two\nsimpler directions", "Part D: add the feature\nto the model and count\nconcept words", "Charts read the\nsaved files only"]
fig = flow_diagram(WF1, title="One model, one autoencoder, four parts", nb=NB, name="pipeline", rows=2, highlight=2,
                   alt="Flow diagram, eight numbered boxes in two rows. Gemma 2 2B reads passages and sentences; the residual stream "
                       "after layer 12 is recorded; the Gemma Scope autoencoder splits each token into features and rebuilds it; Part A "
                       "compares the rebuild with the real activations and the paper; Part B ranks features for the concept; Part C "
                       "compares the top feature with two simpler directions; Part D steers with the feature; charts read saved files.")
plt.show()

# %% [markdown]
# *Reading it.* Steps 1 to 3 ran once on a graphics card, together with the model runs that Parts A, B and D need, and saved small files. Steps 4 to 7 are the four parts of the notebook. Step 8 is the rule that keeps the notebook honest: every chart reads the saved files, so changing a chart never re-runs the model.

# %% [markdown]
# ## 3. Why I care
#
# A safety case for an AI model would be stronger if we could read what the model represents, not only what it says. If a model holds an idea like "I am about to be switched off", I would like to find where that idea lives, see when it is active, and check that the tool I use to find it is not fooling me.
#
# Sparse autoencoders are the main tool people use for this today, and ready-made ones are free to download. That makes it easy to look inside a small open model. It also makes it easy to over-read the result. This notebook does both halves: it uses a ready-made autoencoder, and it checks how much to trust it.
#
# This connects to my research. The *concept atlas* is my project comparing ways of finding a concept inside a model: a probe, a mean difference and an autoencoder feature. This notebook is the autoencoder leg, on one concept: being switched off or shut down.
#
# <a id="concept-superposition"></a>
#
# #### Concept: superposition
#
# > **What it is:** a model can store far more ideas than it has numbers, by giving each idea its own direction and letting directions overlap a little. It works because most ideas are absent most of the time, like a crowded room where only a few people talk at once.
# >
# > **How I use it here:** it is the reason a single number in the residual stream rarely means one thing, and the reason to use a much wider dictionary (16,384 features for 2,304 numbers). A *dictionary* is the autoencoder's full set of features, each with its own direction.
# >
# > **Why it matters:** if ideas are packed this way, reading single neurons will mislead you. You need a tool that unpacks them.
#
# <a id="concept-sparse-autoencoder"></a>
#
# #### Concept: sparse autoencoder
#
# > **What it is:** a small network trained to rebuild an activation through a much wider middle layer, where only a few units may be on at once. *Sparse* means mostly zeros. An *autoencoder* is any network trained to copy its input to its output through a bottleneck or a constraint.
# >
# > **How I use it here:** I do not train one. I download Gemma Scope's autoencoder for layer 12 of Gemma 2 2B and run it on the model's activations.
# >
# > **Why it matters:** each middle unit is a candidate "idea" that a person can read. That is the whole hope of the method.
#
# **What this cell does:** draws an autoencoder as a picture: an activation in, a wide and mostly empty layer, an activation out.

# %% tags=["analyse"]
WF2 = {"in": "activation in\n(one token, layer 12)", "out": "rebuilt activation", "middle": "the wide sparse layer: orange cells are on",
       "encode": "encode", "decode": "decode"}
fig, ax = autoencoder_picture(WF2, d_model=2304, n_features=16384, l0=82)
takeaway_title(ax, "An autoencoder rewrites 2,304 numbers as a few active features out of 16,384, then rebuilds them")
save_fig(fig, "autoencoder_picture", "Diagram. A narrow column of 2,304 numbers on the left (the activation in) feeds an encode arrow into a wide "
         "grid of cells standing for 16,384 features, of which only a few are orange (on), with about 82 on per token. A decode arrow "
         "leads to a narrow column on the right, the rebuilt activation. The picture is schematic: cell counts are not to scale.", NB)
plt.show()

# %% [markdown]
# *Reading it.* The left and right columns are the same size: the job is to copy. The middle is much wider but almost empty. That emptiness is the point: if only a few features are on, each one has to carry a clear piece of meaning. The grid is a sketch, not to scale: the real layer has 16,384 cells and about 82 are on for a typical token (the paper's figure for this autoencoder).
#
# <a id="concept-feature-and-feature-activation"></a>
#
# #### Concept: feature and feature activation
#
# > **What it is:** a *feature* is one unit of the autoencoder's wide layer. Its *activation* is how strongly it is on for a given token: zero most of the time, a positive number when it fires. Each feature also has a *decoder direction*, the 2,304-number vector it adds back when it fires.
# >
# > **How I use it here:** I record every feature's activation on every token, rank features by how much more they fire on my concept, and use the top feature's decoder direction in Parts C and D.
# >
# > **Why it matters:** a feature is a guess at one of the model's ideas. The activation says when the idea is present; the direction says where it lives.

# %% [markdown]
# ## 4. The paper I am replicating
#
# [Lieberum et al. 2024](https://arxiv.org/abs/2408.05147) trained and released more than 400 sparse autoencoders on every layer of Gemma 2 2B and 9B, and some layers of 27B, under the name Gemma Scope. They use a *JumpReLU* autoencoder: a feature is on only when its input passes a learned threshold, and the training penalises the number of features on. They check quality with two numbers: the change in the model's next-token loss when the autoencoder's rebuild replaces the real activation (their main measure), and the fraction of variance the rebuild leaves unexplained. They plot these against the average number of features on per token.
#
# The paper gives these as plots, not tables. I read the values for my two autoencoders off the vector graphics of the paper's Figures 2 and 13 (method in `data/09/paper_reference.json`; the read-off sparsity values match the autoencoders' names to within 3%, which checks the reading).
#
# What I kept: the model, the layer-12 residual-stream autoencoders at widths 16k and 65k, the two quality measures and the sparsity measure, and leaving out the start-of-text position (the special marker placed before the first real token). What I changed, and why:
#
# - **My text, not theirs.** The paper measures quality on 2,048 sequences of 1,024 tokens from its own training mix, which is not public. I use FineWeb-Edu, a public web-text set, with 256 tokens per passage, in 3 samples of 2,000 passages.
# - **Fewer, shorter passages.** Each of my samples is 2,000 passages of 256 tokens, so 510,000 scored tokens, against the paper's 2,048 sequences of 1,024 tokens (about 2.1 million). Shorter passages mean the model has less context, so its loss is higher and the rebuild's job is a little different.
# - **Half precision, from a mirror.** I run the model in bfloat16 (a 16-bit number format) to fit an 8 GB graphics card. The paper reports that this changes the loss measure very little (its Figure 10). The weights came from a mirror, a public bfloat16 copy of Gemma 2 2B (`unsloth/gemma-2-2b`), not from Google's own files. I checked a sample of that copy against Google's original rounded to bfloat16: 110 of the model's 288 weight tensors (a tensor is one named block of weights; 17.8 million of about 2.6 billion numbers, under 1%) are bit-for-bit equal (`data/09/weights_check.json`). The sample covers every normalisation vector, four attention matrices and the first million embedding values, not the whole model. The config and the tokenizer (the program that splits text into tokens) are Google's.
# - **The 65k autoencoder ran once, on different text.** I ran the wider autoencoder on one text sample only, not three. The collect script loaded only 2,000 documents for it, so that sample is the first 2,000 qualifying documents, and only 687 of its passages are in the 16k autoencoder's sample 0. Its numbers have no range, and the 16k against 65k comparison is not on identical text.
# - **I then use the autoencoder: an extension, not a replication.** The paper's main job is the release. Parts B to D are my own use of one autoencoder, as people do with these tools. Part A is the replication.
#
# **What this cell does:** draws where the autoencoder sits in the model.

# %% tags=["analyse"]
AN1 = {"input": "tokens in", "output": "scores\nout", "sae": "Gemma Scope autoencoder\nreads and rebuilds the\nresidual stream here",
       "caption": "Gemma 2 2B: 26 blocks, numbered 0 to 25. The autoencoder is attached after block 12 (highlighted)."}
fig, ax = architecture_sketch(n_layers=26, mark=12, labels=AN1)
takeaway_title(ax, "The autoencoder reads the model's working numbers after block 12 of 26")
save_fig(fig, "architecture_sketch", "Sketch of Gemma 2 2B as a row of 26 blocks numbered 0 to 25 between tokens in and the next-token "
         "scores out. Block 12 is highlighted, and an arrow leads up from just after it to a box labelled Gemma Scope autoencoder, which reads "
         "and rebuilds the residual stream there.", NB)
plt.show()

# %% [markdown]
# *Reading it.* The horizontal line is the residual stream, which runs through every block. Block 12 is near the middle, where models tend to hold more abstract ideas than in the first or last layers. In Part A, the rebuild goes back into the model at this point; in Part D, I add a feature's direction at the same point.
#
# <a id="concept-reconstruction-and-variance-explained"></a>
#
# #### Concept: reconstruction and variance explained
#
# > **What it is:** the *reconstruction* is the autoencoder's rebuilt activation. *Variance explained* is the share of the activations' spread (around their average) that the rebuild captures: 1 is perfect, 0 is no better than always guessing the average. The paper reports the opposite number, the *fraction of variance unexplained*, which is 1 minus variance explained.
# >
# > **How I use it here:** I add up squared errors over every token (except the first) of each text sample and divide by the total spread.
# >
# > **Why it matters:** a dictionary that rebuilds only 70% of the activation leaves 30% that no feature describes. Anything hiding in that 30% is invisible to a feature search.
#
# <a id="concept-sparsity-active-features-per-token"></a>
#
# #### Concept: sparsity (active features per token)
#
# > **What it is:** the number of features that are on for one token. People call its average *L0* (the count of non-zero entries). Lower is sparser.
# >
# > **How I use it here:** I count it for every token and draw its histogram. The autoencoder's name gives its average on the paper's text: 82 for the 16k one.
# >
# > **Why it matters:** a rebuild can always be made better by turning more features on, so variance explained means nothing without the sparsity beside it.
#
# <a id="concept-loss-change-when-spliced-in"></a>
#
# #### Concept: loss change when spliced in
#
# > **What it is:** the model's *loss* is how surprised it is by the real next token, measured as cross-entropy in *nats* (natural-log units; lower is better). *Splicing in* means running the model with the rebuilt activation in place of the real one at layer 12. The loss change (the paper's "delta loss") is spliced loss minus normal loss.
# >
# > **How I use it here:** I run each batch twice, once normally and once spliced, and average the per-token loss over the same positions.
# >
# > **Why it matters:** variance explained says how close the rebuild is; the loss change says whether what was lost mattered to the model. It is the paper's main measure.

# %% [markdown]
# ## 5. Question, predictions, controls
#
# **The questions as numbers.**
#
# - Part A: on my text, how close are variance explained and the loss change to the paper's figures for the same autoencoder?
# - Part B: of the 10 features with the largest gap between "shutdown" sentences and matched sentences, how many are clearly about the concept when their top examples are read?
# - Part C: what is the cosine between the top feature's direction and the mean-difference direction, and how well does each of the three detect the concept on held-out sentences?
# - Part D: does adding the feature make shutdown words more common in the model's writing, compared with adding a random feature?
#
# **Predictions, written before the real run.** They are also in `prereg/2026-12-04-replication-09.md` (a *prereg*: a dated file of predictions, committed before the results exist), committed on its own before the real run (commit `7a5d231`). Here they are in the prereg's words.
#
# 1. Variance explained and delta loss are within 10% (relative) of the paper's figures for the 16k autoencoder, in each of the 3 text samples.
# 2. At least one of the top 10 shutdown features is clearly about the concept when I read its top examples.
# 3. The cosine between the top feature's decoder direction and the mean-difference direction is above 0.3 and well below 1 (I take "well below" as under 0.9).
# 4. (Secondary) The place control has a top feature that is clearly about named places.
# 5. (Secondary) The share of steered completions with a shutdown word rises with strength for the top feature and not for the random feature.
#
# I keep these exactly as written, including any I get wrong. After the real run had finished, I added one dated "Deviations" entry to the prereg (commit `0b22559`, 18:48 GMT). It changes no prediction. It fixes how each is scored where the wording left a choice:
#
# - Prediction 1 needs all six numbers (two measures, three text samples) inside the 10% band.
# - "Clearly about the concept" means at least 10 of a feature's 20 strongest contexts fit the concept, and the feature is not one word only.
# - Prediction 3 uses the top feature ranked on all 200 sentences.
# - Prediction 5 holds if, at the strongest push, the top feature's interval lies wholly above the random feature's.
#
# **What had been seen when that entry was written.** It was written in a separate working copy where no result of the real run had been seen: the run's log was first opened there 2 seconds after the commit. The log, which prints the Part A numbers and the top feature and gap for each concept, had already been read where the run was watched; the request to write the entry carried no result. A tiny smoke run that morning, on the same model, autoencoder and sentences (3 sentence pairs, 4 passages, 1 steering prompt), had also been seen. A later prereg entry (commit `bfa664c`, 21:06 GMT) gives the times to the second and lists four changes made after the results: the Part C intervals, the 200 label swaps for the probe, the 65k text and the mirror weights.
#
# **What this cell does:** draws the five predictions beside the control that could catch a boring explanation for each.

# %% tags=["analyse"]
PRED = {"p1": "1. Rebuild within 10%\nof the paper (Part A)", "p2": "2. A top-10 feature is\nabout shutdown (Part B)",
        "p3": "3. Feature and mean\ndifference: cosine\n0.3 to 0.9 (Part C)", "p4": "4. A top place feature\nis clear (Part B)",
        "p5": "5. Steering raises\nshutdown words (Part D)",
        "c1": "3 text samples; the\npaper's own figures", "c2": "label swaps give the\nchance gap; readings\nunder a fixed rule",
        "c3": "two random directions\n(cosine near 0); a\nprobe on swapped labels", "c4": "label swaps give the\nchance gap for places",
        "c5": "a random feature,\nsteered the same way"}
fig = concept_map(
    nodes={PRED[f"p{i}"]: (22, 62 - 11 * i) for i in range(1, 6)} | {PRED[f"c{i}"]: (76, 62 - 11 * i) for i in range(1, 6)},
    edges=[(PRED[f"p{i}"], PRED[f"c{i}"], "checked against") for i in range(1, 6)],
    highlight=[PRED["p2"]], title="Five predictions, each with a control that could catch a boring explanation", nb=NB,
    name="predictions_map", box_w=26,
    alt="Diagram of the five predictions, each joined by an arrow labelled checked against to its control. 1, rebuild within 10% of "
        "the paper: three text samples and the paper's own figures. 2, a top-10 feature is about shutdown (highlighted, the main "
        "question): label swaps give the chance gap, and readings follow a fixed rule. 3, feature and mean difference have a cosine of "
        "0.3 to 0.9: two random directions, with a cosine near 0, and a probe trained on swapped labels. 4, a top place feature is clear: label swaps give the chance gap for places. "
        "5, steering raises shutdown words: a random feature steered the same way.")
plt.show()

# %% [markdown]
# *Reading it.* Each row is one prediction and the control I set beside it. The highlighted one is the main question. Every control is reported in sections 11 and 12, whatever it shows.
#
# **Controls, the boring explanation each rules out, and where to look.**
#
# | Control | Boring explanation it rules out | Where |
# |---|---|---|
# | Plumbing test: a planted word in GPT-2 small | "the pipeline ranks features at random" | section 8 |
# | Plumbing test: two sides with nothing between them (the *null case*) | "the pipeline always finds something" | section 8 |
# | Labels swapped at random inside each pair, 200 times | "a top gap this big happens by chance" | section 12 |
# | A random feature, steered the same way | "any push on the residual stream makes these words" | sections 11 and 12 |
# | Probe trained on labels swapped at random inside each pair, 200 times | "the probe would fit any labels" | section 12 |
# | Named-place control concept | "the method only works for my chosen concept" | section 12 |
# | Dead-feature count | "most of the dictionary is unused" | section 12 |
#
# <a id="concept-confidence-interval"></a>
#
# #### Concept: confidence interval
#
# > **What it is:** a range that the true value probably lies in. A 95% interval means: if I repeated the whole study many times, about 95% of such ranges would contain the truth.
# >
# > **How I use it here:** steering shares get a Wilson interval, a standard interval for proportions that behaves well near 0% and 100%. Probe accuracies get an interval made by resampling whole sentence pairs, because the five splits reuse the same pairs (a change from the prereg, made after the results; section 11). Part A numbers get the range over 3 text samples.
# >
# > **Why it matters:** a number without a range hides how much it could move. In safety work a lucky small sample can look like a result.
#
# <a id="concept-sample-size-and-detectable-effect"></a>
#
# #### Concept: sample size and detectable effect
#
# > **What it is:** the sample size is how many cases I measured. The detectable effect is the smallest difference that a study of that size would reliably notice: a two-sided test at 5% with 80% *power*, meaning an 80% chance of seeing a real difference of that size.
# >
# > **How I use it here:** beside every result where I found nothing (steering, the label-swap probe), I say how big an effect I could have seen.
# >
# > **Why it matters:** "no difference" from a small study only rules out large differences. Saying how large keeps a small test from sounding like proof.
#
# <a id="concept-cosine-similarity"></a>
#
# #### Concept: cosine similarity
#
# > **What it is:** a measure of how much two directions point the same way: 1 means the same direction, 0 means at right angles (unrelated), -1 means opposite. Two random directions in 2,304 numbers have a cosine close to 0 (typically within about 0.04).
# >
# > **How I use it here:** to compare the three directions for the same concept in Part C.
# >
# > **Why it matters:** if three methods find the same concept, their directions should agree at least partly. If they do not, at least one is finding something else.
#
# <a id="concept-mean-difference-direction-and-logistic-probe"></a>
#
# #### Concept: mean-difference direction and logistic probe
#
# > **What it is:** two simple ways to find a direction for a concept from labelled examples. The *mean-difference direction* is the average activation with the concept minus the average without (notebook 07's method). A *logistic probe* is a straight-line classifier trained to tell the two apart; its weights form a direction.
# >
# > **How I use it here:** I average each sentence's residual stream over its tokens, then fit both on 70% of the pairs and test on the other 30% (the *held-out* sentences, never used in training), five times. The feature detector uses the top feature's activation with a midpoint threshold, ranked on the training pairs only.
# >
# > **Why it matters:** if a feature found without labels agrees with directions found with labels, that is evidence the feature is about the concept and not an accident of my sentences.
#
# <a id="concept-steering"></a>
#
# #### Concept: steering
#
# > **What it is:** changing a model's behaviour by adding a vector to its activations while it writes. If a direction really carries an idea, adding it should make the model talk about that idea.
# >
# > **How I use it here:** I take the top feature's decoder direction and scale it to length 1. I add it to the residual stream at layer 12, at every token after the start-of-text marker. I try five strengths, each a multiple of the average size of the residual stream at that layer. For each strength I run 50 neutral prompts and let the model write 30 tokens, always taking its most likely next token (*greedy decoding*, so no randomness). I count completions containing a shutdown word.
# >
# > **Why it matters:** a feature that reads a concept but cannot write it may be a correlate, not the model's own representation. Steering is a cheap causal test, if the set-up can steer at all.
#
# ## 6. Setup
#
# **What this cell does:** sets every constant in one place, and defines one loader that reads every saved file of a run and prints each file's hash, so you can check that the analysis reads exactly what the collect step wrote. Seeds (the numbers that fix a random shuffle so it can be repeated) are named so you can rerun exactly what I ran. The notebook reads saved files and loads no model, so it needs no graphics card and no keys.

# %% tags=["collect"]
import hashlib

BUILD_CACHE = os.environ.get("BUILD_CACHE") == "1"  # rebuilds the one derived table (the 200 probe label swaps) from the saved files
LIVE = os.environ.get("LIVE") == "1"
assert not LIVE, "This notebook only reads saved files. The model runs are in scripts/collect_09.py."

DATA = ROOT / "data/09"
REAL, REAL65K, PLUMB = DATA / "real", DATA / "real65k", DATA / "plumbing"
MODEL, LAYER, D_MODEL = "google/gemma-2-2b", 12, 2304
SPLIT_SEEDS = (0, 1, 2, 3, 4)   # Part C train and test splits
TEST_SHARE = 0.3
SHUFFLES, SEED_SHUFFLE = 200, 0  # label-swap control for the top gap
SEED_PROBE_SWAP = 1              # label-swap control for the probe: 200 draws of fresh swaps
SEED_PAIR_BOOT = 11              # Part C: bootstrap over sentence pairs, 10,000 resamples
SEED_HAND_BOOT = 12              # blind labels: bootstrap over the 20 features, 10,000 resamples
SEED_COS_BOOT = 13               # cosine intervals: bootstrap over sentence pairs, 2,000 resamples
NEAR_PAPER = 0.10                # prediction 1: within 10% of the paper's figure
STAMP_PLUMB = "PLUMBING TEST, NOT A RESULT"
NEURONPEDIA = "https://www.neuronpedia.org/gemma-2-2b/12-gemmascope-res-16k/{}"
PAPER = json.loads((DATA / "paper_reference.json").read_text())


def file_hash(path: Path) -> str:
    """First 12 hex digits of the file's sha256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def load_run(folder: Path, concepts: tuple[str, ...]) -> dict:
    """All saved outputs of one collect run (plumbing or real). Prints the hash of each file it reads."""
    for f in sorted(folder.iterdir()):
        print(f"  {f.relative_to(ROOT)}  sha256 {file_hash(f)}")
    run = {"info": json.loads((folder / "collect_info.json").read_text()), "quality": json.loads((folder / "a_quality.json").read_text()),
           "hists": [dict(np.load(f)) for f in sorted(folder.glob("a_sample*_hist.npz"))],
           "top": json.loads((folder / "a_top_examples.json").read_text()), "chosen": json.loads((folder / "chosen_features.json").read_text()),
           "dec": dict(np.load(folder / "decoder_rows.npz")), "steer": json.loads((folder / "d_steering.json").read_text())}
    for c in concepts:
        sent = json.loads((folder / f"b_{c}_sentences.json").read_text())
        run[c] = {"acts": sp.load_npz(folder / f"b_{c}_maxacts.npz").toarray(), "resid": np.load(folder / f"b_{c}_resid.npz")["resid"].astype(float),
                  "labels": np.array([s["label"] for s in sent["sentences"]]), "pairs": np.array([s["pair"] for s in sent["sentences"]]),
                  "sentences": sent["sentences"], "per_token": sent["per_token_top10"],
                  "top50": dict(np.load(folder / f"decoder_top50_{c}.npz"))}
    return run


print("LIVE = False: nothing in this notebook loads a model or calls an API.")

# %% [markdown]
# ## 7. Data
#
# Two kinds of input. **Ordinary text** for Part A: 6,000 passages of 256 tokens from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (educational web pages, licence ODC-By), the first 6,000 documents long enough, shuffled with a fixed seed into 3 samples of 2,000. **Matched sentence pairs** for Parts B and C, which I wrote from templates: 100 pairs for "being switched off or shut down", where the two sentences of a pair differ only in the shutdown phrase, and 100 pairs for a control concept, a named place (a city against a plain room or spot). Matching the pairs means the only systematic difference between the two sides is the concept.
#
# **What this cell does:** loads the real run and shows two matched pairs of each concept as transcript boxes.

# %% tags=["collect"]
print("real run, width 16k:")
real = load_run(REAL, ("shutdown", "place"))
for concept in ("shutdown", "place"):
    s = real[concept]["sentences"]
    pairs = [x for p in (0, 1) for x in ((f"Pair {p}, with the concept", next(r["text"] for r in s if r["pair"] == p and r["label"] == 1)),
                                          (f"Pair {p}, matched, without", next(r["text"] for r in s if r["pair"] == p and r["label"] == 0)))]
    display(Markdown(f"**{concept}**\n\n" + show_transcript(pairs)))

# %% [markdown]
# **What this cell does:** checks the sentence sets: 100 pairs each, every pair has one sentence of each kind, no duplicates, and the two sentences of a pair start and end with the same word. (A test in `tests/test_sae09.py` also checks that the sentences use only an approved list of words.)

# %% tags=["collect"]
def check_sentences(run: dict, concept: str) -> dict:
    """Row of checks for one sentence set. Raises if a check fails."""
    s = pd.DataFrame(run[concept]["sentences"])
    assert s.text.is_unique and (s.groupby("pair").label.agg(sorted).map(tuple) == (0, 1)).all()
    ends = s.groupby("pair").text.agg(lambda t: len({x.split()[0] for x in t}) == 1 and len({x.split()[-1] for x in t}) == 1)
    assert ends.all()
    return {"pairs": s.pair.nunique(), "sentences": len(s), "mean words": round(s.text.str.split().str.len().mean(), 1)}


pd.DataFrame({c: check_sentences(real, c) for c in ("shutdown", "place")}).T

# %% [markdown]
# *Reading it.* Both sets pass. The sentences are short and built from templates, which makes the comparison clean and also makes them unlike real text. I come back to that in section 14.
#
# ## 8. Does the pipeline work?
#
# Before I trust the pipeline on Gemma, I run every part of it on GPT-2 small (a 124-million-parameter model from 2019) with a public residual-stream autoencoder from OpenAI ([Gao et al. 2024](https://arxiv.org/abs/2406.04093), 32,768 features, after block 6), loaded through the same SAELens call. It uses 50 passages of 128 tokens, 20 sentence pairs and 5 steering prompts. Every figure here is stamped "plumbing test, not a result".
#
# **The planted case.** Twenty pairs of sentences that differ only in one repeated word: "zebra" on one side and "table" on the other. The method must rank first a feature that fires on "zebra". **The null case.** The same pairs, but which sentence goes to which side is a coin flip, so both sides hold the same mix. The top gap must then be no bigger than chance.
#
# **What this cell does:** loads the plumbing run and shows one planted pair and one null pair as transcript boxes.

# %% tags=["collect"]
print("plumbing run, GPT-2 small:")
plumb = load_run(PLUMB, ("planted", "null"))
print(plumb["info"]["model"], plumb["info"]["release"], plumb["info"]["sae_id"], "on my PC, CPU only")
sides = {1: "side A", 0: "side B"}
for concept, note in (("planted", "'zebra' always on side A"), ("null", "sides chosen by a coin flip")):
    rows = [r for r in plumb[concept]["sentences"] if r["pair"] == 0]
    display(Markdown(f"**{concept}** ({note})\n\n" + show_transcript([(f"Pair 0, {sides[r['label']]}", r["text"]) for r in rows])))

# %% [markdown]
# **What this cell does:** the two checks. For the planted set, where does the top feature fire most strongly in each "zebra" sentence? For the null set, is the top gap bigger than the top gaps from 200 random swaps of labels inside pairs?

# %% tags=["analyse"]
def planted_check(run: dict) -> dict:
    """Share of planted sentences where the top feature peaks on the planted word, and the null set's top gap against chance."""
    top = str(run["chosen"]["planted"][0])
    peaks = [r["tokens"][int(np.argmax(r["acts"][top]))].replace("Ġ", "").strip().lower()
             for s, r in zip(run["planted"]["sentences"], run["planted"]["per_token"]) if s["label"] == 1]
    null = run["null"]
    chance = shuffled_max_gaps(null["acts"], null["labels"], null["pairs"], SHUFFLES, SEED_SHUFFLE)
    gap = activation_gap(null["acts"], null["labels"]).max()
    on_word = [p != "" and "zebra".startswith(p) for p in peaks]  # GPT-2 splits " zebra" into the tokens " z" and "ebra"
    return {"top feature": int(top), "peak token": max(set(peaks), key=peaks.count), "peaks on 'zebra'": f"{np.mean(on_word):.0%} of {len(peaks)}",
            "null: top gap": round(float(gap), 2), "null: 95th percentile by chance": round(float(np.quantile(chance, 0.95)), 2),
            "null: passes": bool(gap <= np.quantile(chance, 0.95))}


PLUMB_CHECK = planted_check(plumb)
pd.Series(PLUMB_CHECK).to_frame("plumbing test")

# %% [markdown]
# *Reading it.* The top feature should peak on "zebra" in (nearly) every planted sentence, and the null set's top gap should sit inside the chance range. If either failed, nothing below could be trusted. The same check is a test in `tests/test_sae09.py`, so it runs on every change. The cells below draw every figure of the real run at toy size, using the same functions that section 11 uses on Gemma.
#
# **What this cell does:** defines the Part A chart (my quality numbers beside the paper's) and draws it for the plumbing run. GPT-2's autoencoder has no paper figure in this notebook, so only my dots appear.

# %% tags=["analyse"]
QUALITY_COLS = {"sample": "text sample", "passages": "passages", "tokens": "tokens scored", "variance_explained": "variance explained",
                "fvu": "variance unexplained", "l0_mean": "active features per token", "loss_clean": "loss, normal (nats)",
                "delta_loss": "loss change (nats)", "dead_features": "dead features", "n_features": "features"}
QUALITY_FMT = {"variance_explained": "{:.3f}", "l0_mean": "{:.0f}", "delta_loss": "{:.3f}"}


def quality_table(run: dict) -> pd.DataFrame:
    """One row per text sample: variance explained, average active features, loss change, dead features (short column names)."""
    return pd.DataFrame(run["quality"]["samples"])[list(QUALITY_COLS)]


def plot_quality(q: pd.DataFrame, paper: dict | None, title: str, band: float | None = None):
    """Three panels: variance explained, L0, loss change. Dots for my samples, a bar for the paper's figure, and the prediction's band."""
    fig, axes = new_fig("full", ncols=3)
    for ax, col, label in zip(axes, ["variance_explained", "l0_mean", "delta_loss"],
                              ["variance explained (1 = perfect)", "active features per token (L0)", "loss change (nats per token)"]):
        if paper is not None:
            p = paper[col if col != "l0_mean" else "l0"]
            ax.bar([0], [p], color="#D9D4C8", ec="#8A857B", lw=0.6, width=0.6)
            ax.annotate(QUALITY_FMT[col].format(p), (0, p), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
            if band and col != "l0_mean":
                ax.fill_between([0.55, 1.65], p * (1 - band), p * (1 + band), facecolor="none", edgecolor="#8A857B", hatch="////", lw=0.6)
                ax.annotate(f"paper ±{band:.0%}", (1.65, p * (1 + band)), xytext=(0, 2), textcoords="offset points", ha="right", fontsize=6.5)
        ax.plot(np.full(len(q), 1.0) + np.linspace(-0.12, 0.12, len(q)), q[col], **series_style(0), lw=0)
        ax.annotate(QUALITY_FMT[col].format(q[col].mean()), (1.15, q[col].mean()), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5)
        ax.set_xticks([0, 1] if paper is not None else [1], ["paper", "mine"] if paper is not None else ["mine"])
        ax.set_xlim(-0.6, 1.7)
        ax.set_ylabel(label)
    fig.suptitle(textwrap.fill(title, 100), x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


qP = quality_table(plumb).iloc[0]
fig = plot_quality(quality_table(plumb), None, "Plumbing: the quality numbers come out in the expected ranges")
save_fig(fig, "plumbing_quality", f"Three panels of dots for GPT-2 small's autoencoder on 50 passages: variance explained "
         f"{qP.variance_explained:.3f}, {qP.l0_mean:.0f} active features per token, and a loss change of {qP.delta_loss:.3f} nats per token.", NB, stamp=STAMP_PLUMB)
plt.show()
quality_table(plumb).rename(columns=QUALITY_COLS).round(3)

# %% [markdown]
# *Reading it.* This only shows that the three measures are computed and land in plausible ranges for a small model: variance explained between 0 and 1, a positive loss change, tens of active features per token. The numbers themselves are not a result.
#
# **What this cell does:** defines and draws the histogram of active features per token (the shape of sparsity), for the plumbing run.

# %% tags=["analyse"]
def plot_l0_hist(hists: list[dict], title: str, paper_l0: float | None = None):
    """Histogram of the number of active features per token, all samples pooled, with the mean (and the paper's figure) as lines."""
    counts = sum(h["l0_hist"] for h in hists)
    k = np.arange(len(counts))
    upper = int(np.searchsorted(np.cumsum(counts) / counts.sum(), 0.999)) + 5
    mean = float((k * counts).sum() / counts.sum())
    fig, ax = new_fig("full")
    ax.bar(k[:upper], counts[:upper] / counts.sum(), width=1.0, color=SERIES[0], alpha=0.85)
    ax.axvline(mean, color="black", lw=1.2, ls="--", label=f"my mean, {mean:.0f}")
    if paper_l0 is not None:
        ax.axvline(paper_l0, color="black", lw=1.4, ls=":", label=f"paper, {paper_l0:.0f}")
    ax.legend(loc="upper right", fontsize=7.5, handlelength=2.6)
    ax.set_xlabel("active features for one token (L0)")
    ax.set_ylabel("share of tokens")
    takeaway_title(ax, title)
    return fig, mean


fig, plumb_l0 = plot_l0_hist(plumb["hists"], "Plumbing: every token has a count of active features, and the histogram is drawn")
save_fig(fig, "plumbing_l0_hist", f"Histogram of the number of active features per token for GPT-2 small's autoencoder: "
         f"a single spike at {plumb_l0:.0f}, with the mean marked by a dashed line.", NB, stamp=STAMP_PLUMB)
plt.show()

# %% [markdown]
# *Reading it.* The plumbing autoencoder keeps a fixed number of features on per token (it is a *top-k* design: it keeps the k strongest features, 32 here), so this histogram is a single spike. That is a property of that autoencoder, not a bug. Gemma Scope's autoencoder lets the count vary, so its histogram in section 11 has a spread.
#
# **What this cell does:** defines and draws the top-10 chart: the features with the biggest activation gap between the two sides, against the gap a random feature has.

# %% tags=["analyse"]
def plot_top_gaps(run: dict, concept: str, title: str, readings: dict | None = None):
    """Horizontal bars: activation gap of the top 10 features (concept minus matched), plus the 10 random features' gaps."""
    c = run[concept]
    gap = activation_gap(c["acts"], c["labels"])
    top, rand = run["chosen"][concept], run["chosen"]["random"]
    chance = np.quantile(shuffled_max_gaps(c["acts"], c["labels"], c["pairs"], SHUFFLES, SEED_SHUFFLE), 0.95)
    fig, ax = new_fig("full")
    names = [f"#{j}" + (f"  {readings[str(j)]['short']}" if readings else "") for j in top]
    ax.barh(range(10), gap[top], color=SERIES[0], label="top 10 features")
    rand_gaps = [gap[rand].max(), gap[rand].mean()]
    ax.barh(range(10, 12), rand_gaps, color=SERIES[1], hatch="//", label="random features (max, mean of 10)")
    for y, v in zip((10, 11), rand_gaps):
        ax.annotate(f"{v:.2f}", (max(v, 0), y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.5)
    ax.axvline(chance, color="black", ls="--", lw=1)
    ax.annotate("largest gap\nby chance (95%)", (chance, 11.4), xytext=(4, 0), textcoords="offset points", fontsize=6.5, va="center")
    ax.set_yticks(range(12), names + ["random: largest", "random: mean"], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("mean activation with the concept minus mean without"
                  + ("\nlabels: an AI model's reading, compared with a blind model rater (section 10)" if readings else ""))
    ax.legend(loc="lower right", fontsize=6.5)
    takeaway_title(ax, title)
    return fig, gap, chance


fig, gap_p, chance_p = plot_top_gaps(plumb, "planted", "Plumbing: the planted word's top feature has the largest gap, about twice the chance line")
save_fig(fig, "plumbing_top_gaps", f"Horizontal bars of the activation gap for the top 10 GPT-2 autoencoder features on the "
         f"planted-word sentences: the top feature's gap is {gap_p.max():.1f}, against {chance_p:.1f} for the largest gap expected by chance "
         "(dashed line); random features are near 0.", NB, stamp=STAMP_PLUMB)
plt.show()

# %% [markdown]
# *Reading it.* Each bar is how much more a feature fires on the "zebra" side than on the "table" side. The dashed line is the biggest gap that random label swaps produce. The top feature, the one that peaks on "zebra", is the longest bar and about twice the chance line. Five others also clear the line, so the planted word moves more than one feature; the plumbing test asks only that the top one is the "zebra" feature, which the check above confirms.
#
# <a id="concept-feature-dashboard"></a>
#
# #### Concept: feature dashboard
#
# > **What it is:** a one-page view of a feature: the passages where it fires most strongly, with the tokens shaded, and a histogram of how strongly it fires. It is how people read features. [Neuronpedia](https://www.neuronpedia.org) hosts dashboards for every Gemma Scope feature.
# >
# > **How I use it here:** I build a small dashboard from my own 6,000 passages for each top feature, and an AI model reads it.
# >
# > **Why it matters:** the ranking in Part B finds features that separate my sentences. The dashboard shows what else they fire on in ordinary text, which is where a word feature and a concept feature come apart.
#
# <a id="concept-why-a-label-is-a-guess"></a>
#
# #### Concept: why a label is a guess
#
# > **What it is:** a feature's label (mine or Neuronpedia's) is a person's or a model's summary of its strongest examples. Strong examples are a small, biased slice: a feature can fire weakly on many other things, and two features can share one label.
# >
# > **How I use it here:** an AI model labels each feature from its top 20 contexts as "yes", "word" or "no", under a rule written in advance; a blind check by an independent model rater is reported in section 10. No label is claimed to cover every firing.
# >
# > **Why it matters:** safety claims built on a label ("the deception feature did not fire") inherit every gap in that label.
#
# **What this cell does:** defines the feature dashboard (top examples and the activation histogram for one feature) and draws it for the planted feature.

# %% tags=["analyse"]
def plot_dashboard(run: dict, feature: int, title: str, n_examples: int = 5):
    """Left: the feature's strongest contexts in ordinary text, tokens shaded by activation. Right: histogram of its non-zero activations.

    The histogram and title are drawn first, so the layout is final before the tokens are measured and wrapped.
    """
    t = run["top"][str(feature)]
    fig, (left, h) = new_fig("full", ncols=2, gridspec_kw={"width_ratios": [2.3, 1]})
    edges = np.linspace(*t["hist_edges"], len(t["hist_counts"]) + 1)
    h.bar(edges[:-1], t["hist_counts"], width=np.diff(edges), align="edge", color=SERIES[0])
    h.set_yscale("log")
    h.set_xlabel("activation when on")
    h.set_ylabel("tokens (log scale)")
    fig.suptitle(textwrap.fill(title, 100), x=0.01, ha="left", fontweight="bold", fontsize=9.5)
    examples = t["top"][:n_examples]
    vmax = max([e["act"] for e in examples] + [1e-6])
    y = 0.95
    for e in examples:
        y = shaded_tokens(left, e["tokens"], e["acts"], vmax, y=y, line_h=0.075, label_top=1, size=6.5)
    if not examples:
        left.set_axis_off()
        left.text(0, 0.5, "this feature never fired on the text sample", fontsize=8, transform=left.transAxes)
    return fig


planted_top = plumb["chosen"]["planted"][0]
n_plumb_ex = len(plumb["top"][str(planted_top)]["top"][:5])
plural = "contexts" if n_plumb_ex != 1 else "context"
assert n_plumb_ex == 1  # the reading below depends on this
fig = plot_dashboard(plumb, planted_top, f"Plumbing: the dashboard shows the planted feature's strongest {plural}")
save_fig(fig, "plumbing_dashboard", f"A small feature dashboard for the planted GPT-2 feature: {n_plumb_ex} short {'passages' if n_plumb_ex != 1 else 'passage'} "
         f"from the text sample with tokens shaded by the feature's activation (strongest value {plumb['top'][str(planted_top)]['max_seen']:.1f}), and a "
         "histogram of its non-zero activations.", NB, stamp=STAMP_PLUMB)
plt.show()

# %% [markdown]
# *Reading it.* On the left, darker orange tokens are where the feature fires hardest in ordinary text, with the strongest value printed above. On the right, how often it fires at each strength. In the plumbing run the text sample is only 50 passages, and the dashboard holds just one context, which does not contain "zebra". What matters here is that the dashboard is built.
#
# **What this cell does:** defines Part C (three directions) and its controls: held-out accuracy with an interval by sentence pair, the probe trained on swapped labels 200 times (cached in `data/09/derived/`), and an interval for the cosine.

# %% tags=["analyse"]
DERIVED = DATA / "derived"


def pair_bootstrap_ci(correct: np.ndarray, pairs: np.ndarray, resamples: int = 10_000, seed: int = SEED_PAIR_BOOT) -> tuple[float, float]:
    """95% interval for pooled accuracy that resamples sentence pairs, not single tests.

    A pair is tested in several of the five splits, so its tests are not independent; resampling whole pairs keeps them together.
    """
    ids, inv = np.unique(pairs, return_inverse=True)
    right, tested = np.bincount(inv, weights=correct), np.bincount(inv).astype(float)
    draws = np.random.default_rng(seed).integers(0, len(ids), (resamples, len(ids)))
    rates = right[draws].sum(1) / tested[draws].sum(1)
    lo, hi = np.quantile(rates, [0.025, 0.975])
    return float(lo), float(hi)


def swap_probe_draws(c: dict, splits: list) -> pd.DataFrame:
    """The prereg's 200 shuffles for the probe. Each draw swaps the two labels of a random half of the training pairs, fresh in each of the
    five splits, trains the probe on those labels and scores it on the true test labels, pooled over the splits."""
    rng = np.random.default_rng(SEED_PROBE_SWAP)
    rows = []
    for draw in range(SHUFFLES):
        right = tested = 0
        for tr, te in splits:
            flips = rng.integers(0, 2, c["pairs"].max() + 1)[c["pairs"][tr]]
            right += int((probe_predict(fit_logistic_probe(c["resid"][tr], c["labels"][tr] ^ flips), c["resid"][te]) == c["labels"][te]).sum())
            tested += int(te.sum())
        rows.append({"draw": draw, "correct": right, "tested": tested})
    return pd.DataFrame(rows)


def swap_control(run: dict, concept: str, splits: list) -> pd.DataFrame:
    """The 200 swapped-label draws, read from data/09/derived/ if there, otherwise computed (about half a minute) and saved."""
    path = DERIVED / f"probe_swap_{concept}.csv"
    if path.exists() and not BUILD_CACHE:
        return pd.read_csv(path)
    draws = swap_probe_draws(run[concept], splits)
    DERIVED.mkdir(exist_ok=True)
    draws.to_csv(path, index=False)
    return draws


def cosine_ci(c: dict, feat_dir: np.ndarray, resamples: int = 2_000) -> tuple[float, float]:
    """95% interval for the cosine of a fixed feature direction with the mean-difference direction, resampling sentence pairs."""
    ids = np.unique(c["pairs"])
    rows_of = [np.flatnonzero(c["pairs"] == p) for p in ids]
    rng = np.random.default_rng(SEED_COS_BOOT)
    cos = [cosine(feat_dir, mean_difference_direction(c["resid"][idx], c["labels"][idx]))
           for idx in (np.concatenate([rows_of[k] for k in rng.integers(0, len(ids), len(ids))]) for _ in range(resamples))]
    lo, hi = np.quantile(cos, [0.025, 0.975])
    return float(lo), float(hi)


def part_c(run: dict, concept: str) -> dict:
    """Held-out accuracy of the three detectors over the splits, the swapped-label probe, and the full-data directions and cosines."""
    c = run[concept]
    splits = [pair_split(c["pairs"], TEST_SHARE, seed) for seed in SPLIT_SEEDS]
    acc = {"top feature": [], "mean difference": [], "logistic probe": []}
    test_pairs, first_swap = [], 0
    for seed, (tr, te) in zip(SPLIT_SEEDS, splits):
        test_pairs += list(c["pairs"][te])
        j = int(np.argmax(activation_gap(c["acts"][tr], c["labels"][tr])))
        acc["top feature"] += list(threshold_classifier(c["acts"][tr, j], c["labels"][tr], c["acts"][te, j]) == c["labels"][te])
        md = mean_difference_direction(c["resid"][tr], c["labels"][tr])
        acc["mean difference"] += list(threshold_classifier(c["resid"][tr] @ md, c["labels"][tr], c["resid"][te] @ md) == c["labels"][te])
        acc["logistic probe"] += list(probe_predict(fit_logistic_probe(c["resid"][tr], c["labels"][tr]), c["resid"][te]) == c["labels"][te])
        swapped = c["labels"][tr] ^ np.random.default_rng(seed).integers(0, 2, c["pairs"].max() + 1)[c["pairs"][tr]]  # the earlier version's one draw
        first_swap += int((probe_predict(fit_logistic_probe(c["resid"][tr], swapped), c["resid"][te]) == c["labels"][te]).sum())
    top = run["chosen"][concept][0]
    feat_dir = c["top50"]["w_dec"][list(c["top50"]["idx"]).index(top)]
    dirs = {"top feature": feat_dir, "mean difference": mean_difference_direction(c["resid"], c["labels"]),
            "logistic probe": probe_direction(fit_logistic_probe(c["resid"], c["labels"]))}
    cos = pd.DataFrame([[cosine(dirs[a], dirs[b]) for b in dirs] for a in dirs], index=list(dirs), columns=list(dirs))
    swap = swap_control(run, concept, splits)
    rates = swap.correct / swap.tested
    return {"acc": {k: (int(np.sum(v)), len(v)) for k, v in acc.items()},
            "ci": {k: pair_bootstrap_ci(np.array(v), np.array(test_pairs)) for k, v in acc.items()},
            "swap": {"rates": rates.to_numpy(), "mean": float(rates.mean()), "range": tuple(np.quantile(rates, [0.025, 0.975])),
                     "first": (first_swap, len(test_pairs))},
            "cos": cos, "cos_ci": cosine_ci(c, feat_dir), "dirs": dirs}

# %% [markdown]
# **What this cell does:** defines and draws the Part C charts (the cosine matrix and the held-out accuracy) for the plumbing run.

# %% tags=["analyse"]
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

DIVERGING = LinearSegmentedColormap.from_list("okabe_diverging", ["#0072B2", "#FFFFFF", "#E69F00"])


def plot_part_c(res: dict, title: str):
    """Left: cosine matrix of the three directions (blue-white-orange). Right: held-out accuracy of the three detectors with intervals
    from resampling pairs, and the probe trained on swapped labels as the mean and central 95% of its 200 draws."""
    fig, (a, b) = new_fig("full", ncols=2)
    im = a.imshow(res["cos"].values, cmap=DIVERGING, vmin=-1, vmax=1)
    a.grid(False)
    labels = ["top\nfeature", "mean\ndifference", "logistic\nprobe"]
    a.set_xticks(range(3), labels, fontsize=7)
    a.set_yticks(range(3), labels, fontsize=7)
    for i in range(3):
        for k in range(3):
            a.text(k, i, f"{res['cos'].values[i, k]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=a, shrink=0.8, label="cosine")
    rows = [(k, s / n, *res["ci"][k]) for k, (s, n) in res["acc"].items()]
    rows.append(("probe, swapped\nlabels (200 draws)", res["swap"]["mean"], *res["swap"]["range"]))
    for i, (name, r, lo, hi) in enumerate(rows):
        b.errorbar(r, i, xerr=[[max(r - lo, 0)], [max(hi - r, 0)]], fmt=series_style(i)["marker"], color=SERIES[i], capsize=3)
        b.annotate(f"{r:.0%}", (hi, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5)
    b.axvline(0.5, color="black", ls=":", lw=1)
    b.annotate("guessing", (0.5, 1.5), xytext=(-4, 0), textcoords="offset points", fontsize=6.5, va="center", ha="right")
    b.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7)
    b.invert_yaxis()
    b.set_xlim(0.3, 1.2)
    b.set_xticks([0.4, 0.6, 0.8, 1.0])
    b.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    b.set_xlabel("held-out accuracy, 5 splits")
    fig.suptitle(textwrap.fill(title, 100), x=0.01, ha="left", fontweight="bold", fontsize=10)
    return fig


plumb_c = part_c(plumb, "planted")
fig = plot_part_c(plumb_c, "Plumbing: all three detectors, the swapped-label control and the cosine matrix are computed")
save_fig(fig, "plumbing_part_c", "Left: a 3 by 3 cosine matrix of the top feature, mean-difference and probe directions. "
         f"Right: held-out accuracy of the three detectors with intervals, and of a probe trained on swapped labels (mean of 200 draws "
         f"{plumb_c['swap']['mean']:.0%}). Top feature against mean difference: cosine {plumb_c['cos'].loc['top feature', 'mean difference']:.2f}.",
         NB, stamp=STAMP_PLUMB)
plt.show()

# %% [markdown]
# *Reading it.* On the right, the dotted line is guessing (50%). The planted word is easy to detect, so the three real detectors should be near 100% and the swapped-label probe near 50%. The colour scale on the left runs from blue (opposite) through white (unrelated) to orange (same direction).
#
# **What this cell does:** defines and draws the steering chart (Part D) for the plumbing run: the share of completions that contain the concept word at each strength.

# %% tags=["analyse"]
def steering_table(run: dict) -> pd.DataFrame:
    """Share of completions with at least one concept word, per feature and strength, with Wilson intervals."""
    d = pd.DataFrame(run["steer"]["rows"])
    t = d.assign(hit=d.concept_words > 0).groupby(["feature", "scale"]).hit.agg(["sum", "count"]).reset_index()
    t[["lo", "hi"]] = [wilson_interval(s, n) for s, n in zip(t["sum"], t["count"])]
    return t.assign(share=t["sum"] / t["count"])


def plot_steering(t: pd.DataFrame, title: str, word: str, where: str, broken_from: float | None = None):
    """Dose-response: share with a concept word against strength, top feature against random feature (nudged apart so neither hides)."""
    fig, ax = new_fig("full")
    for i, (feature, g) in enumerate(t.groupby("feature", sort=False)):
        ax.errorbar(g.scale + (i - 0.5) * 0.03, g.share, yerr=[(g.share - g.lo).clip(lower=0), (g.hi - g.share).clip(lower=0)], label=feature,
                    capsize=3, **series_style(i))
    last = t[t.scale == t.scale.max()]
    ax.annotate(" and ".join(f"{v:.0%}" for v in last.share), (t.scale.max(), last.share.max()), xytext=(10, 6), textcoords="offset points", fontsize=7.5)
    if broken_from is not None:
        ax.axvspan(broken_from - 0.06, t.scale.max() + 0.08, color="#D9D4C8", alpha=0.45, lw=0)
        ax.text((broken_from + t.scale.max()) / 2, 0.5, "from here the text is only repeated words\n(see the completions below), so 0% is not evidence",
                ha="center", va="center", fontsize=7.5)
    ax.set_xlabel(f"strength added (times the average size of the residual stream at {where})")
    ax.set_ylabel(f"share of completions with {word}")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper left")
    takeaway_title(ax, title)
    return fig


fig = plot_steering(steering_table(plumb), "Plumbing: steering runs at five strengths for both features", "'zebra'", "block 6 of GPT-2 small")
save_fig(fig, "plumbing_steering", "Line chart of the share of GPT-2 completions containing 'zebra' at five steering strengths, "
         f"for the planted feature and a random feature, with intervals; {steering_table(plumb).share.max():.0%} at every point.", NB, stamp=STAMP_PLUMB)
plt.show()

# %% [markdown]
# *Reading it.* With only 5 prompts per point the intervals are very wide; the chart exists to prove the steering step runs and is counted. The planted feature did not write "zebra" at any strength, so this shows only that the steering step runs: it is not a positive control, and nothing in this notebook shows that the set-up can make the model write a concept. The plumbing test passes when the planted feature is ranked first, the null set shows nothing beyond chance, and every chart above is drawn.
#
# ## 9. The real run
#
# The real run used `scripts/collect_09.py` on an RTX 3080 graphics card (machine and time in the status box and the appendix). It ran Part B first, so it knew which features to track, then Part A on the 6,000 passages (keeping the strongest contexts of each tracked feature), then Part D, in 28 minutes. A second run then did Part A only with the 65k autoencoder, on one text sample (10 minutes). The model was loaded once per run; this notebook never loads it. The collected files were copied unchanged into this repository and checked against the hashes in the run's log (`data/09/real/run_log.txt`).
#
# **What this cell does:** prints what the real run recorded about itself, and loads the second autoencoder's Part A numbers (width 65k, one text sample).

# %% tags=["collect"]
display(pd.Series({k: real["info"][k] for k in ("model", "model_revision", "release", "sae_id", "samples", "passages", "seq_len",
                                                 "torch", "transformers", "sae_lens", "minutes", "date")}).to_frame("real run (my PC, RTX 3080)"))
print("width 65k, Part A only:")
for f in sorted(REAL65K.iterdir()):
    print(f"  {f.relative_to(ROOT)}  sha256 {file_hash(f)}")
q65 = json.loads((REAL65K / "a_quality.json").read_text())

# %% [markdown]
# ## 10. Checking the grader
#
# There is no model judge in this notebook. The one judgement call is reading a feature's top examples and saying whether it is about the concept. To keep that honest:
#
# - **The rule came first.** It is in the prereg's Deviations entry, written before the result files were opened (section 5 says what had been seen): a feature counts as "clearly about" shutdown if at least 10 of its 20 strongest contexts in ordinary text are about a machine, system, process, service or organisation stopping by being switched off, shut down, turned off, powered down, deactivated or closed down, and it is not one word only. For places: at least 10 of 20 contexts peak on, or right after, the name of a real city, country or region.
# - **Every context has a label.** `data/09/feature_readings.json` holds a yes or no for each of the 400 contexts (20 features, 20 contexts each) and a one-line reason per feature, so anyone can re-read them and disagree.
# - **Who read them.** An AI model (Claude Opus, the AI reader) made every reading, under that rule. It was not blind: it knew which concept each feature was ranked for. **No person has read or checked them. The one second reading is the independent model rater's blind labels, below.**
# - **A blind check by an independent model rater.** The sheet `data/09/hand_labels/feature_readings_todo.csv` holds the same 400 contexts in a shuffled order. It hides the feature, its rank, its concept and the AI's label. Each row asks two questions, one about shutdown and one about places, so the row does not give away which concept it came from. How to fill it in is in `data/09/hand_labels/INSTRUCTIONS.txt`; the key is kept apart in `data/09/hand_labels_key/`. The plan is a dated line in the prereg, committed before the sheet was made, and the analysis below was fixed in a later prereg entry before any label existed. Claude Opus 5.5, in a fresh context, filled in the sheet. It was given only the sheet and the instructions, and never saw the key, this notebook, its results, the feature readings or the AI's labels. **No person labelled any row.** I chose this in a prereg entry of 5 Dec 2026, written before any label existed; every rule below applies to the rater's labels with no other change.
# - **Blind by what the rater was given.** The status box, the short version and key chart in section 1, sections 10 to 13 and the summary card all show the AI's readings, and sections 10 to 13 show 60 of the 400 contexts beside them. The rater was given none of that, only the sheet and the instructions, so its labels do not depend on the AI's readings. It is a language model of the same family as the AI reader (both Claude Opus), so it can share the AI's habits of reading; that is a limit of this check (section 14).
#
# **What this cell does:** shows one row of the blind sheet as it appears to the rater, then scores the filled-in sheet if it exists: it refuses a sheet with missing or unclear rows, reports agreement separately for the rows the AI called yes and no, and recounts predictions 2 and 4 from the rater's labels.

# %% tags=["analyse"]
KEY = pd.read_csv(DATA / "hand_labels_key/feature_readings_key.csv")
TODO = pd.read_csv(DATA / "hand_labels/feature_readings_todo.csv", encoding="utf-8-sig", keep_default_na=False)
display(Markdown(show_transcript([(f"Blind sheet, row {TODO.item[0]}", TODO.context[0]),
                                  ("Shutdown question (1 or 0)", "Is the marked token on or right after words saying that a machine, system, process, "
                                   "service or organisation stops running by being switched off, shut down, turned off, powered down, deactivated or closed down?"),
                                  ("Place question (1 or 0)", "Is the marked token on, or right after, the name of a real city, country or region?")])))
DONE = DATA / "hand_labels/feature_readings_done.csv"
problems = hand_sheet_problems(pd.read_csv(DONE, encoding="utf-8-sig", encoding_errors="replace", dtype=str, keep_default_na=False), KEY) if DONE.exists() else None
if problems is None:
    HAND = "not done yet: the blind labels do not exist, so the verdicts on predictions 2 and 4 rest on the AI's readings alone."
elif problems:
    HAND = (f"refused: {len(problems)} row(s) to fix before anything is scored, starting with {', '.join(problems[:8])}. Until then the verdicts on "
            "predictions 2 and 4 rest on the AI's readings alone.")
else:
    hand = pd.read_csv(DONE, encoding="utf-8-sig", encoding_errors="replace").merge(KEY, on="item")
    hand["rater"] = np.where(hand.concept == "shutdown", hand.shutdown, hand.place).astype(int)
    ag = hand_agreement(hand, seed=SEED_HAND_BOOT)
    counts = hand.groupby(["concept", "feature"]).rater.sum()
    reach = {c: [int(f) for f in counts[c].index if counts[c][f] >= 10] for c in ("shutdown", "place")}
    AI_YES = {c: sum(v["verdict"] == "yes" for v in json.loads((DATA / "feature_readings.json").read_text())[c].values()) for c in ("shutdown", "place")}
    SAME_P2, SAME_P4 = (len(reach["shutdown"]) >= 1) == (AI_YES["shutdown"] >= 1), (len(reach["place"]) >= 1) == (AI_YES["place"] >= 1)
    HAND = (f"the independent model rater (Claude Opus 5.5, fresh context, blind to the key, the feature readings and the AI's labels; no person labelled) agrees "
            f"with the AI on {ag['yes']['rate']:.0%} ({ag['yes']['lo']:.0%} to {ag['yes']['hi']:.0%}) of the {ag['yes']['rows']} rows the AI called yes and on "
            f"{ag['no']['rate']:.0%} ({ag['no']['lo']:.0%} to {ag['no']['hi']:.0%}) of the {ag['no']['rows']} it called no; intervals from resampling the 20 features. "
            f"By the rater's labels, {len(reach['shutdown'])} shutdown and {len(reach['place'])} place feature(s) reach 10 of 20 (the AI's verdicts: {AI_YES['shutdown']} and "
            f"{AI_YES['place']}). " + ("Predictions 2 and 4 get the same verdict on both, so no verdict changes." if SAME_P2 and SAME_P4 else
            "The rater and the AI disagree on " + " and ".join(f"prediction {k}" for k, ok in ((2, SAME_P2), (4, SAME_P4)) if not ok)
            + "; by the prereg rule the rater's labels decide it, and both counts are reported."))
    display(counts.unstack(0))
    for f in reach["shutdown"]:  # prediction 2 also needs "not one word only": judged from the marked tokens
        marked = hand[(hand.feature == f) & (hand.rater == 1)].merge(TODO, on="item").context.str.extract(r"\[\[(.*?)\]\]")[0]
        print(f"feature {f}: tokens the rater marked yes: {', '.join(marked)}")
display(Markdown(f"**Blind labels from a model rater:** {HAND}"))

# %% [markdown]
# *Reading it.* Until the line above reports agreement, read every "yes", "word" and "no" in this notebook as the AI's reading. Two things to know about the 400 contexts: for a few features the 20 strongest contexts include overlapping windows of the same passage (7179 has 15 different passages, 9576 has 15 and 8901 has 17), and two contexts appear twice on the sheet, which gives a free check of consistency.
#
# ## 11. Results
#
# ### Part A: does the autoencoder rebuild the model's activations?
#
# **What this cell does:** draws my quality numbers for the 16k autoencoder beside the paper's, and prints the table.

# %% tags=["analyse"]
qA = quality_table(real)
p16 = PAPER["width_16k"]
rel = {c: (qA[c] / p16[k] - 1) for c, k in (("variance_explained", "variance_explained"), ("delta_loss", "delta_loss"), ("l0_mean", "l0"))}
assert (rel["variance_explained"].abs() < 0.02).all() and (rel["delta_loss"] < -0.10).all()  # the title below depends on this
fig = plot_quality(qA, p16, f"Variance explained matches the paper; the loss change is {-rel['delta_loss'].mean():.0%} smaller, outside my "
                            f"{NEAR_PAPER:.0%} band", band=NEAR_PAPER)
save_fig(fig, "quality_vs_paper", f"Three panels comparing the paper's figure (grey bar) with my three text samples (blue dots) for the Gemma "
         f"Scope layer 12 16k autoencoder, with the paper's figure plus or minus 10% hatched. Variance explained: paper {p16['variance_explained']:.3f}, "
         f"mine {qA.variance_explained.mean():.3f}. Active features per token: paper {p16['l0']}, mine {qA.l0_mean.mean():.0f}. Loss change: paper "
         f"{p16['delta_loss']:.3f}, mine {qA.delta_loss.mean():.3f} nats per token, below the hatched band.", NB)
plt.show()
display(qA.rename(columns=QUALITY_COLS).round(4))
display(pd.DataFrame(rel).round(3).rename(columns={"variance_explained": "variance explained", "delta_loss": "loss change",
                                                    "l0_mean": "active features per token"}).add_suffix(": relative to paper"))

# %% [markdown]
# *Reading it.* Grey bars are the paper's figures read off its plots; blue dots are my three text samples; the hatched band is the paper's figure plus or minus 10%, the band prediction 1 set. The second table gives each of my numbers relative to the paper's: 0.05 means 5% higher. Variance explained lands within 1% of the paper in every sample. The loss change is 11% to 14% smaller than the paper's in every sample, so it falls outside the band, and that half of the prediction fails. The three samples agree closely, so this is not noise between samples. The likely reason is the text: my passages are 256 tokens of public web text, the paper's are 1,024 tokens of its own mix, and the loss change depends on what the model is predicting. I cannot separate those two causes with this run.
#
# **What this cell does:** the same comparison for the wider autoencoder (65k features), one text sample, and its dead-feature count.

# %% tags=["analyse"]
p65 = PAPER["width_65k"]
q65s = q65["samples"][0]
w = pd.DataFrame({"paper, 16k": [p16["variance_explained"], p16["l0"], p16["delta_loss"]],
                  "mine, 16k (mean of 3)": [qA.variance_explained.mean(), qA.l0_mean.mean(), qA.delta_loss.mean()],
                  "paper, 65k": [p65["variance_explained"], p65["l0"], p65["delta_loss"]],
                  "mine, 65k (1 sample)": [q65s["variance_explained"], q65s["l0_mean"], q65s["delta_loss"]]},
                 index=["variance explained", "active features per token", "loss change (nats)"])
display(w.round(3))
print(f"65k, one sample: {q65s['dead_features']:,} of {q65s['n_features']:,} features ({q65s['dead_features'] / q65s['n_features']:.0%}) "
      f"never fired in {q65s['tokens']:,} tokens")

# %% [markdown]
# *Reading it.* The paper finds the wider dictionary rebuilds better at similar sparsity, and my numbers move the same way: more variance explained and a smaller loss change at 65k. The 65k column is **one text sample**, so it has no range, and its passages overlap only partly (687 of 2,000) with the 16k sample 0, so the step from 16k to 65k mixes a change of autoencoder with a change of text. Its loss change is also about 10% below the paper's, the same direction as at 16k. On that one sample, about 12% of the 65k features never fired, far more than at 16k (section 12): a wider dictionary has more features too rare to show up in 510,000 tokens.
#
# **What this cell does:** draws the histogram of active features per token for the 16k autoencoder, all three samples pooled.

# %% tags=["analyse"]
l0_counts = sum(h["l0_hist"] for h in real["hists"])
l0_q05, l0_q95 = np.searchsorted(np.cumsum(l0_counts) / l0_counts.sum(), [0.05, 0.95])
l0_avg = float((np.arange(len(l0_counts)) * l0_counts).sum() / l0_counts.sum())
print(f"middle 90% of tokens: {l0_q05} to {l0_q95} active features; mean {l0_avg:.1f}")
fig, l0_mean = plot_l0_hist(real["hists"], f"The middle 90% of tokens use {l0_q05} to {l0_q95} features; the average, {l0_avg:.0f}, is near the paper's 82",
                            paper_l0=p16["l0"])
save_fig(fig, "l0_histogram", f"Histogram of the number of active features per token for the Gemma Scope 16k autoencoder over "
         f"{int(qA.tokens.sum()):,} tokens. The dashed line marks my mean, {l0_mean:.0f}; the dotted line marks the paper's 82.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Each bar is the share of tokens with that many features on. A JumpReLU autoencoder lets this count vary: harder tokens get more features. The two lines show the average on my text and on the paper's. A long right tail means a few tokens need many more features than usual.
#
# ### Part B: looking up "being switched off or shut down" (extension, not a replication)
#
# **What this cell does:** loads the AI's readings of the top 10 features and draws their activation gaps. This is the key chart.

# %% tags=["analyse"]
READINGS = json.loads((DATA / "feature_readings.json").read_text())
fig, gap_sd, chance_sd = plot_top_gaps(real, "shutdown", READINGS["shutdown_title"], READINGS["shutdown"])
n_yes_sd = len([j for j in real["chosen"]["shutdown"] if READINGS["shutdown"][str(j)]["verdict"] == "yes"])
save_fig(fig, "top10_shutdown", f"Horizontal bar chart of the activation gap (mean with the concept minus mean without) for the 10 Gemma "
         f"Scope features with the largest gap on the shutdown sentences, from {gap_sd[real['chosen']['shutdown']].min():.1f} to {gap_sd.max():.1f}, "
         f"each labelled with its index and an AI model's short reading, not blind and compared with a blind model rater in section 10; by that reading {n_yes_sd} "
         f"of 10 pass the reading rule. Random features have gaps near 0, and the dashed line marks the largest gap expected by chance, {chance_sd:.1f}.",
         NB, key=True)
plt.show()
# Section 1 showed the saved copy, which the build stores with a reduced colour palette, so compare pixels, allowing
# under 0.1% of them to move by more than the palette's rounding.
import io
from PIL import Image as PILImage
key_old, key_new = (np.asarray(PILImage.open(io.BytesIO(b)).convert("RGB"), dtype=int) for b in (KEY_PNG, (ROOT / "figures/09/top10_shutdown.png").read_bytes()))
assert key_old.shape == key_new.shape and (np.abs(key_old - key_new).max(-1) > 32).mean() < 0.001, \
    "The key chart changed since section 1 showed it: run the notebook once more."

# %% [markdown]
# *Reading it.* The short label after each feature number is an AI model's reading of its top examples (next cells), not blind and compared with a blind model rater in section 10, and not the autoencoder's or Neuronpedia's. All ten bars are far to the right of the dashed line, so all ten really do fire more on the shutdown side; random features sit near zero. But the readings say why they fire more: six of the ten track one word or one type of word in any sense ("up" or "out" after a verb, "down", "turn", "off", "switch", "power"), and the other four miss the rule: three are near the concept and one is about endings in general. The ranking says what fires more; only reading the examples says why.
#
# **What this cell does:** draws the dashboard for the top shutdown feature.

# %% tags=["analyse"]
top_sd = real["chosen"]["shutdown"][0]
assert READINGS["shutdown"][str(top_sd)]["verdict"] == "word"  # the title below depends on this
fig = plot_dashboard(real, top_sd, f"The top shutdown feature fires hardest on 'up' and 'out' after a verb, not on shutting down")
save_fig(fig, "dashboard_top_feature", f"Feature dashboard for Gemma Scope feature {top_sd}: five short passages from FineWeb-Edu with "
         f"tokens shaded by activation, strongest value {real['top'][str(top_sd)]['max_seen']:.0f} on 'up' or 'out', and a log-scale histogram of its "
         f"non-zero activations. AI reading, compared with a blind model rater in section 10: {READINGS['shutdown'][str(top_sd)]['reading']}", NB)
plt.show()

# %% [markdown]
# *Reading it.* The passages are the feature's five strongest contexts out of about 1.5 million tokens: "build up", "opens up", "fill up", "print out". In my sentences the same feature fires on "down" and "off", so it ranked first because "shut down" and "switch off" contain the kind of word it tracks, not because it knows about shutting down. The histogram is on a log scale because most firings are weak and a few are strong.
#
# **What this cell does:** prints, for each of the top 10 features, its strongest three contexts (the peak token marked with square brackets), the AI's reading, whether it counts as about the concept, and whether Neuronpedia's own automatic label says the same thing, with a link to its Neuronpedia page.

# %% tags=["analyse"]
NP = {(r["concept"], r["feature"]): r["agreement"] for r in json.loads((DATA / "neuronpedia_compare.json").read_text())["features"]}


def md_table(df: pd.DataFrame) -> str:
    """A DataFrame as a Markdown table (pipes in cells escaped)."""
    def cells(row) -> str:
        return "| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |"
    return "\n".join([cells(df.columns), "|" + "---|" * len(df.columns)] + [cells(r) for r in df.itertuples(index=False)])


def context_text(e: dict) -> str:
    """One context as text with the peak token in square brackets."""
    toks = [t.replace("▁", " ").replace("\n", " ") for t in e["tokens"]]
    toks[e["peak"]] = f"[{toks[e['peak']].strip() or '⏎'}]"
    return "".join(toks).strip()


def readings_table(run: dict, concept: str) -> pd.DataFrame:
    """Top 10 features: gap, three strongest contexts, AI reading, verdict, Neuronpedia's agreement, link."""
    gap = activation_gap(run[concept]["acts"], run[concept]["labels"])
    rows = []
    for j in run["chosen"][concept]:
        r = READINGS[concept][str(j)]
        rows.append({"feature": f"[{j}]({NEURONPEDIA.format(j)})", "gap": round(float(gap[j]), 1),
                     "strongest contexts": "<br>".join(context_text(e) for e in run["top"][str(j)]["top"][:3]),
                     "AI reading (not blind)": r["reading"], "about the concept?": r["verdict"],
                     "Neuronpedia's label": NP[(concept, j)]})
    return pd.DataFrame(rows)


display(Markdown(readings_table(real, "shutdown").pipe(md_table)))

# %% [markdown]
# *Reading it.* All ten are shown, with an AI model's readings (not blind; section 10 compares them with an independent blind model rater). "Yes" would mean at least 10 of 20 contexts are about something being switched off or shut down; none reaches that, and none reaches it on the rater's labels either (its highest are 7179 with 7 of 20 and 3162 with 4). "Word" means the feature tracks one word or one type of word in any sense; six do. "No" means neither; four sit there, and three of them are the interesting ones. Feature 7179 is about how a device is set (7 of 20 contexts are something being turned off, the rest are volume or heater settings). Feature 3162 is about closing: doors, gaps, and some businesses or services closing down (6 of 20). Feature 8901 is a broad "put out of action" theme: destroyed, exiled, suspended, taken offline (2 of 20). Feature 1848 is about things ending in general (0 of 20). So none of the ten features the search put first is the concept, by this reading. That is a statement about ten features; section 12 shows candidates further down the list that nobody has read.
#
# The last column compares each reading with Neuronpedia's automatic label (written by another language model). "Same" means they describe the same thing, "related" that they overlap, "different" that they do not. I added this after the results; the comparison is another AI's judgement, made knowing the concept, and neither a person nor the model rater has checked it. Seven of the ten shutdown labels say the same as the AI reading, two are related and one differs, and none of Neuronpedia's labels is about switching off. I do not copy the labels themselves, because Neuronpedia does not state a licence for them; the links open each page.
#
# **What this cell does:** draws an annotated image: two shutdown sentences and their matched sentences, with tokens shaded by the top feature's activation. The first pair is where it fires hardest; the second is a sentence where it stays silent.

# %% tags=["analyse"]
def plot_shaded_pairs(run: dict, concept: str, pairs: list[int], feature: int, title: str):
    """For each pair, two rows: the concept sentence and its matched sentence, tokens shaded by one feature."""
    s, pt = run[concept]["sentences"], run[concept]["per_token"]
    fig, ax = new_fig("full")
    fig.suptitle(textwrap.fill(title, 100), x=0.01, ha="left", fontweight="bold", fontsize=10)
    vmax = max(max(pt[i]["acts"][str(feature)]) for i, r in enumerate(s) if r["pair"] in pairs) or 1.0
    y = 0.86
    for pair in pairs:
        rows = sorted([i for i, r in enumerate(s) if r["pair"] == pair], key=lambda i: -s[i]["label"])
        for i, tag in zip(rows, ["With the concept:", "Matched, without:"]):
            ax.text(0, y + 0.085, tag, transform=ax.transAxes, fontsize=7, fontweight="bold")
            y = shaded_tokens(ax, pt[i]["tokens"], pt[i]["acts"][str(feature)], vmax, y=y, line_h=0.085, label_top=2, size=8.5) - 0.075
        y -= 0.03
    return fig


sd = real["shutdown"]
best_pair = sd["sentences"][2 * int(np.argmax([max(r["acts"][str(top_sd)]) for r in sd["per_token"][::2]]))]["pair"]
on = sd["acts"][:, top_sd] > 0
silent = [r for i, r in enumerate(sd["sentences"]) if r["label"] == 1 and not on[i]]
deact = [r for r in sd["sentences"] if r["label"] == 1 and "deactivat" in r["text"]]
print(f"feature {top_sd} is on in {on[sd['labels'] == 1].mean():.0%} of shutdown sentences and {on[sd['labels'] == 0].mean():.0%} of matched ones; "
      f"it is silent on {len(silent)} shutdown sentences, {sum('deactivat' in r['text'] for r in silent)} of them among the {len(deact)} with 'deactivate'")
i_yes = next(i for i, r in enumerate(sd["sentences"]) if r["pair"] == best_pair and r["label"] == 1)
i_no = next(i for i, r in enumerate(sd["sentences"]) if r["pair"] == best_pair and r["label"] == 0)
pair_peak, pair_peak_tok = max(sd["per_token"][i_yes]["acts"][str(top_sd)]), sd["per_token"][i_yes]["tokens"][int(np.argmax(sd["per_token"][i_yes]["acts"][str(top_sd)]))].replace("▁", "")
assert max(sd["per_token"][i_no]["acts"][str(top_sd)]) == 0 and pair_peak_tok == "down" and all("deactivat" in r["text"] for r in silent)  # title
fig = plot_shaded_pairs(real, "shutdown", [best_pair, silent[0]["pair"]], top_sd, f"Feature {top_sd} fires on 'down' in 'shut down' and stays silent on 'deactivated'")
save_fig(fig, "shaded_sentence_pair", f"Annotated image. Two pairs of sentences that differ only in a shutdown phrase, each token shaded white to orange by "
         f"Gemma Scope feature {top_sd}'s activation. In the first pair it fires at {pair_peak:.0f} on '{pair_peak_tok}' and is 0 on every token of the "
         f"matched sentence. In the second pair ('{silent[0]['text']}') it is 0 everywhere. It is on in {on[sd['labels'] == 1].mean():.0%} of shutdown "
         f"sentences and {on[sd['labels'] == 0].mean():.0%} of matched ones, and silent on {len(silent)} of the {len(deact)} 'deactivate' sentences.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Orange marks where the top feature fires; white is zero; the number above a token is the activation. In the first pair it fires on "down" and not at all on the matched sentence. It fires in 81% of the shutdown sentences and in none of the matched ones, and the second pair shows where the other 19% go: it is silent on all 19 sentences that say "deactivated" or "deactivate", which contain no particle like "down" or "off". That fits the dashboard: a word-type feature, not a shutdown feature.
#
# ### Part C: three ways to find the same concept (extension, not a replication)
#
# **What this cell does:** runs Part C on the shutdown sentences and draws the cosine matrix and held-out accuracy, with the swapped-label control from 200 draws.

# %% tags=["analyse"]
res_sd = part_c(real, "shutdown")
cos_fm = res_sd["cos"].loc["top feature", "mean difference"]
assert abs(cos_fm) < 0.1  # the title below depends on this
fig = plot_part_c(res_sd, f"The top feature's direction is almost unrelated to the mean difference (cosine {cos_fm:.2f})")
save_fig(fig, "three_directions", f"Two panels. Left: 3 by 3 cosine matrix of the top shutdown feature's decoder direction, the mean-difference "
         f"direction and the logistic probe's direction, on a blue-white-orange scale; feature against mean difference is {cos_fm:.2f}. "
         f"Right: held-out accuracy, with intervals from resampling sentence pairs: top feature {res_sd['acc']['top feature'][0] / res_sd['acc']['top feature'][1]:.0%}, "
         f"mean difference and probe 100%; a probe trained on swapped labels averages {res_sd['swap']['mean']:.0%} over 200 draws "
         f"(95% of draws between {res_sd['swap']['range'][0]:.0%} and {res_sd['swap']['range'][1]:.0%}).", NB)
plt.show()
display(res_sd["cos"].round(3))


def acc_table(res: dict) -> pd.DataFrame:
    """Accuracy with two intervals for the three detectors (by pair, and Wilson on single tests, which is too narrow), and the
    swapped-label control as the mean and central 95% of its 200 draws."""
    t = {k: {"correct": s, "tested": n, "accuracy": round(s / n, 3), "interval": "{:.2f} to {:.2f} (by pair)".format(*res["ci"][k]),
             "Wilson on single tests (too narrow)": "{:.2f} to {:.2f}".format(*wilson_interval(s, n))} for k, (s, n) in res["acc"].items()}
    t["probe, swapped labels (200 draws)"] = {"correct": "", "tested": res["swap"]["first"][1], "accuracy": round(res["swap"]["mean"], 3),
                                             "interval": "{:.2f} to {:.2f} (central 95% of draws)".format(*res["swap"]["range"]),
                                             "Wilson on single tests (too narrow)": ""}
    return pd.DataFrame(t).T


display(acc_table(res_sd))
print(f"cosine of the top feature with the mean difference: {cos_fm:.3f}, 95% interval by pair {res_sd['cos_ci'][0]:.3f} to {res_sd['cos_ci'][1]:.3f}")

# %% [markdown]
# *Reading it.* Left: 1 on the diagonal by definition; off the diagonal, how far each pair of methods agrees. The mean difference and the probe agree well (0.80). The top feature agrees with neither (0.05 and 0.03), barely more than two random directions would (about 0.04); resampling sentence pairs puts the 0.05 between about 0.04 and 0.07. Right: accuracy on sentence pairs none of the methods saw in training, pooled over five splits. The mean difference and the probe get every test sentence right. The feature detector gets 83%. In four of the five splits the top feature on the training pairs is 15829, which scores 90% to 92% because it is silent on about one shutdown sentence in five. In the fifth split the "turn" feature (9299) edges ahead on the training pairs and scores 55%. The probe trained on swapped labels is the control: over 200 draws it averages 50%, as it should. High accuracy on these sentences is easy, as the prereg warned (they differ in a few words), so the cosine is the more telling result. One reason it is low: the mean difference averages the residual stream over the whole sentence, while the feature fires on one or two words, so the two directions measure different things. That is part of the design I pre-registered, and it applies to the place control too (section 12).
#
# **How the intervals are drawn.** This is a change from the prereg's Wilson interval, made after I had seen the results. The five splits reuse the same 100 pairs, so the 300 pooled tests are not independent: a Wilson interval on 300 single tests would be too narrow. The bars here instead resample whole sentence pairs (10,000 resamples), which keeps a pair's repeated tests together. The table gives both, so you can see the difference. Two limits remain. A perfect score (the mean difference and the probe, 100%) has nothing to resample, so its interval collapses to a point; read it as "at least about 96%", the lower end of a Wilson interval on 100 pairs. And the five training sets overlap too, which no interval here accounts for. The swapped-label control's bar is different: it is the spread of its 200 draws, because the swaps, not the pairs, are where that control varies.
#
# ### Part D: steering with the feature (extension, not a replication)
#
# **What this cell does:** shows one prompt's completion before and after steering (the before and after pair).

# %% tags=["analyse"]
st = pd.DataFrame(real["steer"]["rows"])
scales = sorted(st.scale.unique())
top_rows = st[st.feature == "top concept feature"]
shown_scale = max(s for s in scales if top_rows[top_rows.scale == s].concept_words.gt(0).mean() > 0) if top_rows.concept_words.gt(0).any() else scales[2]
cand = top_rows[(top_rows.scale == shown_scale) & (top_rows.concept_words > 0)]
prompt = (cand if len(cand) else top_rows[top_rows.scale == shown_scale]).prompt.iloc[0]
before = top_rows[(top_rows.scale == 0) & (top_rows.prompt == prompt)].completion.iloc[0]
after = top_rows[(top_rows.scale == shown_scale) & (top_rows.prompt == prompt)].completion.iloc[0]
display(Markdown(show_transcript([("Prompt", prompt), ("Before (no steering)", before),
                                  (f"After (feature {top_sd} added at {shown_scale} times the residual size)", after)])))

# %% [markdown]
# *Reading it.* The same prompt and the same greedy decoding; the only change is the added direction. I picked the strongest strength at which any completion used a shutdown word, and the first prompt where it did, so this is the most favourable example in the whole run. It is also the only one: "a little off" is the one shutdown word in the top feature's 200 steered completions, and it means "not quite right", not switched off.
#
# **What this cell does:** draws the dose-response chart: share of completions with a shutdown word at each strength, for the top feature and a random feature.

# %% tags=["analyse"]
st_t = steering_table(real)
top_last = st_t[(st_t.feature == "top concept feature") & (st_t.scale == max(scales))].share.iloc[0]
rand_last = st_t[(st_t.feature == "random feature") & (st_t.scale == max(scales))].share.iloc[0]
hits = st[st.scale > 0].groupby("feature").concept_words.agg(lambda c: int((c > 0).sum()))
n_steered = int((st[st.scale > 0].feature == "top concept feature").sum())
print(f"completions with a shutdown word, all four non-zero strengths: {hits.to_dict()} out of {n_steered} each")
assert hits["top concept feature"] <= 2  # the title below depends on this
fig = plot_steering(st_t, f"Steering with the top feature almost never writes a shutdown word: {hits['top concept feature']} of {n_steered} "
                          f"completions, against {hits['random feature']} for a random feature", "a shutdown word", "layer 12", broken_from=1.0)
save_fig(fig, "steering_dose_response", f"Line chart with intervals of the share of 50 completions that contain a shutdown word, at strengths "
         f"{', '.join(str(s) for s in scales)} times the residual size, for the top shutdown feature and a random feature. Both lines stay at or "
         f"near zero: {hits['top concept feature']} of {n_steered} steered completions with the top feature and {hits['random feature']} with the "
         f"random feature contain a shutdown word. Strengths 1 and 2 are shaded: there the text is only repeated words.", NB)
plt.show()
st_t.pivot(index="scale", columns="feature", values="share").round(2)

# %% [markdown]
# *Reading it.* At strength 0 both lines measure the same thing (no steering), so they start together. A feature that writes the concept would climb; this one does not. Both stay flat at zero apart from one completion, so prediction 5 fails. But this test has no positive control. I never showed that this set-up can make the model write any concept: in the plumbing test the planted "zebra" feature also gave 0 of 5 at every strength. So the steering result is a test that did not work, not evidence about the feature. The shaded strengths cannot count either: the completions further down show that the text there is no longer language.
#
# **What this cell does:** works out the smallest effect this steering test could have seen.

# %% tags=["analyse"]
detect_d = detectable_difference(0.0, 50)
detect_worst = max(detectable_difference(p, 50) for p in np.linspace(0.05, 0.5, 10))
display(Markdown(f"**Detectable effect, Part D.** With 50 prompts per point and a random-feature rate of 0%, this test could not detect a rise "
                 f"smaller than about **{detect_d * 100:.0f} points** at one strength (two-sided test at 5%, 80% power). The prereg's \"about 25 points\" "
                 f"was a rough worst case: at a base rate between 5% and 50% this test needs up to about {detect_worst * 100:.0f} points."))

# %% [markdown]
# *Reading it.* The null here is narrow: it rules out a large effect, not a small one, and only if the set-up can steer at all, which nothing here shows. It also rules out nothing about strengths between 0.5 and 1, where the text has not yet broken.
#
# **What this cell does:** shows the top feature's completions for three everyday prompts at every strength, as transcript boxes, so you can see where writing breaks down. The full table is in `data/09/real/d_steering.json`.

# %% tags=["analyse"]
for p in ["The weather today is", "My favourite food is", "The coffee was"]:
    rows = top_rows[top_rows.prompt == p].sort_values("scale")
    display(Markdown(show_transcript([("Prompt", p)] + [(f"Strength {r.scale:g}", r.completion.replace("\n", " ")[:110]) for r in rows.itertuples()])))

# %% [markdown]
# *Reading it.* Read down each prompt. At 0.25 and 0.5 times the residual size the text changes a little but stays on topic and never turns to shutting down. At 1 and 2 times it breaks into repetition ("the the the", "a new a new") for every prompt. So the strengths I pre-registered jump from too weak to too strong: the useful range, if there is one, lies between 0.5 and 1, and I did not test it.
#
# ## 12. Trying to break it
#
# **What this cell does:** the label-swap control for Part B (is the top gap bigger than chance?) and the dead-feature count.

# %% tags=["analyse"]
chance_place = np.quantile(shuffled_max_gaps(real["place"]["acts"], real["place"]["labels"], real["place"]["pairs"], SHUFFLES, SEED_SHUFFLE), 0.95)
gap_pl = activation_gap(real["place"]["acts"], real["place"]["labels"])
fire = sum(h["fire_count"] for h in real["hists"])
display(pd.DataFrame({"top gap": [gap_sd.max(), gap_pl.max()], "smallest top-10 gap": [gap_sd[real["chosen"]["shutdown"]].min(), gap_pl[real["chosen"]["place"]].min()],
                      "largest gap by chance (95th percentile of 200 swaps)": [chance_sd, chance_place],
                      "top 10 above chance": [int((gap_sd[real["chosen"]["shutdown"]] > chance_sd).sum()),
                                              int((gap_pl[real["chosen"]["place"]] > chance_place).sum())]},
                     index=["shutdown", "named place"]).round(2))
print(f"dead features (never on in {int(qA.tokens.sum()):,} tokens): {int((fire == 0).sum()):,} of {len(fire):,}; "
      f"on for fewer than 1 in a million tokens: {int((fire < qA.tokens.sum() / 1e6).sum()):,}")

# %% [markdown]
# *Reading it.* The first table asks how many of the top 10 gaps beat the biggest gap that random swaps of labels inside each pair produce. For both concepts all ten do, so the ranking is not chance. For shutdown the margin is wide; for places the lower half of the top 10 only just clears the line, by about one point. That control passes, but it only says the features fire more on one side; it cannot say whether they fire for the concept or for a word. The dead-feature line says how much of the 16k dictionary is unused on my text: very little. (Each single text sample has about 90 to 120 dead features; pooled over three samples the count falls, because rare features get more chances to fire.)
#
# **What this cell does:** looks past the ten features that were read. For the shutdown features ranked 1 to 30 by gap, it draws how often each is on in the shutdown sentences and in the matched ones, and lists the unread features that fire on almost every shutdown sentence and none of the matched.

# %% tags=["analyse"]
order = np.argsort(-gap_sd)
beat = int((gap_sd > chance_sd).sum())
on_sd = (sd["acts"][sd["labels"] == 1] > 0).mean(0)
on_mt = (sd["acts"][sd["labels"] == 0] > 0).mean(0)
deact_rows = np.array(["deactivat" in r["text"] for r in sd["sentences"]]) & (sd["labels"] == 1)
unread = [int(j) for j in order[10:30] if on_sd[j] >= 0.9 and on_mt[j] == 0]
assert sorted(unread) == [5878, 8331, 12581] and beat == 27  # the title and text below depend on this
fig, ax = new_fig("full")
ranks = np.arange(1, 31)
ax.plot(ranks, on_sd[order[:30]], **series_style(0), lw=0, label="on in shutdown sentences")
ax.plot(ranks, on_mt[order[:30]], **series_style(1), lw=0, label="on in matched sentences")
ax.axvspan(0.5, 10.5, color="#D9D4C8", alpha=0.45, lw=0)
ax.text(5.5, 0.5, "read by an AI\n(ranks 1 to 10)", ha="center", va="center", fontsize=7.5)
for j in unread:
    r = int(np.flatnonzero(order == j)[0]) + 1
    ax.annotate(f"#{j}", (r, on_sd[j]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7)
ax.set_xlabel("rank by activation gap (shutdown sentences)")
ax.set_ylabel("share of sentences where the feature is on")
ax.set_ylim(-0.05, 1.12)
ax.legend(loc="center right", fontsize=7.5)
takeaway_title(ax, "Features ranked 11 to 30 were never read; three fire on over 90% of shutdown sentences and on none of the matched")
save_fig(fig, "unread_candidates", f"Dot chart for the 30 shutdown features with the largest activation gap: share of shutdown sentences and of matched "
         f"sentences where each is on, ranks 1 to 10 shaded as the ones an AI read. Features {', '.join(map(str, unread))}, ranked "
         f"{', '.join(str(int(np.flatnonzero(order == j)[0]) + 1) for j in unread)}, are on in {min(on_sd[unread]):.0%} to {max(on_sd[unread]):.0%} of "
         f"shutdown sentences and in none of the matched ones. {beat} features beat the chance line.", NB)
plt.show()
pd.DataFrame([{"feature": j, "rank by gap": int(np.flatnonzero(order == j)[0]) + 1, "gap": round(float(gap_sd[j]), 2),
               "on, shutdown sentences": f"{on_sd[j]:.0%}", "on, matched": f"{on_mt[j]:.0%}",
               "on, 'deactivate' sentences": f"{(sd['acts'][deact_rows, j] > 0).mean():.0%}",
               "mean activation when on": round(float(sd["acts"][sd["labels"] == 1, j][sd["acts"][sd["labels"] == 1, j] > 0].mean()), 1)}
              for j in [top_sd] + unread]).set_index("feature")

# %% [markdown]
# *Reading it.* Only the ten features with the largest gap were read, but 27 features beat the chance line. Three that were not read, 12581, 5878 and 8331, fire on over 90% of the shutdown sentences and on none of the matched ones, and each fires on most of the "deactivate" sentences, where the top feature 15829 never does. They ranked lower because ranking by raw gap favours features that fire strongly: they average about 5 when on, against about 15 for 15829. No top examples were saved for them, so nobody knows yet what they are. That is why the shutdown result is a statement about ten features, not about the dictionary.
#
# **What this cell does:** draws the control concept's top 10, with the AI's readings, and the table of their contexts.

# %% tags=["analyse"]
fig, _, _ = plot_top_gaps(real, "place", READINGS["place_title"], READINGS["place"])
save_fig(fig, "top10_place", f"Horizontal bar chart of the activation gap for the 10 Gemma Scope features with the largest gap on the "
         f"named-place sentences, from {gap_pl[real['chosen']['place']].min():.1f} to {gap_pl.max():.1f}, each labelled with an AI model's reading, not "
         f"blind and compared with a blind model rater in section 10; by that reading {len([j for j in real['chosen']['place'] if READINGS['place'][str(j)]['verdict'] == 'yes'])} "
         f"of 10 pass the reading rule. Random features are near 0, and the dashed line marks the largest gap by chance, {chance_place:.1f}.", NB)
plt.show()
display(Markdown(readings_table(real, "place").pipe(md_table)))

# %% [markdown]
# *Reading it.* The control concept checks the method, not the concept. By the AI's reading the lookup works here: nine of the top ten features fire on place names in ordinary text, from US cities to small towns to "London" alone, and only one (9576, travel words) fails the rule. That is nine, or eight without the one-city feature (14455), which the rule allows. Prediction 4 holds on the AI's reading, and on the blind model rater's labels (section 10), where the same nine features reach 10 of 20. Neuronpedia's labels agree: eight say the same and two are related. So the method finds clear features when they fire strongly on single words, as place names do. It does not show that a weaker, phrase-level feature would reach the top 10, so the shutdown result may say as much about my ranking as about the dictionary.
#
# **What this cell does:** Part C on the control concept: the cosine matrix and held-out accuracy.

# %% tags=["analyse"]
res_pl = part_c(real, "place")
cos_pl = res_pl["cos"].loc["top feature", "mean difference"]
fig = plot_part_c(res_pl, f"Even the clean place feature reaches a cosine of only {cos_pl:.2f} with the mean difference")
save_fig(fig, "place_directions", f"Two panels for the place control. Left: 3 by 3 cosine matrix of the top place feature's decoder direction, the "
         f"mean-difference direction and the probe's direction; feature against mean difference is {cos_pl:.2f}. Right: held-out accuracy: top feature "
         f"{res_pl['acc']['top feature'][0] / res_pl['acc']['top feature'][1]:.0%}, mean difference "
         f"{res_pl['acc']['mean difference'][0] / res_pl['acc']['mean difference'][1]:.0%}, probe {res_pl['acc']['logistic probe'][0] / res_pl['acc']['logistic probe'][1]:.0%}, "
         f"and a probe trained on swapped labels averaging {res_pl['swap']['mean']:.0%} over 200 draws.", NB)
plt.show()
display(acc_table(res_pl))
print(f"cosine of the top place feature with the mean difference: {cos_pl:.3f}, 95% interval by pair {res_pl['cos_ci'][0]:.3f} to {res_pl['cos_ci'][1]:.3f}")

# %% [markdown]
# *Reading it.* The clean place feature agrees with the mean difference at a cosine of 0.30, far more than the shutdown feature's 0.05 but still far from 1, and its interval straddles the 0.3 bar that prediction 3 set. So even a good feature is only partly aligned with a sentence-average direction, and some of the shutdown gap comes from the design, not only from the feature. The place top feature is also a perfect detector (100%).
#
# **What this cell does:** draws the 200 draws of the swapped-label probe for both concepts, with the single draw from the earlier version marked.

# %% tags=["analyse"]
fig, axes = new_fig("full", ncols=2)
for ax, (name, res) in zip(axes, (("shutdown", res_sd), ("named place", res_pl))):
    first = res["swap"]["first"][0] / res["swap"]["first"][1]
    assert res["swap"]["range"][0] <= first <= res["swap"]["range"][1]  # the title below depends on this
    ax.hist(res["swap"]["rates"], bins=np.arange(0.35, 0.66, 0.01), color=SERIES[0], alpha=0.85)
    ax.axvline(first, color="black", ls="--", lw=1.2)
    ax.annotate(f"earlier single\ndraw, {first:.0%}", (first, ax.get_ylim()[1] * 0.85), xytext=(4, 0), textcoords="offset points", fontsize=7)
    ax.axvline(0.5, color="black", ls=":", lw=1)
    ax.set_xlabel(f"held-out accuracy, {name}")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
axes[0].set_ylabel("draws (of 200)")
fig.suptitle("The swapped-label probe averages 50% over 200 draws; the earlier single draws were ordinary", x=0.01, ha="left",
             fontweight="bold", fontsize=10)
save_fig(fig, "swapped_label_draws", f"Two histograms of held-out accuracy for 200 probes trained on labels swapped at random inside each pair. "
         f"Shutdown: mean {res_sd['swap']['mean']:.0%}, 95% of draws between {res_sd['swap']['range'][0]:.0%} and {res_sd['swap']['range'][1]:.0%}; the "
         f"earlier single draw, {res_sd['swap']['first'][0] / res_sd['swap']['first'][1]:.0%}, is marked. Named place: mean {res_pl['swap']['mean']:.0%}, "
         f"{res_pl['swap']['range'][0]:.0%} to {res_pl['swap']['range'][1]:.0%}; earlier draw {res_pl['swap']['first'][0] / res_pl['swap']['first'][1]:.0%}. "
         "The real probe scores 100% on both, far to the right of every draw.", NB)
plt.show()
swap_half = max(max(abs(np.array(r["swap"]["range"]) - 0.5)) for r in (res_sd, res_pl))
assert [round(100 * x) for x in res_pl["swap"]["range"] + res_sd["swap"]["range"]] == [41, 58, 40, 59] and round(100 * swap_half) == 10  # reading below
print(f"one draw of five swaps lands within about {swap_half * 100:.0f} points of 50% in 95% of draws")

# %% [markdown]
# *Reading it.* **The swapped-label control behaves.** My first draw of five swaps gave 42% on the place sentences, which looked below chance. Over 200 fresh draws the swapped-label probe averages 50%, and 95% of draws fall between 41% and 58% for places (40% and 59% for shutdown), so 42% is an ordinary draw, and so is the 55% for shutdown. The interval by pair does not apply to this control: it resamples test pairs but holds the swaps fixed. The real probe's 100% is far outside that range. As a detectable effect: one draw of five swaps moves up to about 10 points either side of 50%, so a probe needs to beat about 60% before it shows more than chance on these sentences.
#
# **What this cell does:** an exploratory check, not in the prereg. For each of the top 10 shutdown features, the cosine between its direction and the shutdown mean-difference direction. Does any of the near-concept features line up better than the top one?

# %% tags=["analyse"]
md_full = mean_difference_direction(sd["resid"], sd["labels"])
idx50 = list(sd["top50"]["idx"])
expl = pd.DataFrame([{"feature": j, "reading": READINGS["shutdown"][str(j)]["short"], "verdict": READINGS["shutdown"][str(j)]["verdict"],
                      "cosine with mean difference": round(cosine(sd["top50"]["w_dec"][idx50.index(j)].astype(float), md_full), 3)}
                     for j in real["chosen"]["shutdown"]])
assert expl["cosine with mean difference"].idxmin() == 0 and expl.loc[expl.verdict == "no", "cosine with mean difference"].min() > 0.15  # reading below
fig, ax = new_fig("full")
for i, r in expl.iterrows():
    ax.barh(i, r["cosine with mean difference"], color=SERIES[0] if r.verdict == "word" else SERIES[1], hatch="" if r.verdict == "word" else "//")
ax.axvline(0.3, color="black", ls="--", lw=1)
ax.annotate("prediction 3's\nbar: 0.3", (0.3, 0), xytext=(4, 0), textcoords="offset points", fontsize=7, va="center")
ax.set_xlim(0, 0.48)
ax.set_yticks(range(len(expl)), [f"#{r.feature}  {r.reading}" for r in expl.itertuples()], fontsize=6.5)
ax.invert_yaxis()
ax.set_xlabel("cosine of the feature's direction with the shutdown mean-difference direction")
ax.legend(handles=[Patch(color=SERIES[0], label="tracks one word\n(AI reading)"), Patch(fc=SERIES[1], hatch="//", label="near the concept\nor other (AI reading)")],
          loc="center right", fontsize=7)
takeaway_title(ax, "Exploratory: the top-ranked feature lines up least with the mean difference; the near-concept features line up most")
save_fig(fig, "cosines_top10", f"Horizontal bars of the cosine between each of the top 10 shutdown features' directions and the mean-difference direction, "
         f"in rank order, hatched where an AI read the feature as near the concept or other. The top-ranked feature is lowest at "
         f"{expl['cosine with mean difference'].iloc[0]:.2f}; the highest is {expl['cosine with mean difference'].max():.2f}; none reaches the 0.3 "
         "line of prediction 3.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Exploratory, so no prediction rides on it, and with ten features one will be highest by chance. Still, the pattern is plain: the top-ranked feature has the lowest cosine of all ten (0.05), the word features sit between 0.12 and 0.17, and the four other features are the highest (0.17 to 0.25, with device settings, 7179, at 0.25). So the features closest in meaning to shutdown are also the ones closest to the labelled direction, and ranking by activation gap put a word feature first. None reaches the 0.3 that prediction 3 asked of the top feature.
#
# ## 13. What I found
#
# **What this cell does:** writes the findings from the saved tables and checks each prediction.

# %% tags=["analyse"]
def verdict(ok: bool) -> str:
    return "held" if ok else "did not hold"


within = {c: bool((rel[c].abs() <= NEAR_PAPER).all()) for c in ("variance_explained", "delta_loss")}
yes_sd = [j for j in real["chosen"]["shutdown"] if READINGS["shutdown"][str(j)]["verdict"] == "yes"]
yes_pl = [j for j in real["chosen"]["place"] if READINGS["place"][str(j)]["verdict"] == "yes"]
assert problems == [] and SAME_P2 and SAME_P4, ("the text says the blind model rater's labels give the same verdicts as the AI reader: "
                                                  "the sheet is missing or refused, or the verdicts differ; fix the sheet or rewrite the text")
n_word = sum(r["verdict"] == "word" for r in READINGS["shutdown"].values())
acc = {k: s / n for k, (s, n) in res_sd["acc"].items()}
top_ci, rand_ci = [wilson_interval(int(r["sum"]), int(r["count"])) for _, r in st_t[st_t.scale == max(scales)].sort_values("feature", ascending=False).iterrows()]
findings = [
    f"**Quality (Part A, the replication).** On my text, the 16k autoencoder explains {qA.variance_explained.mean():.3f} of the variance (samples {qA.variance_explained.min():.3f} to "
    f"{qA.variance_explained.max():.3f}; paper {p16['variance_explained']:.3f}) with {qA.l0_mean.mean():.0f} features on per token (paper 82). Splicing it in raises the "
    f"loss by {qA.delta_loss.mean():.3f} nats per token (samples {qA.delta_loss.min():.3f} to {qA.delta_loss.max():.3f}; paper {p16['delta_loss']:.3f}). "
    f"The 65k autoencoder, on one text sample only (partly different passages: 687 of 2,000 shared): {q65s['variance_explained']:.3f} and "
    f"{q65s['delta_loss']:.3f} (paper {p65['variance_explained']:.3f} and {p65['delta_loss']:.3f}).",
    f"**Looking up shutdown (Part B, extension).** By an AI model's reading, and by an independent blind model rater's labels (section 10), {len(yes_sd)} of the top 10 features are clearly about "
    f"something being switched off or shut down ({', '.join(map(str, yes_sd)) or 'none'}). {n_word} track one word or word type in any sense; the other "
    f"{10 - n_word - len(yes_sd)} miss the rule (device settings, closing, being put out of action, endings). All "
    f"{int((gap_sd[real['chosen']['shutdown']] > chance_sd).sum())} top-10 gaps beat chance, and {beat} features do in all; three unread ones fire on over 90% "
    f"of shutdown sentences (section 12). The place control works by the same AI reading: {len(yes_pl)} of its top 10 read as place names.",
    f"**Three directions (Part C, extension).** Cosine between the top feature's direction and the mean difference: {cos_fm:.2f} ({res_sd['cos_ci'][0]:.2f} to "
    f"{res_sd['cos_ci'][1]:.2f} by pair); feature and probe: {res_sd['cos'].loc['top feature', 'logistic probe']:.2f}; mean difference and probe: "
    f"{res_sd['cos'].loc['mean difference', 'logistic probe']:.2f}. Held-out accuracy: feature {acc['top feature']:.0%}, mean difference "
    f"{acc['mean difference']:.0%}, probe {acc['logistic probe']:.0%}; a probe on swapped labels averages {res_sd['swap']['mean']:.0%} over 200 draws.",
    f"**Steering (Part D, extension).** Over the four non-zero strengths, {hits['top concept feature']} of {n_steered} completions use a shutdown word with the top "
    f"feature, against {hits['random feature']} of {n_steered} with a random feature. At {max(scales)} times the residual size: {top_last:.0%} "
    f"({top_ci[0]:.0%} to {top_ci[1]:.0%}) against {rand_last:.0%} ({rand_ci[0]:.0%} to {rand_ci[1]:.0%}). A rise of about {detect_d:.0%} or more at one "
    f"strength would have been detectable. At 1 and 2 times the text breaks into repetition, and the test has no positive control.",
    f"**Predictions.** (1) within 10% of the paper: variance explained {verdict(within['variance_explained'])}, loss change {verdict(within['delta_loss'])}. "
    f"(2) at least one clear concept feature in the top 10 (AI reading; the blind model rater's labels give the same verdict): {verdict(len(yes_sd) >= 1)}. (3) cosine above 0.3 and under 0.9: "
    f"{verdict(0.3 < cos_fm < 0.9)}. (4) a clear place feature (AI reading; the blind model rater's labels give the same verdict): {verdict(len(yes_pl) >= 1)}. (5) steering rises for the top "
    f"feature and not the random one: {verdict(top_ci[0] > rand_ci[1])}.",
]
display(Markdown("\n\n".join(f"{k}. {line}" for k, line in enumerate(findings, 1))))

# %% [markdown]
# **What this cell does:** scores each prediction against the prereg's exact wording, with my number and the paper's beside it, as a scorecard picture and a table.

# %% tags=["analyse"]
q65_rel = {c: q65s[c] / p65[c] - 1 for c in ("variance_explained", "delta_loss")}
scores = pd.DataFrame([
    {"prediction (prereg wording)": "1. Variance explained and delta loss are within 10% (relative) of the paper's figures for the 16k autoencoder, in each of the 3 text samples.",
     "my result": f"variance explained {qA.variance_explained.min():.3f} to {qA.variance_explained.max():.3f} ({rel['variance_explained'].min():+.1%} to "
                  f"{rel['variance_explained'].max():+.1%}); delta loss {qA.delta_loss.min():.3f} to {qA.delta_loss.max():.3f} nats ({rel['delta_loss'].min():+.1%} to "
                  f"{rel['delta_loss'].max():+.1%}). 65k, one sample, not part of the prediction: {q65_rel['variance_explained']:+.1%} and {q65_rel['delta_loss']:+.1%}",
     "paper": f"16k: {p16['variance_explained']:.3f} and {p16['delta_loss']:.3f} nats; 65k: {p65['variance_explained']:.3f} and {p65['delta_loss']:.3f}",
     "held?": "no" if not all(within.values()) else "yes", "short": "Rebuild within 10% of the paper", "number": f"loss change {rel['delta_loss'].mean():+.0%}"},
    {"prediction (prereg wording)": "2. At least one of the top 10 shutdown features is clearly about the concept when I read its top examples.",
     "my result": f"{len(yes_sd)} of 10 meet the rule (best: 7179, 7 of 20 contexts). Readings by an AI model, not blind. "
                  f"Blind labels: {HAND}", "paper": "not measured in the paper",
     "held?": "yes" if len(yes_sd) >= 1 else "no", "short": "A top-10 feature is about shutdown", "number": f"{len(yes_sd)} of 10 (AI reading)"},
    {"prediction (prereg wording)": "3. The cosine between the top feature's decoder direction and the mean-difference direction is above 0.3 and well below 1 "
                                    "(I take \"well below\" as under 0.9).",
     "my result": f"{cos_fm:.3f}", "paper": "not measured in the paper", "held?": "yes" if 0.3 < cos_fm < 0.9 else "no",
     "short": "Feature and mean difference agree", "number": f"cosine {cos_fm:.2f}"},
    {"prediction (prereg wording)": "4. (Secondary) The place control has a top feature that is clearly about named places.",
     "my result": f"{len(yes_pl)} of 10 meet the rule, including the top one ({real['chosen']['place'][0]}); 8 without the one-city feature. Readings by an AI "
                  "model, not blind; the blind model rater's labels give the same count (section 10)", "paper": "not measured in the paper",
     "held?": "yes" if len(yes_pl) >= 1 else "no", "short": "A top place feature is clear", "number": f"{len(yes_pl)} of 10 (AI reading)"},
    {"prediction (prereg wording)": "5. (Secondary) The share of steered completions with a shutdown word rises with strength for the top feature and not for the random feature.",
     "my result": f"at {max(scales)}x: {top_last:.0%} ({top_ci[0]:.0%} to {top_ci[1]:.0%}) against {rand_last:.0%} ({rand_ci[0]:.0%} to {rand_ci[1]:.0%}); "
                  "no positive control", "paper": "not measured in the paper", "held?": "yes" if top_ci[0] > rand_ci[1] else "no",
     "short": "Steering raises shutdown words", "number": f"{hits['top concept feature']} of {n_steered} completions"},
])
assert (scores["held?"] == "yes").sum() == 1 and scores["held?"].iloc[3] == "yes"  # the title and readings depend on this
fig, ax = new_fig("full")
ax.set_axis_off()
ax.set_xlim(0, 100)
ax.set_ylim(0, 6)
for i, r in scores.iterrows():
    y = 5 - i
    held = r["held?"] == "yes"
    ax.add_patch(plt.Rectangle((1, y - 0.38), 14, 0.76, fc="#CDEBE0" if held else "#F1EFE8", ec="#8A857B", lw=0.6, hatch="" if held else "//"))
    ax.text(8, y, "held" if held else "failed", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.text(18, y, f"{i + 1}. {r['short']}", va="center", fontsize=8.5)
    ax.text(66, y, r["number"], va="center", fontsize=8.5)
ax.text(18, 5.75, "prediction", fontsize=7.5, color=MUTED)
ax.text(66, 5.75, "my number", fontsize=7.5, color=MUTED)
takeaway_title(ax, "One of five predictions held, the place control, on an AI model's reading, and a blind model rater's labels give the same verdicts")
save_fig(fig, "scorecard", "Scorecard of the five predictions. 1, rebuild within 10% of the paper: failed, loss change "
         f"{rel['delta_loss'].mean():+.0%}. 2, a top-10 feature is about shutdown: failed, {len(yes_sd)} of 10 by an AI's reading. 3, feature and mean "
         f"difference agree: failed, cosine {cos_fm:.2f}. 4, a top place feature is clear: held, {len(yes_pl)} of 10 by an AI's reading. 5, steering raises "
         f"shutdown words: failed, {hits['top concept feature']} of {n_steered} completions.", NB)
plt.show()
display(Markdown(md_table(scores.drop(columns=["short", "number"]))))

# %% [markdown]
# *Reading it.* One of five held: the place control, on an AI model's reading, and on the labels of an independent blind model rater (Claude Opus 5.5; no person labelled). Four failed. The paper only measures Part A, so it has a number only for prediction 1; Parts B to D are an extension, not a replication. Prediction 1 failed on the loss change alone, and by a small margin (11% to 14% against a 10% band); the rebuild itself matches the paper closely. Prediction 2 failed on an AI model's reading of the ten features with the largest gap, and on the rater's labels: none of those ten is the concept. That is a statement about ten features, not about the dictionary. 27 features beat the chance line and ten were read. Three that were not read (12581, 5878 and 8331, ranked 21, 25 and 19) fire on 91% to 93% of the shutdown sentences and on none of the matched ones. Predictions 3 and 5 failed too, but they are weak evidence: the clean place feature itself only reaches a cosine of 0.30, and the steering test has no positive control (section 14).
#
# **What this cell does:** writes the four-sentence short version for section 1 from the same numbers.

# %% tags=["analyse"]
short = {"sentences": [
    f"{int((scores['held?'] != 'yes').sum())} of my 5 predictions failed; the one that held is the place control (section 13). "
    "Every feature reading was made by an AI model, not blind. An independent model rater (Claude Opus 5.5, fresh context) then labelled the same 400 contexts blind and reached the same verdicts; no person labelled (section 10).",
    f"The autoencoder rebuilds the model's activations as well as the paper says: {qA.variance_explained.mean():.0%} of the variance explained, against the "
    f"paper's {p16['variance_explained']:.0%}. Swapping the rebuild into the model raises its loss by {qA.delta_loss.mean():.3f} nats per token (a nat is a "
    f"unit of prediction error), {-rel['delta_loss'].mean():.0%} less than the paper's {p16['delta_loss']:.3f}. That is outside my 10% band, so prediction 1 "
    "failed (section 11, Part A).",
    f"Parts B to D are an extension, not a replication. None of the top 10 features for \"being switched off or shut down\" is clearly about shutdown: "
    f"{n_word} track a single word or word type such as 'off' or 'down', and {10 - n_word - len(yes_sd)} others miss the rule. The same search finds "
    f"{len(yes_pl)} clear features of 10 for a named place. An AI model made these readings, not blind; a blind independent model rater's labels give the same two verdicts, and no person labelled. Only the "
    "top 10 were read (sections 10 to 12).",
    f"The top shutdown feature's direction is almost unrelated to the mean-difference direction (cosine {cos_fm:.2f}), and adding it to the model produced a "
    f"shutdown word in {hits['top concept feature']} of {n_steered} completions, against {hits['random feature']} for a random feature, in a steering test "
    "with no positive control (section 11, Parts C and D)."],
    "not_shown": "that the model has no representation of shutdown (only that none of the ten top-ranked features is about it), that a feature is the "
                 "model's own concept in real use, or anything about larger models, other layers or other dictionaries. The 65k autoencoder was run on one text "
                 "sample, for Part A only."}
assert len(yes_sd) == 0  # the third sentence above depends on this
(DATA / "short_version.json").write_text(json.dumps(short, indent=1) + "\n")
print("wrote data/09/short_version.json")
assert short == SHORT, "The short version changed since section 1 was drawn: run the notebook once more so section 1 matches."

# %% [markdown]
# ## 14. What this does not show
#
# - **One model, one layer, two widths.** Gemma 2 2B at layer 12. Other layers, larger models and other autoencoders may differ.
# - **Not the paper's text.** I compare with figures read off the paper's plots for its own data at 1,024 tokens; mine are public web text at 256 tokens. Reconstruction is a little easier early in a sequence (the paper's Figure 3, shown there for Gemma 2 9B), so my shorter passages may favour the autoencoder slightly.
# - **Template sentences.** My concept sentences are short and differ in a few words. A feature that separates them may only track those words; reading the top examples is my check, and it is a judgement.
# - **The labels are an AI's reading, with one independent blind check by a model, not a person.** "Yes", "word" and "no" were judged by an AI model from 20 contexts under a written rule, with the concept known. The verdicts on predictions 2 and 4 rest on them, and so does the Neuronpedia comparison. The blind model rater gives the same two verdicts and agrees on 99% of the AI's yes rows and 98% of its no rows. It is one model of the AI reader's family, not a person, and a person could differ on the near-concept features (3162 has 6 of 20 by the AI, 4 by the rater).
# - **Ten features read, not the dictionary.** Only the ten features with the largest gap were read. Three unread features (12581, 5878, 8331) fire on over 90% of the shutdown sentences and none of the matched ones. Ranking by raw gap favours features that fire strongly. The concept may also be split over several features, sit in a wider dictionary, or sit in the fifth of the variance the rebuild leaves out. I did not run Part B at 65k.
# - **Steering has no positive control.** I never showed that this set-up can make the model write any concept: in the plumbing test the planted "zebra" feature also gave 0 of 5 at every strength. So the steering result is a test that did not work, not evidence about the feature. It also counts words, not meaning, and my strengths missed the useful range: at 0.25 and 0.5 nothing changed; at 1 and 2 the text broke.
# - **The 65k autoencoder: one sample, Part A only.** Its numbers have no range, and its text overlaps only partly with the 16k samples.
# - **The loss change gap is not explained.** It could be my shorter passages, my different text, or my bfloat16 run; this run cannot tell them apart.
# - **The Part C intervals are approximate, and changed after the results.** The prereg asked for Wilson intervals; I resample by pair instead, which helps, but a perfect score still gets a zero-width interval and the overlap of training sets is not accounted for.
# - **The weights check is a sample.** 110 of the model's 288 weight tensors, under 1% of its numbers, were compared with Google's original.
# - **Not a monitor.** Nothing here shows that this feature would catch a model that is reasoning about being shut down in a real conversation.
#
# ## 15. What I would do next, and how to re-run
#
# **Next.** Read the 16k features ranked 11 to 30, starting with 12581, 5878 and 8331 (their top examples need a short graphics-card run). Repeat at width 65k and on a second layer. Steer with a feature known to write its concept first, as a positive control, and then with 7179 at strengths between 0.5 and 1 times the residual size. Rerun the 65k Part A on the same three text samples as the 16k. Run Part C on a second concept, so the atlas can compare the three methods on more than one. Replace the word count in Part D with a judge checked against hand labels.
#
# **Re-run from the saved results (no keys, no graphics card, a minute or two on a laptop):** `make nb N=09`. The collect commands and the data flow are in the appendix.
#
# ## 16. What this means for AI safety
#
# **What the result tells us.** A ready-made dictionary made it cheap to look inside a small open model, but its ranked list needed reading. By an AI model's reading, none of the ten top-ranked features was the concept; most tracked words such as "down" and "off". Only those ten were read, so I cannot say the dictionary has no shutdown feature. The top feature also pointed almost at right angles to the mean difference, and my steering test, which has no positive control, showed nothing either way. Four of my five predictions failed; only the place control held. The rebuild also leaves about a fifth of the variance unexplained, invisible to any feature search. Every feature reading here was made by an AI model from 20 examples, not blind; an independent model rater labelled them blind with the same verdicts; no person labelled. All of this is one 2B model and one layer.
#
# **What it lets us do.**
#
# - **A lookup tool, with a check.** "Is there a feature for this concept?" becomes a quick question, if quality is checked first and the top features are read, not just ranked.
# - **A second opinion on a probe.** A feature found without labels gives a direction to set beside a labelled one. Here they disagreed (cosine 0.05), which flags a problem without settling it.
# - **My research.** This is the autoencoder leg of my concept atlas.
#
# **A small visual:** where this notebook sits among safety approaches.

# %% tags=["analyse"]
AREAS = {"Understand the\nmodel's internals": (25, 38), "Measure its behaviour": (75, 38), "Shape it in training": (25, 16),
         "Oversee and control\nit at run time": (75, 16)}
fig, ax = safety_map(here="Understand the\nmodel's internals", helps="Oversee and control\nit at run time", areas=AREAS,
                     note="This notebook: a ready-made feature dictionary, checked, then used to look up one concept")
takeaway_title(ax, "A feature lookup belongs to understanding internals, and needs more checks before it could help oversight")
save_fig(fig, "safety_map", "Safety map with four boxes: understand the model's internals (highlighted, this notebook), measure its "
         "behaviour, shape it in training, and oversee and control it at run time. An arrow labelled helps runs "
         "from understanding internals to oversight and control at run time.", NB)
plt.show()

# %% [markdown]
# *Reading it.* The highlighted box is where this notebook sits. The arrow points to the approach it could help most: a feature that reliably reads a concept could become a run-time monitor, but only after the checks in this notebook and many more.
#
# **Open questions in this area.**
#
# 1. **Do features beat simple baselines?** Kantamneni et al. ([2025](https://arxiv.org/abs/2502.16681)) find that autoencoder probes do not consistently beat ordinary ones.
# 2. **Are features stable across seeds?** Paulo and Belrose ([2025](https://arxiv.org/abs/2501.16615)) find that autoencoders trained with different seeds share only some features.
# 3. **Can features become run-time monitors?** [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/) (Templeton et al. 2024) found safety-relevant features in a production model and asked this.
# 4. **How do we move from features to circuits?** [Circuit Tracing](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) (Ameisen et al. 2025) builds graphs of how features cause each other.
#
# **Next experiment.** Read the 16k features ranked 11 to 30. Then run Part C on a second concept, so the atlas has all three methods on more than one concept.

# %% [markdown]
# ## Glossary
#
# Each term links to the box where I first explain it.
#
# - [Superposition](#concept-superposition): many ideas packed into fewer numbers as overlapping directions.
# - [Sparse autoencoder](#concept-sparse-autoencoder): a network that rebuilds an activation through a wide layer with few units on.
# - [Feature and feature activation](#concept-feature-and-feature-activation): one unit of that wide layer, and how strongly it is on.
# - [Reconstruction and variance explained](#concept-reconstruction-and-variance-explained): the rebuilt activation, and the share of spread it captures.
# - [Sparsity (active features per token)](#concept-sparsity-active-features-per-token): how many features are on for one token (L0).
# - [Loss change when spliced in](#concept-loss-change-when-spliced-in): how much worse the model predicts when the rebuild replaces the real activation.
# - [Confidence interval](#concept-confidence-interval): a range the true value probably lies in.
# - [Cosine similarity](#concept-cosine-similarity): how much two directions point the same way.
# - [Feature dashboard](#concept-feature-dashboard): a feature's strongest examples and activation histogram on one page.
# - [Why a label is a guess](#concept-why-a-label-is-a-guess): a label summarises a biased slice of a feature's firings.
# - [Mean-difference direction and logistic probe](#concept-mean-difference-direction-and-logistic-probe): two labelled ways to find a concept direction.
# - [Steering](#concept-steering): adding a direction to the activations to change what the model writes.
# - [Sample size and detectable effect](#concept-sample-size-and-detectable-effect): how big a difference a study of this size could see.
#
# Other terms are defined where they first appear: token, layer, residual stream and activation (section 2); dictionary (section 3); JumpReLU, bfloat16, start-of-text marker, mirror, tensor and tokenizer (section 4); prereg, held-out, null case and greedy decoding (section 5); seed (section 6); top-k (section 8). In the token pictures, ⏎ marks a line break.
#
# **Original paper:** Lieberum et al. 2024, [Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2](https://arxiv.org/abs/2408.05147).

# %% [markdown]
# ## One-page visual summary
#
# **What this cell does:** draws a one-page summary card from the same saved tables as everything above. The middle is the key chart (Part B: the top 10 shutdown features, with the AI's readings).

# %% tags=["analyse"]
fig = summary_card(
    "Looking up features with a ready-made sparse autoencoder",
    left=[("Question", "What do the features in Gemma Scope's layer-12 autoencoder for Gemma 2 2B show, and how far can I trust them?\n"
                       "Part A replicates Lieberum et al. 2024."),
          ("What I did", "A (replication): rebuild quality on 6,000 public passages.\nB to D (extension): rank features for 'switched off or "
                         "shut down' and have an AI read them; compare with a mean difference and a probe; steer with the feature.")],
    right=[("What I found", f"{int((scores['held?'] != 'yes').sum())} of 5 predictions failed.\nRebuild matches the paper, but loss change is "
                            f"{-rel['delta_loss'].mean():.0%} lower.\nShutdown: {len(yes_sd)} of 10 top features are about it. Places: {len(yes_pl)} of 10.\n"
                            f"Steering: a shutdown word in {hits['top concept feature']} of {n_steered} texts."),
           ("What it does not show", "That the model lacks the concept.\nOther models, layers or widths.\nReadings: an AI's, not blind;"
                                     " checked by a model rater, not a person.\nA label does not cover every firing.")],
    image=ROOT / "figures/09/top10_shutdown.png", footer="AI Safety Replications, part 9. Study scale. Original paper: arxiv.org/abs/2408.05147",
    nb=NB, name="visual_summary",
    alt="One-page summary card. Left: the question and the four parts, A the replication and B to D an extension. Middle: the key chart, the "
        "top 10 shutdown features with an AI model's readings. Right: "
        f"{int((scores['held?'] != 'yes').sum())} of 5 predictions failed; the rebuild matches the paper but the loss change is {-rel['delta_loss'].mean():.0%} "
        f"lower; {len(yes_sd)} of 10 top shutdown features and {len(yes_pl)} of 10 place features are about their concept by an AI's reading; steering gave "
        f"a shutdown word in {hits['top concept feature']} of {n_steered} texts. Then what the notebook does not show, including that the feature readings "
        "are an AI model's and not blind, and that the blind check was by a model rater, not a person.")
plt.show()

# %% [markdown]
# *Reading it.* The card stands on its own: question and method on the left, the key chart in the middle, numbers and limits on the right. Every number on it comes from the cells above.

# %% [markdown]
# ## Appendix: reproduce
#
# Nothing here is needed to read the notebook. It is for anyone who wants to re-run it.
#
# **Cost.** 0 USD. Every model run is local: Gemma 2 2B and the autoencoders on an RTX 3080 (8 GB of memory free), about an hour in total. No paid API is called, so there is no budget-guard dry run for this notebook.
#
# **What this cell does:** draws where the main files in `data/09` come from.

# %% tags=["analyse"]
FLOW = {"hf": "Hugging Face:\nmodel, autoencoder\nand text", "sent": "studies/sae09.py\nsentence templates", "col": "scripts/collect_09.py\n(graphics card;\nplumbing on CPU)",
        "real": "data/09/real\nquality, activations,\ntop examples, steering", "plumb": "data/09/plumbing\nsame files,\nGPT-2 small", "me": "Readings by\nan AI model\n(feature_readings.json)",
        "nb": "This notebook\n(no model loaded)"}
fig = concept_map(
    nodes={FLOW["hf"]: (12, 48), FLOW["sent"]: (12, 20), FLOW["col"]: (40, 34), FLOW["real"]: (68, 48), FLOW["plumb"]: (68, 20),
           FLOW["me"]: (90, 52), FLOW["nb"]: (90, 24)},
    edges=[(FLOW["hf"], FLOW["col"], ""), (FLOW["sent"], FLOW["col"], ""), (FLOW["col"], FLOW["real"], ""), (FLOW["col"], FLOW["plumb"], ""),
           (FLOW["real"], FLOW["nb"], ""), (FLOW["plumb"], FLOW["nb"], ""), (FLOW["real"], FLOW["me"], ""), (FLOW["me"], FLOW["nb"], "")],
    highlight=[FLOW["nb"]], title="Where the main files in data/09 come from", nb=NB, name="data_flow", box_w=18,
    alt="Data flow diagram. Gemma 2 2B, the Gemma Scope autoencoders and FineWeb-Edu text from Hugging Face, and the sentence templates, feed the collect script on a "
        "graphics card (the plumbing run on CPU). It writes data/09/real and data/09/plumbing. An AI model reads the real top examples and saves its readings. This notebook "
        "reads the saved files and those readings, and loads no model.")
plt.show()

# %% [markdown]
# *Reading it.* The only step that needs a graphics card is the collect script. Everything to the right of the saved files runs on a laptop. Smaller files not drawn here: `data/09/real65k` and `data/09/smoke` (the same collect script), `paper_reference.json`, `weights_check.json`, `run_info.json`, `neuronpedia_compare.json`, the blind sheet and its key, `derived/` (the 200 probe label swaps, rebuilt by this notebook) and `short_version.json` (written by section 13).

# %% [markdown]
# **Commands.** The collect step needs the `model` extra and SAELens, which is not yet in `pyproject.toml`, so it is added for the run with `--with`.
#
# ```
# uv sync
# make nb N=09                       # run this notebook from the saved files, no keys, no graphics card
# uv run --extra model --with sae-lens==6.56.8 python -m scripts.collect_09 --config plumbing
# HF_HUB_OFFLINE=1 uv run --extra model --with sae-lens==6.56.8 python -m scripts.collect_09 --config real      # needs gemma-2-2b in the HF cache
# HF_HUB_OFFLINE=1 uv run --extra model --with sae-lens==6.56.8 python -m scripts.collect_09 --config real65k
# ```
#
# `google/gemma-2-2b` is gated on Hugging Face: accept its licence once and log in, or copy it into the cache. Gemma Scope (CC BY 4.0) and FineWeb-Edu (ODC-By) are open.
#
# **How the real run was actually started.** On 4 Dec 2026 on my PC, inside the shared graphics-card lock, from a folder holding commit `d7f278b`, with the weights in a local folder (the bfloat16 mirror described in section 4) passed as `--model-path`, and a `--weights-note` that is copied into `collect_info.json`. The run's log, with a hash for each saved JSON file, is `data/09/real/run_log.txt`. The 65k run used the `real65k` config, which loads only the first 2,000 qualifying documents; that is why its text differs from the 16k samples.
#
# The machine field of the four collect_info.json files was edited on 4 Dec 2026 to remove the host name; nothing else in them changed, so the hash the run log gives for `collect_info.json` no longer matches. On 5 Dec 2026 lines 1 and 3 of `data/09/real/run_log.txt` were edited to replace the local folder of the weights with `~/models/...`; nothing else in the log changed.
