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
# # Reading each layer's guess
#
# **If I ask each layer of a language model for its best guess at the next word, where does the right answer form, and which way of asking is more faithful?**
#
# Part 31 of *AI Safety Replications*, in the series *How concepts form*. This replicates the main method of [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112) (Belrose et al., 2023), which improves on the [logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) (nostalgebraist, 2020). I train my own lenses, with no extra package, on GPT-2 small and on the final `pythia-160m`. A small extension, labelled as one, reads `pythia-160m` at eight points of its training. It is a small replication on small models, not new research.

# %% tags=["status"]
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from IPython.display import Image, Markdown, display

from studies import analyse31 as A

LENS_FULL = EXT_FULL = A.lens_is_full() and A.ext_is_full()      # one flag: the page is a pilot or full as a whole, never half and half
PILOT = not LENS_FULL
RUN_INFO = json.loads(((ROOT / "data/31/run_info.json") if LENS_FULL else (A.PLUMB_LENS / "run_info.json")).read_text())
STATUS = (f"Complete. Version 2, {RUN_INFO['run_date']}. Lenses trained on {RUN_INFO['machine']}." if not PILOT else
          "PILOT BUILD. The charts come from a tiny test run of the same code (two toy models, made-up text). No number on this page is a finding.")

display(Markdown(f"""
| | |
|---|---|
| **Status** | {STATUS} |
| **Models** | GPT-2 small, and `EleutherAI/pythia-160m` (the standard model, not the deduped one) at its last checkpoint. Extension: `pythia-160m` at 8 checkpoints. |
| **Lenses** | My own affine lens, 3 seeds per model, plus a shuffled-target control. On GPT-2 small I also read the library's published lens. |
| **Cost** | 0 USD. Nothing here calls a paid service. |
| **Commit** | {RUN_INFO['commit']} |
"""))

# %% [markdown]
# ## 1. The short version
#
# 1. **What I measure.** A language model builds its answer layer by layer. I read each layer's running total two ways: the *logit lens* (feed it straight to the output stage) and the *tuned lens* (first apply a small map trained so that the layer's guess matches the model's final guess). I trained my own tuned lens, three seeds each, on GPT-2 small and on the final `pythia-160m`.
# 2. **What I found.** Of my five predictions, three held and two did not (sections 10 to 13).
#    - Held: the tuned lens is closer to the final answer at every one of 12 readings below the last, in both models and all 3 seeds. The average distance falls from 8.28 to 1.59 nats on GPT-2 small and from 13.81 to 2.22 on `pythia-160m`. The logit lens is also more biased (1.24 against 0.13, and 3.66 against 0.73), and the tuned lens's loss falls at every step with depth.
#    - Did not hold: my lens is 19.4% away from the library's published lens on GPT-2 small (limit 10%). It is lower than theirs (1.59 against 1.97).
#    - Extension, not a replication, did not hold: over the checkpoints from step 256 the answer settles at later layers as training goes on (rho +0.96), not earlier.
# 3. **How the answer is scored.** Five predictions, written before the lenses were trained, with rules for what counts as held (section 5). The scorecard in section 13 computes each verdict in code.
#
# **What this does not show:** that a layer's decodable guess is what the model uses. A lens shows what can be read out of a layer, which is not always what the layer's later parts rely on (section 14).
#
# **Map of this notebook.** Sections 2 to 5 set the question, the paper and my predictions. Sections 6 to 9 set up the data and prove the code on planted answers. Sections 10 to 12 are the results and the controls. Sections 13 to 16 say what I found, what it does not show, and what it means for AI safety.

# %% [markdown]
# ## 2. The experiment in one picture
#
# **Words I use.** A *language model* reads text and scores which token (a piece of a word) comes next. It is a stack of *layers*, and each layer adds to a running total called the *residual stream*. A *guess* is the probability the model would give each possible next token. I explain each term properly the first time it matters.
#
# **What this cell does:** draws the whole experiment as numbered boxes.

# %% tags=["analyse"]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.plots import ACCENT, INK, MUTED, SERIES, concept_map, flow_diagram, show_transcript, summary_card, use_style
from studies import lens31 as LN
from studies.figs31 import *  # drawing helpers: they only read the saved tables

use_style()
NB = "31"
STAMP = "PILOT, NOT A FINDING" if PILOT else None
STAMP_L = None if LENS_FULL else "PILOT, NOT A FINDING"
STAMP_E = None if EXT_FULL else "PILOT, NOT A FINDING"
flow_diagram(
    ["Take a model and\n500 passages of\n128 tokens of text",
     "Run it once and\nkeep the running\ntotal at every layer",
     "Read each layer's\nguess: the logit\nlens, or my tuned lens",
     "Train the tuned lens\nto match the final\nguess (model frozen)",
     "Measure distance,\nloss, bias and the\nlayer where it settles",
     "Score five predictions\nwritten before the\nlenses were trained"],
    title="From a model and some text to a score for each way of reading a layer", nb=NB, name="setup", rows=2, highlight=3, stamp=None,
    alt="Flow diagram with six numbered boxes in two rows. 1: take a model and 500 passages of 128 tokens of text. 2: run it once and keep the running "
        "total at every layer. 3: read each layer's guess with the logit lens or my tuned lens. 4: train the tuned lens to match the final guess with the "
        "model frozen. 5: measure distance, loss, bias and the layer where the guess settles. 6: score five predictions written before the lenses were trained.")
plt.show()

# %% [markdown]
# *Reading it.* Boxes 1 to 3 are one reading of one model. Box 4 (highlighted) is the new part compared with the plain logit lens: a small map is trained for every layer. Boxes 5 and 6 are what I report. The model itself is never changed.
#
# **What this cell does:** draws the concept map. The highlighted box is this notebook. The others are the ideas it uses and the notebooks around it.

# %% tags=["analyse"]
nodes = {"Residual stream\n(running total)": (12, 46), "Logit lens: read it\nas it is": (37, 53), "Tuned lens: map it\nfirst, then read": (37, 39),
         "Guess at each\nlayer": (87, 46), "KL: how far apart\ntwo guesses are": (37, 27), "Bias and prediction\ndepth": (62, 27),
         "31 This notebook": (12, 27), "06 Finding a circuit": (12, 8), "32 A trait you can watch\nduring fine-tuning\n(not yet published)": (37, 8),
         "Concept atlas: which\nlayer to read from": (62, 8), "Concept-formation\nproject (my research)": (87, 27)}
k = list(nodes)
concept_map(nodes, [(k[0], k[1], ""), (k[0], k[2], ""), (k[1], k[3], ""), (k[2], k[3], ""), (k[3], k[4], ""),
                    (k[4], k[5], ""), (k[7], k[6], ""), (k[6], k[9], ""), (k[5], k[10], ""),
                    (k[6], k[8], "")],
            highlight=["31 This notebook"], title="The ideas in this notebook and what they connect to", nb=NB, name="concept_map", box_w=17,
            alt="Concept map. The residual stream is read by the logit lens and by the tuned lens, and each gives a guess at every layer. The guesses are "
                "compared with the final guess using KL, summarised as bias and prediction depth, which give a depth axis for my concept-formation project. "
                "This notebook reads the same stream as notebook 06, tells the concept atlas which layer to read from, and gives readings for notebook 32, "
                "which is not yet published.")
plt.show()

# %% [markdown]
# *Reading it.* Read the top row left to right: the stream, two ways of reading it, and the guess each gives. The row below is how I compare the guesses. The bottom row is why I built this: when other notebooks say a concept appears at some layer or some point in training, I need to know whether the reading tool itself moves that date.
#
# ## 3. Why I care
#
# Models do not decide in one step. Each layer adds to a running total, and the answer is only the last total passed through a final stage. If I want to know where in a model an answer forms, I need a way to read the running total part-way. The simple way can mislead, and I want to know by how much.
#
# This links to my research. The *concept atlas* asks where inside a model to look for a concept. My *concept-formation project* follows how concepts form across training, and a per-layer reading at each checkpoint is the depth axis it needs. A reading tool that is biased toward some tokens at early layers could move a date I report, so I check the tool before I use it.
#
# <a id="concept-residual-stream"></a>
#
# #### Concept: residual stream
#
# > **What it is:** the running total a transformer keeps for each token. Each layer reads it, computes something, and adds the result back. It is a list of numbers, 768 for the models here.
# > **How I use it here:** I tap it after the embedding step and after each layer. These are the *readings*: reading 0 is the embeddings, reading l is the total after layer l, and the last reading is the end of the model. [Notebook 06](https://arxiv.org/abs/2211.00593) uses the same stream to find a circuit.
# > **Why it matters:** it is the one place where every layer's work is in one list, so it is the natural place to look for where an answer forms.
#
# <a id="concept-unembedding"></a>
#
# #### Concept: unembedding and the final guess
#
# > **What it is:** the last stage of a language model. A *layer norm* rescales the stream, and the *unembedding* (a table of numbers) turns it into one score per token in the vocabulary. A *softmax* turns the scores into probabilities. That set of probabilities is a *guess*.
# > **How I use it here:** I send every reading through the same layer norm and unembedding the model uses at its end, so each reading gives a guess in the same form as the final one.
# > **Why it matters:** it is the fixed reader. A lens differs only in what it does to the stream before this stage.
#
# <a id="concept-logit-lens"></a>
#
# #### Concept: logit lens
#
# > **What it is:** reading the stream at some layer by sending it straight through the final layer norm and unembedding, as if the model stopped there. A *logit* is a token's score before it becomes a probability.
# > **How I use it here:** it is the baseline. It needs no training. A map fixed at the identity must give exactly this lens, which I check.
# > **Why it matters:** it is the simplest view of a layer. It is cheap, and it can be misleading: early layers were not trained to be read this way.
#
# <a id="concept-tuned-lens"></a>
#
# #### Concept: tuned lens
#
# > **What it is:** a logit lens with one small map put in front, for each layer. The map is *affine*: it multiplies the stream by a table of numbers and adds a fixed list. It starts as the identity, so it begins as the logit lens, and it is trained so that the layer's guess matches the model's final guess. The model itself stays frozen.
# > **How I use it here:** I train my own, one map for each reading below the last, on 2 million tokens of ordinary text, with 3 seeds. The paper's code gave me the recipe, and I say where mine differs (section 4).
# > **Why it matters:** if it reads early layers better than the logit lens, then the logit lens was the tool's problem, not the layer's.
#
# <a id="concept-kl"></a>
#
# #### Concept: KL, how far apart two guesses are
#
# > **What it is:** KL divergence is a number, in *nats*, for how surprised you would be by one probability guess if the other were true. It is zero when they match and grows as they differ.
# > **How I use it here:** the distance from the model's final guess to a layer's guess, at every position, averaged over 500 passages.
# > **Why it matters:** it asks whether a layer's guess is *like the answer*, which is more than asking whether the top token is the same.
#
# <a id="concept-lens-bias"></a>
#
# #### Concept: bias of a lens
#
# > **What it is:** whether a lens, on average, hands out probability to different tokens from the model. I take each guess's average over all positions and passages, and measure the KL between the final average and the lens's average (the paper's definition).
# > **How I use it here:** one number for each reading, averaged over the readings below the last.
# > **Why it matters:** a lens can be right on average for a given token and still be a worse guide to it. A biased lens may say something is present at a layer because of the lens, not the layer.
#
# <a id="concept-prediction-depth"></a>
#
# #### Concept: prediction depth
#
# > **What it is:** for one token, the first reading whose top guess equals the final top guess and stays equal at every later reading.
# > **How I use it here:** I count it for every token, for both lenses, and take the mean.
# > **Why it matters:** it is a single "where did the answer form" number for a token, and it can be compared across lenses and across training.
#
# **What this cell does:** draws a sketch of where the readings are taken.

# %% tags=["analyse"]
architecture(12, NB, None)
plt.show()

# %% [markdown]
# *Reading it.* This is an illustration, not a measurement. The sketch shows 12 blocks because both full-size models have 12. Each arrow is one reading, and all of them go through the same final stage.
#
# **What this cell does:** draws one reading step by step, the way both lenses are built.

# %% tags=["analyse"]
flow_diagram(
    ["Residual stream\nat layer l\n(768 numbers)",
     "Tuned lens only:\nmap h to\nh + W h + b",
     "Final layer norm\n(rescale)",
     "Unembedding:\none score per\ntoken",
     "Softmax: the\nlayer's guess\n(probabilities)"],
    title="One reading: the logit lens skips box 2, the tuned lens uses it", nb=NB, name="reading_step", rows=1, highlight=1, stamp=None,
    alt="Flow diagram with five numbered boxes in a row. 1: the residual stream at layer l, 768 numbers. 2: tuned lens only, map h to h plus W h plus b. "
        "3: final layer norm. 4: unembedding, one score per token. 5: softmax, the layer's guess as probabilities.")
plt.show()

# %% [markdown]
# *Reading it.* Box 2 is the only difference between the two lenses. W and b are different for each layer. They start at zero, so the box starts as "do nothing", and training moves them.
#
# ## 4. The paper I am replicating
#
# [Belrose et al. (2023)](https://arxiv.org/abs/2303.08112) compare two ways of reading a transformer's layers. They train an affine map for each layer of a frozen model, starting at the identity, so that the layer's guess matches the model's final guess (KL from the final guess to the lens's guess). They report that this *tuned lens* is more reliable and less biased than the logit lens.
#
# **How I read their recipe.** I read the paper (its section 3 and appendix) and its public code, `tuned_lens/scripts/train_loop.py`, on 5 Dec 2026. They use SGD with Nesterov momentum 0.9 and a learning rate they call 1.0 (their code hands PyTorch 1.0 × (1 − 0.9) = 0.1, to undo the way PyTorch's momentum enlarges each step), a linearly falling rate over 250 steps, weight decay 0.001, gradients clipped to norm 1, and 2^18 tokens per step (about 65 million tokens), on slices of the Pile validation set cut into 2,048-token pieces. They leave out the last transformer layer for GPT-2 and Pythia, which is the same as my "below the last".
#
# **What I changed.** Same optimiser, momentum, weight decay, clipping and linear decay. Different: my code hands PyTorch a learning rate of 1.0, so my steps are ten times theirs; 128 steps of 16,384 tokens (2 million tokens, one thirty-second of theirs), WikiText-103 instead of the Pile, 256-token sequences that begin with a start token, and no extra package: the lens is about fifty lines in `studies/lens31.py`. They say their own lenses were undertrained, and mine are trained for less, so I expect mine to be a little worse than theirs. On GPT-2 small I put my lens beside the one they published.
#
# **What I did not do.** The paper also checks that the lens reads what the model uses, with a causal test, which I did not attempt, and it uses the lens on larger models and for spotting unusual inputs. I do none of these, and the page does not claim them.
#
# ## 5. Question, predictions, controls
#
# **The question as numbers.** At each reading below the last: the distance (KL) from the layer's guess to the final guess, the loss against the true next token, the bias, and the prediction depth, for both lenses.
#
# **Predictions, written before the lenses were trained** (the commit that adds `prereg/2026-12-04-replication-31.md` dates them, and the dated entry under Deviations fixes the scoring rules):
#
# 1. The tuned lens is closer (KL) to the final answer than the logit lens at every reading below the last, most of all in early layers. It must hold for all 3 seeds, and the largest drop must fall in the first third of the readings.
# 2. The logit lens is the more biased, averaged over the readings below the last, for all 3 seeds.
# 3. Under the tuned lens the loss falls with depth, never rising by more than 0.1 nats between neighbouring readings.
# 4. On GPT-2 small my lens is within 10% of the library's, on mean KL over the readings below the last.
# 5. *Extension, not a replication.* Over the 7 checkpoints of `pythia-160m` from step 256, the answer settles at earlier layers as training goes on: Spearman's rho between step and mean prediction depth is below 0, and the depth at step 143,000 is below the depth at step 1,000. Step 0 is shown with no verdict.
#
# **Controls, and what each rules out.** A map fixed at the identity equals the logit lens exactly (a check that my lens code adds nothing of its own). A lens trained on shuffled targets (it should fail: the lens is learning the model, not the average). A lens on the untrained `step0` weights. My lens against the library's on GPT-2 small (my code finds what theirs finds). Two planted cases with a known answer, in section 8.
#
# ## 6. Setup
#
# **What this cell does:** chooses which tables to read (the real lens run if it is saved, otherwise the plumbing run of the same code), loads them and sets the pilot stamps.

# %% tags=["analyse"]
MODELS = A.FULL_MODELS if LENS_FULL else A.PLUMB_MODELS
CKPTS = A.FULL_CKPTS if LENS_FULL else A.PLUMB_CKPTS
LROOT = A.FULL_LENS if LENS_FULL else A.PLUMB_LENS
EROOT = A.EXT_FULL if EXT_FULL else A.EXT_PLUMB
DATA = {lab: A.load_model(LROOT, tag) for tag, lab in MODELS}
LAB1, LAB2 = [lab for _, lab in MODELS]
PAIRS = [(lab, DATA[lab]) for _, lab in MODELS]
CK = [(step, A.load_model(LROOT, tag)) for tag, step in CKPTS]
EXT = A.load_ext(EROOT)
ROWS = A.scorecard(DATA, EXT, LAB1)
print("lens tables:", LROOT.relative_to(ROOT), "| extension tables:", EROOT.relative_to(ROOT), "| pilot:", PILOT)
print("models:", [lab for _, lab in MODELS], "| seeds per model:", {lab: len(d["tuned"]) for lab, d in DATA.items()},
      "| passages:", DATA[LAB1]["logit"]["kl"].shape[0], "| readings:", DATA[LAB1]["logit"]["kl"].shape[1], "| extension checkpoints:", sorted(EXT))
print("Seeds: lens training order 0, 1, 2; shuffled-target control 0; bootstrap 3101.")

# %% [markdown]
# ## 7. Data
#
# **What the model reads.** The test text is 500 passages of 128 tokens from the WikiText-103 test split, picked once and frozen before the lenses were trained. Each is a start token and 127 tokens of ordinary text. The lenses train on 2 million tokens from the start of WikiText-103's training shard, so none of the test passages are seen in training. Everything is ordinary text.
#
# **What this cell does:** shows one passage as the model reads it, and one of the six example sentences used for the grids.

# %% tags=["analyse"]
from studies.passages_pythia import P31, load_passages

passage = load_passages(P31)[0]
ex = DATA[LAB2]["tuned"][0]["examples"][0]
display(Markdown(show_transcript([("A test passage (first 300 characters)", passage[:300]),
                                  ("An example sentence, as tokens the model reads", " | ".join(ex["tokens"]))])))
print("passages:", len(load_passages(P31)), "| each a start token and 127 text tokens" + (" | pilot tables use made-up token streams, so the example above is made up" if PILOT else ""))

# %% [markdown]
# ## 8. Does the pipeline work?
#
# Before I read any number as a result, the lens code has to undo a known change and leave alone a known nothing.
#
# **Check 1, planted rotation.** A toy model whose readings are known rotations of its final stream. The trained lens must undo the rotation (KL near zero), while the logit lens fails. **Check 2, planted identity.** A toy model whose readings already equal the final stream. The lens must stay the identity. **Check 3.** A lens with all-zero maps must equal the logit lens exactly.
#
# **What this cell does:** runs the three checks now, on CPU, in a few seconds, and prints the numbers.

# %% tags=["analyse"]
chk = LN.planted_checks()
print(f"check 1, planted rotation: mean KL {chk['rotation_logit_kl']:.4f} for the logit lens and {chk['rotation_tuned_kl']:.6f} for the trained lens "
      f"({chk['rotation_tuned_kl'] / chk['rotation_logit_kl']:.2%} of it)")
print(f"check 2, planted identity: largest weight after training {chk['identity_largest_weight']:.1e}, KL {chk['identity_kl']:.1e}")
print("check 3, all-zero maps equal the logit lens exactly:", chk["zero_map_equals_logit_lens"])
planted_chart(chk, NB)
plt.show()

# %% [markdown]
# *Reading it.* The chart is check 1: the orange bars are the logit lens, which cannot see through the rotation, and the blue bars are the trained lens. The rotation is undone to under 1% of the logit lens's distance, and the identity does not move. Both are checks on the code, not on any language model. They run again every time this page is built.
#
# **Check 4, the last reading.** At the last reading every lens is the model's own output, so its distance from the final answer must be zero. **Check 5, my code against the collector.** In the real run I recompute the logit lens at the last checkpoint of `pythia-160m` and compare it with the tables the shared pass saved, which were made by separate code.
#
# **What this cell does:** prints the largest distance at the last reading in every table, and the comparison with the collector.

# %% tags=["analyse"]
last = {lab: max(float(np.abs(u["kl"][:, -1]).max()) for u in [d["logit"], *d["tuned"]]) for lab, d in DATA.items()}
print("check 4, largest KL at the last reading:", {lab: f"{v:.1e}" for lab, v in last.items()})
for lab, d in DATA.items():
    m = d["logit"]["meta"]
    if "identity_max_abs_diff_loss" in m:
        print(f"identity control, {lab}, zero-weight lens against the logit lens on the first {m['identity_passages']} test passages: "
              f"largest difference in loss {m['identity_max_abs_diff_loss']:.1e}, in KL {m['identity_max_abs_diff_kl']:.1e} (tolerance 1e-4)")
if LENS_FULL and EXT_FULL:
    mine = DATA[LAB2]["logit"]["kl"]
    theirs = EXT[143000]["kl"]
    print(f"check 5, my logit lens against the collector's table at step 143,000: largest difference in per-passage KL {np.abs(mine - theirs).max():.1e}")
else:
    print("check 5 needs the real lens run and the collector's tables for pythia-160m: not available in the pilot build")

# %% [markdown]
# ## 9. The real run
#
# The trainer and reader are `studies/lens31.py` and `scripts/run_31.py`. The run trains one lens at a time, reads it on the 500 test passages, writes small tables for it and a marker, and moves on, so a stopped run resumes at the first lens not done. This notebook downloads and trains nothing: it reads the small tables, so a new way to summarise a lens never needs a model.
#
# **What this cell does:** draws where each table comes from.

# %% tags=["analyse"]
nodes = {"Hugging Face:\nmodel, text,\nlibrary lens": (11, 30), "scripts/run_31.py\ntrain and read\neach lens": (36, 30), "studies/lens31.py\nlens, trainer,\nreader": (36, 8),
         "data/31/summaries/\nsmall tables\nper lens": (62, 44), "data/pythia/31/160m/\nlogit-lens tables\nper checkpoint": (62, 16), "This notebook\nscores, draws": (88, 30)}
k = list(nodes)
concept_map(nodes, [(k[0], k[1], ""), (k[2], k[1], "used by"), (k[1], k[3], "writes"), (k[4], k[5], "read only"), (k[3], k[5], "read only")],
            highlight=[k[5]], title="Where each table comes from", nb=NB, name="data_flow", box_w=17,
            alt="Data flow diagram. A Hugging Face download feeds the run script, which uses the lens code and writes small tables for each lens. The collector's "
                "logit-lens tables for each checkpoint are separate. This notebook reads both sets of tables and writes the figures.")
plt.show()

# %% tags=["collect"]
# Collect cell: nothing is downloaded or trained here. It prints the checks on the saved tables (names, sizes, hashes from the done markers).
n_units = 0
for p in sorted(Path(LROOT).rglob("_done.json")):
    n_units += 1
    if p.parent.name in ("logit", "tuned_seed0"):
        m = json.loads(p.read_text())
        print(p.parent.parent.name, p.parent.name, {k: f"{v['bytes']:,} B {v['sha256'][:8]}" for k, v in list(m["files"].items())[:2]}, f"{m['seconds']} s")
print(n_units, "lens tables read | total size:", f"{sum(f.stat().st_size for f in Path(LROOT).rglob('*') if f.is_file()) / 1e6:.1f} MB")
print("extension tables:", len(A.ext_steps_available(EROOT)), "checkpoints at", EROOT.relative_to(ROOT))

# %% [markdown]
# ## 10. Results
#
# **The first look: distance to the final answer.** For each reading below the last I average the KL from the model's final guess to the lens's guess over the 500 passages. The dashed line is the logit lens. The solid line is the tuned lens, mean of 3 seeds, with a band from the lowest to the highest seed. Prediction 1 says solid is below dashed everywhere.
#
# **What this cell does:** draws it for both models.

# %% tags=["analyse"]
kl_by_layer(PAIRS, NB, STAMP_L)
plt.show()
for lab, d in DATA.items():
    lg, tu = A.layer_mean(d["logit"]["kl"])[:-1], A.seed_band(d["tuned"], "kl")[0][:-1]
    lo, hi = A.boot_ci(A.below_last(d["logit"]["kl"])), A.boot_ci(A.below_last(d["tuned"][0]["kl"]))
    print(f"{lab}: mean KL over readings below the last, logit lens {lg.mean():.3f} (95% interval over passages {lo[0]:.3f} to {lo[1]:.3f}), "
          f"tuned lens seed 0 {A.below_last(d['tuned'][0]['kl']).mean():.3f} ({hi[0]:.3f} to {hi[1]:.3f}); readings where tuned is lower: {int((tu < lg).sum())} of {len(lg)}")

# %% [markdown]
# *Reading it.* A lower line is closer to the final answer. Prediction 1 says the solid line is below the dashed one at every reading, with the biggest gap in the first third of the readings. The band is the spread over 3 seeds. The seeds change only the order of the training batches, because the lens starts from the identity, so a narrow band means the training is stable, not that the result is certain. The intervals printed above are over the 500 passages.
#
# **The loss.** Loss against the true next token, by reading. It starts high at the embeddings and ends at the model's own loss.
#
# **What this cell does:** draws it, and prints the largest rise between neighbouring readings for each seed (prediction 3).

# %% tags=["analyse"]
loss_by_layer(PAIRS, NB, STAMP_L)
plt.show()
for lab, d in DATA.items():
    r3 = A.p3_model(d["tuned"])
    print(f"{lab}: largest rise in tuned-lens loss between neighbouring readings, by seed: {[round(x, 3) for x in r3['largest_rise_per_seed']]} nats (limit 0.1); ends below start: {r3['ends_below_start']}")

# %% [markdown]
# *Reading it.* Prediction 3 allows no rise of more than 0.1 nats between neighbouring readings. The last step goes to the model's own output, which is the same for both lenses, so the two lines meet there.
#
# **A grid of guesses.** One example sentence under the tuned lens: one column per token, one row per reading, each cell the top guess, shaded by its probability. An orange box marks, in each column, the first reading from which the top guess equals the model's final guess and stays equal.
#
# **What this cell does:** draws the grid for one of the six example sentences.

# %% tags=["analyse"]
example_grid(DATA[LAB2]["tuned"][0]["examples"][0], f"{LAB2}, tuned lens (seed 0): top guess at each reading", NB, STAMP_L)
plt.show()

# %% [markdown]
# *Reading it.* Read a column from the bottom up: the box shows the reading where that token's guess settles on the final one. Dark cells are ones where the lens is confident. This is one sentence and one seed, so it is an illustration, not a statistic.
#
# **The same sentence under both lenses.** The same grid for the logit lens (top) and the tuned lens (bottom).
#
# **What this cell does:** draws both grids for another example sentence.

# %% tags=["analyse"]
grids_compare(DATA[LAB2]["logit"]["examples"][5], DATA[LAB2]["tuned"][0]["examples"][5], NB, STAMP_L)
plt.show()

# %% [markdown]
# *Reading it.* This is the before and after of the lens. Where the boxes are lower down the grid under one lens than the other, that lens only reads the answer at a later layer. The title gives the average reading for this one sentence.
#
# **Bias.** For each reading, how far a lens's average guess is from the model's average guess, in nats. Prediction 2 says the logit lens is higher.
#
# **What this cell does:** draws it, and prints the average over readings for each lens and seed.

# %% tags=["analyse"]
bias_by_layer(PAIRS, NB, STAMP_L)
plt.show()
for lab, d in DATA.items():
    r2 = A.p2_model(d["logit"], d["tuned"])
    print(f"{lab}: bias averaged over readings below the last: logit lens {r2['logit_bias']:.3f}, tuned lens by seed {[round(x, 3) for x in r2['tuned_bias_per_seed']]}; logit above tuned at every reading: {r2['logit_above_tuned_at_every_reading']}")

# %% [markdown]
# *Reading it.* A high line means the lens, on average, hands out probability to the wrong tokens at that layer. The bias is a different question from the distance: a lens can be close on each token and still be biased on average, or the other way round. I show both.
#
# **Prediction depth.** For every token, the first reading whose top guess equals the final top guess and stays equal. The bars are the share of tokens at each depth. A bar further left means the answer is readable earlier.
#
# **What this cell does:** draws it for both lenses (the tuned lens at seed 0) and both models.

# %% tags=["analyse"]
depth_hist(PAIRS, NB, STAMP_L)
plt.show()
for lab, d in DATA.items():
    print(f"{lab}: mean prediction depth, logit lens {A.mean_depth(d['logit']['depth']):.2f}, tuned lens by seed {[round(A.mean_depth(t['depth']), 2) for t in d['tuned']]}")

# %% [markdown]
# *Reading it.* The last reading always counts as settled, so depth cannot be larger than the last reading. If the bars under one lens sit to the left of the other's, that lens lets me read the answer earlier. That is a statement about the lens as much as about the model.
#
# **My lens beside the library's, GPT-2 small only.** The library publishes a ready-made lens for GPT-2 small. I read it with my code on the same passages. I use no lens made for another model, and there is no library lens for the standard `pythia-160m`, because the published Pythia lenses are for the `-deduped` models, which are different weights.
#
# **What this cell does:** draws my lens, the library's and the logit lens together, and prints the gap.

# %% tags=["analyse"]
r4 = ROWS[3]["detail"]                      # the scorecard's prediction 4, so the gate on the identity control applies here too
library_vs_mine(LAB1, DATA[LAB1], DATA[LAB1]["library"], r4, NB, STAMP_L)
plt.show()
if "mine" in r4:
    print(f"{LAB1}: mean KL over readings below the last: mine {r4['mine']:.4f} (seeds {[round(x, 4) for x in r4['mine_by_seed']]}), library {r4['library']:.4f}, mine minus library {r4['signed_difference']:+.4f}, relative gap {r4['relative_gap']:.1%} (limit 10%)")
    meta = DATA[LAB1]["library"]["meta"]
    print("library file:", meta.get("library_file", meta.get("stand_in")), "| hash", meta.get("library_sha256_16", "(stand-in file)"))
else:
    print("prediction 4: not tested.", r4.get("reason", "The library's lens failed its hash, config or shape check, so it was not read."))

# %% [markdown]
# *Reading it.* My lens has a short run on WikiText with a start token in front. I did not find out how the library's published file was trained, so I cannot say whether the gap comes from the training. Here my lens is closer to the final answer than theirs on my passages, and the gap is in the table above; prediction 4 is scored on it.

# %% [markdown]
# ## 11. Checking the grader
#
# There is no judge in this notebook. Every measure is a number computed from the model's guesses, so there is nothing to hand-label. The checks that play the part of a grader are in section 8: two planted cases with known answers, the identity check and the last-reading check.

# %% [markdown]
# ## 12. Trying to break it
#
# **Could the tuned lens just be learning the average output?** If so it would reduce the distance without reading the layer. The shuffled-target control trains the same lens on the final guesses of other positions. It should stay far from the final answer. **Is the lens doing anything on an untrained model?** A lens trained on the `step0` weights shows what it learns when the layers hold nothing yet.
#
# **What this cell does:** draws the mean distance for the logit lens, the trained lens and the shuffled lens in each model, and for the logit and trained lens at step 0.

# %% tags=["analyse"]
controls_chart(PAIRS, CK[0][1], NB, STAMP_L)
plt.show()
for lab, d in DATA.items():
    c = A.controls(d)
    print(f"{lab}: shuffled-target lens mean KL {c['shuffled_mean_kl']:.3f} against {c['trained_seed0_mean_kl']:.3f} for the trained lens; shuffled above trained at every reading: {c['shuffled_above_trained_everywhere']}")
m0 = CK[0][1]
print(f"step-0 model: logit lens mean KL {A.below_last(m0['logit']['kl']).mean():.3f}, trained lens {A.below_last(m0['tuned'][0]['kl']).mean():.3f}; "
      f"top-1 accuracy against the true next token at the last reading {m0['logit']['acc'][:, -1].mean():.3f}")

# %% [markdown]
# *Reading it.* The shuffled lens is the control that should fail. It behaves as it should if its bar is above the trained lens's at every reading, which the printed line says for each model. The step-0 numbers have no verdict: they show what a lens learns on a model that has not been trained.
#
# **Extension, not a replication: the logit lens across training.** The shared pass saved the logit lens's per-layer tables for `pythia-160m` at 8 checkpoints. The heatmap shows loss at each reading and checkpoint. This is read from the saved tables, and no model is loaded.
#
# **What this cell does:** draws the extension's heatmap.

# %% tags=["analyse"]
checkpoint_heatmap(EXT, NB, STAMP_E)
plt.show()

# %% [markdown]
# *Reading it.* Each row is a checkpoint, each column a reading, and darker cells are lower loss. Read a row to see where in the model the loss falls. Read down a column to see training. This is the extension, and `pythia-160m` has one training run, so it is one history and not a population.
#
# **Extension, not a replication: tuned lenses at four checkpoints.** I also trained a lens, one seed each, at steps 0, 1,000, 20,000 and 143,000. **What this cell does:** draws their distances beside the logit lens's, and prints prediction 5's numbers.

# %% tags=["analyse"]
checkpoint_tuned(CK, NB, STAMP_E)
plt.show()
r5 = A.p5(EXT)
print("prediction 5 numbers:", {k: v for k, v in r5.items() if k != "depth_by_step"}, "| mean depth by step:", {s: round(v, 2) for s, v in r5.get("depth_by_step", {}).items()})
if "depth_by_step" not in r5:
    print({s: round(A.mean_depth(EXT[s]["depth"]), 2) for s in sorted(EXT)})

# %% [markdown]
# *Reading it.* A line close to its dashed twin means the tuned lens adds little at that checkpoint. This is an extension with one seed per checkpoint, so it shows a pattern, and the verdict for prediction 5 uses only the logit-lens depths over the 7 checkpoints from step 256.
#
# ## 13. What I found
#
# **What this cell does:** scores each of the five predictions against the numbers, using the rules I wrote down before the lenses were trained. Each line is generated from the saved tables.

# %% tags=["analyse"]
for r in ROWS:
    print(A.score_line(r, PILOT))
print("Causal check from the paper (the lens reads what the model uses): not attempted, as the scoring rules said.")
if PILOT:
    display(Markdown("**No finding is stated in this build.** The lines above come from the tiny test run, so the verdict column reads `PILOT, no verdict`."))
else:
    held = [r for r in ROWS if r["verdict"] == "held"]
    d = {r["n"]: r["detail"] for r in ROWS}
    g, p = LAB1, LAB2
    display(Markdown(f"""**{len(held)} of the 5 predictions held.**

1. **Closer to the final answer: {ROWS[0]['verdict']}.** The tuned lens is lower than the logit lens at all 12 readings below the last, in all 3 seeds, in both models. The smallest drop is {min(d[1][g]['smallest_drop_per_seed']):.2f} nats for {g} and {min(d[1][p]['smallest_drop_per_seed']):.2f} for {p}. The largest drop is at reading 0 ({d[1][g]['largest_drop']:.1f} and {d[1][p]['largest_drop']:.1f} nats), inside the first third.
2. **Less biased: {ROWS[1]['verdict']}.** Averaged over the readings, the logit lens's bias is {d[2][g]['logit_bias']:.2f} for {g} and {d[2][p]['logit_bias']:.2f} for {p}. The tuned lens's is {min(d[2][g]['tuned_bias_per_seed']):.2f} to {max(d[2][g]['tuned_bias_per_seed']):.2f} and {min(d[2][p]['tuned_bias_per_seed']):.2f} to {max(d[2][p]['tuned_bias_per_seed']):.2f}.
3. **Loss falls with depth: {ROWS[2]['verdict']}.** In every seed of both models the tuned lens's loss does not rise between any two neighbouring readings (the largest change is {max(d[3][g]['largest_rise_per_seed']):.2f} and {max(d[3][p]['largest_rise_per_seed']):.2f} nats, a fall), and it ends below where it began.
4. **Within 10% of the library's lens: {ROWS[3]['verdict']}.** On {g}, mine averages {d[4]['mine']:.2f} nats and the library's {d[4]['library']:.2f}, a gap of {d[4]['relative_gap']:.1%}. Mine minus the library's is {d[4]['mine'] - d[4]['library']:.2f}, so mine is the closer one. I did not test the reason.
5. **Extension, not a replication, answer settles earlier in training: {ROWS[4]['verdict']}.** Mean prediction depth is {d[5]['depth_by_step'][256]:.2f} at step 256, {d[5]['depth_by_step'][1000]:.2f} at 1,000 and {d[5]['depth_by_step'][143000]:.2f} at 143,000. The rank correlation with step is {d[5]['rho']:+.2f}, the opposite sign to the prediction. Step 0 reads {d[5]['depth_by_step'][0]:.2f}, with no verdict.

**The learning rate.** My lens used PyTorch's SGD at rate 1.0 for every lens. The library's own rate, as PyTorch receives it, is 0.1, so each of my steps is ten times larger (entry 3 of the prediction file). No lens failed to train, so no fallback rate was used. **The causal check** from the paper was not attempted."""))

# %% [markdown]
# **What this cell does:** shows the first chart of section 10 again beside the scorecard.

# %% tags=["analyse"]
display(Image(filename=str(ROOT / "figures/31/ch1_kl.png"), width=900))
display(Markdown("*Reading it.* This is the chart for prediction 1. The numbers in the scorecard above are the readings where the solid line is below the dashed one."))

# %% [markdown]
# ## 14. What this does not show
#
# - **That a lens shows what the model uses.** A lens shows what can be decoded from a layer. The paper checks use with a causal test, which I did not attempt. A decodable guess may never be read by later layers.
# - **That my lens is the paper's lens.** I trained on 2 million tokens, one thirty-second of the paper's, on different text, so a gap to their published lens may be partly a training gap.
# - **That this holds for larger models.** Two small models, one training run each for the checkpoint extension. The paper's uses on larger models are out of scope.
# - **That layers hold concepts.** A top guess is a token. A concept can be present in a layer without being the layer's next-token guess.
# - **That the training steps are a finding.** The extension reads one run at eight checkpoints, with one lens seed at four of them. It is an extension, not a replication.
#
# ## 15. What I would do next, and how to re-run
#
# **Next.** Read the tuned lens across the fine-tuning checkpoints of notebook 32 (not yet published), and use each layer's guess as the depth axis for the lead-lag maps of my concept-formation project.
#
# **Re-run.** `make nb N=31` runs this notebook from the saved tables in under three minutes. The lenses come from `uv run python -m scripts.run_31`, run on the RTX 3080 PC, which downloads GPT-2 small, four checkpoints of `pythia-160m` (about 1.5 GB, each deleted after use) and one shard of WikiText-103. Cost: 0 USD.

# %% [markdown]
# ## 16. What this means for AI safety
#
# **What the result tells us.** On two small models, a trained lens reads each layer's guess much closer to the final answer than the simple lens, with far less bias. It matched the library's lens only loosely (19% gap). The answer did not settle earlier as `pythia-160m` trained, which I had predicted. A lens shows what can be decoded, not what the model uses, and I did not attempt the paper's causal check.
#
# **What it lets us do.**
#
# - **See where a model commits.** A quick view of the layer where an answer settles: on average reading 7.6 to 7.9 of 12 under the tuned lens, against 10.2 to 11.3 under the logit lens.
# - **Check "this concept lives at layer L".** A claim read with an unchecked lens may only describe the lens.
# - **My research.** A depth axis for the concept-formation project, with the lens's bias known first.
#
# **A small visual.** The map below shows where this sits among safety approaches.

# %% tags=["analyse"]
fig = safety_map(0, 1, "notebook 31", NB,
                 "Map of four safety approaches in a row: understand the model's internals, measure its behaviour, shape it in training, oversee "
                 "and control it at run time. The first box is filled and labelled notebook 31. A curved arrow runs from it to the second box, "
                 "measure its behaviour, labelled what this result helps most.")
plt.show()
display(Markdown("*Reading it.* The result sits in the first box, because it reads inside a model. It helps most with the second, because it gives a way to read what a model is about to say before its last layer."))

# %% [markdown]
# **Open questions.**
#
# 1. Are there better ways to ask a layer what it holds? ([Ghandeharioun et al. 2024](https://arxiv.org/abs/2401.06102))
# 2. Does a layer already hold tokens further ahead? ([Pal et al. 2023](https://arxiv.org/abs/2311.04897))
# 3. Can weights be read the same way without running the model? ([Dar et al. 2022](https://arxiv.org/abs/2209.02535))
# 4. Do such readings stay steady across training? ([Tigges et al. 2024](https://arxiv.org/abs/2407.10827))
#
# **Next experiment.** Tuned-lens readings on the fine-tuning checkpoints of notebook 32.

# %% [markdown]
# ## Glossary
#
# Each term links to the box where I first explain it.
#
# - [Residual stream](#concept-residual-stream): the running total each layer adds to.
# - [Unembedding and the final guess](#concept-unembedding): the last stage that turns the stream into probabilities for the next token.
# - [Logit lens](#concept-logit-lens): reading a layer by sending it straight through that last stage.
# - [Tuned lens](#concept-tuned-lens): the same, with a trained affine map in front for each layer.
# - [KL](#concept-kl): how far apart two guesses are, in nats.
# - [Bias of a lens](#concept-lens-bias): how far a lens's average guess is from the model's.
# - [Prediction depth](#concept-prediction-depth): the first reading whose top guess equals the final one and stays.
#
# **Original paper:** Belrose et al. 2023, [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112). **Logit lens:** nostalgebraist 2020, [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). **Models:** GPT-2 small, and Pythia ([Biderman et al., 2023](https://arxiv.org/abs/2304.01373)).

# %% [markdown]
# ## One-page visual summary
#
# **What this cell does:** draws a one-page summary card from the saved tables, with the distance chart in the middle.

# %% tags=["analyse"]
r1 = ROWS[0]["detail"]
fig = summary_card(
    "Reading each layer's guess",
    left=[("Question", "Where in a model does the answer form, and is a trained lens a more faithful way to read a layer?\nFollows Belrose et al. 2023."),
          ("What I did", "Trained my own lens, 3 seeds, on GPT-2 small and pythia-160m.\nRead 500 held-out passages two ways.\nControls: identity, shuffled, step 0, library.")],
    right=[("What it shows", ("Pilot build: a tiny test run of the same code. No number here is a finding." if PILOT else
                              "\n".join(f"P{r['n']}{' (extension)' if r['n'] == 5 else ''}: {r['verdict']}" for r in ROWS))),
           ("What it does not show", "That a decodable guess is what the model uses.\nLarge models.\nThe paper's causal check, which I did not attempt.")],
    image=ROOT / "figures/31/ch1_kl.png", footer="AI Safety Replications, part 31. Original paper: arxiv.org/abs/2303.08112", nb=NB, name="visual_summary",
    alt="One-page summary card. Left: the question and what I did. Middle: the distance chart, KL to the final answer by reading for the logit lens and the tuned lens. "
        "Right: what it shows and what it does not show.", stamp=STAMP)
plt.show()

# %% [markdown]
# *How to read this card.* Left: the question and what I did. Middle: the key chart, distance to the final answer for the two lenses. Right: the scored predictions and the limits.

# %% [markdown]
# ## Appendix: reproduce
#
# Nothing here is needed to read the notebook. It is for anyone who wants to re-run it.
#
# **What this cell does:** prints the cost and the history of the prediction file.

# %% tags=["analyse"]
print("Paid calls in this notebook: none. Cost: 0 USD.")
print("Prediction file: prereg/2026-12-04-replication-31.md. First committed on 4 Dec 2026 (04:47 GMT) in one commit with the files for three other notebooks, "
      "and amended once at 05:25 GMT, both before the first table of the shared pass (05:38 GMT). The plumbing run on pythia-70m existed before the first commit.")
print("A dated entry under Deviations, written on 5 Dec 2026 before any lens was trained and before any collected table was read, fixes the scoring rules.")

# %% [markdown]
# **Commands.**
#
# ```
# uv sync --extra model --extra concepts
# make nb N=31                                               # run this notebook from the saved tables
# uv run python -m scripts.run_31 --plumbing                 # CPU test of the whole pipeline on tiny models (about a minute)
# flock /tmp/gpu.lock uv run python -m scripts.run_31 --pilot   # speed, memory and training loss on GPT-2 small, a few minutes
# flock /tmp/gpu.lock uv run python -m scripts.run_31          # the full run, resumable, ends with DONE or STOPPED
# uv run pytest tests/test_lens31.py tests/test_analyse31.py   # planted cases and scoring rules
# ```
#
# The runner deletes each `pythia-160m` checkpoint from the Hugging Face cache after use. Trained lens weights (about 28 MB each) are kept under `data/31/lenses/` and are not committed.
