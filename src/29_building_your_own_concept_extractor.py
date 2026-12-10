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
# **AI Safety Replications, part 29**
#
# # Building your own concept extractor
#
# **If I train my own sparse autoencoder on a small language model, do I get readable features, and do they split into finer ones as the dictionary grows?**
#
# Part 29 of *AI Safety Replications*, in the series *How concepts form*. This replicates [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) (Bricken et al., 2023; a web article, not on arXiv) at a small scale, on a public one-layer model. The training and every measurement ran on my own PC, with no paid call. The blind ratings in Part B are the one step done elsewhere, by a hosted model. The table below gives the details.

# %% tags=["status"]
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data/29"
REAL = (DATA / "real/run_info.json").exists()  # the real run's tables; otherwise the notebook draws from the plumbing run
MODE = "real" if REAL else "plumbing"
FOLDER = DATA / MODE
RUN = json.loads((FOLDER / "run_info.json").read_text())

from IPython.display import Markdown, display

MULTS = RUN["mults"]
N_FEAT = [int(m * 2048) for m in MULTS]
M = RUN["machine"]
status_rows = f"""
| | |
|---|---|
| **Model** | `{RUN["model_repo"]}` (TransformerLens name `{RUN["tl_name"]}`): one layer, 8 heads, MLP width {RUN["model_config"]["d_mlp"]:,}, {RUN["model_config"]["act_fn"].upper()}, trained on {RUN["model_config"]["dataset_name"]} |
| **Where I read it** | the MLP's activations after the GELU, `{RUN["hook"]}`: {RUN["model_config"]["d_mlp"]:,} numbers per token |
| **Autoencoders** | {", ".join(f"{m:g} times ({n:,} features)" for m, n in zip(MULTS, N_FEAT))}; two seeds each; a third and fourth autoencoder at {MULTS[1]:g} times on a random-weights copy of the model and on shuffled activations |
| **Tokens** | {", ".join(f"{RUN['settings']['budgets_steps'][str(m)] * RUN['settings']['batch'] / 1e6:g} million at {m:g} times" for m in MULTS)} |
| **Machine** | my PC: {M["gpu"] or "CPU only"}; PyTorch {M["torch"]}; {"trained on 5 and 6 December 2026, measured on " if REAL else "run on "}{M["date_utc"][:10]} |
| **Cost** | 0 USD |
| **Status** | Version 2, 6 Dec 2026{"; Part B ratings pending" if (REAL and not (DATA / "hand_labels/ratings_counts.json").exists()) else ""} |
| **Commit** | {"private history (see prereg/README.md)" if REAL else M["commit"]} |
"""
display(Markdown(status_rows))
if REAL:
    display(Markdown("**Run notes.** The whole run, the sweep and all eight autoencoders, trained on my own PC, on one RTX 3080, in TF32; no rented machine was used. "
                     "Training was interrupted three times and each time continued from its saves, never restarted from the beginning. "
                     "Early on, I paused it at step 2,673 of the 16-times autoencoders so that another job could use the GPU; it continued at 10:10 on 5 December. "
                     "The system then killed it at 15:03 on 5 December (exit code 137, most likely for memory); it continued from the saves at step 50,000 of the 16-times autoencoders. "
                     "I stopped it on purpose at 01:51 on 6 December and it continued from step 10,238 of 50,000 for the last group, the random-weights and shuffled-column autoencoders. "
                     "Training finished and saved at 04:43 on 6 December. The analysis stage then ran out of GPU memory at its start, because the training models were still loaded; "
                     "it was rerun at 04:53 with the finished weights skipped and ran to the end. The tables below come from that rerun."))
if not REAL:
    display(Markdown(f"**This build draws every table and picture from the plumbing run** (about 200,000 real activations used again and again for {RUN['settings']['budgets_steps'][str(MULTS[0])]} steps, dictionaries of {', '.join(f'{n:,}' for n in N_FEAT)} features, a learning rate of {RUN['settings']['lr']:g} and a {RUN['settings']['warmup']}-step start so that 600 steps learn something; far too short to converge). Each picture carries a grey stamp, \"PLUMBING TEST, NOT A RESULT\". Nothing below is a finding."))

# %% tags=["analyse"]
import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.plots import ACCENT, INK, MUTED, SERIES, concept_map, flow_diagram, new_fig, safety_map, save_fig, summary_card, use_style
from common.stats import detectable_difference, wilson_interval
from studies import sae29 as a
from studies.figs29 import *  # the drawing helpers: they only read the saved tables

use_style()
NB = "29"
LIVE = os.environ.get("LIVE") == "1"
assert not LIVE, "This notebook only reads saved tables. Training is in scripts/collect_29.py."
STAMP = None if REAL else "PLUMBING TEST, NOT A RESULT"
FIGNB = NB if REAL else f"{NB}/plumbing"
print("LIVE = False: nothing in this notebook trains a model or loads one.")


def out(fig, name: str, alt: str):
    """Save a figure (stamped when it comes from the plumbing run) and show it."""
    if not REAL or name == "planted":  # the planted test is a plumbing check even in the real build
        plumbing_title(fig, name)
        if REAL:
            alt = f"Plumbing test, not a result. {alt}"
    save_fig(fig, name, alt, FIGNB, stamp=STAMP)
    plt.show()


def show_table(df) -> None:
    """Show a DataFrame as a Markdown table."""
    head = "| " + " | ".join(str(c) for c in df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "\n".join("| " + " | ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in row) + " |" for row in df.itertuples(index=False))
    display(Markdown(head + body))


def hash_line(path: Path) -> str:
    return f"{path.name:18s} {path.stat().st_size / 1e3:8.0f} kB   hash {hashlib.sha256(path.read_bytes()).hexdigest()[:8]}"


def need(name: str) -> Path:
    """A saved table. A missing one stops the notebook: nothing is ever recomputed here."""
    p = FOLDER / name
    assert p.exists(), f"{name} is missing from {FOLDER.relative_to(ROOT)}. Build it with scripts/collect_29.py."
    return p


# %% tags=["collect"]
Q = json.loads(need("quality.json").read_text())
DENS = np.load(need("density.npz"))
TOP = np.load(need("top20.npz"))
SWEEP = json.loads(need("sweep.json").read_text())
PAIRING = json.loads(need("pairing.json").read_text())
TREES = json.loads(need("trees.json").read_text())
EXAMPLES = json.loads(need("examples.json").read_text())
PASSAGE = json.loads(need("passage.json").read_text())
SPLIT = [np.load(need(f"split_s{s}.npz")) for s in (0, 1)]
MATCH = [np.load(need(f"match_{k}.npz")) for k in range(len(MULTS))]
PLANTED = json.loads((DATA / "plumbing/planted.json").read_text())
for fn in ("quality.json", "density.npz", "top20.npz", "sweep.json", "pairing.json", "trees.json", "examples.json", "passage.json", "split_s0.npz", "split_s1.npz"):
    print(hash_line(FOLDER / fn))

# %% tags=["analyse"]
names = lambda m, s: f"x{m:g}_s{s}"
MID = MULTS[1]
NAME_MID = names(MID, 0)
N_TOK = int(DENS["n_tokens"])
LIVE_MASK = {k: a.density_classes(DENS[k], N_TOK)["live"] for k in DENS.files if k != "n_tokens"}
CONV = {m: bool(Q[names(m, 0)]["convergence"]["ok"] and Q[names(m, 1)]["convergence"]["ok"]) for m in MULTS}
PRED_SIZES = [m for m in MULTS if CONV[m]]
MATCH_TABLES = [{**{k: MATCH[i][k] for k in MATCH[i].files}, "share": PAIRING[str(i)]["mutual_share"]} for i in range(len(MULTS))]
conc = lambda key, ids: a.concentrations(TOP[f"{key}__tok"], ids)
CONC = {
    "real features (seed 0)": conc(NAME_MID, np.flatnonzero(LIVE_MASK[NAME_MID])),
    "random-weights model": conc(f"{NAME_MID}_random", np.flatnonzero(LIVE_MASK[f"{NAME_MID}_random"])),
    "shuffled columns": conc(f"{NAME_MID}_shuffled", np.flatnonzero(LIVE_MASK[f"{NAME_MID}_shuffled"])),
    "neurons": conc("neurons", np.arange(2048)),
}
DIFF = {
    "random": dict(zip(("diff", "lo", "hi"), a.bootstrap_median_diff(CONC["real features (seed 0)"], CONC["random-weights model"]))),
    "shuffled": dict(zip(("diff", "lo", "hi"), a.bootstrap_median_diff(CONC["real features (seed 0)"], CONC["shuffled columns"]))),
}
print("converged by size (both seeds):", {f"{m:g}x": CONV[m] for m in MULTS})


def ratings():
    """Blind ratings as counts of clear, mixed and unclear for features and neurons, from the saved counts file. Otherwise None.

    The counts are checked against the per-item file (item, kind, id, rating) that scripts/handlabels_29.py --finish writes from the rated sheet and its key.
    """
    f = DATA / "hand_labels/ratings_counts.json"
    if not (REAL and f.exists()):
        return None
    counts = json.loads(f.read_text())
    by_item = pd.read_csv(DATA / "hand_labels/ratings_by_item.csv")
    for kind in ("features", "neurons"):
        got = by_item.loc[by_item["kind"] == kind, "rating"].value_counts()
        assert int(got.sum()) == counts[kind]["n"] and all(int(got.get(v, 0)) == counts[kind][v] for v in ("clear", "mixed", "unclear")), "the counts file and the per-item ratings disagree"
    return counts


RATINGS = ratings()

# %% tags=["analyse"]
res = {"quality": {s: {"var": Q[names(MID, s)]["final"]["var"], "loss_recovered": Q[names(MID, s)]["loss"]["recovered"]} for s in (0, 1)},
       "ratings": None if RATINGS is None else {"feature_clear": RATINGS["features"]["clear"], "feature_n": RATINGS["features"]["n"],
                                                "neuron_clear": RATINGS["neurons"]["clear"], "neuron_n": RATINGS["neurons"]["n"]},
       "match": {m: PAIRING[str(i)]["mutual_share"] for i, m in enumerate(MULTS) if CONV[m]},
       "random": DIFF["random"], "shuffled": DIFF["shuffled"]}
big_k = a.splitting_size_index(MULTS, CONV)  # parents must converge too
live_small = np.flatnonzero(LIVE_MASK[names(MULTS[0], 0)])
if big_k is not None:
    cos_big = SPLIT[0][f"cos{big_k}"].astype(np.float32)
    kids_big = a.n_children(cos_big[live_small], LIVE_MASK[names(MULTS[big_k], 0)][SPLIT[0][f"idx{big_k}"][live_small]])
    res["split"] = {"share": float((kids_big >= 2).mean()), "n_roots": len(live_small), "size": f"{MULTS[big_k]:g}"}
ROWS = a.score_predictions(res)
for r_ in ROWS:
    r_["text"] = r_["text"].replace("4 times", f"{MID:g} times")
N_HELD, N_FAILED = sum(r_["held"] is True for r_ in ROWS), sum(r_["held"] is False for r_ in ROWS)
VOID = [r_["id"] for r_ in ROWS if r_["held"] is None]  # the check on its measure failed: neither held nor failed
NOT_SCORED = [i for i in range(1, 6) if i not in {r_["id"] for r_ in ROWS}]
name_them = lambda ids: ("prediction " if len(ids) == 1 else "predictions ") + " and ".join(map(str, ids))

# %% [markdown]
# ## 1. The short version

# %% tags=["analyse"]
def lines_for_short_version() -> str:
    scored = {r["id"] for r in ROWS}
    parts = [f"I trained sparse autoencoders (dictionaries of features) on the {RUN['model_config']['d_mlp']:,} MLP numbers of a one-layer model, at {', '.join(f'{m:g}' for m in MULTS)} times its width, two seeds each. "
             f"I wrote five predictions down before the run. {N_HELD + N_FAILED} could be decided here: {N_HELD} held and {N_FAILED} did not."
             + (f" {name_them(VOID).capitalize()} is void." if VOID else "") + (f" {name_them(NOT_SCORED).capitalize()} is not scored." if NOT_SCORED else "")
             + " Every verdict below comes from the table in section 13.", ""]
    for r in ROWS:
        parts.append(f"- **Prediction {r['id']}** ({'held' if r['held'] else 'did not hold' if r['held'] is False else 'void'}). {r['text']}. I measured: {r['measured']}.")
    if 2 not in scored:
        parts.append("- **Prediction 2** (undecided, NOT READ). The 60 blind ratings of Part B have not been read yet, so the readability comparison between features and neurons has no result.")
    if 3 not in scored:
        parts.append("- **Prediction 3** (not scored). It needs the 1-times size to have converged in both seeds, and it did not, so splitting is not scored (Deviations entry 3).")
    if 2 in scored:
        parts.append("- **On prediction 2.** The 60 ratings were made blind by an independent model rater, not by a person, so they show how readable the top examples are to a model.")
    if 4 in scored and len(PRED_SIZES) == 1:
        parts.append(f"- **On prediction 4.** Only {PRED_SIZES[0]:g} times met the convergence rule, so it rests on one size and its \"never rises\" part holds trivially.")
    if 1 in scored and not CONV[MID]:
        q_mid = [Q[names(MID, s)] for s in (0, 1)]
        settled = max(max(q["convergence"]["mse_change"], q["convergence"]["l0_change"]) for q in q_mid)
        quiet = [next(c["dead"] for c in q["curve"] if c["tokens"] > 0.10 * q["tokens"]) for q in q_mid]  # first mark after the last restart
        n_live = [int(LIVE_MASK[names(m, s)].sum()) for m in (MID, MULTS[0]) for s in (0, 1)]
        parts.append(f"- **On prediction 1.** The {MID:g}-times autoencoders did not meet the convergence rule, but only on the dead share (it moved {q_mid[0]['convergence']['dead_change'] * 100:.1f} and {q_mid[1]['convergence']['dead_change'] * 100:.1f} points over the last tenth); "
                     f"their loss and active features had settled (they changed by at most {settled:.1%}). Ten million tokens after their last restart of features that had stopped firing, {quiet[0]:.0%} and {quiet[1]:.0%} of their features had stopped firing, and nothing restarted them later: "
                     f"they end with {n_live[0]:,} and {n_live[1]:,} live features, about as many as the {MULTS[0]:g}-times size ({n_live[2]:,} and {n_live[3]:,}), and the same quality. The prediction is scored there regardless, by the Deviations entry.")
    unmet = [f"{m:g} times" for m in MULTS if not CONV[m]]
    parts += ["", f"- **Convergence.** Sizes that met the rule I wrote before the run: {', '.join(f'{m:g} times' for m in MULTS if CONV[m]) or 'none'}."
              + (f" Sizes that did not: {', '.join(unmet)}. Their quality numbers are shown and marked. Their splitting and matching numbers are shown too, each marked, and are used for no prediction and no claim. The prediction file says such numbers are left out; its dated entry 12 records that I show them." if unmet else "")
              + (" The 16-times size converged, so it was not extended to 800 million tokens." if CONV[MULTS[-1]] else "")]
    parts += ["", "**What this does not show.** That these features are what a large model uses, or that a feature is a fact about the model and not about the dictionary I chose. A one-layer model is far from a frontier model."]
    return "\n".join(parts)


if REAL:
    display(Markdown(lines_for_short_version()))
else:
    display(Markdown("This build shows the notebook running end to end on the plumbing data, so the short version states no result. It is written from the real run's tables by the same cell. The planted check passed: "
                     f"the autoencoder recovered {PLANTED['planted']['n_recovered']} of {PLANTED['planted']['n_planted']} known directions and {PLANTED['noise']['n_recovered']} of {PLANTED['noise']['n_planted']} from Gaussian noise."))

# %% tags=["analyse"]
fig = plot_quality(Q, MULTS)
out(fig, "chart_quality",
    "Four small panels, one point per autoencoder, sizes along the bottom, two seeds as circles and squares. Left to right: variance explained, loss recovered, active features per token and the dead share. "
    "Dotted lines mark the 70% and 80% bars from the predictions. A hollow marker means that autoencoder did not meet the convergence rule.")

# %% [markdown]
# *Reading it.* This is the key figure, from Part A. Each panel is one quality measure for each of the six dictionaries: variance explained and loss recovered should be high (dotted lines are the bars I set), and the active-features count says how sparse the code is. A hollow marker means the autoencoder had not settled by the end of its tokens, by the rule in section 5. The rest of the notebook explains how I got these numbers.

# %% [markdown]
# ## 2. The experiment in one picture
#
# **Words I use here, in plain terms.** A *sparse autoencoder* is a small network trained to rebuild a layer's numbers through a much wider middle layer where only a few units are on at once. Each wide-layer unit is a *feature*, a candidate idea a person can read. A *dictionary* is the autoencoder's full set of features. The boxes in section 3 explain each of these properly.
#
# **What this cell does:** draws the whole experiment as five boxes: stream the text, read the model, train six autoencoders on the same stream, measure on held-out text, compare.

# %% tags=["analyse"]
fig = plot_pipeline()
out(fig, "setup",
    "Flow diagram with five numbered boxes. 1: text from the model's training mix, shuffled. 2: run the one-layer model and read the 2,048 MLP numbers per token, never stored. "
    "3: train six autoencoders on the same stream, highlighted. 4: measure on held-out text: quality, dead and dense features, top examples. 5: compare with neurons, sizes, seeds, a random-weights model and shuffled columns.")

# %% [markdown]
# *Reading it.* Box 3 is the long step: the six autoencoders train on one stream of activations: the same batches in the same order. The stream is made as training goes and never stored, so the model reads the text again for each group trained together (the four smaller autoencoders in one group, the two largest in another). Box 4 uses text the autoencoders never saw. Box 5 is where the findings come from.
#
# **What this cell does:** draws the one-layer model with the autoencoder on its MLP, to show where I read the numbers and where I put the rebuilt numbers back.

# %% tags=["analyse"]
fig = plot_architecture(f"{N_FEAT[1]:,}")
out(fig, "architecture",
    "Sketch of the one-layer model as four boxes in a row: token embedding, attention with 8 heads, the MLP with 2,048 neurons (highlighted), and the output layer. An arrow from the MLP goes down to the autoencoder: an encoder, a row of "
    "circles that are the features with three switched on, and a decoder. A second arrow runs from the decoder back up into the model, labelled put back into the model to see how much loss the rebuild costs.")

# %% [markdown]
# *Reading it.* I read the MLP's 2,048 numbers after the GELU, for every token. The autoencoder learns to rebuild them from a wide code where a few features are on. To see how much the rebuild costs, I put its output back where the real numbers were and measure how much worse the model predicts the next token.

# %% [markdown]
# ## 3. Why I care
#
# My concept atlas needs a list of features for each model I want to study. For some models somebody has released a ready-made dictionary; for most models, and for most training checkpoints, nobody has. So I need to be able to build one, and to know how far to trust it. My concept-formation project asks how features form, split and depend on each other during training. This notebook builds the tool that project needs and a known-answer test for it. It reports no result from that project.
#
# Two questions decide whether a home-made dictionary is any good. Are its features readable, more than the model's own neurons are? And are they stable: do they split into finer features as the dictionary grows, and would a second run find the same ones? The answer to the second question sets the noise floor that any feature-matching across checkpoints has to beat.
#
# <a id="concept-superposition"></a>
#
# #### Concept: superposition
#
# > **What it is:** a model can store far more ideas than it has numbers, by giving each idea its own direction and letting directions overlap a little. It works because most ideas are absent most of the time, like a crowded room where only a few people talk at once.
# >
# > **How I use it here:** it is the reason a single MLP neuron rarely means one thing, and the reason to use a much wider dictionary (up to 32,768 features for 2,048 neurons). My earlier notebook, Many ideas in few neurons (part 26), builds the same effect from scratch in a toy.
# >
# > **Why it matters:** if ideas are packed this way, reading single neurons will mislead you. You need a tool that unpacks them.
#
# <a id="concept-sparse-autoencoder"></a>
#
# #### Concept: sparse autoencoder
#
# > **What it is:** a small network trained to rebuild an activation through a much wider middle layer, where only a few units may be on at once. *Sparse* means mostly zeros. An *autoencoder* is any network trained to copy its input to its output through a bottleneck or a constraint.
# >
# > **How I use it here:** I train six of them myself, with the design the paper describes: a ReLU encoder, a decoder whose columns all have length 1, and a loss of squared error plus a penalty on how much the features are on.
# >
# > **Why it matters:** each middle unit is a candidate "idea" that a person can read. That is the whole hope of the method.
#
# <a id="concept-dictionary-size"></a>
#
# #### Concept: dictionary size
#
# > **What it is:** the number of features the autoencoder has, usually given as a multiple of the number of neurons it reads. With 2,048 neurons, "4 times" means 8,192 features.
# >
# > **How I use it here:** 1, 4 and 16 times: 2,048, 8,192 and 32,768 features, each trained for longer than the one before.
# >
# > **Why it matters:** a bigger dictionary can hold finer ideas. Whether the extra features are new ideas or the same ones cut thinner is the question of splitting, in Part C.
#
# <a id="concept-l1-penalty"></a>
#
# #### Concept: L1 penalty
#
# > **What it is:** an extra cost, equal to a weight times the sum of the feature values. Because it grows with every unit that is on, the autoencoder is pushed to keep most of them off.
# >
# > **How I use it here:** one weight for every size, picked by a sweep of three values at 4 times (section 6): the one that gives about 20 features on per token.
# >
# > **Why it matters:** too small a weight gives a dense code that is hard to read, too large a weight gives a bad rebuild. It is the one dial that trades readability against accuracy.
#
# <a id="concept-active-features-per-token"></a>
#
# #### Concept: active features per token
#
# > **What it is:** how many features are above zero for one token, on average. Sometimes written L0.
# >
# > **How I use it here:** I measure it on held-out text, and use it both to pick the L1 weight and to decide whether training has settled.
# >
# > **Why it matters:** a code with 20 features on per token can be read; one with 500 on cannot.
#
# <a id="concept-dead-and-dense-features"></a>
#
# #### Concept: dead and dense features
#
# > **What it is:** a *dead* feature never turns on. A *dense* feature turns on for more than one token in ten. An *ultra-low* feature turns on for fewer than 20 tokens of the 2.09 million I test on. A *live* feature is none of these.
# >
# > **How I use it here:** I count each kind, resample dead features during training (the paper's trick: restart them on inputs the autoencoder rebuilds badly), and read only live features.
# >
# > **Why it matters:** dead features are wasted room, and dense ones act like a bias, not an idea. Neither can be read.
#
# **What this cell does:** draws the map of ideas in this notebook, with the neighbouring notebooks and the two parts of my programme it feeds.

# %% tags=["analyse"]
CM_NODES = {  # every arrow runs between two boxes with no third box in its way
    "Superposition": (10, 54), "Sparse\nautoencoder": (36, 54), "Dictionary\nsize": (63, 54), "L1 penalty": (90, 54),
    "Many ideas in\nfew neurons (26)": (10, 31), "Dead and dense\nfeatures": (36, 31), "Feature\nsplitting": (63, 31), "Active features\nper token": (90, 31),
    "Looking up features\n(09)": (10, 7), "My concept\natlas": (36, 7), "Matching between\ntwo runs": (63, 7), "My concept-formation\nproject": (90, 7),
}
CM_EDGES = [
    ("Superposition", "Sparse\nautoencoder", "needs one to\nunpack it"), ("Sparse\nautoencoder", "Dictionary\nsize", "how wide"),
    ("L1 penalty", "Active features\nper token", "sets"), ("Sparse\nautoencoder", "Dead and dense\nfeatures", "some units\nnever help"),
    ("Dictionary\nsize", "Feature\nsplitting", "bigger splits\nideas"), ("Feature\nsplitting", "Matching between\ntwo runs", "needs a\nfixed rule"),
    ("Many ideas in\nfew neurons (26)", "Superposition", "toy version"), ("Sparse\nautoencoder", "Looking up features\n(09)", "ready-made\nversion"),
    ("Matching between\ntwo runs", "My concept-formation\nproject", "noise floor\nfor tracking"), ("Dictionary\nsize", "My concept\natlas", "a dictionary for\nany model"),
]
fig = concept_map(nodes=CM_NODES, edges=CM_EDGES, highlight=["Sparse\nautoencoder"], title="The ideas in this notebook, its neighbours and my programme", box_w=17)
out(fig, "concept_map",
    "Concept map. Top row: superposition, sparse autoencoder (highlighted), dictionary size and L1 penalty. Middle row: the notebook Many ideas in few neurons, dead and dense features, feature splitting and active features per token. "
    "Bottom row: the notebook Looking up features, my concept atlas, matching between two runs and my concept-formation project. Superposition needs a sparse autoencoder to unpack it; the autoencoder has a dictionary size and an "
    "L1 penalty, which sets the active features per token; some units are dead or dense; a bigger dictionary splits features, and matching between two runs needs a fixed rule and gives a noise floor for my concept-formation project. "
    "Many ideas in few neurons is the toy version of superposition, Looking up features is the ready-made version of the autoencoder, and the dictionary size leads to a dictionary for any model in my concept atlas.")

# %% [markdown]
# *Reading it.* The highlighted box is the tool. Left to right in the top row: the problem it answers and its two dials. Under them is what I measure: the units that never help, the splitting a bigger dictionary brings with the matching rule it needs, and the active count the L1 penalty sets. The other four boxes are what this connects to: a toy version of superposition I built earlier (26), the ready-made dictionary lookup that comes before this one (09), and the two parts of my programme that need a home-made dictionary.

# %% [markdown]
# ## 4. The paper I am replicating
#
# [Bricken et al. 2023](https://transformer-circuits.pub/2023/monosemantic-features) train sparse autoencoders on the MLP activations of a one-layer transformer, with dictionaries from 1 times (512 features) to 256 times (131,072 features), on 8 billion activations. They find that the features read more cleanly than the neurons, that they can be traced to what they do to the output, and that as the dictionary grows, features split into families of finer ones. They also show that dead features need resampling, and they describe the training in an appendix.
#
# What I kept: the architecture, the loss, the unit-length decoder, the removal of the gradient along each column, the resampling of dead features, the neurons-against-features readability comparison, and feature splitting by decoder direction. What I changed, and why:
#
# - **A public model, not the paper's.** The paper's model (MLP width 512, ReLU, trained on the Pile) is not public. I use `NeelNanda/GELU_1L512W_C4_Code`: MLP width 2,048, GELU, trained on C4 and code. The loader and the hook name are checked in section 8.
# - **Far fewer tokens.** The paper used about 8 billion. I use 100 million, 200 million and 400 million for the three sizes, one stream for all of them. That is about 12,000 tokens per feature at the largest size. Whether that is enough is what the convergence rule tests.
# - **Three sizes, not six.** 1, 4 and 16 times, with two seeds each.
# - **Smaller resampling pool and my own learning rate and L1 weight.** The paper's page gives no learning rate. It does give L1 weights: 0.004 for one run at its largest size, and the table of runs it links lists five, from 0.001 to 0.01. I did not take mine from there: I use a learning rate of 0.0001 and pick the L1 weight by a sweep. I score 65,536 inputs when resampling, where the paper used 819,200.
# - **The decoder bias starts at a mean.** The paper starts the bias at the geometric median of its data. I start it at the mean of the scaled activations of the first 100 training texts. In both, it is learned from there.
# - **One model rater, and not an author.** The paper's blind annotator was one of the authors. Mine is an independent model rater (Claude Opus 5.5, in a fresh context that sees only the blind sheet and the written rule), on 30 features and 30 neurons. No person rates.
# - **Extras of mine.** A random-weights control, a shuffled-columns control, an automatic readability stand-in for those two, and a matching measure across seeds. The paper does not report the last of these.

# %% [markdown]
# ## 5. Question, predictions, controls
#
# **The question as a number.** At 4 times the MLP width, do my autoencoders rebuild the activations well (variance explained above 70%, loss recovered above 80%); are their features rated clear more often than neurons; do most 1-times features have two or more close children at the largest size; what share of features match across two seeds; and is the readability smaller on a model with random weights?
#
# **Predictions, written before the real run.** The commit that adds `prereg/2026-12-05-replication-29.md` (079d7fb) dates them. They stay here as written. Section 13 reports each as held or not held.
#
# 1. **Quality at 4 times.** Variance explained is above 70% and loss recovered above 80%, for both seeds.
# 2. **Readable.** At least 60% of 30 random features are rated clear, against at most 30% of 30 random neurons. This is a coarse check: 30 against 30 can only see a gap of about 35 points.
# 3. **Splitting.** More than half of the live 1-times features have two or more children (a child has a decoder direction with cosine above 0.7 with its parent) at the largest size that converged.
# 4. **Matching.** At every converged size, between 50% and 80% of features match across the two seeds (each is the other's best match, with cosine above 0.9), and the share never rises as the size grows.
# 5. **Random weights.** Features from a model with random weights are less clear: the median token concentration of the real features is above that of the random-weights features, with a bootstrap interval that excludes 0. If the same test does not separate real from shuffled-column features, the comparison is void.
#
# **The convergence rule, fixed before the run.** Held-out loss and active features per token are measured every 10 million tokens. A dictionary has converged when, from its 90% mark to the end, the loss and the active features per token each change by under 2% of the 90% value and the dead share by at most one percentage point. A size converged when both seeds do. If 16 times fails, it is run on to 800 million tokens once; if it still fails, I train 2 and 8 times instead and report 1, 2 and 8. Match and splitting numbers were to come only from converged sizes. I show them for every size, each marked, and use only converged sizes for a prediction or a claim (dated entry 12 of the prediction file).
#
# **What each control rules out.**
#
# | Control | The boring explanation it rules out |
# |---|---|
# | Planted directions and Gaussian noise | The code finds "features" in anything |
# | Neurons as a baseline for readability | Any 20 top examples look clear |
# | Random weights | The autoencoder reads the model's input words, not what the model learned |
# | Shuffled columns | The readability stand-in measures activation sizes, not structure |
# | Random directions as a match baseline | A high best-match cosine happens by chance in 2,048 dimensions |
# | One-to-one pairing beside best match | Several features choosing the same partner inflates the match share |
# | The convergence rule | An unfinished dictionary looks like splitting and like poor matching |
#
# **What this cell does:** draws one training step of the autoencoder as six numbered boxes.

# %% tags=["analyse"]
fig = plot_train_step()
out(fig, "training_step",
    "Flow diagram with six numbered boxes in two rows. 1: take 4,000 activations of 2,048 numbers each. 2: subtract the bias, multiply and keep the positives, which gives the features. 3: rebuild with the decoder times the features plus the bias. "
    "4: the loss is squared error plus the L1 weight times the sum of the features, highlighted. 5: an Adam step that drops the part of each decoder gradient along its column and makes each column length 1 again. 6: at set steps, restart the features that never fire.")

# %% [markdown]
# *Reading it.* Boxes 1 to 5 repeat for every batch. Box 4 is where sparsity comes from: every unit that is on costs something. Box 5 is the paper's fix for a clash between Adam and the unit-length rule. Box 6 happens four times, early in each autoencoder's run.
#
# ## 6. Setup
#
# Nothing here trains a model: the training is in `scripts/collect_29.py` and the tables it saved are in `data/29/`. The real run does these stages in order: a sweep of three L1 weights at the middle size, six autoencoders (three sizes, two seeds) on one stream, two controls at the middle size, then the measurements.
#
# **What this cell does:** puts every size, rate and threshold in one place.

# %% tags=["analyse"]
CONFIG = [
    ("model, and where I read it", f"{RUN['model_repo']}, {RUN['hook']}"),
    ("training text", f"{RUN['dataset_repo']}: 27 shards in a fixed random order; the 28th is held out"),
    ("batch size", f"{RUN['settings']['batch']:,} activations; the first token of each text is dropped"),
    ("dictionary sizes", ", ".join(f"{m:g} times = {n:,}" for m, n in zip(MULTS, N_FEAT))),
    ("steps for each size", ", ".join(f"{m:g} times: {RUN['settings']['budgets_steps'][str(m)]:,}" for m in MULTS)),
    ("optimiser", f"Adam, learning rate {RUN['settings']['lr']:g}, both it and the L1 weight rising over the first 2,000 steps"),
    ("L1 weight", f"{RUN['chosen_lambda']:g}, picked from {', '.join(f'{l:g}' for l in RUN['settings']['lambdas'])} (section 8)"),
    ("dead features", "resampled at 2.5%, 5%, 7.5% and 10% of each autoencoder's steps"),
    ("a live feature", f"active on at least {a.ULTRALOW_TOKENS} and at most {a.DENSE_SHARE:.0%} of {N_TOK:,} held-out tokens"),
    ("a child feature", f"decoder direction with cosine above {a.SPLIT_COS} with its parent"),
    ("a matched pair", f"each the other's best match, cosine above {a.MATCH_COS}, both live"),
]
show_table(pd.DataFrame(CONFIG, columns=["setting", "value"]))

# %% [markdown]
# ## 7. Data
#
# The text is already cut into 1,024-token pieces, tokenised for this model. Each piece is run through the model, its 2,048 MLP numbers are read at every token except the first, divided by one fixed number so their mean square is 1, and mixed with the rest of a chunk of 500 pieces. Nothing is stored. The one-layer model also gives me a check on my set-up: it predicts the next token on held-out text, and an autoencoder spliced in should cost little of that.
#
# **What this cell does:** shows one passage from the held-out text, shaded by how strongly one randomly sampled feature is on at each word. The feature was drawn at random from the live 4-times features (section 8 shows how). Darker means stronger.

# %% tags=["analyse"]
fig = plot_passage(PASSAGE)
out(fig, "passage",
    "A short passage of text laid out in lines, each word shaded blue by how strongly one feature is on there. Most words are unshaded; the strongest shading is on the peak word, which is the feature's best example in the held-out text.")

# %% [markdown]
# *Reading it.* One feature, one passage: it is off nearly everywhere and strongest in one place. This is what "sparse" looks like in practice. Whether the place it fires is a single idea is what Part B asks.

# %% [markdown]
# ## 8. Does the pipeline work?
#
# Before any real run I proved the pipeline on a planted answer. Sixty-four known directions in 32 dimensions (more directions than dimensions, as in superposition), each switched on with probability 0.04 at a strength between 0.5 and 1.5. A 64-feature autoencoder, trained with the same code, must recover at least 90% of them with cosine above 0.9, and must recover nothing from Gaussian noise. I chose its L1 weight (0.04) on this planted data only.

# %% tags=["analyse"]
p, n_ = PLANTED["planted"], PLANTED["noise"]
show_table(pd.DataFrame([
    {"trained on": "planted directions", "recovered (cosine above 0.9)": f"{p['n_recovered']} of {p['n_planted']} ({p['share']:.1%})", "variance explained": f"{p['var']:.1%}", "active per sample": round(p["l0"], 1), "bar": "at least 90%"},
    {"trained on": "Gaussian noise", "recovered (cosine above 0.9)": f"{n_['n_recovered']} of {n_['n_planted']}", "variance explained": f"{n_['var']:.1%}", "active per sample": round(n_["l0"], 1), "bar": "none"},
    {"trained on": "random directions (chance)", "recovered (cosine above 0.9)": f"{PLANTED['chance_share']:.1%}", "variance explained": "", "active per sample": "", "bar": "about 0"},
]))
assert p["share"] >= 0.9 and n_["n_recovered"] == 0, "the planted check failed: do not read any result"
print(f"Planted check passed: {p['n_recovered']} of {p['n_planted']} recovered, {n_['n_recovered']} from noise.")
fig = plot_planted(PLANTED)
out(fig, "planted",
    f"Three panels. Two heatmaps of the cosine between each of 64 planted directions (rows) and each learned decoder column (columns): trained on planted directions, a bright line runs down the diagonal and {p['n_recovered']} of 64 are recovered; trained on Gaussian noise, nothing stands out and "
    f"{n_['n_recovered']} are recovered. Right: each planted direction's best cosine, sorted, for the planted run (most above the dotted 0.9 line) and the noise run (all below it).")

# %% [markdown]
# *Reading it.* This is the plumbing check made before the real run; it is not one of the results. The left heatmap has one bright cell in nearly every row: each planted direction has its own learned column. The middle one has none. The right panel sorts the best cosine for each planted direction: the planted run sits above the 0.9 line for almost all of them, the noise run for none.
#
# **The model and the hook.** The notebook records what I found when I loaded the model's configuration and ran it.

# %% tags=["analyse"]
mc = RUN["model_config"]
show_table(pd.DataFrame([
    {"item": "Hugging Face repository", "found": f"{RUN['model_repo']} (revision {RUN['model_revision'][:8]})"},
    {"item": "TransformerLens name", "found": f"{RUN['tl_name']} resolves to that repository"},
    {"item": "layers, heads, residual width, MLP width", "found": f"{mc['n_layers']}, {mc['n_heads']}, {mc['d_model']}, {mc['d_mlp']:,} (the paper's MLP is 512)"},
    {"item": "activation function, normalisation", "found": f"{mc['act_fn']}, {mc['normalization']} (the paper: ReLU)"},
    {"item": "context length, vocabulary", "found": f"{mc['n_ctx']:,}, {mc['d_vocab']:,}"},
    {"item": "training data", "found": f"{mc['dataset_name']}; I stream the tokenised copy {RUN['dataset_repo']} (revision {RUN['dataset_revision'][:8]})"},
    {"item": "hook I read", "found": f"{RUN['hook']}, the MLP activations after the GELU"},
]))

# %% [markdown]
# **What this cell does:** shows how I chose the L1 weight: three values at 4 times, one seed, 50 million tokens each, on the same stream. The one whose active features per token on held-out text are closest to 20 (on a log scale) is used for every size.

# %% tags=["analyse"]
fig = plot_sweep(SWEEP)
out(fig, "sweep",
    f"A line chart on log axes of active features per token against the L1 weight for three values. The line falls as the weight rises. A dashed horizontal line marks the target of {SWEEP['target_l0']:g}. The chosen weight, {SWEEP['chosen']:g}, is circled.")

# %% [markdown]
# *Reading it.* A heavier penalty switches more features off. I picked the weight that lands nearest the target of 20. If the circled value were at either end of the three, the grid would not have bracketed the target, and I would say so here.
#
# ## 9. The real run
#
# Training is in `scripts/collect_29.py`. It reads the shards in a fixed order, streams the activations, trains the autoencoders and writes small tables to `data/29/real/`. The weights and the full training state stay out of git. This notebook reads the tables and trains nothing. Each table's hash was printed in the collect cell at the top, so a later change is visible.
#
# **What this cell does:** lists each autoencoder with its size, seed, tokens, final held-out numbers and whether it met the convergence rule.

# %% tags=["analyse"]
rows_ = []
for k, q in Q.items():
    cv = q["convergence"]
    rows_.append({"autoencoder": k, "features": f"{q['n_features']:,}", "tokens (million)": q["tokens"] / 1e6, "variance explained": f"{q['final']['var']:.1%}",
                  "active per token": round(q["final"]["l0"], 1), "dead": f"{q['dead_share']:.1%}", "live": f"{q['live_share']:.1%}",
                  "converged": "yes" if cv["ok"] else f"no (loss {cv.get('mse_change', float('nan')):.1%}, active {cv.get('l0_change', float('nan')):.1%}, dead share {cv.get('dead_change', float('nan')) * 100:.1f} points)"})
show_table(pd.DataFrame(rows_))

# %% [markdown]
# **What this cell does:** draws the training curves: held-out loss and active features per token as each autoencoder trains. The last tenth of each curve is lightly shaded: that is the window the convergence rule judges.


# %% tags=["analyse"]
fig = plot_curves(Q, MULTS)
out(fig, "curves",
    "Two panels on log axes against million tokens trained. Left: held-out squared error. Right: active features per token. Six lines, one for each autoencoder (colour by size, dashes by seed). The last tenth of each size's training is shaded.")

# %% [markdown]
# *Reading it.* At 40 million tokens, 10% of the budget, both 16-times autoencoders show a spike in the held-out measures (squared error about 1,082 and 976, and about 12,000 active features per token, against 0.36 and 0.35 for squared error and 45 and 30 for active features at the 30 and 50 million marks, seed 0). That mark is measured in the same step that restarted the features that had stopped firing: 24,061 and 23,307 of the 32,768, because about three quarters of each dictionary went quiet between 30 and 40 million tokens. So the spike shows the dictionaries just after that restart. Training was disturbed over the next 10 million tokens too (training squared error 1.38 and 1.27, against 0.35 before), and both settled again by 50 million tokens. The convergence rule looks only at the last tenth of each run, so it does not use that mark. A curve that is flat in its shaded window has settled; one still sloping has not. The rule in section 5 puts numbers on that: under 2% change in loss and in active features, and a dead share that moves by at most a point.
#
# ## 10. Checking the grader
#
# There is no automatic grader. The one judgement not made by code is Part B, the blind rating of features against neurons, made by an independent model rater.

# %% tags=["analyse"]
if RATINGS is not None:
    display(Markdown(f"The 30 features and 30 neurons were rated blind by an independent model rater (Claude Opus 5.5, in a fresh context), on {', '.join(RATINGS['dates']) or 'dates not recorded'}, from a sheet of 60 anonymous items in a shuffled order, using the written rule in the sheet's instructions "
                     "(clear: one simple idea covers at least 18 of the 20 marked words; mixed: 10 to 17, or two clear ideas; unclear: no idea covers more than 9). The rater saw only the sheet and the instructions, never the key, the notebook or any result. No person rated. Every item's rating, with which item is which, is in `data/29/hand_labels/ratings_by_item.csv`; the rated passages are the top examples in `data/29/real/examples.json`."))
else:
    display(Markdown("**Ratings pending.** The blind sheet is built (60 anonymous items) and has not been rated. Until it is, Part B is NOT READ and prediction 2 is undecided."))

# %% [markdown]
# ## 11. Results
#
# ### Part A: how good is the rebuild?
#
# <a id="concept-variance-explained-and-loss-recovered"></a>
#
# #### Concept: variance explained and loss recovered
#
# > **What it is:** *variance explained* is the share of the activations' spread that the rebuild captures: 100% is a perfect copy. *Loss recovered* is what happens when the rebuilt numbers are put back into the model: 100% means the model predicts the next token as well as before, 0% means it does no better than with the MLP's numbers set to zero.
# >
# > **How I use it here:** both on 64 and 256 held-out texts. Loss recovered is measured with the first token of each text left alone.
# >
# > **Why it matters:** a dictionary that reads well but rebuilds badly would be explaining something other than the model.
#
# **What this cell does:** shows how many features are dead, ultra-low, dense and live at the middle size, as a histogram of how often each live feature is on.

# %% tags=["analyse"]
fig = plot_density(DENS[NAME_MID], N_TOK, f"{MID:g}-times")
out(fig, "density",
    "A histogram of the share of tokens on which each feature is active, on a log scale from rare to common. Two dashed lines mark the ultra-low cut at 20 tokens and the dense cut at 10% of tokens. Text on the chart gives the dead, ultra-low, dense and live shares.")

# %% [markdown]
# *Reading it.* Most live features are on for a small share of tokens. Features left of the first dashed line are too rare to read, and to the right of the second are on too often to be one idea. Dead features are not drawn at all: they have no activity to plot.
#
# ### Part B: are the features readable?
#
# <a id="concept-why-a-label-is-a-guess"></a>
#
# #### Concept: why a label is a guess
#
# > **What it is:** a feature's label is a person's or a model's summary of its strongest examples. Strong examples are a small, biased slice: a feature can fire weakly on many other things, and two features can share one label.
# >
# > **How I use it here:** an independent model rater rates each item from its top 20 examples as clear, mixed or unclear, with no label of my own for what the feature is. No rating is claimed to cover every firing.
# >
# > **Why it matters:** safety claims built on a label ("the deception feature did not fire") inherit every gap in that label.
#
# **What this cell does:** puts the top examples of one randomly sampled neuron beside those of one randomly sampled feature, so the difference between reading a neuron and reading a feature can be seen directly. The peak word is shaded.

# %% tags=["analyse"]
first_neuron, first_feature = next(iter(EXAMPLES["neurons"].values())), next(iter(EXAMPLES["features"].values()))
fig = plot_examples_pair(first_neuron, first_feature)
out(fig, "examples_pair",
    "Two columns of six short text snippets each. Left: the six strongest examples of one neuron. Right: the six strongest examples of one feature. In each snippet the word the unit responds to most is shaded.")

# %% [markdown]
# *Reading it.* Both were drawn at random, not picked for looking good. For each unit the six snippets are its six strongest examples from the held-out text, one per text. The peak word in each is shaded. Whether the right column is more consistent than the left is what the 60 blind ratings test.

# %% tags=["analyse"]
if RATINGS is not None:
    f_, n_r = RATINGS["features"], RATINGS["neurons"]
    d_ = detectable_difference(0.3, 30, direction="rise")
    display(Markdown(f"**Ratings.** Clear: {f_['clear']} of {f_['n']} features, {n_r['clear']} of {n_r['n']} neurons. Mixed: {f_['mixed']} and {n_r['mixed']}. Unclear: {f_['unclear']} and {n_r['unclear']}. With 30 against 30 and a base rate of 30%, I could only see a gap of about {d_ * 100:.0f} points or more, so this is a coarse check. An independent model rated, and no person did, so this shows how readable the passages are to a model, not to a person."))
    fig = plot_clear_shares(RATINGS)
    out(fig, "chart_clear_shares",
        f"Two stacked bars. Features: {f_['clear']} clear, {f_['mixed']} mixed and {f_['unclear']} unclear out of {f_['n']}. Neurons: {n_r['clear']} clear, {n_r['mixed']} mixed and {n_r['unclear']} unclear out of {n_r['n']}. "
        "Each bar has the clear share and its Wilson 95% interval written beside it.")
else:
    display(Markdown("**Ratings pending.** No rating exists yet, so no clear share is shown for features or for neurons, and prediction 2 is undecided."))

# %% [markdown]
# ### Part C: do features split as the dictionary grows?
#
# <a id="concept-feature-splitting"></a>
#
# #### Concept: feature splitting
#
# > **What it is:** when the dictionary grows, one feature in a small dictionary can be replaced by several finer ones. A feature and the finer features that replace it are a *family*: the first is the parent, the others its children.
# >
# > **How I use it here:** a child is a live feature in a bigger dictionary (same seed) whose decoder direction has cosine above 0.7 with the parent. I count children per parent and draw three families, picked by their number of children, never by what they mean.
# >
# > **Why it matters:** if features split, "the feature for X" depends on the dictionary size. Whether splitting is a fact about the model or about the dictionary is an open question.
#
# **Status of this part.** The 1-times size did not meet the convergence rule (seed 0 did, seed 1 did not), so none of Part C is scored: prediction 3 needs a converged 1-times size. The families and counts below show what splitting looks like in these dictionaries and are not a result.
#
# **What this cell does:** draws one family tree: the live 1-times feature with the most children, its children at the larger sizes, and one of the strongest examples of each. The other two trees (the median and the fewest) are in the next cell.

# %% tags=["analyse"]
fig = plot_tree(TREES, MULTS, "most")
out(fig, "tree_most",
    "A family tree in three columns for sizes 1, 4 and 16 times (the plumbing build uses smaller sizes). On the left, one parent feature in a filled box with a short example snippet. In the other columns, its children as boxes with their cosine with the parent and an example snippet each, joined to the parent by lines.")

# %% [markdown]
# *Reading it.* The parent is the live 1-times feature with the most children, chosen by that count alone. Each box on the right is a child, with its cosine with the parent and one top example. If the children's examples share a word with the parent's but show finer sub-cases, that is splitting. If they look unrelated, the cosine rule has joined features that are not a family.

# %% tags=["analyse"]
fig = plot_tree(TREES, MULTS, "median")
out(fig, "tree_median",
    "A family tree in the same layout as the previous one, for the live 1-times feature with the median number of children.")

# %% [markdown]
# *Reading it.* The median family: the typical case, picked by count and not by taste.

# %% tags=["analyse"]
fig = plot_tree(TREES, MULTS, "fewest")
out(fig, "tree_fewest", "A family tree in the same layout, for the live 1-times feature with the fewest children.")

# %% [markdown]
# *Reading it.* The family with the fewest children: a feature that did not split, or split least. If its box has no children, nothing in the bigger dictionaries lies close to it.
#
# **What this cell does:** counts the children of every live 1-times feature at each bigger size and draws the histogram.

# %% tags=["analyse"]
CHILD_COUNTS = {}
for k in range(1, len(MULTS)):
    cos_k = SPLIT[0][f"cos{k}"].astype(np.float32)[live_small]
    CHILD_COUNTS[f"{MULTS[k]:g} times" + ("" if CONV[MULTS[k]] else " (not converged)")] = a.n_children(cos_k, LIVE_MASK[names(MULTS[k], 0)][SPLIT[0][f"idx{k}"][live_small]])
fig = plot_children(CHILD_COUNTS, None if CONV[MULTS[0]] else "Shown, not scored: the 1-times parents did not converge in both seeds")
out(fig, "children",
    "A grouped bar chart of the share of live 1-times features with 0, 1, 2 and more children, one set of bars for each bigger dictionary size. The legend gives the share with two or more children at each size.")

# %% [markdown]
# *Reading it.* Each bar is a share of the live 1-times features. A feature with zero children has no close relative at that size; one with two or more has split. The legend gives the share with two or more children at each size. Neither share is a result: the 1-times parents did not meet the convergence rule in both seeds, so prediction 3 is not scored at any size.
#
# ### Part D: would a second run find the same features?
#
# <a id="concept-matching-features-between-two-runs"></a>
#
# #### Concept: matching features between two runs
#
# > **What it is:** two autoencoders trained the same way from different starting weights will not give features in the same order, so features have to be paired by what they point at: a feature in run A matches one in run B when each is the other's closest direction.
# >
# > **How I use it here:** closest means largest cosine between decoder columns; a pair counts when the cosine is above 0.9 and both features are live. I also pair features one to one with an assignment algorithm at 1 and 4 times as a check.
# >
# > **Why it matters:** if two runs find different features, any claim about a feature is partly about the run. The share that match is also the noise floor for any matching of features across training checkpoints.
#
# **What this cell does:** draws the cosine of each feature's best match in the other seed, for each size, with the 0.9 line and a baseline of random directions. The bars show the share of live features in matched pairs.

# %% tags=["analyse"]
fig = plot_matching(MATCH_TABLES, MULTS, [CONV[m] for m in MULTS])
out(fig, "matching",
    "Left: a line for each size showing the share of seed-0 features whose best match in seed 1 has at least a given cosine, plus a grey line for random directions that falls to zero well before 0.9. A dotted vertical line marks 0.9. Right: one bar per size for the share of live features in a matched pair; the bar of a size that did not converge is hollow and labelled not used.")

# %% [markdown]
# *Reading it.* The left curves ask how close each feature's nearest neighbour in the other run is: a curve that stays high up to 0.9 means most features have a near-twin. The grey line is what chance gives in 2,048 dimensions. The bars on the right apply the full rule (mutual best match, above 0.9, both live). A hollow bar is a size that did not meet the convergence rule: it is shown and used for nothing, so only the 16-times bar counts towards prediction 4. The one-to-one pairing in the table below exists only at 1 and 4 times, the two sizes that did not converge, so it checks the counting method there and cannot check the 16-times share.

# %% tags=["analyse"]
rows_ = []
for i, m in enumerate(MULTS):
    r_ = PAIRING[str(i)]
    rows_.append({"size": f"{m:g} times" + ("" if CONV[m] else " (not converged)"), "matched pairs": r_["mutual_pairs"], "share, mutual best match": f"{r_['mutual_share']:.1%}",
                  "share, one-to-one pairing": f"{r_['pairing_share']:.1%}" if "pairing_share" in r_ else "not computed (table too large)",
                  "two methods agree (within 0.05)": ("yes" if abs(r_["pairing_share"] - r_["mutual_share"]) <= 0.05 else "no") if "pairing_share" in r_ else "-"})
show_table(pd.DataFrame(rows_))

# %% [markdown]
# ### Part E: the same autoencoder on a model with random weights
#
# **What this cell does:** compares a stand-in for readability, token concentration, across four groups: my real 4-times features, features trained on a random-weights copy of the model, features trained on activations with every column shuffled, and the neurons. Token concentration is the share of a unit's top 20 examples whose peak word is its most common peak word: 1 means every example is the same word, so it measures one kind of clarity only.

# %% tags=["analyse"]
fig = plot_controls(CONC, DIFF, void=not DIFF["shuffled"]["lo"] > 0)
out(fig, "controls",
    "Four violin shapes of token concentration, one for the real features, the random-weights model's features, the shuffled-columns features and the neurons, each with its median and number of units written above. The title gives real minus random weights with its 95% interval, and says so when the comparison is void.")
if REAL:
    modal = np.array([np.bincount(r[r >= 0]).argmax() for r in TOP[f"{NAME_MID}_shuffled__tok"][LIVE_MASK[f"{NAME_MID}_shuffled"]]])
    common = int(np.bincount(modal).argmax())
    display(Markdown(f"**Why the shuffled control scores so high.** {int((modal == common).sum()):,} of its {len(modal):,} live features have the same most common peak word (token {common}"
                     + (", the end-of-document marker" if common == 0 else "") + ") at the same few places in the held-out text, where the activations are extreme. "
                     "The score rewards that, so it does not measure structure, and by the rule written before the run the random-weights comparison is void."))

# %% [markdown]
# *Reading it.* Higher means the top examples share one peak word more often. The real features are compared with the two controls: the random-weights features and the shuffled-columns features. The shuffled-columns control is the check on the measure itself: if shuffling does not lower the score, the score does not measure structure, and the random-weights comparison would mean nothing.

# ## 12. Trying to break it
#
# **What this cell does:** lists every control with its result, including any that failed.

# %% tags=["analyse"]
cmp = {"real minus random": DIFF["random"], "real minus shuffled": DIFF["shuffled"]}
show_table(pd.DataFrame([
    {"control": "planted directions", "result": f"{PLANTED['planted']['n_recovered']} of 64 recovered", "passed": PLANTED["planted"]["share"] >= 0.9},
    {"control": "Gaussian noise", "result": f"{PLANTED['noise']['n_recovered']} of 64 recovered", "passed": PLANTED["noise"]["n_recovered"] == 0},
    {"control": "shuffled columns lower the readability stand-in", "result": f"real minus shuffled {DIFF['shuffled']['diff']:+.2f} ({DIFF['shuffled']['lo']:+.2f} to {DIFF['shuffled']['hi']:+.2f})", "passed": DIFF["shuffled"]["lo"] > 0},
    {"control": "random-weights model (the comparison itself)", "result": f"real minus random {DIFF['random']['diff']:+.2f} ({DIFF['random']['lo']:+.2f} to {DIFF['random']['hi']:+.2f})", "passed": DIFF["random"]["lo"] > 0},
    {"control": "random directions as a match baseline", "result": f"median best cosine {np.median(MATCH[-1]['chance'].astype(float)):.2f} against {np.median(MATCH[-1]['cos01'][:, 0].astype(float)):.2f} for trained features at the largest size", "passed": bool(np.median(MATCH[-1]['chance'].astype(float)) < 0.9)},
    {"control": "one-to-one pairing agrees with best match", "result": ", ".join(f"{MULTS[i]:g}x: {PAIRING[str(i)]['pairing_share']:.0%} against {PAIRING[str(i)]['mutual_share']:.0%}" for i in range(len(MULTS)) if 'pairing_share' in PAIRING[str(i)]), "passed": all(abs(PAIRING[str(i)]["pairing_share"] - PAIRING[str(i)]["mutual_share"]) <= 0.05 for i in range(len(MULTS)) if "pairing_share" in PAIRING[str(i)])},
    {"control": "every size met the convergence rule", "result": ", ".join(f"{m:g}x: {'yes' if CONV[m] else 'no'}" for m in MULTS), "passed": all(CONV.values())},
]))

# %% [markdown]
# ## 13. What I found
#
# **What this cell does:** checks each pre-registered prediction against the saved tables by the rule written beside it, and builds the table below. Nothing in it is typed by hand: each row is computed.

# %% tags=["analyse"]
if REAL:
    show_table(pd.DataFrame({"prediction": [f"{r['id']}. {r['text']}" for r in ROWS], "what I measured": [r["measured"] for r in ROWS],
                             "held?": ["held" if r["held"] else "did not hold" if r["held"] is False else "void" for r in ROWS]}))
    fig = plot_scorecard(ROWS)
    out(fig, "chart_scorecard",
        "A list with one row per scored prediction: a filled circle if it held, a cross if it did not, a square if void, then the prediction in bold and what I measured underneath. "
        f"{N_HELD} held and {N_FAILED} did not.")
else:
    display(Markdown("The predictions are scored in the real build. The scoring rules are pure functions in `studies/sae29.py`, tested on made-up numbers in `tests/test_sae29.py`; here they run on the plumbing tables only to prove they run. "
                     f"They would give: {', '.join(f'{r['id']}: ' + ('held' if r['held'] else 'did not hold' if r['held'] is False else 'void') for r in ROWS)}. These verdicts are about a run too short to converge and mean nothing."))
    fig = plot_scorecard(ROWS)
    out(fig, "chart_scorecard", "A list with one row per scorable prediction, drawn from the plumbing tables to prove the chart works.")

# %% [markdown]
# *Reading it.* One row per prediction that has a result. Each shows the number behind the verdict. A square marks a void prediction: the check on its measure failed, so it neither held nor failed. A prediction that is not scored has no row. Prediction 4 rests on the one size that converged, so its never-rising part had nothing to compare. A prediction that rests on the blind ratings is scored only when the rated sheet exists. Predictions that did not hold stay in the table as written.

# %% [markdown]
# ## 14. What this does not show
#
# - **A one-layer model.** Real language models have many layers, and their features can depend on each other across layers. Nothing here says the same works at that scale.
# - **A dictionary is a choice.** The features depend on the size, the L1 weight, the seed and the amount of training. Whether splitting is a fact about the model or about the dictionary I picked is not answered here.
# - **Far fewer tokens than the paper.** The convergence rule checks that my autoencoders had stopped changing, not that they would give the paper's features with 8 billion tokens.
# - **The L1 weight and the learning rate are mine.** The paper's page gives no learning rate, and I did not take my L1 weight from the ones it gives. A different weight changes every number in Parts A to D.
# - **One model rater, 60 items.** The readability comparison is one model's blind rating with a written rule (a second model reading the same passages shows how readable they are to a model, not what a person would see), and 30 against 30 can only see a gap of about 35 points. "Not different" means "could not detect a gap of 35 points or more".
# - **Token concentration is a narrow stand-in.** A feature can fire on one word and still mean something that matters; a feature can fire on many words and be clear. I use the score only to compare real, random-weights and shuffled dictionaries.
# - **Two seeds.** The match share has no spread beyond the two views of one pair.
# - **The 16-times size has the fewest tokens per feature.** About 12,000 per feature. It met the convergence rule; the 1-times and 4-times sizes did not, so what the rules allow from Parts C and D rests on a single size, and splitting is not scored.
# - **I did not search any feature for a concept.** Features were sampled at random or reached by the splitting rule. That keeps the readability results from being a hunt for good-looking examples.
#
# ## 15. What I would do next, and how to re-run
#
# **Next.** Train the same autoencoder on two checkpoints of a model trained in public, such as two Pythia checkpoints, and try the same matching: that is the cross-checkpoint problem my concept-formation project needs, in its easiest form.
#
# **Re-run from the saved tables (no keys, a minute or two on an ordinary CPU):** `make nb N=29`. The commands to rebuild the tables are in the appendix.

# %% [markdown]
# ## 16. What this means for AI safety

# %% tags=["analyse"]
fig = safety_map("int", [("ov", "dictionaries let a monitor\nread ideas, not neurons"), ("tr", "features to track\nduring training")],
                 title="Where this notebook sits among approaches to safety", nb=FIGNB, stamp=STAMP,
                 alt="Map of five approaches to AI safety: understand the model's internals (highlighted, this notebook), measure its behaviour, shape it in training, oversee and control it at run time, and consider its welfare. "
                     "Two arrows run from understanding internals: one to overseeing and controlling it at run time, labelled dictionaries let a monitor read ideas, not neurons, and one to shaping it in training, labelled features to track during training.")
plt.show()

# %% [markdown]
# *Reading it.* This notebook sits in the highlighted box. Its result helps most with the two boxes the arrows point to: a monitor that reads features instead of neurons, and a way to follow features during training.

# %% tags=["analyse"]
if REAL:
    q0 = Q[names(MID, 0)]
    display(Markdown(f"""
**What the result tells us.** At {MID:g} times the MLP width my autoencoders rebuilt {q0['final']['var']:.0%} of the variance and recovered {q0['loss']['recovered']:.0%} of the model's loss, below the bars I set (70% and 80%). Only {q0['live_share']:.0%} of their {N_FEAT[1]:,} features are live ({int(LIVE_MASK[names(MID, 0)].sum()):,}, against {int(LIVE_MASK[names(MULTS[0], 0)].sum()):,} at {MULTS[0]:g} times); they missed the convergence rule only on the dead share. {N_HELD} of five predictions held and {N_FAILED} did not{' (readability rests on a model rater\'s ratings, not a person\'s)' if 2 in {r['id'] for r in ROWS} else '; readability is undecided until the blind ratings are read'}{'; ' + name_them(VOID) + ' is void' if VOID else ''}{'; ' + name_them(NOT_SCORED) + ' is not scored' if NOT_SCORED else ''}. This reaches only as far as one one-layer model, two seeds and about {Q[names(MID, 0)]['tokens'] / 1e6:g} million tokens. For a frontier model, concepts would have to be stored as directions at far greater scale than the paper's 131,072 features, and larger work suggests that holds ([Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)). I have not tested that.

**What it lets us do.** I can build a dictionary for a model that has none and know how well it rebuilds. At the one size that met the convergence rule ({', '.join(f'{m:g}' for m in PRED_SIZES)} times), {PAIRING[str(len(MULTS) - 1)]['mutual_share']:.0%} of features match across two seeds, which gives a measured noise floor for matching features across checkpoints at that size only.

**Open questions.**

1. Is splitting a fact about the model or about the dictionary? [Chanin et al. 2024](https://arxiv.org/abs/2409.14507) argue it is partly about the dictionary. Next: rerun Part C with a sparser L1 weight and see whether the families change.
2. Do two seeds find the same features? [Paulo and Belrose 2025](https://arxiv.org/abs/2501.16615) find they often do not. Next: train a third seed and check whether the unmatched features match each other.
3. Do better autoencoder designs change the answer? [Gao et al. 2024](https://arxiv.org/abs/2406.04093) train much larger top-k autoencoders. Next: swap my ReLU and L1 for top-k and repeat Parts A and D.
4. How should features be matched across models or checkpoints? [Sparse crosscoders](https://transformer-circuits.pub/2024/crosscoders/index.html) learn one dictionary for both. Next: train on two Pythia checkpoints and apply my matching.
5. Does any of this hold at scale? [Gemma Scope](https://arxiv.org/abs/2408.05147) is the largest open release I know of. Next: plant known features in a small open model and check that an autoencoder finds them.
"""))
else:
    display(Markdown("The closing section is written from the real run's numbers. It covers what the result tells us and how far it reaches, what it lets me do, and five open questions from the literature: whether splitting is about the model or the dictionary ([Chanin et al. 2024](https://arxiv.org/abs/2409.14507)), whether two seeds find the same features ([Paulo and Belrose 2025](https://arxiv.org/abs/2501.16615)), "
                     "whether better designs change the answer ([Gao et al. 2024](https://arxiv.org/abs/2406.04093)), how to match features across checkpoints ([sparse crosscoders](https://transformer-circuits.pub/2024/crosscoders/index.html)), and whether any of it holds at scale ([Lieberum et al. 2024](https://arxiv.org/abs/2408.05147))."))

# %% [markdown]
# ## Glossary
#
# Each term links to the box where I first explain it.
#
# - [Superposition](#concept-superposition): storing more ideas than there are numbers, by sharing space.
# - [Sparse autoencoder](#concept-sparse-autoencoder): a network that rebuilds an activation through a wide, mostly-off middle layer.
# - [Dictionary size](#concept-dictionary-size): the number of features, as a multiple of the number of neurons.
# - [L1 penalty](#concept-l1-penalty): a cost on every unit that is on, which keeps the code sparse.
# - [Active features per token](#concept-active-features-per-token): how many features are on for one token.
# - [Dead and dense features](#concept-dead-and-dense-features): features that never turn on, or turn on too often to be one idea.
# - [Variance explained and loss recovered](#concept-variance-explained-and-loss-recovered): how well the rebuild copies the numbers, and how little it hurts the model.
# - [Why a label is a guess](#concept-why-a-label-is-a-guess): a label summarises a biased slice of a feature's firing.
# - [Feature splitting](#concept-feature-splitting): one feature in a small dictionary replaced by several finer ones in a bigger one.
# - [Matching features between two runs](#concept-matching-features-between-two-runs): pairing features by direction, since order means nothing.
#
# **Original paper:** Bricken et al. 2023, [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features).

# %% [markdown]
# ## One-page visual summary
#
# **What this cell does:** draws a one-page summary card from the saved tables. The middle is the key figure, the quality of the rebuild by dictionary size.

# %% tags=["analyse"]
if REAL:
    verdict = {r["id"]: "held" if r["held"] else "did not hold" if r["held"] is False else "void" for r in ROWS}
    found = (f"{N_HELD} held, {N_FAILED} did not hold.\n"
             + "\n".join(f"{i}: {verdict.get(i, 'undecided, not read' if i == 2 else 'not scored')}" for i in range(1, 6))
             + f"\nConverged: {', '.join(f'{m:g}x' for m in PRED_SIZES) or 'none'} only.")
else:
    found = "Plumbing build: no result is claimed.\nThe planted check passed: " + f"{PLANTED['planted']['n_recovered']} of 64 recovered, {PLANTED['noise']['n_recovered']} from noise."
fig = summary_card(
    "Building your own concept extractor",
    left=[("Question", "Do my own sparse autoencoders give readable features, and do they split as the dictionary grows?\nReplicates Bricken et al. 2023, small scale."),
          ("What I did", "Trained six autoencoders on one stream of MLP activations: three sizes, two seeds. Measured the rebuild, had a model rate features beside neurons blind, drew family trees, matched features across seeds.")],
    right=[("What I found", found),
           ("What it does not show", "That large models work like this. One layer, two seeds, far fewer tokens than the paper.")],
    image=ROOT / f"figures/{FIGNB}/chart_quality.png",
    footer="AI Safety Replications, part 29. Original paper: transformer-circuits.pub/2023/monosemantic-features",
    nb=FIGNB, name="visual_summary",
    alt="One-page summary card. Left: the question and what I did. Middle: the key chart of rebuild quality by dictionary size. Right: what I found, and what it does not show.",
    stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The card puts the question, the method, the key chart and the results on one page. The middle chart is the quality chart from Part A.

# %% [markdown]
# ## Appendix: reproduce
#
# Nothing here is needed to read the notebook. It is for anyone who wants to re-run it.
#
# ```
# uv sync
# make nb N=29                                       # run this notebook from the saved tables, no keys
# uv run python -m scripts.collect_29 --planted      # the planted check, on CPU, seconds
# uv run python -m scripts.collect_29 --plumbing     # the pipeline at small size on real activations, on CPU, under an hour
# uv run python -m scripts.collect_29 --pilot        # on a GPU: tokens per second and peak memory, a few minutes
# uv run python -m scripts.collect_29 --full         # on a GPU: the real run, many hours, resumes where it stopped
# ```
#
# The real run needs a GPU with about 8 GB free. It downloads the 28 data shards (about 3 GB) and the model (about 0.2 GB) from Hugging Face, and writes weights and resumable saves (about 15 GB) to `data/29/big/`, which git ignores. Nothing here calls a paid API. The model `NeelNanda/GELU_1L512W_C4_Code` is under the MIT licence according to its Hugging Face card. The text excerpts on this page come from its training text `NeelNanda/c4-code-tokenized-2b`, whose card states no licence; they are included for research commentary and their rights stay with their owners.
