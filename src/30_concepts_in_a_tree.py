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
# **AI Safety Replications, part 30**
#
# # Concepts in a tree
#
# **Does a model store "animal" and "dog" in a shape that mirrors the tree they sit in, and when in training does that shape appear?**
#
# Part 30 of *AI Safety Replications*, in the series *How concepts form*. I use 5,432 WordNet concepts (the tree of word meanings) on the Pythia models, and the paper's own Gemma model for the first part. This replicates [The Geometry of Categorical and Hierarchical Concepts in Large Language Models](https://arxiv.org/abs/2406.01506) (Park, Choe, Jiang and Veitch, 2024) in Parts A and B. **Part C, across training checkpoints, is an extension and not a replication**, and every chart and sentence about it says so.

# %% tags=["status"]
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
RUN_INFO = json.loads((ROOT / "data/30/run_info.json").read_text())

from IPython.display import Image, Markdown, display

display(Markdown(f"""
| | |
|---|---|
| **Status** | {RUN_INFO['status_text']} |
| **Part A model** | {RUN_INFO['gemma_model'] or 'none in a pilot (the final pythia-70m stands in)'} |
| **Part B and C models** | `EleutherAI/pythia-70m`, `160m` and `410m`, the standard models. One training run each. |
| **Checkpoints** | {', '.join(f"{k}: {len(v)}" for k, v in RUN_INFO['sizes'].items())} |
| **Collected on** | {RUN_INFO['machine']} |
| **Cost** | 0 USD. Nothing here calls a paid service. |
| **Commit** | {RUN_INFO['commit']} |
"""))

# %% tags=["analyse"]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common.plots import (ACCENT, INK, MUTED, SERIES, concept_map, new_fig, save_fig, show_transcript, summary_card, takeaway_title, use_style)
from studies import analyse30 as A

use_style()
NB = "30"
PILOT = RUN_INFO["pilot"]
STAMP = "PILOT, NOT A FINDING" if PILOT else None
TABLE = pd.read_csv(A.TABLE)
TABS = A.load_tables(ROOT / RUN_INFO["source"])        # raises if the saved tables are missing: no silent fallback
R = A.score_all(TABS, TABLE, PILOT)
SIZES = R["sizes"]
PA = SIZES[0] if PILOT else "partA"          # the pilot flag decides, never which folders exist
PA_STEP = 143000 if PILOT else -1
PA_NAME = RUN_INFO["gemma_model"] or "pythia-70m (pilot stand-in)"
FIRST = SIZES[0]
N_CONC = len(TABLE)
N_PAIRS = int(TABS[FIRST]["gap"].n_pairs.iloc[0])
N_PA = len(pd.read_csv(ROOT / RUN_INFO["source"] / "partA_concepts.csv")) if not PILOT else None
GRID_STEPS = sorted(int(s) for s in TABS[FIRST]["sep"]["steps"])
print(f"{N_CONC:,} concepts and {N_PAIRS:,} parent-child pairs on Pythia; Part A on {PA_NAME}" + ("" if N_PA is None else f" with {N_PA:,} concepts") + f"; pilot: {PILOT}")


def V(verdict: str) -> str:
    """A verdict word, or a note that this render is a pilot and scores nothing."""
    return "pilot, not scored" if PILOT else verdict


def ci(r: dict, k: str = "excess") -> str:
    return f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"


# %% tags=["analyse"]
def plain_note(w: dict, p: dict) -> str:
    """One sentence, from the numbers, on whether the plain inner product also shows a gap (prediction 1 and 2 need it not to)."""
    return (f"The whitened gap is {'above' if A.above0(w) else 'not above'} zero and the plain gap is {'also above' if A.above0(p) else 'not above'} zero"
            f"{', so the rule (whitened yes, plain no) fails' if A.above0(p) else ''}. The whitened gap is {w['excess'] / p['excess']:.1f} times the plain one.")


fa = lambda rows: f"whitened {ci(rows[0])}, plain {ci(rows[1])}"
display(Markdown(f"""
## 1. The short version

1. **What I measured.** The paper says a model lays out related concepts so that the step from a parent (animal) to a child (mammal) is at a right angle to the parent. I score that on {N_CONC:,} WordNet concepts and {N_PAIRS:,} parent-child pairs on Pythia. A pair's score is the cosine of the parent's vector and the child minus the parent. I count it only as a gap from two controls: a shuffled tree, and the same data with the rows of the unembedding shuffled.
2. **Part A, the paper's result on {PA_NAME}.** {V(R['p1']).capitalize()}. Excess gap {fa(R['p1_rows'])} (prediction 1). {plain_note(*R['p1_rows'])}
3. **Part B, the final Pythia models.** {V(R['p2']).capitalize()}, with {', '.join(f"{s}: {R['p2_each'][s]}" for s in SIZES) if not PILOT else 'pilot numbers only'} (prediction 2). The plain gap is above zero in {sum(A.above0(R['final_rows'][z][1]) for z in SIZES)} of {len(SIZES)} sizes. At step 0: {V(R['p3'])} (prediction 3).
4. **Part C, an extension and not a replication.** Gradual opening of the gap: {V(R['p4'])} (prediction 4). Concepts high in the tree separable first, with equal words per concept: {V(R['p5'])} (prediction 5).

**What this does not show:** that the model uses this layout, or that the layout is built the way the tree is built. I read one matrix of weights. See section 14.

**Map of this notebook.** Sections 2 to 5 set the question and predictions. Sections 6 to 8 set up and prove the code on a planted tree. Sections 9 to 12 hold the results. Sections 13 to 16 give the scorecard, the limits and what it means for safety.
"""))

# %% [markdown]
# ## 2. The experiment in one picture
#
# **Words I use.** The *unembedding* is the table a language model uses at its last step to turn its internal state into a score for every word: one row of numbers per token. A *concept* is a WordNet meaning with its words, such as *mammal*. A *parent* is the broader concept (animal) and a *child* the narrower one (mammal). I explain each properly below, the first time it matters.
#
# **What this cell does:** draws the whole experiment as six numbered boxes. The last box is the extension.

# %% tags=["analyse"]
from studies.figs30 import *  # drawing helpers: they only read the saved tables

pipeline(stamp=None)
plt.show()

# %% [markdown]
# *Reading it.* Boxes 1 to 4 are the paper's method. Box 5 is what keeps it honest: a right angle between two vectors is the normal state of things in many dimensions, so only a gap from the controls counts. Box 6 (highlighted) is my addition.
#
# ## 3. Why I care
#
# A model that stores concepts in a shape that mirrors a known tree gives me a check that needs no probe: I can look at the weights and ask whether *animal* and *mammal* sit where the theory says. This connects to my own research on how concepts form during training. The *concept atlas* is about where and when to look for a concept. The *concept-formation project* is about how features form, split and depend on each other. WordNet is a tree I already know, so it is a known-answer case for building family trees of features, and Part C gives dates for parents and children. Notebook 27 supplies the null for those dates: a strong pattern can arrive first with no dependence. This notebook reports no result from the project itself.
#
# <a id="concept-unembedding"></a>
#
# #### Concept: unembedding
#
# > **What it is:** the last table a language model multiplies its internal state by. It has one row for every token, and a row is that token's direction.
# > **How I use it here:** no text goes through the model. I read this one table from each model and checkpoint.
# > **Why it matters:** it is the place where the model's internal state meets words, so directions in it can be tied to words.
#
# <a id="concept-whitening"></a>
#
# #### Concept: whitening, or measuring with the model's own ruler
#
# > **What it is:** a change of axes so that the unembedding rows have no preferred direction: their spread is the same in every direction. The paper calls the resulting inner product the *causal inner product*.
# > **How I use it here:** I centre the rows, then multiply by the inverse square root of their covariance, plus a small ridge (0.001 times the mean eigenvalue) so that near-flat early checkpoints stay stable. I also run the plain inner product, which skips the whitening.
# > **Why it matters:** the paper reports right angles only after whitening. Without it, a stretched axis can make unrelated directions look related or the reverse.

# %% tags=["analyse"]
concept_map(
    nodes={"Unembedding\n(one row per token)": (14, 46), "Whitening:\nthe model's ruler": (38, 46), "Concept vector\n(one per concept)": (62, 46),
           "Right angle:\nparent vs child-parent": (86, 46), "WordNet tree\n(parents, children)": (62, 28), "Controls:\nshuffled tree, rows": (86, 28),
           "30 This notebook": (14, 28), "26 and 27: how features\nform and in what order": (14, 8), "28 and 31: when": (46, 8),
           "Concept atlas and\nconcept-formation project": (86, 8)},
    edges=[("Unembedding\n(one row per token)", "Whitening:\nthe model's ruler", "rescale"), ("Whitening:\nthe model's ruler", "Concept vector\n(one per concept)", "words in"),
           ("Concept vector\n(one per concept)", "Right angle:\nparent vs child-parent", "tested on pairs"), ("WordNet tree\n(parents, children)", "Concept vector\n(one per concept)", "gives the words"),
           ("Right angle:\nparent vs child-parent", "Controls:\nshuffled tree, rows", "only a gap counts"),
           ("26 and 27: how features\nform and in what order", "30 This notebook", "feed"), ("30 This notebook", "28 and 31: when", "compare dates with"),
           ("Controls:\nshuffled tree, rows", "Concept atlas and\nconcept-formation project", "a known tree to test on")],
    highlight=["30 This notebook"], title="The ideas in this notebook and what they connect to", nb=NB, name="concept_map", box_w=19, stamp=None,
    alt="Concept map. The unembedding is whitened, and the words of each WordNet concept turn into one vector per concept. The right-angle test is run "
        "on parent-child pairs, and only a gap from the controls (a shuffled tree and shuffled rows) counts. This notebook follows notebooks 26 and 27 and "
        "is compared with notebooks 28 and 31. It gives my concept atlas and concept-formation project a known tree to test on.")
plt.show()

# %% [markdown]
# *Reading it.* The top row is the method, left to right. The box under the concept vector is the tree that tells me which words belong together. The bottom row is where this notebook sits: after the notebooks on how features form and in what order, and next to two others: 28, *Watching a skill switch on*, and 31, *Reading each layer's guess*.
#
# <a id="concept-concept-vector"></a>
#
# #### Concept: concept vector, or concept direction
#
# > **What it is:** one vector for a whole concept, estimated from the unembedding rows of its words. The paper's estimate takes the mean of the words' whitened rows and tilts it by the inverse of their spread, so that every word of the concept projects to about the same value (1 on its own vector) and other words project to about 0.
# > **How I use it here:** for each concept I use the words in the paper's four forms (dog, Dog, dogs, Dogs, each with a leading space) that are a single token. A concept counts if it has at least 5 such tokens, and a parent includes the words of everything below it.
# > **Why it matters:** the whole test works on these vectors.
#
# **What this cell does:** draws how a set of words becomes one vector.

# %% tags=["analyse"]
word_to_vector(stamp=None)
plt.show()

# %% [markdown]
# *Reading it.* Box 3 is where the paper's method differs from a plain average. The mean says where the words are. The spread estimate says which directions the words vary in, so the vector leans away from them.
#
# <a id="concept-parent-and-child"></a>
#
# #### Concept: parent and child concepts, and right angles (orthogonality)
#
# > **What it is:** a parent concept (animal) holds a child (mammal). The paper's claim is that the step from the parent's vector to the child's is at a right angle (*orthogonal*) to the parent's vector.
# > **How I use it here:** for every parent-child pair I compute the cosine of the parent's vector and the child's minus the parent's. A cosine of 0 is a right angle.
# > **Why it matters:** it would mean "mammal" adds something new to "animal" without disturbing it.
#
# <a id="concept-why-near-zero-is-the-default"></a>
#
# #### Concept: why near-right-angles is the default in many dimensions
#
# > **What it is:** two random directions in hundreds of dimensions are nearly at right angles. A parent's words also contain the child's words, which pushes a vector estimated from all of them towards a right angle even on meaningless data. The paper says this in its appendix G.
# > **How I use it here:** I estimate the parent's vector and the child's from independent random halves of their words, and I report the gap between the shuffled tree and the true tree, minus the same gap with the rows of the unembedding shuffled. That is the *excess gap*. The raw numbers are shown too.
# > **Why it matters:** without this, a plain test would show a "tree" in noise.

# %% [markdown]
# **What this cell does:** draws a piece of the tree and the three vectors of one pair.

# %% tags=["analyse"]
tree_sketch(stamp=None)
plt.show()

# %% [markdown]
# *Reading it.* This is a sketch of the claim, not a measurement. The green arrow is the step from animal to mammal. The paper's claim is that, in the whitened space, it meets the blue arrow at a right angle.
#
# <a id="concept-simplex"></a>
#
# #### Concept: simplex for sibling categories
#
# > **What it is:** a *simplex* is the simplest shape with k corners: a line segment for 2, a triangle for 3, a tetrahedron for 4. The paper's claim is that sibling categories (mammal, bird, fish) are the corners of one.
# > **How I use it here:** I project the words of four animal categories onto the plane of the first three category vectors and look at the shape.
# > **Why it matters:** it says that "which kind of animal" is stored as a position among corners, not as separate switches.
#
# <a id="concept-replication-and-extension"></a>
#
# #### Concept: replication against extension
#
# > **What it is:** a replication repeats a paper's method to see if its result comes back. An extension asks a new question with the same tools.
# > **How I use it here:** Parts A and B repeat the paper's test, on its own model and on small models. Part C asks when in training the shape appears. The paper did not do this, so every chart and sentence about it says "extension, not a replication".
# > **Why it matters:** I did not pre-check Part C against anyone's numbers, and a reader should weigh it that way.
#
# ## 4. The paper I am replicating
#
# [Park, Choe, Jiang and Veitch (2024)](https://arxiv.org/abs/2406.01506) study the unembedding of Gemma-2B and LLaMA-3-8B. I read the paper's section 5 and appendices E to G, and the public code (its README and the notebooks' method, read only; the repository has no licence file, so I copied none of it).
#
# **What they did.** They whiten the unembedding, estimate one vector per WordNet concept with "at least 50 words" in the Gemma vocabulary by a variant of linear discriminant analysis, and show (1) that held-out words project to about 1 on a concept's vector and other words to about 0, (2) that the child minus the parent is at a right angle to the parent, much more than for a random parent, (3) that the right angles go away without whitening, and (4) that categories such as mammal, bird and fish form a simplex.
#
# **What I changed.** Pythia has a 50,000-token vocabulary, so concepts need at least 5 single-token words, not more than 50. I add a ridge to the whitening. I estimate parent and child from independent halves of their words and subtract a rows-shuffled control, because the paper's own appendix G shows that a parent containing its child's words gives right angles on shuffled data. I use word splits of 50/50, not 70/30. The full list is in the appendix and in the prediction file's first Deviations entry.
#
# **What I added.** Part C: the same scores at 28 points in training for three Pythia sizes, with onset dates for each concept and a test of whether concepts high in the tree become separable first.
#
# ## 5. Question, predictions, controls
#
# **The question as numbers.** The excess gap with its interval, on the paper's model and the final Pythia models, and then how it changes with training.
#
# **Predictions.** I wrote them before any collected table was read, in [`prereg/2026-12-04-replication-30.md`](../prereg/2026-12-04-replication-30.md). The scoring rules were added to that file in a first dated entry before any collected table was read, and a second entry followed (appendix, "History of the prediction file").
#
# For pythia-70m at steps 0, 1,000 and 143,000 the tables come from the test run, which existed before the predictions were written. I scored them with the committed rules before the other 81 checkpoints and Gemma were read, and the second entry in the prediction file was written after that. The fourth entry changed how the interval is computed after those three 70m steps were seen, so for them the interval is not blind either. The paper keeps concepts with "at least 50 words"; my Gemma lists keep concepts with "more than 50 tokens". With three sizes, a 95% range misses 0 for at least one of them by chance about one time in seven even when there is no gap (1 minus 0.95 cubed), so a lone miss in prediction 3 is weak evidence. On made-up rows with no tree, laid on these concept lists, the scored range missed 0 in 4.8% of runs (standard error 0.5 points); the earlier pair-bootstrap interval missed 0 in 11.5%, which is why it is shown and not scored. Prediction 5's interval resamples concepts as if they were independent, though nested concepts share words, so it may be too narrow. I have not measured by how much.
#
# 1. On Gemma, true parent-child pairs sit nearer zero than shuffled pairs under the whitened inner product, and not under the plain one.
# 2. The same on the final Pythia models, with fewer concepts and more noise.
# 3. At `step0` there is no gap.
# 4. In Part C (extension) the gap opens gradually, not in one step: sharpness below 0.5.
# 5. In Part C (extension) concepts high in the tree become separable before those below them, and still do with equal words per concept. If the order goes away with equal words, I call it a counting effect.
#
# **Controls.** Each one rules out a boring explanation.
#
# | Control | Boring explanation it rules out |
# |---|---|
# | Shuffled tree (a random parent for each child) | any two concepts look related in this space |
# | Rows of the unembedding shuffled | the right angle comes from a parent containing its child's words |
# | Plain inner product | the right angle is a property of the coordinates, not of the model's ruler |
# | `step0` weights | the shape is built into the architecture or the start |
# | Equal words per concept | high concepts are separable first only because they have more words |
# | Word frequency | frequent words are simply learned first |
# | A planted tree, and a Gaussian matrix (section 8) | the code finds a tree anywhere |
#
# **Power.** A pair is one parent and one child, so 5,556 pairs sit on a smaller number of concepts, and pairs that share a concept are not independent. The scored interval is therefore not a bootstrap over pairs: it is a 95% range from 20 row permutations, what the gap would be with no tree. The pair bootstrap is shown beside it, labelled not scored and too narrow on rows with no tree. This range answers one question, whether the gap differs from what rows with no tree give. It is not an interval for the size of the gap. Shuffling the rows removes all structure among the words, not only the tree, so an excess above 0 can also come from structure that is not a tree, such as the four forms of one word sharing a direction. The number of concepts and pairs on each model is stated where it is used. A rho of 0.1 or more is detectable on thousands of concepts.

#
# ## 6. Setup
#
# **What this cell does:** reads the saved tables, scores every prediction with the rules in `studies/analyse30.py`, and sets the pilot stamp. Nothing here needs keys. `LIVE` stays false because nothing paid is run. In a pilot render every figure carries the stamp "PILOT, NOT A FINDING".

# %% tags=["analyse"]
LIVE = os.environ.get("LIVE") == "1"
if LIVE:
    raise RuntimeError("This notebook only reads saved tables and spends nothing.")
print("seeds: word splits", A.SPLIT_SEEDS, "| shuffled tree", A.SHUFFLE_SEED, "| bootstrap over pairs (shown, not scored)", A.BOOT_SEED_GAP, "| over concepts", A.BOOT_SEED_RHO,
      "| shuffled rows", A.NULL_SEED, "| row permutations behind a scored range", A.NULL_PERMS)
print("ridge", A.LAMBDA, "times the mean eigenvalue | equal words per concept", A.EQUAL_WORDS, "| onset needs AUROC >=", A.MIN_AUROC)
print("pilot render:", PILOT, "| tables read from", RUN_INFO["source"], "| Pythia steps in the tables:", GRID_STEPS if len(GRID_STEPS) < 6 else f"{len(GRID_STEPS)} from {GRID_STEPS[0]} to {GRID_STEPS[-1]}")

# %% [markdown]
# ## 7. Data
#
# **The concepts.** WordNet has about 82,000 noun meanings. For each, I find the words in the paper's four forms that are a single Pythia token, and a concept's words include everything below it in the tree. The frozen list has **5,432 concepts with at least 5 tokens**, 5,556 parent-child pairs among them, and 2,000 other words that belong to no concept. The paper keeps concepts with "at least 50 words" on Gemma, and my Gemma lists keep concepts with more than 50 tokens, which is why Part A has fewer and larger concepts.
#
# **Part A's model.** `google/gemma-2b` is released under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and is gated on Hugging Face, so re-collecting it means accepting those terms once and logging in. Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms. No Gemma weights are in this repository. The Part A files in `data/30/derived` (names containing `partA`) and the Part A figures hold numbers computed from its embedding matrix: cosines, AUROCs, histogram counts, and the 3-number positions of 447 animal-word rows drawn in the simplex chart.
#
# **What this cell does:** shows three concepts as transcripts: the words and the tokens that carry them, and where the concept sits in the tree.

# %% tags=["analyse"]
examples = json.loads((ROOT / "data/30/examples.json").read_text())
for name, words in examples.items():
    c = TABLE.set_index("concept").loc[name]
    display(Markdown(show_transcript([("Concept", f"{name}: {c.n_lemmas} lemmas, {c.n_tokens} single tokens, depth {c.depth}, parent {c.parents.replace(';', ', ')}"),
                                      ("Some of its tokens", ", ".join(words))])))
print("concepts with at least 10 tokens (kept in the equal-words analysis):", int((TABLE.n_tokens >= A.EQUAL_WORDS).sum()), "of", N_CONC)
print("concepts by depth:", TABLE.depth.value_counts().sort_index().to_dict())

# %% [markdown]
# ## 8. Does the pipeline work?
#
# Before I read any number as a result, the scoring code has to find a planted tree and find nothing when none is planted. I build a made-up unembedding with a known three-level tree: a root, 16 children and 48 grandchildren, each child's direction at a right angle to its parent's. I pass the rows through a random stretching matrix, so the plain inner product is wrong and the whitened one can undo it. Then I run exactly the code of the real run on four matrices: the planted tree whitened, the planted tree plain, the same matrix with its rows shuffled, and pure Gaussian rows with the same word sets.
#
# **What this cell does:** runs those four and draws the excess gap with its interval for each. Each line printed is one case.

# %% tags=["analyse"]
ANISO = 40000.0        # stretch of the planted matrix: strong enough that the plain inner product hides the tree
g_, sets_, pairs_, depth_, other_, names_ = A.planted_unembedding(seed=1, aniso=ANISO)
gs_ = g_[np.random.default_rng(5).permutation(len(g_))]
gg_, sets_g, pairs_g, _, _, names_g = A.planted_unembedding(seed=1, tree=False, aniso=ANISO)
SP = A.SPLIT_SEEDS     # the same 3 word splits and 20 row permutations as a scored checkpoint
PLANT = {"planted tree, whitened": A.recover_planted(g_, sets_, pairs_, names_, seeds=SP), "planted tree, plain": A.recover_planted(g_, sets_, pairs_, names_, lam=None, seeds=SP),
         "planted, rows shuffled, whitened": A.recover_planted(gs_, sets_, pairs_, names_, seeds=SP), "Gaussian rows, whitened": A.recover_planted(gg_, sets_g, pairs_g, names_g, seeds=SP)}
for k, r in PLANT.items():
    print(f"{k}: raw gap {r['raw']:.3f}, rows-shuffled gap (mean of 20 shufflings) {r['null_gap_mean']:.3f}, excess gap {ci(r)}; range above 0: {A.above0(r)}; pair bootstrap (not scored) [{r['pairboot_lo']:.3f}, {r['pairboot_hi']:.3f}]")
planted_check(PLANT, "Four range marks for the excess gap, from 20 row permutations: the planted tree whitened, the planted tree with the plain inner product, "
              "the planted matrix with its rows shuffled, and Gaussian rows. The whitened planted tree is above zero.")
plt.show()

# %% [markdown]
# *Reading it.* The planted tree is found under the whitened product. Under the plain product the stretch of 40,000 hides it in most draws and not in all: over 200 made-up matrices the plain range was above zero in 17 (8.5%), so the printed lines above give this one draw. The two matrices with no tree should have a range that includes zero in about 19 draws of 20, and the printed lines give this draw. Their raw gap is large (printed above): that is the set-inclusion effect, and it is why I score the excess gap and not the raw one. Over 8 to 24 other made-up matrices the same code found the whitened tree every time and missed 0 on null rows about as often as 5% should.
#
# ## 9. Part A: the paper's result on the paper's model
#
# Part A reads the unembedding of the Part A model and nothing else. The concept lists are rebuilt from WordNet with my version of the paper's rule: more than 50 tokens, where the paper keeps concepts with at least 50 words (section 5). In a pilot render there is no Gemma table, so the final pythia-70m stands in, and every figure says so.
#
# **What this cell does:** draws, for each concept, how far its held-out member words and other words project onto its vector. The paper's version of this is its figure 3.

# %% tags=["analyse"]
ta, da = TABS[PA], A.detail_at(TABS[PA], PA_STEP)
projections(ta["sep"]["proj_test"], ta["sep"]["proj_other"], PA_NAME if not PILOT else "pythia-70m",
            f"Histogram of each concept's mean projection onto its own vector, for held-out member words (blue) and for other words (orange), "
            f"on {PA_NAME}. Member words sit near 1 and other words near 0 when the concept vectors exist.", stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* A concept vector is useful if its own held-out words land near 1 and other words near 0. The paper reports exactly that on Gemma, and a shuffled-rows baseline where the member words land near 0. How close the blue pile is to 1 tells me how much of each concept is a single direction.
#
# **What this cell does:** draws the right-angle test itself: the cosine of parent and child-minus-parent, for true pairs, shuffled-tree pairs and true pairs on shuffled rows, whitened and plain.

# %% tags=["analyse"]
pair_histograms(da, PA_NAME if not PILOT else "pythia-70m",
                "Two histograms of the cosine between a parent's vector and the child minus the parent, whitened on the left and plain on the right. "
                "Three overlays in each: true pairs, shuffled-tree pairs and true pairs on shuffled rows.", stamp=STAMP)
plt.show()
n_pa = int(R["p1_rows"][0]["n_pairs"])
ctl = pd.DataFrame([{"inner product": v, "|cos| true": r["mean_abs_true"], "shuffled tree": r["mean_abs_shuf"], "true, rows shuffled": r["mean_abs_null_true"],
                     "shuffled tree, rows shuffled": r["mean_abs_null_shuf"], "unrelated pairs": r["mean_abs_unrelated"], "same-token-set pairs": r["n_same_set_pairs"]}
                    for v, r in zip(("whitened", "plain"), R["p1_rows"])])
show_table(ctl, {c: "{:.3f}" for c in ctl.columns[1:6]})
w1 = R["p1_rows"][0]
print(f"whitened excess gap minus plain: {w1['diff']:.3f} [{w1['diff_lo']:.3f}, {w1['diff_hi']:.3f}] (no verdict)")
show_table(pd.DataFrame([{"inner product": v, "pairs": int(r["n_pairs"]), "pairs dropped (no angle)": int(r["n_pairs_dropped"]), "raw gap": r["raw"], "rows-shuffled gap (mean of 20 shufflings)": r["null_gap_mean"], "excess gap, 95% range from 20 row permutations": ci(r), "pair bootstrap (not scored; too narrow on rows with no tree)": f"[{r['pairboot_lo']:.3f}, {r['pairboot_hi']:.3f}]"}
                         for v, r in zip(("whitened", "plain"), R["p1_rows"])]), {"raw gap": "{:.3f}", "rows-shuffled gap (mean of 20 shufflings)": "{:.3f}"})

# %% [markdown]
# *Reading it.* The paper's own figure shows true pairs piled at zero and a random parent far from it. Here the blue pile is the true pairs. The two controls are the orange (shuffled tree) and green (rows shuffled) piles. Only the gap between blue and orange, minus the same gap on the shuffled rows, is scored. The table gives it for both inner products.
#
# **What this cell does:** shows the same animal subtree twice, with the plain and the whitened inner product. Each square is the cosine of two concepts' vectors, from blue (negative) through white (zero) to orange (positive).

# %% tags=["analyse"]
def subtree(model_tab, step):
    d = A.detail_at(model_tab, step)
    return d["plain_subtree_cos"], d["white_subtree_cos"], d["subtree_groups"], d["subtree_names"]


cp, cw, grp, nms = subtree(ta, PA_STEP)
plain_vs_whitened(cp, cw, grp, f"Plain against whitened: mean off-diagonal cosine {np.abs(cp[~np.eye(len(cp), dtype=bool)].astype(float)).mean():.2f} against "
                  f"{np.abs(cw[~np.eye(len(cw), dtype=bool)].astype(float)).mean():.2f}",
                  "Two heatmaps of cosines between concept vectors in the animal subtree, plain inner product on the left and whitened on the right, with the branches outlined. "
                  "Blue is negative, white zero and orange positive.", stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The outlined squares are branches of the tree. If the tree is in the layout, concepts of one branch are closer to each other than to other branches, and the picture should look more like blocks after whitening. The paper's figures 4 and 9 show this on Gemma.
#
# **What this cell does:** draws the whitened subtree on its own, larger, with its tree blocks marked.

# %% tags=["analyse"]
subtree_heatmap(cw, grp, "The whitened animal subtree, branch by branch", f"Heatmap of whitened cosines between {len(cw)} concept vectors under animal, with the branches outlined. "
                "Blue is negative, white zero, orange positive.", stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* This is the right-hand picture of the previous figure, the whitened one, drawn larger. Dark squares inside an outline are concepts of one branch sitting close together. Squares between outlines are concepts of different branches.
#
# **What this cell does:** draws four animal categories in the plane of their category vectors, to look for the paper's simplex.

# %% tags=["analyse"]
simplex(da, "white", PA_NAME if not PILOT else "pythia-70m",
        "Two scatter plots of the words of four animal categories (mammal, bird, fish, insect) in the plane of the first three category vectors, whitened. "
        "Each category forms its own cloud.", stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* If the categories are corners of a simplex, each cloud sits at its own corner and the corners are about equally far apart. The title gives the mean cosine between the four category vectors. Axis 1 is the mammal vector, axis 2 the part of the bird vector at right angles to it, and axis 3 the part of the fish vector at right angles to both. Four categories give a tetrahedron, and two flat views show it only in part.
#
# ## 10. Part B: the final Pythia models
#
# Part B repeats the right-angle test on the final checkpoint (step 143,000) of each Pythia model, with 5,432 concepts and 5,556 pairs.
#
# **What this cell does:** draws the excess gap, whitened and plain, for each final model, with its 95% interval, and gives the table.

# %% tags=["analyse"]
rows = []
for s in SIZES:
    for v, r in zip(("white", "plain"), R["final_rows"][s]):
        rows.append({"label": f"pythia-{s}", "variant": v, "excess": r["excess"], "excess_lo": r["excess_lo"], "excess_hi": r["excess_hi"]})
for v, r in zip(("white", "plain"), R["p1_rows"]):
    rows.append({"label": "Part A" if not PILOT else "pilot stand-in", "variant": v, "excess": r["excess"], "excess_lo": r["excess_lo"], "excess_hi": r["excess_hi"]})
by_size(pd.DataFrame(rows), "Interval marks for the excess gap, whitened in blue and plain in orange, for each final Pythia model and for the Part A model.", stamp=STAMP)
plt.show()
show_table(pd.DataFrame([{"model": f"pythia-{s}", "pairs": int(R["final_rows"][s][0]["n_pairs"]), "pairs dropped (no angle)": int(R["final_rows"][s][0]["n_pairs_dropped"]), "whitened excess, range [95%]": ci(R["final_rows"][s][0]), "plain excess, range [95%]": ci(R["final_rows"][s][1]), "whitened pair bootstrap (not scored)": f"[{R['final_rows'][s][0]['pairboot_lo']:.3f}, {R['final_rows'][s][0]['pairboot_hi']:.3f}]",
                          "verdict (prediction 2)": V(R["p2_each"][s])} for s in SIZES]))

# %% [markdown]
# *Reading it.* A range wholly right of the line says the true pairs are nearer a right angle than the controls. Prediction 2 asks for that whitened and not plain. Pythia's lists hold more concepts and pairs than Part A's, because Part A keeps only concepts with more than 50 tokens, while a Pythia concept may have as few as 5 words. Compare the widths of these ranges with Part A's in section 9.
#
# ## 11. Part C (extension, not a replication): when does the shape appear?
#
# This part is **an extension, not a replication**. I compute the same score from the unembedding saved at each checkpoint of the grid. The step-1 unembedding equals the step-0 one value for value for every size (a few zeros differ only in sign), so its scores are the same. For pythia-70m I compared the weights: all 76 tensors are equal. So of the 27 steps between neighbouring checkpoints, the first changes nothing. One training run per size means the sizes are the only replication.
#
# **What this cell does:** draws the whitened excess gap against training step on a log axis, for each size. The line is the excess gap against one shuffling of the rows at every step, which prediction 4 reads. At step 0 and the final step, the two scored points, a bar gives the 95% range from 20 row permutations, centred on the excess gap against their mean, which predictions 3 and 4 read (extension, not a replication).

# %% tags=["analyse"]
gap_all = pd.concat([TABS[s]["gap"].assign(model=s) for s in SIZES])
gap_over_steps(gap_all, "Line chart of the whitened excess gap against training step on a log axis, one line per Pythia size, with a 95% range from 20 row permutations drawn at step 0 and at the final step, the two scored points. "
               "Extension, not a replication.", stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Extension, not a replication. A line that rises across many checkpoints is gradual. A line that sits at zero and then jumps in one step is sudden. Prediction 4 uses a number for this: the largest single step as a share of all the change. The scorecard gives it for each size, with a note when the line never leaves zero and there is nothing to judge.
#
# **What this cell does:** draws, for the largest size, each concept's onset step against its depth in the tree, with all words and with equal words (extension, not a replication).

# %% tags=["analyse"]
big = SIZES[-1]
ex = R["extra"][big]
onset_by_depth(TABLE.depth.values, ex["onset_all"], ex["onset_equal"], f"pythia-{big}",
               "Two panels of onset step against depth in the WordNet tree for the largest Pythia size, with all words on the left and equal words per concept on the right. "
               "Extension, not a replication.", stamp=STAMP)
plt.show()
rho_rows = []
for s in SIZES:
    a, e = R["rho"][s]
    rho_rows.append({"model": f"pythia-{s}", "dated, all words": R["extra"][s]["n_dated_all"], "never separable": R["extra"][s]["n_never_all"],
                     "rho (depth, onset), all [95%]": f"{a['rho']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}]", "dated, equal words": R["extra"][s]["n_dated_equal"],
                     "rho, equal words [95%]": f"{e['rho']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}]", "verdict": V(R["p5_each"][s])})
show_table(pd.DataFrame(rho_rows))

# %% [markdown]
# *Reading it.* Extension, not a replication. If concepts high in the tree separate first, the points rise to the right. The equal-words panel gives every concept the same 10 words, 5 to fit and 5 to test, so a concept cannot be early only because it has more words. Concepts with fewer than 10 words drop out of that panel; the table gives how many were dated. A concept that never reaches an AUROC of 0.6 has no onset and is counted, not dated.
#
# **What this cell does:** draws the heatmap of the animal subtree at an early and at a late checkpoint, for the largest size (extension, not a replication).

# %% tags=["analyse"]
early, late = (1000, 143000)
ce, cl_ = A.detail_at(TABS[big], early)["white_subtree_cos"], A.detail_at(TABS[big], late)["white_subtree_cos"]
gb = A.detail_at(TABS[big], late)["subtree_groups"]
early_vs_late(ce, cl_, gb, (early, late), "Extension, not a replication: the whitened animal subtree early and late in training",
              f"Two heatmaps of whitened cosines between concept vectors in the animal subtree for pythia-{big}, at step {early:,} on the left and step {late:,} on the right. "
              "Extension, not a replication.", stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Extension, not a replication. Branch blocks that are clearer on the right than on the left are a layout that formed during training. The two steps are the ones the derive script saves in detail. They were set in the code before any table of the full pass was read; the prediction file does not name them.
#
# ## 12. Trying to break it
#
# **Word frequency and words per concept.** Frequent words may be learned first, and big concepts have more words. The table gives, for each size, the rank correlation of onset with the mean word frequency of the concept (WordNet lemma counts, which are SemCor counts and are zero for many words), with the log of its words, and the depth correlation with frequency partialled out. No verdict is attached.
#
# **What this cell does:** prints that table, then the controls that ran: step 0, the plain inner product, the shuffled rows and the planted tree. It then prints three tables that the prediction file says are shown with no verdict: the whole-set version of the gap, where both vectors of a pair come from all of the concept's words as in the paper's main figures; the whitened excess gap at two other strengths of the ridge; and the numbers behind each scored Pythia gap.

# %% tags=["analyse"]
ctrl = pd.DataFrame([{"model": f"pythia-{s}", "rho(onset, frequency)": R["extra"][s]["rho_freq"], "rho(onset, log words)": R["extra"][s]["rho_words"],
                      "depth vs onset, frequency out (all)": R["extra"][s]["partial_depth_all"], "(equal words)": R["extra"][s]["partial_depth_equal"]} for s in SIZES])
show_table(ctrl, {c: "{:.3f}" for c in ctrl.columns[1:]})
show_table(pd.DataFrame([{"model": f"pythia-{s}", "step 0 whitened excess gap [95%]": ci(R["step0_rows"][s]), "includes 0": A.includes0(R["step0_rows"][s])} for s in SIZES]))
# Shown with no verdict, as the prediction file says (entry 1; entry 2, point 9; entry 5 records that they were added after the first page).
models_shown = [*SIZES, *([] if PILOT else ["partA"])]
name_of = lambda m: PA_NAME if m == "partA" else f"pythia-{m}"
step_of = lambda s: "final" if s == -1 else f"{int(s):,}"
ws = pd.read_csv(ROOT / RUN_INFO["source"] / "whole_set.csv")       # raises if missing: no silent fallback
ws = pd.concat([ws[ws.model == m] for m in models_shown])
ws_tab = pd.DataFrame([{"model": name_of(r.model), "step": step_of(r.step), "inner product": {"white": "whitened", "plain": "plain"}[r.variant], "|cos| true": r.mean_abs_true,
                        "shuffled tree": r.mean_abs_shuf, "true, rows shuffled": r.mean_abs_null_true, "shuffled tree, rows shuffled": r.mean_abs_null_shuf,
                        "whole-set excess gap (one shuffling, no range)": r.excess} for r in ws.itertuples()])
print("Whole-set version: both vectors of a pair from all of the concept's words (no verdict)")
show_table(ws_tab, {c: "{:.3f}" for c in ws_tab.columns[3:]})
RIDGES = (("ridge 0.0001", "white_1e-4"), ("ridge 0.001 (scored)", "white"), ("ridge 0.01", "white_1e-2"))
ridge_tab = pd.DataFrame([{"model": name_of(m), "step": step_of(s), **{lab: A.gap_row(TABS[m], s, v)["excess_curve"] for lab, v in RIDGES}}
                          for m in models_shown for s in sorted(TABS[m]["gap"].step[TABS[m]["gap"].variant == "white_1e-4"].unique())])
print("Whitened excess gap against one shuffling of the rows, at three strengths of the ridge (no verdict)")
show_table(ridge_tab, {lab: "{:.4f}" for lab, _ in RIDGES})
four_tab = pd.DataFrame([{"model": f"pythia-{s}", "step": step_of(st), "inner product": lab, "|cos| true": r["mean_abs_true"], "shuffled tree": r["mean_abs_shuf"],
                          "true, rows shuffled": r["mean_abs_null_true"], "shuffled tree, rows shuffled": r["mean_abs_null_shuf"], "unrelated pairs": r["mean_abs_unrelated"],
                          "same-token-set pairs": int(r["n_same_set_pairs"]), "whitened minus plain excess [95%]": ci(r, "diff") if v == "white" else ""}
                         for s in SIZES for st in (0, 143000) for lab, v in (("whitened", "white"), ("plain", "plain")) for r in [A.gap_row(TABS[s], st, v)]])
print("The numbers behind each scored Pythia gap, as for Part A in section 9 (no verdict)")
show_table(four_tab, {c: "{:.3f}" for c in four_tab.columns[3:8]})
ws_late = ws[(ws.variant == "white") & (ws.step != 0)]
ridge_spread = float((ridge_tab[[lab for lab, _ in RIDGES]].max(axis=1) - ridge_tab[[lab for lab, _ in RIDGES]].min(axis=1)).max())
display(Markdown(f"*Reading the three tables.* In the whole-set version the true pairs sit near a right angle on shuffled rows as well: their mean absolute cosine is "
                 f"{ws.mean_abs_null_true.min():.3f} to {ws.mean_abs_null_true.max():.3f} there, against {ws.mean_abs_true.min():.3f} to {ws.mean_abs_true.max():.3f} on the real rows. "
                 f"So that version cannot tell a tree from a parent that contains its child's words, which is why the scored version uses independent halves. "
                 f"Its whitened excess gap after training is {ws_late.excess.min():+.3f} to {ws_late.excess.max():+.3f}, with no range. "
                 f"Across the three ridge strengths the excess gap differs by at most {ridge_spread:.4f}. None of these tables has a verdict."))
planted_check(PLANT, "Four range marks for the excess gap, from 20 row permutations: the planted tree whitened, the planted tree with the plain inner product, "
              "the planted matrix with its rows shuffled, and Gaussian rows. The whitened planted tree is above zero.", name="planted_check_again")
plt.show()

# %% [markdown]
# *Reading it.* The first table says whether frequency or word count could explain the order of onsets. The second is prediction 3's control, read from step 0. The chart repeats the planted tests of section 8, so the controls sit in one place.
#
# ## 13. What I found
#
# **What this cell does:** scores each of my five predictions with the rules in the prediction file's dated entries. The appendix says when each was written. Each line is generated from the saved tables.

# %% tags=["analyse"]
verdicts = [("1", "Gemma: whitened excess gap above 0, plain not", f"whitened {ci(R['p1_rows'][0])}; plain {ci(R['p1_rows'][1])}", R["p1"]),
            ("2", "final Pythia models: the same", "; ".join(f"{s}: {R['p2_each'][s]}" for s in SIZES), R["p2"]),
            ("3", "step 0: whitened interval includes 0", "; ".join(f"{s}: {ci(R['step0_rows'][s])}" for s in SIZES), R["p3"]),
            ("4", "extension: gap opens gradually (sharpness below 0.5)", "; ".join(f"{s}: {R['p4_detail']['sharpness'][s]:.2f} ({R['p4_detail']['verdicts'][s]})" for s in SIZES), R["p4"]),
            ("5", "extension: high concepts separable first, also with equal words", "; ".join(f"{s}: {R['p5_each'][s]}" for s in SIZES), R["p5"])]
card = pd.DataFrame([(a, b, c, V(d)) for a, b, c, d in verdicts], columns=["#", "prediction (shortened)", "what I measured", "verdict"])
show_table(card)
print("verdicts:", " | ".join(f"P{a}: {V(d)}" for a, _, _, d in verdicts), "| pilot render:", PILOT)
display(Image(filename=str(ROOT / "figures/30/gap_over_steps.png"), width=900))
display(Markdown("*Reading it.* This is the extension chart again, beside the scorecard. Predictions 3 and 4 are read from its left end and its shape. Extension, not a replication."))

# %% tags=["analyse"]
display(Markdown(f"""
1. **Part A.** {V(R['p1']).capitalize()}. On {PA_NAME} the whitened excess gap is {ci(R['p1_rows'][0])} and the plain one {ci(R['p1_rows'][1])}. Section 9.
2. **Part B.** {V(R['p2']).capitalize()}. Section 10.
3. **Step 0.** {V(R['p3']).capitalize()}. The step-0 whitened excess gap is {', '.join(f"{ci(R['step0_rows'][s])} on {s}" for s in SIZES)}. Section 12.
4. **Part C, the opening of the gap (extension, not a replication).** {V(R['p4']).capitalize()}. Sharpness {', '.join(f"{R['p4_detail']['sharpness'][s]:.2f} on {s}" for s in SIZES)}. Section 11.
5. **Part C, the order of onsets (extension, not a replication).** {V(R['p5']).capitalize()}. Section 11 and the control table in section 12.
"""))
display(Image(filename=str(ROOT / "figures/30/onset_by_depth.png"), width=900))

# %% [markdown]
# ## 14. What this does not show
#
# - **That the model uses this layout.** I read the unembedding only. A right angle in the weights does not say a computation depends on it.
# - **That the tree causes the layout.** WordNet is one tree, chosen by people. A different tree would give different pairs.
# - **Anything about Gemma if the paper's model was not used.** The model line in the status table says which model ran. If it is not `google/gemma-2b`, Part A is a replication on a related model.
# - **Part C is an extension.** One training run per size, three sizes, and a grid with no checkpoint between step 512 and step 1,000. Dates are resolved to the grid, and step 1 has the same table as step 0.
# - **Pairs are not independent.** Pairs that share a concept share its vector, so a bootstrap over pairs is too narrow; the scored range comes from row permutations instead. Prediction 5's interval resamples concepts, which share words when nested, and may be too narrow by an amount I have not measured.
# - **Word frequency is a rough control.** WordNet lemma counts are sparse, so a frequency effect I cannot see may remain.
# - **Pythia concepts are crude.** Many have only 5 to 10 single-token words, and 5 is the smallest I allow.
#
# ## 15. What I would do next, and how to re-run
#
# **Cost and time.** 0 USD. The saved tables load in seconds. Deriving them from the unembeddings takes several hours on a CPU, and collecting the unembeddings is the shared Pythia pass plus one Gemma download. The full rebuild also needs the paper's word list `animals.json` in `data/pythia/30/`, which this repository does not hold because its source has no licence file; the README says where to get it.
#
# **Next.** Compare these onset dates with the dates in notebook 28, *Watching a skill switch on*, and read concept vectors from a middle layer at each checkpoint instead of from the unembedding.
#
# **Commands.**
#
# ```
# uv sync --extra concepts
# make nb N=30                                                  # run this notebook from the saved tables, no keys
# uv run --extra concepts python -m scripts.derive_30 --plumbing   # rebuild the pilot tables (minutes)
# uv run --extra concepts python -m scripts.derive_30              # rebuild the full tables from the unembeddings (hours)
# uv run pytest tests/test_analyse30.py                         # the estimator and the planted-tree test
# ```

# %% tags=["analyse"]
display(Markdown(f"""
## 16. What this means for AI safety

**What the result tells us.** On {PA_NAME} the whitened excess gap is {ci(R['p1_rows'][0])} and the plain one {ci(R['p1_rows'][1])}. {plain_note(*R['p1_rows'])} So related concepts sit nearer a right angle to their parents than shuffled ones do, more clearly after whitening, but the plain product shows part of it too, and my pre-registered rule for prediction 1 ({V(R['p1'])}) and prediction 2 ({V(R['p2'])}) asked for none. At step 0 there is no gap (prediction 3, {V(R['p3'])}). In Part C, an extension, the gap opens over training (prediction 4, {V(R['p4'])}). Concepts high in the tree separate earlier only by counting: with equal words per concept the order is gone (prediction 5, {V(R['p5'])}). I read only the unembedding, so this is about where words sit, not about what the model does.

**What it lets us do.** First, a probe-free check on whether a concept direction is where theory says. Second, a known tree to test tree-building methods on: my concept-formation project can compare a tree it recovers from features with the WordNet tree. I report no result from that project here.

**Open questions.**

1. Where does the linear picture come from? ([Park, Choe and Veitch 2023](https://arxiv.org/abs/2311.03658)). Next: test the same pairs on a middle layer.
2. Do autoencoder features respect the tree or break it? ([Chanin et al. 2024](https://arxiv.org/abs/2409.14507)). Next: compare their splits with these pairs.
3. Is the order of formation set by the data's statistics alone? ([Saxe et al. 2019](https://arxiv.org/abs/1810.10531)). Next: compare with notebook 27's null.
4. Is the structure stable across training and scale? ([Tigges et al. 2024](https://arxiv.org/abs/2407.10827)). Next: repeat on larger Pythia models.

**A small picture.** The map shows where this notebook sits among the main approaches to AI safety.
"""))
safety_map(0, 2, "notebook 30", NB,
           "Map of four safety approaches in a row: understand the model's internals, measure its behaviour, shape it in training, oversee and control it at run time. "
           "The first box is filled and labelled notebook 30. A curved arrow runs from it to the third box, shape it in training, labelled what this result helps most.", stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The result sits in the first box, because it is about what is inside the model. It helps most with the third, because Part C dates when the layout forms during training, which tells me when to look; that part is an extension, from one training run per size.
#
# ## Glossary
#
# Each term links to the box where I first explain it.
#
# - [Unembedding](#concept-unembedding): the last table of a language model, one row per token.
# - [Whitening](#concept-whitening): rescaling the axes so the rows have no preferred direction. The model's own ruler.
# - [Concept vector](#concept-concept-vector): one direction for a whole set of words.
# - [Parent and child concepts, right angles](#concept-parent-and-child): the paper's claim that the step from parent to child is at a right angle to the parent.
# - [Why near-right-angles is the default](#concept-why-near-zero-is-the-default): random directions, and a parent that contains its child's words, are near right angles anyway.
# - [Simplex](#concept-simplex): the corners of a line, triangle or tetrahedron.
# - [Replication and extension](#concept-replication-and-extension): repeating a paper against asking a new question.
# - **Excess gap:** the gap between shuffled-tree and true pairs, minus the same gap on shuffled rows. At a scored checkpoint the rows are shuffled 20 times and the mean is subtracted; on the curve over training they are shuffled once.
# - **AUROC:** the chance that a held-out member word scores above an other word. 0.5 is chance.
# - **Onset:** the first checkpoint at which AUROC minus 0.5 reaches half of its maximum.
#
# **Original paper:** Park, Choe, Jiang and Veitch 2024, [The Geometry of Categorical and Hierarchical Concepts in Large Language Models](https://arxiv.org/abs/2406.01506).

# %% [markdown]
# ## One-page visual summary
#
# **What this cell does:** draws a one-page summary card from the saved tables. The middle is the extension chart.

# %% tags=["analyse"]
summary_card(
    "Concepts in a tree",
    left=[("Question", "Does a model lay concepts out like their tree, and when does that appear?\nReplicates Park et al. 2024. Part C is an extension."),
          ("What I did", f"Unembeddings of the Part A model and 3 Pythia models.\n{N_CONC:,} concepts, {N_PAIRS:,} pairs.\nControls: shuffled tree and rows, plain product, step 0, equal words, a planted tree.")],
    right=[("What I found", "\n".join(f"P{a}: {V(d)}" for a, _, _, d in verdicts) + f"\nPlain gap above 0 in Part A: {'yes' if A.above0(R['p1_rows'][1]) else 'no'}"),
           ("What it does not show", "That the model uses the layout. That Part C, one run per size, holds elsewhere.")],
    image=ROOT / "figures/30/gap_over_steps.png", footer="AI Safety Replications, part 30. Original paper: arxiv.org/abs/2406.01506",
    nb=NB, name="visual_summary", stamp=STAMP,
    alt="One-page summary card. Left: the question and what I did. Middle: the extension chart of the whitened excess gap against training step for three sizes. "
        "Right: the verdict for each of five predictions, and what the result does not show.")
plt.show()

# %% [markdown]
# *How to read this card.* Left: the question and what I did. Middle: the extension chart. Right: a verdict per prediction and the main limit.
#
# ## Appendix: reproduce, and the history of the prediction file
#
# Nothing here is needed to read the notebook.
#
# **Cost.** 0 USD. Nothing in this notebook calls a paid service, so the budget guard has nothing to print.
#
# **History of the prediction file.** The prediction file was first committed on 4 Dec 2026 together with those of three other notebooks, so one commit holds four files. The text above its Deviations heading was amended once afterwards. Both commits came before the first table of the full pass was written. Later, after the run, I reworded one phrase in its second line (how my plan for the notebook is referred to); no prediction, rule, number, date or commit id changed. A trial run on pythia-70m (steps 0, 1,000 and 143,000) existed before the first commit. The scoring rules were added in a first dated entry under Deviations on 5 Dec 2026, before any collected table was read. A second entry, also on 5 Dec, came after I had scored pythia-70m at steps 0, 1,000 and 143,000 with those rules; it says so, and for those three steps nothing is blind. The rules for the other checkpoints, the other sizes and Gemma were fixed before any of their tables was read.
#
# **Where I differ from the paper.** (1) A ridge of 0.001 times the mean eigenvalue in the whitening. (2) The covariance uses the real vocabulary rows and divides by n minus 1. (3) Concept lists rebuilt from WordNet, at least 5 single-token words on Pythia and more than 50 on Gemma, with no merging of single-child chains and every kept parent used. (4) 50/50 word splits. (5) Vectors from independent random halves for the pair statistic, and the rows-shuffled control subtracted. (6) A gap is scored against a shuffled tree, with a range from 20 row permutations. The paper plots the cosines and does not give a gap with an interval.
#
# **What this cell does:** draws the data flow, so you can see which step made which file.

# %% tags=["analyse"]
flow = {"code": "studies/analyse30.py\nestimator, gaps,\nscoring rules", "tests": "tests/test_analyse30.py\nplanted-tree test", "script": "scripts/derive_30.py\nraw to small tables",
        "raw": "data/pythia/30\nunembeddings (not in git)", "tab": "data/30/derived\nsmall tables", "nb": "This notebook\nreads, scores, draws", "figs": "figures/30\nand alt.json"}
concept_map(
    nodes={flow["raw"]: (14, 44), flow["script"]: (40, 44), flow["tab"]: (66, 44), flow["nb"]: (88, 30), flow["code"]: (40, 18), flow["tests"]: (14, 14), flow["figs"]: (88, 8)},
    edges=[(flow["raw"], flow["script"], "read by"), (flow["script"], flow["tab"], "writes"), (flow["tab"], flow["nb"], "saved tables"), (flow["code"], flow["script"], "used by"),
           (flow["code"], flow["tests"], "checked by"), (flow["nb"], flow["figs"], "")],
    highlight=[flow["nb"]], title="Where each file in data/30 comes from", nb=NB, name="data_flow", stamp=STAMP, box_w=21,
    alt="Data flow diagram. The unembeddings, which are not in git, are read by the derive script, which writes the small saved tables. The notebook reads those "
        "and writes the figures. The analysis code is used by the script and checked by a test.")
plt.show()
display(Markdown("*Reading it.* Everything to the right of the saved tables runs in seconds with no keys. The derive script is the only slow step."))
