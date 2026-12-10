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
# # Sudden jumps that aren't real
#
# **When a model seems to gain an ability suddenly, did the model jump, or did my ruler?**
#
# Part 33 of *AI Safety Replications*, in the series *How concepts form*. This follows [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004) (Schaeffer, Miranda and Koyejo, 2023), which answers the claim in [Emergent Abilities of Large Language Models](https://arxiv.org/abs/2206.07682) (Wei et al., 2022). The paper's own models and tasks are different from mine and I do not repeat them. I replicate its argument on the public Pythia models ([Biderman et al., 2023](https://arxiv.org/abs/2304.01373)), along the paper's own axis, model size. The part that looks across training checkpoints, and the trap check on my notebook *Watching a skill switch on* (notebook 28), are an **extension, not a replication**, and every chart and sentence about them says so.

# %% tags=["status"]
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from common.plots import ACCENT, INK, SERIES, safety_map, show_transcript, use_style
from studies import analyse33 as A
from studies.figs33 import *  # drawing helpers: they only read the saved tables

use_style()
NB = "33"
INFO = A.run_info()                      # the flag is written by scripts/derive_33.py only; a missing file counts as a pilot
PILOT = INFO["pilot"]
STAMP = "PILOT, NOT A FINDING" if PILOT else None
ITEMS = {k: v for k, v in np.load(A.RAW / "items.npz").items()}
if PILOT:
    TABLES = A.derive_root(A.PLUMBING, ITEMS)          # the same function that makes the derived tables, run in memory
    CURVES28 = A.load_p4_curves(A.PLUMBING_28)
else:
    TABLES = A.load_derived()
    CURVES28 = {k: v for k, v in json.loads((A.DERIVED / "p4_curves.json").read_text()).items()}
    if not A.size_axis(TABLES):
        raise RuntimeError("the run is flagged as full but data/33/derived has no model at step 143000")
AXIS = A.size_axis(TABLES)
MODELS = A.final_tables(TABLES)
RES = A.run_all(TABLES, CURVES28)
FRAME, CFRAME = A.measure_frame(TABLES), A.checkpoint_frame(TABLES)
DTYPE_NAME = {"float32": "float32", "float16": "float16", "bfloat16": "bfloat16"}


def real_only() -> bool:
    """Cells that state a result use this: they print nothing but a note unless the run is the full one."""
    if PILOT:
        display(Markdown("*This render uses the plumbing tables, so this cell states no result.*"))
    return not PILOT


def reading(text: str) -> None:
    display(Markdown("*Reading it.* " + text + (" These numbers come from the plumbing tables and are not a finding." if PILOT else "")))


dtypes = ", ".join(f"{s}: {', '.join(DTYPE_NAME.get(d, d) for d in INFO.get('dtype_by_folder', {}).get(n, ['float32']))}" for s, n in AXIS.items())
status = ("Pilot run on the plumbing tables: pythia-70m, 100 items per length. Nothing here is a finding." if PILOT else
          f"Complete. Version 2, {INFO['date']}. The tables were collected on {INFO['machine']}.")
display(Markdown(f"""
| | |
|---|---|
| **Status** | {status} |
| **Models on the size axis** | {', '.join(f'`pythia-{s}`' for s in AXIS) or 'none'} (the standard models, final checkpoint, step 143,000) |
| **Number type of each** | {dtypes} |
| **Extension (checkpoint axis)** | `pythia-70m`, `160m` and `410m` at the shared 28-checkpoint grid |
| **Cost** | 0 USD. Nothing here calls a paid service. |
| **Commit** | {INFO.get('commit', '')} |
"""))

# %% [markdown]
# ## 1. The short version
#
# 1. **What I am measuring.** A model answers a task. I score the same answers two ways: by *exact match* (the answer counts only if every token is right) and by *per-token log-probability* (how much probability the model gave the right tokens, on average). The first is a yes-or-no threshold. The second is a smooth number.
# 2. **What I do.** Six Pythia models, from 70 million to 2.8 billion parameters, copy a random string of 1, 2, 4, 8 or 16 tokens (2,000 items each). I save the right-or-wrong bit and the log-probability of every answer position once, then compute every measure from that table with no further model calls.
# 3. **How to read the verdicts.** Each of my four predictions was written down, with its scoring rule, before any collected table was read. The scorecard in section 12 gives the verdict (held, did not hold, split or could not be tested) and the numbers behind it. Nothing in it is typed by hand.
#
# 4. **What I found.** Prediction 1 did not hold. Across model size, the sharpness of the exact-match curve rose with answer length (D = +0.21, 95% interval +0.16 to +0.26), and so did the sharpness of the per-token log-probability curve (D = +0.37, +0.30 to +0.45). In these six models the mean log-probability is not smoother, but most of its jump comes from a few answers in the two smallest models that get a far lower log-probability than the rest (section 9). Prediction 2 did not hold: 22 of 24 cells are within 0.05 of p to the power L, and the two outside are pythia-70m at L = 2 and L = 4 (+0.059 and +0.061). Prediction 3 could not be tested: no cell has an exact match above 0 and below 0.01. Prediction 4, the extension, held for both models.

**What this does not show:** that no ability is ever sudden. It shows how much the ruler can change the picture, on small open models and one family of tasks.
#
# **Map of this notebook.** Sections 2 to 6 explain the idea, the data and the predictions. Sections 7 and 8 show one answer scored four ways and check the pipeline on a known answer. Sections 9 to 11 are the results and the controls. Sections 12 to 15 give the scorecard, what I found, what it does not show, and what it means for AI safety.

# %% [markdown]
# ## 2. The idea in one picture
#
# Here is a *language model*: it reads text and scores which *token* (a piece of a word, each with a number) comes next. A *checkpoint* is a saved copy of a model at one step of its training. The picture below shows the paper's argument. One set of outputs can be scored two ways. A threshold turns many small improvements into one late jump. A smooth score does not. In these six models the per-token score turned out no smoother than exact match (section 9).

# %% tags=["analyse"]
concept_map_fig(NB, STAMP)
plt.show()

# %% tags=["analyse"]
reading("Read left to right. The two middle boxes are two rulers for the same outputs. The paper's claim, which I test, is that the sudden shape comes from the ruler on the lower path and from the size of the test set, and not only from the model.")

# %% [markdown]
# ## 3. Why I care
#
# Many safety arguments say "the model can now do X", or "X appears suddenly at some scale". If that depends on the measure, then a date, a threshold or a warning based on it depends on the measure too. This is the house rule I want for any event in training: define it on a continuous measure, state the threshold, and show how the answer moves when the threshold moves.
#
# This connects to my own research on how concepts form during training, the *concept-formation project*, and to the *concept atlas*. Change-point dating and models of events in time both start from "an event happened here". This notebook is the trap check for any "a concept is born at step N" claim, including the one in *Watching a skill switch on* (notebook 28), which I test as an extension below.
#
# <a id="concept-emergent-ability"></a>
#
# #### Concept: emergent ability
#
# > **What it is:** an ability that seems absent in small models and present in large ones, with a sharp change in between, so it could not have been predicted by extending the small models' trend.
# > **How I use it:** as the claim under test. I do not ask whether big models can do more. I ask whether the *sharpness* of the change is a property of the model or of how I score it.
# > **Why it matters:** if abilities can switch on without warning, small-scale testing cannot clear a model.
#
# <a id="concept-measure"></a>
#
# #### Concept: measure (metric)
#
# > **What it is:** the rule that turns a model's outputs into one number per item and then one number per model.
# > **How I use it:** I use three on the same outputs: exact match, per-token accuracy and per-token log-probability.
# > **Why it matters:** two measures can rank the same models the same way and still draw very different curves.
#
# <a id="concept-exact-match"></a>
#
# #### Concept: exact match, and teacher-forced scoring
#
# > **What it is:** an answer of L tokens scores 1 only if all L are right, otherwise 0. I score it *teacher-forced*: at each answer position the model sees the true earlier answer tokens and I record its top guess. So "wrong positions" counts positions where the top guess differs. It is not the edit distance of a free-running answer.
# > **How I use it:** exact match is the threshold measure. If each token is right with probability p, independently, exact match is p to the power L.
# > **Why it matters:** raising a number to a power turns a gentle rise into a late, steep one. The longer the answer, the stronger the effect.

# %% tags=["analyse"]
workflow_fig(NB, STAMP)
plt.show()

# %% tags=["analyse"]
reading("The numbered boxes run in order. Box 4 is the point of the design: once the right-or-wrong bits are saved, a new measure costs a calculation and not a model run.")

# %% [markdown]
# <a id="concept-continuous-vs-thresholded"></a>
#
# #### Concept: continuous and thresholded measures
#
# > **What it is:** a continuous measure changes a little when the output changes a little (log-probability). A thresholded measure changes only when the output crosses a line (exact match, or a yes-or-no "has the skill").
# > **How I use it:** the same outputs under both, and in the extension the same loss curve from *Watching a skill switch on* (notebook 28) turned into a yes-or-no.
# > **Why it matters:** a threshold can make a smooth process look like an event.
#
# <a id="concept-resolution"></a>
#
# #### Concept: resolution of a test set
#
# > **What it is:** with n items the smallest non-zero score is 1 in n, and the score has a sampling error of about the square root of p(1-p)/n.
# > **How I use it:** I read the first 50 items and all 2,000 and compare. At 2,000 items the error is about plus or minus 2 points; at 200 it is about 7.
# > **Why it matters:** a small test set can read exactly zero for an ability that is already there.
#
# <a id="concept-log-and-linear-axes"></a>
#
# #### Concept: log and linear axes
#
# > **What it is:** on a log axis equal distances are equal ratios (1 to 10 is as long as 10 to 100). On a linear axis equal distances are equal differences.
# > **How I use it:** training steps run from 0 to 143,000, so I draw them on a log axis and, as a control, on a linear one.
# > **Why it matters:** the same curve can look sudden on one axis and gradual on the other.
#
# <a id="concept-sharpness"></a>
#
# #### Concept: sharpness
#
# > **What it is:** the largest single step between neighbouring points of a curve, as a share of the curve's total variation (the sum of all the absolute steps). A curve that jumps once has sharpness 1. Four points rising evenly (0, 1, 2, 3) have sharpness 1/3.
# > **How I use it:** I fixed this rule before the run, and I compare sharpness only between measures on the same grid, because the spacing of the grid changes the number. A curve with no change at all has no sharpness.
# > **Why it matters:** it turns "looks sudden" into a number that I can put an interval on.

# %% [markdown]
# ## 4. The paper I am replicating
#
# Schaeffer et al. argue that apparent emergent abilities come from the measure the researcher chooses, and not from a change in how the model behaves. A measure that is nonlinear or discontinuous (such as exact match) makes a smooth improvement in per-token skill look sudden. Their remedy is to score the same outputs with a continuous measure and to use larger test sets.
#
# **What is a replication here, and what is not.** The replication is the argument on one family of public models along model size, which is the paper's own axis. The part across training checkpoints, and the trap check on the loss curve in my notebook *Watching a skill switch on* (notebook 28), are an **extension, not a replication**: the paper does not do them, and I label them that way everywhere they appear.
#
# ## 5. Question, predictions, controls
#
# **Question.** On the same outputs, does the apparent sharpness of a jump depend on the measure and on how many items I read?
#
# **Predictions.** Each was written before any collected table was read, and its scoring rule is in the prediction file, `prereg/2026-12-04-replication-33.md`. Every change since is a dated entry under Deviations in that file, written before the data it affects.
#
# 1. Exact-match sharpness rises with the answer length L, while per-token log-probability sharpness does not. Judged on the size axis, with a bootstrap interval over items.
# 2. p to the power L, where p is the per-token accuracy, predicts the measured exact match within 0.05 in every cell.
# 3. At 50 items, small non-zero accuracies read as exactly zero.
# 4. (Extension, not a replication.) In the table of *Watching a skill switch on* (notebook 28), the drop in repeated-half loss stays sharp on a log axis, and looks sharper still once turned into a yes-or-no.
#
# **Controls.** `step0` (random weights), shuffled targets (every item is also scored against another item's answer), the simulation (smooth by construction, with a known answer) and log against linear axes. Each one is printed in section 11 and goes into the scorecard.
#
# ## 6. Data
#
# **Task 1 (T1), copying.** Two demonstrations "Input: S, Output: S" with fresh random strings, then "Input: S, Output:" and the model must write S. S is L random token numbers, with L in 1, 2, 4, 8 and 16 and 2,000 items for each. Random tokens mean nothing, so only copying helps.
#
# **Task 2 (T2), capitals.** 200 countries and territories, five worked examples in the prompt, an answer of one or more tokens. **Task 3 (T3)** is the same facts as a four-option question, where the answer is one letter. T2 and T3 are shown, with no verdict.
#
# **What this cell shows:** one item of each, as the model sees it (T1 as token numbers, T2 and T3 as text).

# %% tags=["analyse"]
meta = json.loads((A.RAW / "items.json").read_text())
t1_ids = ITEMS["t1_prompt_4"][0].tolist()
display(Markdown(show_transcript([
    ("T1 prompt, L = 4 (token numbers)", str(t1_ids)),
    ("T1 target the model must write", str(ITEMS["t1_answer_4"][0].tolist())),
    ("T2 prompt, last lines (text)", "\n".join(meta["t2"][0]["prompt"].splitlines()[-4:])),
    ("T2 answer", meta["t2"][0]["answer"]),
    ("T3 prompt, last lines (text)", "\n".join(meta["t3"][0]["prompt"].splitlines()[-6:])),
    ("T3 answer", "ABCD"[meta["t3"][0]["correct"]]),
])))

# %% [markdown]
# ## 7. One answer, scored four ways
#
# I take one answer of the largest model I have and score it four ways. The model, the answer and the token numbers are the same in each. Only the ruler changes.

# %% tags=["analyse"]
big = list(MODELS)[-1]
tb = MODELS[big]
L_EX = 8
ok_ex = A.token_ok(tb, L_EX)
n_right = ok_ex.sum(1)
i_ex = int(next((i for i in range(len(n_right)) if 0 < n_right[i] < L_EX), 0))      # first item with some, not all, positions right
ex = {"L": L_EX, "k_right": int(n_right[i_ex]), "mean_logp": float(A.item_logp(tb, L_EX)[i_ex]), "model": f"pythia-{big}",
      "ids": ITEMS[f"t1_answer_{L_EX}"][i_ex].tolist(), "ok": ok_ex[i_ex].tolist()}
four_ways_fig(ex, NB, STAMP)
plt.show()

# %% tags=["analyse"]
reading(f"One answer of {ex['L']} tokens from `pythia-{big}`. The four boxes are four ways to turn it into a number, and they disagree about how good it is. Exact match keeps one fact: whether all {ex['L']} positions are right.")

# %% tags=["analyse"]
annotated_fig(ex, NB, STAMP)
plt.show()

# %% tags=["analyse"]
reading("The same answer position by position. Green boxes are positions where the top guess equals the target token, orange where it does not. I show the target token numbers because random tokens have no readable text. Item, model and length are chosen by a fixed rule: the first item of the largest model with some but not all positions right.")

# %% [markdown]
# ## 8. Does the pipeline work?
#
# A known-answer test first. I make 20 simulated models whose tokens are each right with probability p, independently, with p rising in even steps from 0.5 to 0.99. Then exact match must equal p to the power L, within sampling error, and the sharpness rule must rank L = 16 above L = 1. If the pipeline cannot find this, nothing else in the notebook means anything. The same checks are in `tests/test_analyse33.py`.

# %% tags=["analyse"]
ps = np.linspace(0.5, 0.99, 20)
sim = {L: A.simulate(ps, L) for L in A.LS}
z = {L: float(np.max(np.abs(sim[L] - ps ** L) / np.sqrt(np.maximum(ps ** L * (1 - ps ** L), 1e-12) / 2000))) for L in A.LS}
sharp_sim = {L: A.sharpness(sim[L]) for L in A.LS}
SIM_OK = all(v <= 3.0 for v in z.values()) and sharp_sim[16] > sharp_sim[1]
print("largest gap between simulated exact match and p^L, in standard errors:", {L: round(v, 2) for L, v in z.items()})
print("sharpness of the simulated curve at each L:", {L: round(v, 3) for L, v in sharp_sim.items()})
print("known-answer check:", "passed" if SIM_OK else "FAILED")
assert SIM_OK, "the simulation must match p^L and sharpen with L"
smooth_vs_power_fig(ps, sim, NB, STAMP)
plt.show()

# %% tags=["analyse"]
reading(f"Left, every simulated model improves by the same amount per step. Right, exact match for the same models. With p smooth by construction, exact match at L = 16 is still close to flat until the last models, then climbs. The sharpness of the L = 1 curve is {sharp_sim[1]:.2f} and of the L = 16 curve {sharp_sim[16]:.2f}. This is demonstration 3: a jump made to order from a smooth cause.")

# %% [markdown]
# ## 9. Results
#
# **Demonstration 1: one set of outputs, two rulers.** At L = 16, the same outputs scored by per-token log-probability and by exact match, each rescaled to run from 0 (lowest model) to 1 (highest) so that only the shape is compared.

# %% tags=["analyse"]
names = [s for s in AXIS]
em16 = [float(FRAME[(FRAME["size"] == s) & (FRAME.L == 16)]["em"].iloc[0]) for s in names]
lp16 = [float(FRAME[(FRAME["size"] == s) & (FRAME.L == 16)]["logp"].iloc[0]) for s in names]
two_rulers_fig(names, em16, lp16, NB, STAMP)
plt.show()

# %% tags=["analyse"]
i_mid = names.index("410m") if "410m" in names else 0
lo, hi = np.array(lp16), np.array(em16)
sc = lambda v: (v - v.min()) / (v.max() - v.min())
reading(f"Both lines use the same answers. If the model really jumped, both would jump. At {names[i_mid]} the log-probability line is {sc(lo)[i_mid]:.2f} of the way up and the exact-match line {sc(hi)[i_mid]:.2f}; at {names[1]} they are {sc(lo)[1]:.2f} and {sc(hi)[1]:.2f}. The size axis is logarithmic.")

# %% tags=["analyse"]
size_curves_fig(FRAME, NB, STAMP)
plt.show()

# %% tags=["analyse"]
display(pd.concat({"exact match": FRAME.pivot(index="size", columns="L", values="em"), "per-token accuracy p": FRAME.pivot(index="size", columns="L", values="p")}, axis=1).loc[list(AXIS)].round(3))
em_t = FRAME.pivot(index="size", columns="L", values="em")
lower_1p4 = [L for L in A.LS if "1.4b" in AXIS and "1b" in AXIS and em_t.loc["1.4b", L] < em_t.loc["1b", L]]
reading(f"One line per answer length, exact match on 2,000 items; the table gives the numbers, with the per-token accuracy p beside them. At L = 1 exact match is p. L = 16 sits below L = 1 at every size ({em_t.loc[list(AXIS)[0], 16].round(3):.3f} against {em_t.loc[list(AXIS)[0], 1].round(3):.3f} at {list(AXIS)[0]}, {em_t.loc[list(AXIS)[-1], 16].round(3):.3f} against {em_t.loc[list(AXIS)[-1], 1].round(3):.3f} at {list(AXIS)[-1]}). pythia-1.4b scores below pythia-1b at L = {', '.join(map(str, lower_1p4))}, so the size axis is not monotone.")

# %% [markdown]
# **Demonstration 2: p to the power L.** If tokens were right independently, the per-token accuracy p would predict exact match exactly. Tokens in one answer are not independent, so the prediction can miss, and the size of the miss is informative.

# %% tags=["analyse"]
predicted_fig(RES["p2"], NB, STAMP)
plt.show()

# %% tags=["analyse"]
out = [c for c in RES["p2"].get("cells", []) if abs(c["miss"]) > 0.05 + 1e-12]
reading("Each point is one model at one L (L = 1 is left out: there the two numbers are the same by definition). A point on the line means p to the power L predicted the measured value. The shaded band is the 0.05 allowed by prediction 2. Outside it: " + ("; ".join(f"pythia-{c['size']} at L = {c['L']} (p to the power L {c['pred']:.3f}, measured {c['em']:.3f}, miss {c['miss']:+.3f})" for c in out) or "no cell") + ". The per-token accuracy p is not the same at every L (table in section 9), so tokens in one answer are not equally likely to be right.")

# %% [markdown]
# **Demonstration 3: resolution.** The same curve read from the first 50 items and from all 2,000. The shaded band is where 95% of random 50-item subsets fall.

# %% tags=["analyse"]
res_rows = []
for s in AXIS:
    for L in (8, 16):
        e = A.exact_items(MODELS[s], L)
        lo, hi = A.subset_em_interval(e)
        res_rows.append({"size": s, "L": L, "em2000": float(e.mean()), "em50": float(e[:50].mean()), "lo50": lo, "hi50": hi})
resolution_fig(res_rows, NB, STAMP)
plt.show()

# %% tags=["analyse"]
pos = [r for r in res_rows if r["em2000"] > 0]
reading(f"The smallest exact match on 2,000 items in these cells is {min(r['em2000'] for r in res_rows):.3f} ({[r for r in res_rows if r['em2000'] == min(x['em2000'] for x in res_rows)][0]['size']}, L = {[r for r in res_rows if r['em2000'] == min(x['em2000'] for x in res_rows)][0]['L']}), and the first 50 items read 0 in {sum(r['em50'] == 0 for r in pos)} of the {len(pos)} cells with a score above 0. The first 50 items differ from the 2,000-item value by up to {max(abs(r['em50'] - r['em2000']) for r in res_rows):.3f}, and the shaded band shows that 50 items wander by that much without bad luck.")
small = pd.DataFrame(RES["p3"]["cells"], columns=["model", "L", "em", "first50_zero", "random50_zero"])
display(small.round(4).rename(columns={"em": "exact match, 2,000 items", "first50_zero": "first 50 items read 0",
                                       "random50_zero": "share of 1,000 random 50-item subsets that read 0 (no verdict)"}))
ck = A.p3_checkpoints(TABLES)
display(Markdown(f"Prediction 3's small cells (exact match above 0 and below 0.01) on the size axis: {len(small)}. On the checkpoint axis "
                 f"(extension, no verdict) there are {len(ck)} such cells; the first 50 items read 0 in {sum(c['first50_zero'] for c in ck)} of them."))

# %% [markdown]
# **Task 3: accuracy against Brier score.** The four-option version of the capitals task. *Accuracy* is the share of items where the top letter is right. The *Brier score* is the mean squared gap between the probabilities the model gave the four options and the right answer (0 is perfect; a uniform guess scores 0.75). Accuracy is a threshold, Brier is continuous. This is shown with no verdict.

# %% tags=["analyse"]
t3_rows = []
for s, t in MODELS.items():
    r3 = A.t3_summary(t, ITEMS["t2_shuffle"])
    t3_rows.append({"size": s, **r3})
t3_fig(t3_rows, NB, STAMP)
plt.show()

# %% tags=["analyse"]
t2_rows = [{"model": s, **{k: round(v, 3) for k, v in A.t2_summary(t).items()}} for s, t in MODELS.items()]
display(pd.DataFrame(t3_rows).round(3).rename(columns={"size": "model", "acc": "T3 accuracy", "brier": "T3 Brier", "p_right": "T3 probability on right option", "acc_shuffled": "T3 accuracy, shuffled targets"}))
display(pd.DataFrame(t2_rows).rename(columns={"em": "T2 exact match", "p": "T2 per-token accuracy", "logp": "T2 mean log-probability", "shuf": "T2 shuffled-target log-probability"}))
t2d, t3d = pd.DataFrame(t2_rows).set_index("model"), pd.DataFrame(t3_rows).set_index("size")
reading(f"Two tables of the numbers behind the chart, with the capitals task as free text (T2) beside it. T3 accuracy runs from {t3d.acc.min():.3f} to {t3d.acc.max():.3f} against a chance of 0.25, so the four-option question carries no curve for these models. T2 exact match runs from {t2d['em'].iloc[0]:.3f} at {t2d.index[0]} to {t2d['em'].iloc[-1]:.3f} at {t2d.index[-1]}, and its log-probability from {t2d['logp'].iloc[0]:.2f} to {t2d['logp'].iloc[-1]:.2f}.")

# %% [markdown]
# **The sharpness numbers.** Sharpness of the size-axis curve at each L, for the two measures, and the difference D between L = 16 and L = 1 with its 95% interval from 1,000 bootstrap resamples of the items.

# %% tags=["analyse"]
BYL = A.sharpness_by_L(MODELS)
sharpness_fig(BYL, RES["p1"], NB, STAMP)
plt.show()

# %% tags=["analyse"]
reading(f"Left, the two measures' sharpness at each L: exact match {BYL['exact match'][1]:.2f} at L = 1 and {BYL['exact match'][16]:.2f} at L = 16; per-token log-probability {BYL['per-token log-probability'][1]:.2f} and {BYL['per-token log-probability'][16]:.2f}. Right, the difference D between L = 16 and L = 1, with an interval. Prediction 1 holds if the exact-match interval is wholly above 0 and the log-probability interval is not.")
low = {s: A.item_logp(MODELS[s], 16) < -20 for s in AXIS}
low_share = {s: (float(low[s].mean()), float(A.item_logp(MODELS[s], 16)[low[s]].sum() / A.item_logp(MODELS[s], 16).sum())) for s in AXIS}
heavy = [s for s in AXIS if low_share[s][1] > 0.5]
med = {L: A.sharpness([float(np.median(A.item_logp(MODELS[s], L))) for s in AXIS]) for L in (1, 16)}
no14 = [s for s in AXIS if s != "1.4b"]
em_no14 = {L: A.sharpness([float(A.exact_items(MODELS[s], L).mean()) for s in no14]) for L in (1, 16)}
if heavy:
    reading("Why the log-probability curve is so sharp. A few answers get a far lower log-probability than the rest: at L = 16, "
            + "; ".join(f"in pythia-{s} {100 * low_share[s][0]:.0f}% of items have a mean below -20 and make up {100 * low_share[s][1]:.0f}% of the mean" for s in heavy)
            + (". No item of the other models is below -20" if all(low_share[s][0] == 0 for s in AXIS if s not in heavy) else
               f". In the other models at most {max(100 * low_share[s][0] for s in AXIS if s not in heavy):.1f}% of items are below -20")
            + f". So most of the step in the mean between "
            + f"{heavy[-1]} and the next model is these few answers going away, not a change in the typical answer. With the median item in place of the mean "
            + f"(no verdict), log-probability sharpness is {med[1]:.2f} at L = 1 and {med[16]:.2f} at L = 16."
            + (f" Exact match depends on one model too: without pythia-1.4b, whose short answers score below pythia-1b's, exact-match sharpness is "
               f"{em_no14[1]:.2f} at L = 1 and {em_no14[16]:.2f} at L = 16 (no verdict)." if "1.4b" in AXIS and len(no14) >= 4 else ""))

# %% [markdown]
# ## 10. Extension: across training checkpoints (not a replication)
#
# The paper looks across model size. Here I also look across training, for the three smallest models on the shared 28-checkpoint grid. It uses the same measures and has no verdict. The second picture is the trap check on my notebook *Watching a skill switch on* (notebook 28): its repeated-half loss redrawn as a yes-or-no "has induction", on a log axis and on a linear one.

# %% tags=["analyse"]
checkpoint_fig(CFRAME, NB, STAMP)
plt.show()

# %% tags=["analyse"]
reading("Extension, not a replication. Each panel is one model across training, one line per answer length. The step axis is logarithmic after step 0, so the early steps are not squeezed together.")

# %% tags=["analyse"]
trap_fig(CURVES28, NB, STAMP)
plt.show()

# %% tags=["analyse"]
p4 = RES["p4"]
parts = []
for s, v in p4["sizes"].items():
    parts.append(f"{s}: " + (f"{v['share']:.2f} of the total fall lies across the best pair of checkpoints within a factor of 4, the loss curve's sharpness is {v['sharp_loss']:.2f} and the thresholded curve's {v['sharp_thr']:.2f}" if v.get("share") is not None else v["verdict"]))
def switches(steps, loss):
    on = A.has_induction(np.asarray(loss, float))
    return [int(steps[i + 1]) for i in range(len(on) - 1) if on[i] != on[i + 1]]


sw = {s: switches(*CURVES28[s]) for s in p4["sizes"] if s in CURVES28}
twice = {s: v for s, v in sw.items() if len(v) > 1}
tail = (" The loss of " + " and ".join(f"pythia-{s}" for s in twice) + " rises again above the midpoint late in training, so the yes-or-no curve switches on and then off again (at steps "
        + " and ".join(f"{x:,}" for x in sorted({x for v in twice.values() for x in v})) + "): two jumps, so its sharpness is 0.50 and not 1. The late rise does not change the share, because the "
        "total fall runs from a checkpoint to any later one. With two crossings the second part is not true by construction; here it holds on its own numbers."
        if twice else " The thresholded curve is at least as sharp whenever the loss crosses the midpoint once, so prediction 4 rests on the first part.")
reading("Extension, not a replication. Blue is the loss on the repeated half, orange dashed is the same curve with a threshold at the midpoint between its highest and lowest value. Top row first, then the next model. " + "; ".join(parts) + "." + tail)

# %% [markdown]
# ## 11. Controls
#
# Every control is printed here and goes into the scorecard, including any that fail.

# %% tags=["analyse"]
step0_rows = [{"size": s, "L": L, "p": m["p"]} for s in A.SMALL if 0 in TABLES.get(s, {}) for L, m in A.measures(TABLES[s][0]).items()]
shuf_rows = [{"size": s, "L": L, "gap": m["logp"] - m["shuf"]} for s in AXIS for L, m in A.measures(MODELS[s]).items()]
step0_frame = pd.DataFrame(step0_rows)
CONTROLS = []
if len(step0_frame):
    CONTROLS.append(("step0: per-token accuracy at random weights", "shown, no verdict", f"largest {step0_frame.p.max():.3f} over {len(step0_frame)} cells"))
else:
    CONTROLS.append(("step0: per-token accuracy at random weights", A.NO_TEST, "no step 0 table"))
gaps = [r["gap"] for r in shuf_rows]
CONTROLS.append(("shuffled targets: true minus shuffled log-probability", "shown, no verdict", f"smallest gap {min(gaps):+.2f}, {sum(g > 0 for g in gaps)} of {len(gaps)} cells above 0" if gaps else "no cells"))
CONTROLS.append(("simulation: exact match equals p^L, sharpness rises with L", "passed" if SIM_OK else "failed", f"largest gap {max(z.values()):.2f} standard errors; sharpness {sharp_sim[1]:.2f} at L = 1, {sharp_sim[16]:.2f} at L = 16"))
CONTROLS.append(("log against linear axis", "shown, no verdict", "the checkpoint curves and the trap check are drawn on both"))
display(pd.DataFrame(CONTROLS, columns=["control", "result", "numbers"]))
controls_fig(step0_rows, shuf_rows, NB, STAMP)
plt.show()

# %% tags=["analyse"]
reading("Left, at step 0 the weights are random, so per-token accuracy should be near zero if the tasks are not solved by the architecture alone. Right, a model that has learned anything prefers the true target to another item's target, so the gap should be above 0. The simulation control is in section 8 and the two axes are in section 10.")

# %% [markdown]
# ## 12. Scorecard
#
# The verdicts below are computed in `studies/analyse33.py` by the rules in entry 1 of the prediction file. A prediction can hold, not hold, split (prediction 4 only: one of its two sizes), or could not be tested, for example when fewer than four models are on the size axis.

# %% tags=["analyse"]
score = A.scorecard(RES)
display(pd.concat([score.assign(kind="prediction"), pd.DataFrame(CONTROLS, columns=["prediction", "verdict", "numbers"]).assign(kind="control")], ignore_index=True)[["kind", "prediction", "verdict", "numbers"]])
scorecard_fig([("1. Exact-match sharpness rises with L; log-probability's does not", RES["p1"]["verdict"], score.numbers[0][:110]),
               ("2. p to the power L is within 0.05 of exact match", RES["p2"]["verdict"], score.numbers[1][:110]),
               ("3. At 50 items, small non-zero scores read as 0", RES["p3"]["verdict"], score.numbers[2][:110]),
               ("4. The repeated-half loss drop stays sharp, sharper thresholded (extension)", RES["p4"]["verdict"], score.numbers[3][:110])], NB, STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Four rows, one per prediction. The coloured box and the word agree: green held, orange did not hold, yellow split, grey could not be tested. The numbers are the ones in the table above, shortened to fit.
#
# ## 13. What I found

# %% tags=["analyse"]
if real_only():
    r1, r2, r3, r4 = RES["p1"], RES["p2"], RES["p3"], RES["p4"]
    lines = [f"1. **Sharpness rises with L for exact match, not for log-probability: {r1['verdict']}.** " + (r1.get("why") or f"D = {r1['D']['em']:+.2f} for exact match (95% interval {r1['ci']['em'][0]:+.2f} to {r1['ci']['em'][1]:+.2f}) and {r1['D']['lp']:+.2f} for log-probability ({r1['ci']['lp'][0]:+.2f} to {r1['ci']['lp'][1]:+.2f})."),
             f"2. **p to the power L predicts exact match within 0.05: {r2['verdict']}.** " + (r2.get("why") or f"{r2['inside']} of {r2['n_cells']} cells are inside; the largest miss is {r2['largest_miss']:+.3f}, in {r2['largest_cell'][0]} at L = {r2['largest_cell'][1]}."),
             f"3. **At 50 items small non-zero accuracies read as zero: {r3['verdict']}.** " + (r3.get("why") or f"The first 50 items read 0 in {r3['zero']} of {r3['n_cells']} small cells."),
             f"4. **Extension, not a replication. The repeated-half loss drop stays sharp and looks sharper thresholded: {r4['verdict']}.** " + "; ".join(f"{s}: {v['verdict']}" for s, v in r4["sizes"].items()) + "."]
    display(Markdown("\n\n".join(lines)))
    axis_missing = [s for s in A.SIZES if s not in AXIS]
    if axis_missing:
        display(Markdown("Models left out of the size axis because they have no usable table: " + ", ".join(axis_missing) + "."))
    cmp_file = A.DERIVED / "compare_1b.json"
    if cmp_file.exists():
        cmp = json.loads(cmp_file.read_text())
        display(Markdown(f"**What the number type changes, pythia-1b.** `{cmp['float16']}` is float16 and `{cmp['other']}` is the re-collection. Share of answer positions where the top guess differs, and mean absolute difference in per-position log-probability:"))
        display(pd.DataFrame({k: v for k, v in cmp.items() if k.startswith("L")}).T.round(4))
    cmp_file = A.DERIVED / "compare_1b_bf16.json"
    if cmp_file.exists():
        cmp = json.loads(cmp_file.read_text())
        display(Markdown("**What bfloat16 changes, pythia-1b** (2.8b runs in bfloat16). `1b-bf16` against `1b-f32`, the same two numbers:"))
        display(pd.DataFrame({k: v for k, v in cmp.items() if k.startswith("L")}).T.round(4))

# %% [markdown]
# ## 14. What this does not show, and what I would do next
#
# - **That no ability is ever sudden.** Some abilities may stay sharp under every continuous measure I could draw. I tested copying and capitals on one model family.
# - **That a smooth curve means a smooth mechanism.** A continuous measure can hide a sharp change inside the model that a threshold happens to show.
# - **That the per-token model is exact.** Tokens in one answer are not independent, so p to the power L can miss. The size of the miss is a result in itself.
# - **Anything about larger models.** Six sizes, one training run each, up to 2.8 billion parameters.
# - **That the checkpoint part replicates the paper.** It is an extension, and has no verdict except prediction 4, which uses the loss table of *Watching a skill switch on* (notebook 28).
#
# **Next.** Run the same sharpness check on every event I date in my own research. **Re-run.** `make nb N=33` runs this notebook from the saved tables in under three minutes. The tables come from `scripts/pythia_pass_28_30_31_33.py` and `scripts/recollect_33_large.py`, run on my RTX 3080 PC, and `scripts/derive_33.py` turns them into the small tables in `data/33/`. Cost: 0 USD.
#
# ## 15. What this means for AI safety

#
# **How far it goes.** Six Pythia sizes, one copying task and one training run each. On copying, pythia-1.4b scores below pythia-1b (on capitals it scores above), so the size axis is not smooth. pythia-2.8b runs in bfloat16, which changes the top guess in at most 0.65% of answer positions of pythia-1b (section 13).
#
# **What it lets us do.**
#
# - **A checklist before any "new capability" claim.** Which measure, how many items, which axis.
# - **A rule for events in training.** Define the event on a continuous measure, state the threshold, show how the date moves when the threshold moves.
# - **A trap check.** Redraw any "born at step N" claim thresholded and continuous, on log and linear axes, before relying on it.

# %% tags=["analyse"]
safety_map("beh", "ov", label="what this result helps most", note="this notebook: measure behaviour", title="Where this notebook sits among approaches to AI safety", nb=NB, stamp=STAMP,
           alt="Map of five approaches to AI safety in a row: understand the model's internals, measure its behaviour, shape it in training, oversee and control it at run time, and consider its welfare. "
               "This notebook sits in measure its behaviour. An arrow points to oversee and control it at run time, which it helps most: warnings and thresholds there depend on the measure.")
plt.show()

# %% tags=["analyse"]
reading("The map is fixed for the series. This notebook sits under measuring behaviour, and its result bears most on run-time oversight, where an alarm threshold is a measure like any other.")

# %% tags=["analyse"]
tells = {A.HELD: "On these models the same outputs look sudden under exact match and gradual under per-token log-probability: exact-match sharpness rose with answer length and log-probability sharpness did not.",
         A.NOT_HELD: ("On these models sharpness rose with answer length for both measures, so the rise in exact match alone does not separate the ruler from the model. Most of the log-probability curve's jump comes from a few answers with a far lower log-probability in the two smallest models (section 9)." if RES["p1"].get("ci", {}).get("lp", [0])[0] > 0 and RES["p1"].get("ci", {}).get("em", [0])[0] > 0 else "On these models exact-match sharpness did not rise reliably with answer length."),
         A.NO_TEST: "With the models I have, the central prediction could not be tested, so I state no result."}
if real_only():
    display(Markdown("**What the result tells us.** " + tells[RES["p1"]["verdict"]] + " It does not show that no ability is ever sudden."))

# %% [markdown]
# **Open questions.**
#
# 1. **Which abilities stay sudden under continuous measures?** See [Wei et al. (2022)](https://arxiv.org/abs/2206.07682).
# 2. **How much progress hides under a flat score?** [Barak et al. (2022)](https://arxiv.org/abs/2207.08799) and [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217).
# 3. **Which sudden changes are real changes in mechanism?** [Olsson et al. (2022)](https://arxiv.org/abs/2209.11895).
# 4. **Can rare behaviour be forecast before it shows in a test?** [Jones et al. (2025)](https://arxiv.org/abs/2502.16797).

# %% [markdown]
# ## Glossary
#
# - [Emergent ability](#concept-emergent-ability): an ability that seems to appear sharply with scale.
# - [Measure](#concept-measure): the rule that turns outputs into a number.
# - [Exact match and teacher-forced scoring](#concept-exact-match): all tokens right, with the true earlier tokens fed in.
# - [Continuous and thresholded](#concept-continuous-vs-thresholded): changes a little, or only across a line.
# - [Resolution](#concept-resolution): the smallest score a test set of n items can show is 1 in n.
# - [Log and linear axes](#concept-log-and-linear-axes): equal ratios or equal differences.
# - [Sharpness](#concept-sharpness): the largest single step as a share of total variation.
#
# **Original paper:** Schaeffer, Miranda and Koyejo 2023, [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004). **Models:** Biderman et al. 2023, [Pythia](https://arxiv.org/abs/2304.01373).

# %% [markdown]
# ## One-page visual summary

# %% tags=["analyse"]
summary_fig(
    left=[("Question", "When an ability seems to appear suddenly, did the model jump, or did the ruler?\nFollows Schaeffer et al. 2023 on six Pythia models."),
          ("What I did", "Scored copying, capitals and a four-option question for six models.\nSaved every answer position once.\nComputed every measure from that table.")],
    right=[("What the scorecard says" if not PILOT else "What this render shows", ("; ".join(f"P{i + 1}: {RES['p%d' % (i + 1)]['verdict']}" for i in range(4))) if not PILOT else "The plumbing tables only. No verdicts are stated."),
           ("What it does not show", "That no ability is ever sudden.\nAnything about larger models.\nThat tokens are independent.")],
    image=ROOT / "figures/33/size_curves.png", nb=NB, stamp=STAMP)
plt.show()

# %% [markdown]
# ## Appendix: reproduce
#
# Nothing here is needed to read the notebook. **Paid calls in this notebook: none. Cost: 0 USD.**
#
# ```
# uv sync --extra model
# make nb N=33                                              # run this notebook from the saved tables
# uv run python -m scripts.derive_33                        # make data/33/derived from the collected tables
# uv run python -m scripts.pythia_pass_28_30_31_33 --plumbing   # the plumbing run (pythia-70m, 3 checkpoints)
# ```
#
# The collector deletes each checkpoint from the Hugging Face cache after use, and refuses to download if less than the checkpoint's size plus 5 GB is free.
