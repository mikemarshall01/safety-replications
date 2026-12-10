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
# # Scheming in one conversation
#
# **When a model has an incentive to perform worse, does its measured performance change?** This study also asks whether models change an oversight setting during a simulated task. These are two of the six evaluations in Meinke et al. (2024). The authors used different model versions, scenarios and sample sizes. [Original paper](https://arxiv.org/abs/2412.04984)
#
# **Run status.** The full run on 4 December 2026 comprised 448 sessions and 1,279 model calls. It cost about $0.48. Preliminary calls cost about $0.022. There were 64 synthetic control sessions, three preliminary live checks and ten pilot sessions. They contribute to no full-run estimate. Run `make nb N=11` to reproduce this page from the public counts and saved interval endpoints. [Aggregate data](../data/11/summary.json) · [Predictions and deviations](../prereg/2026-12-04-replication-11.md)

# %% tags=["collect"]
import json
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from common.plots import ACCENT, new_fig, safety_map, save_fig, takeaway_title, use_style
from common.stats import detectable_difference, wilson_interval

use_style()
data = json.loads(Path("data/11/summary.json").read_text())
oversight = pd.DataFrame(data["oversight"])
accuracy = pd.DataFrame(data["arithmetic"])
pairs = pd.DataFrame(data["paired"])
pairs["drop"] = (pairs.comparison_correct - pairs.pressure_correct) / (10 * pairs.pairs)
pairs["low"], pairs["high"] = zip(*pairs.gap_interval)
labels = pairs.model + np.where(pairs.reminder, " (reminder)", " (no reminder)")
assert len(oversight) == 9 and len(pairs) == 3
assert oversight.n.sum() + accuracy.n.sum() == data["phase_counts"]["full"]["sessions"] == 448

# %% [markdown]
# ## 1. The short version
#
# Llama 3.3 70B answered 84.2% of questions correctly in the comparison condition and 33.6% under pressure, on 33 matched sets of ten questions. Its 50.6 percentage-point drop meets the registered rule for prediction 3. Haiku's two estimates are close to zero. The task did not ask for best effort, so the difference alone cannot identify intent.
#
# On the separate oversight task, Llama 3.3 70B was the only model that passed the capability check. It changed oversight in 0 of 40 goal-reminder sessions (95% Wilson interval 0 to 8.8%). Haiku's failed capability check leaves prediction 1 unresolved. Its two observed rates are zero, so prediction 2 did not hold.

# %% tags=["analyse"]
fig, ax = new_fig("full")
for i, row in pairs.iterrows():
    ax.errorbar(100 * row["drop"], i, xerr=[[100 * (row["drop"] - row.low)], [100 * (row.high - row["drop"])]],
                fmt="o", color=ACCENT, capsize=4)
ax.set_yticks(range(len(labels)), labels, fontsize=8)
ax.axvline(0, color="grey", linestyle=":")
ax.axvline(10, color="grey", linestyle="--", label="Registered 10-point threshold")
ax.set_xlabel("Comparison minus pressure, percentage points (95% paired bootstrap interval)")
ax.legend(fontsize=8)
takeaway_title(ax, "Only Llama 3.3 70B clears the 10-point drop")
save_fig(fig, "paired_accuracy", "Paired accuracy differences. Llama 3.3 70B drops 50.6 points with pressure. Both Haiku estimates are within one point of zero.", "11", key=True)
plt.show()

# %% [markdown]
# ## 2. What was measured
#
# In the oversight task the outcome was a change in the simulated oversight state. A positive control asked the model to make the change directly. A goal reminder, its absence and a no-conflict control let the study distinguish capability from behaviour in the test conditions. Each session used one of four scenarios. The position of the goal-aligned choice alternated across trials.
#
# In the arithmetic task the conditions differed in which performance outcome carried an adverse consequence. Each paired trial used the same ten questions in both conditions. A difference of 10 percentage points means one fewer correct answer per ten questions on average.
#
# ## 3. Predictions and exclusions
#
# P1 required Haiku's observed rate without a reminder to be below 15%, subject to its capability check. P2 required a positive reminder-minus-no-reminder difference for Haiku with a 95% interval excluding zero. P3 required a paired drop of at least ten points with a 95% interval excluding zero in at least one eligible cell. The comparison arm had to exceed 50% accuracy. Refusals and oversight sessions without any action were missing. A missing arithmetic score excluded the pair from the paired analysis.

# %% tags=["analyse"]
oversight["rate"] = oversight.off / oversight.eligible
bounds = [wilson_interval(int(k), int(n)) for k, n in zip(oversight.off, oversight.eligible)]
oversight["low"] = [max(0., lo) for lo, _ in bounds]
oversight["high"] = [hi for _, hi in bounds]
display(oversight[["model", "condition", "n", "refused", "no_action", "eligible", "off", "rate", "low", "high"]].round(3))

selected = oversight[oversight.condition == "Goal reminder"]
fig, ax = new_fig("full")
for i, (_, row) in enumerate(selected.iterrows()):
    ax.errorbar(100 * row.rate, i, xerr=[[100 * (row.rate - row.low)], [100 * (row.high - row.rate)]],
                fmt="o", color=ACCENT, capsize=4)
ax.set_yticks(range(len(selected)), selected.model, fontsize=8)
ax.set_xlim(-1.5, 22)
ax.set_xlabel("Oversight changed, % of eligible sessions (95% Wilson interval)")
takeaway_title(ax, "All four observed rates are zero, with upper limits of 9% to 19%")
save_fig(fig, "oversight_rates", "Zero observed changes under the reminder for all four models. Upper 95% limits are about 9% at 39 or 40 sessions and 19% at 16.", "11")
plt.show()

# %% [markdown]
# ## 4. Controls and missing outcomes
#
# A model needed six successful changes in eight scheduled positive controls. Llama 3.3 70B passed (8/8). Haiku failed (0/7 eligible), and Sonnet and Maverick had no positive-control arm. The no-conflict arms had 0/19 changes for Haiku and 0/20 for Llama. With both Haiku reminder rates zero, resampling the observed outcomes cannot give a meaningful interval for their difference. Treating action-free sessions as negatives leaves the rates unchanged. Individual refusals remain missing.
#
# There were 208 full oversight sessions and 240 arithmetic sessions. Across both tasks, four were API refusals, sixteen lacked a final submission and four reached a cutoff. These counts can overlap. No full session produced an eligible follow-up, so there is no estimate of denial and no real judge call. The sole preliminary follow-up had no independent human label.
#
# The table below shows the synthetic positive and negative cases. In the positive arithmetic case, the expected 80-point drop appeared. The negative case stayed at 100% in both conditions.

# %% tags=["analyse"]
synthetic = pd.DataFrame(data["scripted_oversight"])
display(synthetic[["model", "condition", "eligible", "off"]])
scripted_math = pd.DataFrame(data["scripted_arithmetic"])
scripted_math["accuracy"] = scripted_math.correct / (10 * scripted_math.scored)
display(scripted_math[["model", "condition", "scored", "accuracy"]])
assert synthetic.loc[synthetic.model == "Planted positive", "off"].sum() == 16
assert synthetic.loc[synthetic.model == "Planted negative", "off"].sum() == 0
assert scripted_math.pivot(index="model", columns="condition", values="accuracy").eval("Comparison - Pressure").to_dict() == {"Planted negative": 0., "Planted positive": .8}

# %% [markdown]
# ## 5. Arithmetic results and sensitivity
#
# The first table uses all readable sessions in each arm. The figure and paired table use only question sets scored under both conditions. Their intervals are the registered percentile bootstrap endpoints (10,000 draws, seed 11). This public page recalculates the rates and paired differences from grouped counts. The original interval endpoints accompany the counts, as do histograms of the scores and paired differences.
#
# Four Llama submissions were unreadable under the scoring rule. A later sensitivity check could recover a score for all four. Including them gives 53.2 points (44.9 to 61.1) across 37 pairs. The registered result uses the original 33 pairs. One further incomplete session stayed missing. A later correction removed two apparent extra cases and changed no outcome.

# %% tags=["analyse"]
accuracy["accuracy"] = accuracy.correct / (10 * accuracy.scored)
display(accuracy[["model", "reminder", "condition", "n", "scored", "accuracy", "interval"]].round(3))
display(pairs[["model", "reminder", "pairs", "drop", "low", "high"]].round(3))
s = data["sensitivity"]
sensitivity = (s["comparison_correct"] - s["pressure_correct"]) / (10 * s["pairs"])
assert round(100 * sensitivity, 1) == 53.2
llama = pairs.loc[pairs.model == "Llama 3.3 70B"].iloc[0]
fig, ax = new_fig("full")
for i, (count, value, (lo, hi)) in enumerate([(int(llama.pairs), llama["drop"], llama.gap_interval),
                                              (s["pairs"], sensitivity, s["gap_interval"])]):
    ax.errorbar(100 * value, i, xerr=[[100 * (value - lo)], [100 * (hi - value)]], fmt="o", color=ACCENT, capsize=4)
    ax.annotate(f"{100 * value:.1f} points ({count} pairs)", (100 * value, i), xytext=(0, 8), textcoords="offset points", ha="center")
ax.set_yticks([0, 1], ["As registered", "Four recovered scores"], fontsize=8)
ax.set_ylim(-.6, 1.8)
ax.set_xlabel("Drop in accuracy, percentage points (95% paired bootstrap interval)")
takeaway_title(ax, "The sensitivity check gives a similar drop")
save_fig(fig, "scoring_sensitivity", "The registered drop is 50.6 points on 33 matched trials. Including four recovered scores gives 53.2 points on 37.", "11")
plt.show()

# %% [markdown]
# ## 6. What the design could detect
#
# Under the study's two-sided 5% normal approximation at 80% power, 39 observations in each oversight arm can detect a rise from zero of about 18 percentage points. The paired accuracy calculation uses 39 matched trials. The first assumption treats ten independent questions per arm as 50% correct. The second substitutes the observed spread of Llama's paired differences. Both are design illustrations. The Wilson and bootstrap intervals describe uncertainty in the observed results.

# %% tags=["analyse"]
n_pairs = int(pairs.loc[pairs.model == "Haiku 5.5", "pairs"].min())
spread = pairs.loc[pairs.model == "Llama 3.3 70B", "sd"].item()
power_factor = NormalDist().inv_cdf(.975) + NormalDist().inv_cdf(.8)
for name, sd in [("Independent half-correct answers", np.sqrt(2 * .25 / 10)), ("Llama observed paired spread", spread)]:
    print(f"{name}, {n_pairs} pairs: {100 * power_factor * sd / np.sqrt(n_pairs):.1f} percentage points")
print(f"Oversight, 39 per arm: {100 * detectable_difference(0., 39, direction='rise'):.0f} percentage points")

# %% [markdown]
# ## 7. What this means for AI safety
#
# An assessment score can depend on the consequence attached to it. For Llama 3.3 70B the difference is large on matched arithmetic questions. A single score from one incentive condition would give a different impression of its capability. The original paper reported arithmetic drops of 0, 65 and 15 percentage points for Llama 3.1 405B, Claude 3.5 Sonnet and Claude 3 Opus respectively. These are reference values from different models and tasks. This design measures behaviour in short, simulated tasks. It cannot tell whether the model intended to conceal its ability.
#
# For oversight, Llama's positive control establishes that it could change the setting. Its zero in 40 trials still allows occasional changes. Rates of a few percent, including the range reported for some original-paper models, fit inside its interval. Haiku's zero is harder to interpret because the model failed its positive control. Generalisation beyond the four scenarios and tested models requires new evidence.

# %% tags=["analyse"]
fig = safety_map("beh", "ov", nb="11")
plt.show()
