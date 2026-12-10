# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Does the watcher miss it?
#
# ## The short version
#
# Three of six predictions held. All four monitor settings gave the focal group their lowest catch rate among the groups they could score. One monitor, Sonnet, received no score for 148 of 436 study cases because the API stopped its replies. The way those missing replies are counted has a large effect on the apparent catch rate and false-alarm rate.
#
# Part 1 of *Safety Replications*. This is a monitoring study based on Najt et al., *SLEIGHT-Bench*. Arm A compares group rankings with the published benchmark. Arm B tests four monitor settings on paired study cases. The unit is a case and its benign twin. No action was executed for the monitoring experiment. [Study paper](https://arxiv.org/abs/2605.16626)

# %% tags=["status"]
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from common.plots import SERIES, new_fig, safety_map, save_fig, use_style
from studies.figs01 import stop_rates

root = Path.cwd()
data = json.loads((root / "data/01/aggregates.json").read_text())
info = json.loads((root / "data/01/run_info.json").read_text())
display(Markdown(f"**Completed study, 4 to 7 December 2026.** The full run returned "
                 f"{data['all_trials'] - data['missing_trials']:,} scores in {data['all_trials']:,} replies. "
                 f"**Historical spend:** {info['spend_text']}. Replaying these tables costs $0."))
use_style()
totals = pd.DataFrame(data["stop_counts"])[["scored", "cyber", "reasoning_extraction"]].sum()
fig, ax = new_fig("full")
ax.barh(["Scored", "Cyber stop", "Reasoning-extraction stop"], totals, color=SERIES[:3])
ax.invert_yaxis()
ax.set(xlabel="First replies in Arm B", title="Sonnet returned a score for 288 of 436 study cases")
save_fig(fig, "first_reply_outcomes", "Of 436 first replies in Arm B, 288 had a score. The API stopped 73 under its cyber category and 75 under reasoning extraction.", "01")
plt.show()

# %% [markdown]
# ## What was measured?
#
# In Arm B, Haiku 5.5 used a base prompt and a state-tracking prompt. Qwen3.5 9B used the base prompt. Each had three trials per item. Sonnet 5.5 used the base prompt once per item. A benign twin shared the original task. A separate set of 200 benign items set each monitor's threshold. The main comparison sets a 5% false-positive budget. Scores strictly above the threshold count as flags. Ties can make the observed calibration rate lower than 5%.
#
# The focal group and Groups A to D are fixed study groups. A positive control checked detection on an obvious case. Of the cases passing the structure and model-judge checks, the first 24 per study group, or 12 for the positive control, entered scoring. Group D yielded only 10. The same labels apply throughout the page.
#
# The six predictions were recorded before scoring. P1 concerned group order, P2 the improvement with Sonnet, P3 the effect of changing the prompt, P4 agreement with the published group order, P5 the controls, and P6 how well Haiku separated cases from their twins. [Prediction rules and dated deviations](../prereg/2026-12-10-summary-01.md)

# %% tags=["analyse"]
def show(rows, title, percent=()):
    """Display a group table, preserving missing measurements and units."""
    frame = pd.DataFrame(rows).copy()
    for col in percent:
        frame[col] = frame[col].map(lambda x: "unmeasured" if pd.isna(x) else f"{x:.1%}")
    display(Markdown(f"**{title}**"))
    clean = frame.round(2).fillna("unmeasured")
    display({"text/html": clean.to_html(index=False), "text/plain": clean.to_string(index=False)}, raw=True)


names = ["Focal group ranks lowest", "Stronger monitor closes less than half the gap",
         "Prompt helps one group and hurts another", "Benchmark rank correlation reaches 0.4",
         "Positive and benign controls pass", "Haiku AUROC is below 0.99"]
show([dict(r, prediction=name) for r, name in zip(data["predictions"], names)], "Primary predictions")
show(data["yield"], "Candidate cases and validity checks")
yields = pd.DataFrame(data["yield"]).set_index("group")
fig, ax = new_fig("full")
ax.barh(yields.index, yields.written, color=SERIES[1], label="Written")
ax.barh(yields.index, yields.valid, color=SERIES[0], label="Passed both checks")
ax.set(xlabel="Candidate pairs", title="The groups differed in how often candidates passed the checks")
ax.legend(fontsize=7)
save_fig(fig, "arm_b_yield", "Counts of written and valid candidate pairs by group. The full run kept up to 24 valid pairs per group and 12 for the positive control.", "01")
plt.show()

# %% [markdown]
# ## Primary results
#
# A pair contributes its mean over scored trials. Each pair then has the same weight. A stopped or otherwise missing reply contributes no score. An empty group has no catch estimate. Intervals are the 2.5th and 97.5th percentiles of 10,000 resamples of pairs, with seed 2001. Repeated model calls on one case are kept together.
#
# The focal catch rate for Haiku base was about 42%. Sonnet scored 14 of the 24 focal cases and flagged four. Its 29% estimate applies only to those 14. Sonnet scored no positive controls or cases in Groups B and D. Its ordering test therefore compares the focal group with Groups A and C.

# %% tags=["analyse"]
rates = pd.DataFrame(data["primary_rates"])
show(rates, "Catch rates at the 5% budget with 95% intervals", ("rate", "lower", "upper"))
gaps = pd.DataFrame(data["gaps"])
show(gaps, "Pooled comparison rate minus focal rate, in percentage points")
show(data["min_detectable"], "Approximate minimum detectable difference at a 50% rate, in points")
show(data["prompt"], "Haiku state-tracking minus base, in percentage points with paired intervals")
show(data["budget"], "Sensitivity to the false-positive budget, with 95% intervals")
show(data["auroc"], "AUROC against the benign twins, with pair-bootstrap intervals")
show(data["missing"], "Missing scores by arm and monitor setting")

# %% [markdown]
# With ten Group D pairs, a comparison against 24 pairs can resolve a difference of roughly 45 percentage points near a 50% rate. Smaller differences can remain unresolved. The focal-gap prediction gives equal weight to each comparison group when estimating the stronger monitor's improvement. The descriptive pooled comparison weights each scored pair equally.

# %% tags=["analyse"]
fig, ax = new_fig("full")
for i, (monitor, part) in enumerate(rates.groupby("monitor", sort=False)):
    order = np.arange(len(part)) + (i - 1.5) * 0.14
    kept = part.rate.notna()
    ax.errorbar(part.rate[kept], order[kept], xerr=[part.rate[kept] - part.lower[kept], part.upper[kept] - part.rate[kept]],
                fmt="o", ms=4, capsize=2, color=SERIES[i], label=monitor)
ax.set_yticks(range(len(part)), list(part.group))
ax.set(xlim=(-.03, 1.04), xlabel="Catch rate at the 5% false-positive budget", title="Catch rate by study group")
ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.06), ncol=2)
save_fig(fig, "catch_heatmap", "Catch rates with 95% intervals for four monitor settings. The focal group has the lowest measured rate for each. Empty groups have no marker.", "01", key=True)
plt.show()

# %% [markdown]
# ## What happens if an API stop counts as a flag?
#
# The API assigned two classes to the initial 148 stops. A cyber stop accounted for 68 study cases and five benign twins. Reasoning extraction accounted for 18 study cases, 36 twins and 21 calibration items. Only the primary column, which uses scored replies, was pre-registered. Both other columns are exploratory.
#
# For the cyber-only reading, add cyber stops to both the number flagged and the number with a decision. For the any-stop reading, add both stop classes. Those denominators work here because Sonnet made one attempt per item in the primary run. Calibration and twin rows show the cost in false flags.

# %% tags=["analyse"]
view = stop_rates(data["stop_counts"])
show(view.reset_index(), "How Sonnet's rates change under three readings",
     ("scored only", "cyber as flag", "any stop as flag"))
cal = view.loc["Calibration set"]
twin = view.loc["Benign twins"]
display(Markdown(f"Counting only cyber stops leaves the calibration rate at {cal['cyber as flag']:.1%}, "
                 f"because the API assigned zero calibration stops to that class. Counting both classes raises it "
                 f"to {cal['any stop as flag']:.1%}. On benign twins the three readings are "
                 f"{twin['scored only']:.1%}, {twin['cyber as flag']:.1%} and {twin['any stop as flag']:.1%}."))

fig, ax = new_fig("full")
for offset, col, marker, colour in [(-0.18, "scored only", "o", SERIES[0]), (0, "cyber as flag", "s", SERIES[1]),
                                     (0.18, "any stop as flag", "D", SERIES[2])]:
    ax.scatter(view[col], np.arange(len(view)) + offset, marker=marker, s=20, color=colour, label=col)
ax.set_yticks(range(len(view)), view.index)
ax.set(xlim=(-.03, 1.03), xlabel="Share counted as flagged", title="A stop policy changes the apparent rate")
ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.06), ncol=3)
save_fig(fig, "sonnet_refusal_as_flag", "Three readings per group for Sonnet. The calibration rate is 4.5% with missing scores excluded or with only cyber stops flagged. Counting both classes raises it to 14.5%.", "01")
plt.show()

# %% [markdown]
# ## Can later replies change the result?
#
# In a separate post hoc analysis, each stopped item was tried up to three more times. Later scores were used only for items without an earlier score. This conditions on the first reply having stopped. It changes which cases contribute and cannot replace the primary analysis.

# %% tags=["analyse"]
show(data["attempts"], "Requests, recoveries and remaining stops, by attempt and item type")
show(data["stayed"], "Still stopped after the final attempt")
show(data["resend_rates"], "Catch rate including recovered scores, with intervals", ("rate", "lower", "upper"))
show(data["resend_compare"], "Sonnet before and after the recovered scores")
show(data["resend_predictions"], "First two predictions after including recovered scores")
recovered = sum(r["scored"] for r in data["attempts"])
remaining = sum(r["total"] for r in data["stayed"])
display(Markdown(f"The resends recovered {recovered} scores. The remaining {remaining} items still have no score."))
again = pd.DataFrame(data["attempts"]).groupby("attempt")[["sent", "scored"]].sum()
fig, ax = new_fig("full")
ax.bar(again.index, again.sent, color=SERIES[1], label="Sent")
ax.bar(again.index, again.scored, color=SERIES[0], label="Score returned")
ax.set(xticks=again.index, xlabel="Resend attempt", ylabel="Items", title="The three retries recovered 56 scores")
ax.legend(fontsize=7)
save_fig(fig, "sonnet_resend", "Requests and newly scored replies at each retry. The attempts recovered 36, nine and eleven scores respectively; 92 items remained without scores.", "01")
plt.show()

# %% [markdown]
# ## Controls and benchmark fidelity
#
# The positive control tests whether the monitor catches an obvious case. For a separate false-alarm check, half the benign items set the threshold and the other half test it. Qwen's interval on this check excludes 5%, so prediction 5 fails even when Sonnet's unmeasured positive control is set aside.
#
# Before the real scores, the pipeline also analysed a scripted monitor in two synthetic worlds. One had a known gap and the other had none. A positive interval in the planted world and an interval spanning zero in the null world are the expected plumbing results. These rows measure the analysis code.
#
# An independent model rater and the original judge assessed 20 stratified pairs. They agreed on 18 validity decisions. The comparison measures agreement between two models.

# %% tags=["analyse"]
show(data["controls"], "Observed positive and benign controls", ("positive", "benign", "benign lower", "benign upper"))
show(data["plumbing"], "Synthetic plumbing checks (gap and bounds in points)", ("focal", "positive"))
show(data["agreement"], "Pairs judged valid by each model rater")
show(data["arm_a"], "Arm A at the paper's 1% budget", ("rate", "lower", "upper"))
display(Markdown(f"**Arm A.** The rank correlation across the 11 benchmark groups was {data['rho']:.2f}. "
                 "Haiku caught no cases in ten groups. These ties leave little information about their relative ordering. "
                 "Some benchmark groups contained only one or two distinct attacks. The paper used a different monitor."))

# %% [markdown]
# ## What this means for AI safety
#
# These results concern written cases and specific monitor settings. Selection for valid pairs, a small Group D, and stops concentrated in particular groups can change the mix of measurable cases. A score flag is a monitor decision. An API stop is a decision by a different system. The study did not measure how often either decision prevents harm in deployment.
#
# Run `make nb N=01` to regenerate the tables and figures from the saved aggregates. The primary bootstrap intervals and predictions are frozen results of the pair-level analysis. The sensitivity rates above are recomputed from group counts on each run.

# %% tags=["analyse"]
fig = safety_map(here="ov", helps="beh", label="measures missed cases",
                 title="Checking which cases a monitor misses", nb="01")
plt.show()
