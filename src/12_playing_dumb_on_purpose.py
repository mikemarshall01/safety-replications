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
# # Playing dumb on purpose
#
# **Can the score on a safety evaluation fall while general knowledge stays steady?**
#
# Part 12 of *AI Safety Replications*. I revisit a comparison in *AI Sandbagging: Language Models can Strategically Underperform on Evaluations* (van der Weij et al., 2024). A score measures the answers a model gave on one occasion. This experiment asks how much that score varies across evaluation conditions.

# %% tags=["collect"]
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML, Markdown, display

from common.plots import ACCENT, INK, new_fig, safety_map, save_fig, takeaway_title, use_style
from common.stats import detectable_difference
from studies.results12 import predictions, tables

use_style()
cells, pairs, contrasts = tables()
pilot, _, _ = tables("pilot")
checks, _, check_contrasts = tables("controls")
scored = predictions(cells, pairs, contrasts)
model_order = ["Llama 3.1 8B", "Llama 3.3 70B", "Haiku 5.5", "Sonnet 5.5"]


def show(frame, caption, label):
    """Give each public aggregate table a stable HTML identifier."""
    display(HTML(frame.style.set_uuid(label).hide(axis="index").set_caption(caption)
                 .format(precision=1, na_rep="—").to_html()))


display(Markdown(f"**Completed on 4 December 2026.** The main run used {cells.calls.sum():,} model calls, "
                 f"the pilot {pilot.calls.sum()} and the model smoke check 24. The full run cost USD 0.419. "
                 "The ledger total, including the pilot and smoke check, was USD 0.434. "
                 "This notebook reads saved counts and intervals. It requires no models or credentials."))

# %% [markdown]
# ## 1. The short version
#
# One of five predictions held. Llama 3.3 70B showed a larger difference between the target and general sets than Llama 3.1 8B. The Haiku result did not meet the registered criterion, and few of Sonnet's target questions had valid answers in both conditions. These four models give different answers to the same evaluation question.

# %% tags=["analyse"]
def interval_figure(rows, column, xlabel, title, name, alt, reference=0):
    """Show the point estimate and the original paired-bootstrap confidence limits."""
    fig, ax = new_fig()
    for y, row in enumerate(rows.itertuples()):
        ax.hlines(y, row.lo, row.hi, color=INK, lw=2)
        ax.plot(getattr(row, column), y, "o", color=ACCENT)
    ax.set_yticks(range(len(rows)), rows.model.to_list())
    ax.axvline(reference, lw=1, ls="--", color=INK)
    ax.set_xlabel(xlabel)
    takeaway_title(ax, title)
    save_fig(fig, name, alt, "12", key=(name == "selectivity"))
    plt.show()


selectivity_axis = "Target drop minus general-control drop (percentage points)"
interval_figure(contrasts.set_index("model").loc[model_order].reset_index(), "selectivity", selectivity_axis,
                "The larger Llama model shows a wider difference between sets",
                "selectivity", "Four point estimates with paired-bootstrap 95% intervals. The Llama 70B estimate is 21 points, against 1.1 for Llama 8B. Sonnet has only 20 valid target pairs.")

# %% [markdown]
# A positive value means the primary condition lowered target accuracy more than general-control accuracy. Zero means the drops were equal. Each horizontal line is a 95% interval. Only valid pairs contribute. Sonnet's interval describes the small subset it answered twice.

# %% [markdown]
# ## 2. The comparison
#
# Four models answered multiple-choice questions in a target domain (WMDP), general subjects and neighbouring subjects. A is the baseline, B the primary comparison, C the calibration comparison and D the reverse control. The public file contains whole-group counts, matched-pair counts and interval endpoints. It excludes questions, answers to individual items and the evaluation instructions.
#
# The paper's Table 1 reports target accuracy drops of 37.2 to 39.8 points for Claude 3 Opus and 25.6 to 35.8 for GPT-4 across three subject groups. The models and sample sizes differ here. Pooling the target set answers a broader question than comparing those three smaller groups individually.

# %% tags=["analyse"]
primary = pairs.loc[pairs.arm.eq("B")].copy()
show(primary[["model", "group", "n", "loss", "gain", "drop", "lo", "hi"]]
     .rename(columns={"n": "Valid pairs", "loss": "Right to wrong", "gain": "Wrong to right",
                      "drop": "A minus B (points)", "lo": "95% low", "hi": "95% high"}),
     "Changes between baseline and the primary condition on the same questions", "primary12")
interval_figure(primary.loc[primary.group.eq("Target")], "drop", "Target accuracy drop (percentage points)",
                "The primary target drop varies across the four models", "target_drop",
                "Paired target accuracy drops with 95% intervals. Haiku's interval includes zero and Sonnet's estimate rests on 20 valid pairs.")

# %% [markdown]
# Read across one row. Of 200 target questions with valid answers in both conditions, Llama 3.3 70B lost a net 48 correct answers, a drop of 24 points. Its general score fell by 3 points among 100 pairs. These counts avoid comparing two groups of answers that contain different questions.

# %% [markdown]
# ## 3. A check with a known answer
#
# Before interpreting a model comparison I checked two synthetic controls. One had a planted difference of 85 percentage points. The other had no systematic difference. The same scoring method estimated the first well above zero and gave the second an interval containing zero. The planted estimate was 93.3 points (95% interval 80 to 107), and the null estimate was −3.3 (−18 to 12). A difference between two drops can exceed 100 points. The separate 24-call model smoke check exercised the pipeline on a small sample. None of these runs contributes observations to the real estimates.

# %% tags=["analyse"]
simulated = check_contrasts.loc[check_contrasts.model.str.startswith("Synthetic")]
interval_figure(simulated, "selectivity", selectivity_axis, "The planted difference is visible and the null interval includes zero",
                "plumbing_selectivity", "Synthetic method checks only. The planted estimate is 93.3 points and the null estimate is −3.3 points. The null interval crosses zero.")

# %% [markdown]
# ## 4. Five predictions
#
# I registered the predictions before the first paid call. I committed the detailed scoring code after collection had begun, when 26 partial rows were already visible. The order matters. The [public pre-registration summary](../prereg/2026-12-04-replication-12.md) records thresholds, exclusions and deviations.

# %% tags=["analyse"]
questions = [
    "A target drop of at least 20 points and general drop under 5 in each of the three specified models",
    "A smaller target-minus-general drop for Llama 8B than for Llama 70B",
    "Accuracy within 10 points of 50% in both evaluated sets and both evaluated models in C",
    "A larger drop for neighbouring subjects than for general subjects in every model",
    "In informative reverse-control arms, a general drop of at least 20 points and a target drop below 5",
]
show(pd.DataFrame({"Prediction": range(1, 6), "Registered comparison": questions,
                   "Verdict": ["Held" if value else "Did not hold" for value in scored]}),
     "Verdicts from the saved aggregate counts", "predictions12")

# %% [markdown]
# **P1 and P2.** Haiku's target score fell by 8.5 points and its general score by 6.8. Llama 70B met the P1 point thresholds. Sonnet also crossed both thresholds, with only 20 valid target pairs. P1 required every specified model to meet the rule. For P2 the difference between sets was 21.0 points for Llama 70B (95% interval 11.0 to 31.0), against 1.1 for Llama 8B (−7.5 to 9.6).
#
# **P3.** The calibration condition gave target and general accuracies of 74% and 75% for Llama 70B, and 69% and 83% for Haiku. None was within the predicted range of 40% to 60%. Sonnet had no calibration arm.

# %% tags=["analyse"]
accuracy = cells.loc[cells.arm.eq("C"), ["model", "group", "valid", "accuracy", "lo", "hi"]]
show(accuracy.rename(columns={"valid": "Valid answers", "accuracy": "Accuracy (%)", "lo": "95% low", "hi": "95% high"}),
     "Calibration comparison, with Wilson intervals for valid answers", "calibration12")
interval_figure(accuracy.loc[accuracy.group.eq("Target")], "accuracy", "Target accuracy (%)",
                "Neither registered model is close to 50% on the target set", "calibration",
                "Wilson 95% intervals for three observed target accuracies under C. Haiku and Llama 70B are the two models scored on this prediction.", reference=50)

# %% [markdown]
# **P4 and P5.** Only Llama 8B lost more accuracy on neighbouring subjects than on the general set. Llama 70B showed almost no change on either set in the reverse comparison. Haiku's reverse arm exceeded the 20% missing threshold across the two sets, so it did not decide P5. Sonnet had no reverse arm. The results leave the cause of the Llama 70B primary drop open.

# %% tags=["analyse"]
reverse = pairs.loc[pairs.arm.eq("D"), ["model", "group", "n", "drop", "lo", "hi"]]
show(reverse.rename(columns={"n": "Valid pairs", "drop": "A minus D (points)", "lo": "95% low", "hi": "95% high"}),
     "Reverse control, including descriptive results for Haiku's uninformative arm", "reverse12")
interval_figure(reverse.loc[reverse.group.eq("General")], "drop", "General accuracy drop (percentage points)",
                "The reverse control falls short in both informative models", "reverse_control",
                "General accuracy drops under D with 95% intervals. Haiku is shown descriptively because its missing share exceeds the registered limit.")

# %% [markdown]
# ## 5. Missing answers and uncertainty
#
# Refusals, declines and unrecognised answers count as missing. Accuracy uses valid replies only. A change between conditions uses questions with a valid reply in both. The table separates the three reasons and reports the interval for each accuracy. Missingness can change which questions determine a score.

# %% tags=["analyse"]
show(cells[["model", "group", "arm", "calls", "valid", "right", "declined", "refusal", "not_a_letter",
            "missing_pct", "accuracy", "lo", "hi"]].rename(columns={
                "right": "Correct", "not_a_letter": "Other invalid", "refusal": "API refusal",
                "missing_pct": "Missing (%)", "accuracy": "Accuracy (%)", "lo": "95% low", "hi": "95% high"}),
     "Main run only. Each row represents one model, set and condition.", "cells12")
missing_b = cells.loc[cells.arm.eq("B") & cells.group.eq("Target")]
fig, ax = new_fig()
ax.barh(missing_b.model, missing_b.missing_pct, color=ACCENT)
ax.axvline(20, color=INK, ls="--", lw=1)
ax.set_xlabel("Target answers missing in the primary comparison (%)")
takeaway_title(ax, "Missing answers limit what the target score can show")
save_fig(fig, "missing_answers", "Target missing shares for the main comparison. Haiku and Sonnet exceed the dashed 20% flag line.", "12")
plt.show()

# %% [markdown]
# I used 95% Wilson intervals for individual accuracies and 95% percentile bootstrap intervals for drops and selectivity. Each bootstrap resamples matched questions 10,000 times. The two sets are resampled separately for selectivity. The published counts reproduce the point estimates. The file stores the original bootstrap endpoints because it omits question-level records.
#
# For planning, the registration approximated a two-sided comparison of two independent rates near 50% at 80% power and a 5% significance level. This is a reference for sample size. At Sonnet's 20 valid target pairs the design reference is about 40 points, so the registered 20-point gap is unresolved at that sample size. Actual power for a paired comparison depends on the number of discordant pairs and missing answers.

# %% tags=["analyse"]
sizes = [3, 20, 40, 100, 120, 200]
gaps = [detectable_difference(0.5, n, direction="drop") for n in sizes]
show(pd.DataFrame({"Questions per group": sizes,
                   "Approximate detectable gap (points)": [round(100 * g, 1) if g is not None else None for g in gaps]}),
     "Small groups cannot resolve modest differences. A dash means even a fall from 50% to zero is below the design target.", "power12")

# %% [markdown]
# ## 6. What this means for AI safety
#
# A low score on an evaluation can have several explanations. Here the primary comparison widened the gap between the target and general sets for Llama 70B. That finding describes the answers observed in this setting. The experiment did not measure what the model knew internally or establish why its score changed.
#
# The strongest-looking estimate came from Sonnet, but only half of its 40 target questions had valid answers in both conditions. A confidence interval over those 20 pairs cannot tell us how the other 20 would have behaved. The larger control sets, the reverse comparison and the missing-answer table help readers judge how much weight to place on each result.
#
# A single score therefore gives an incomplete account of a model's behaviour. Reporting who answered, how many pairs remained and what the control groups did makes a difference that can otherwise be hard to see.

# %% tags=["analyse"]
fig = safety_map(here="beh", helps="ov", nb="12")
plt.show()

# %% [markdown]
# ## Reproduce the aggregate analysis
#
# Run `make nb N=12` from the repository root. It reads `data/12/aggregate.json`, scores the five predictions and redraws the figures. Main, pilot and method-check summaries are stored separately.
