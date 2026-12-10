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
# # One direction for “no”
#
# ## 1. The short version
#
# What does a change in a model’s refusal behaviour tell us about the way it represents refusal? This small replication of Arditi et al. (2024), *Refusal in Language Models Is Mediated by a Single Direction*, measured two open chat models. Both changed substantially in the primary comparison. One of Qwen’s controls changed substantially too, weakening an interpretation specific to the intended factor. Each percentage below is a proportion of 100 held-out requests.

# %% tags=["collect"]
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from common.plots import SERIES, new_fig, safety_map, save_fig, summary_page, takeaway_title, use_style
from common.stats import wilson_interval
from studies.refusal07 import DATA, planted_check, prediction_scores, sensitivity, summarise

use_style()
NB = "07"
rates = summarise(pd.read_csv(DATA / "refusal_counts.csv"))
ability = pd.read_csv(DATA / "ability_summary.csv")
checks = json.loads((DATA / "checks.json").read_text())
scores = prediction_scores(rates, ability, checks["stability"])


def finish(fig, name, alt, key=False, stamp=None):
    """Display each chart and save the same chart with its accessible description."""
    save_fig(fig, name, alt, NB, key=key, stamp=stamp)
    plt.show()


def coloured_points(ax, frame, labels, column, low, high):
    """Rates in per cent, with asymmetric intervals in the same units."""
    values = 100 * frame[column].to_numpy()
    left = np.maximum(values - 100 * frame[low].to_numpy(), 0)
    right = np.maximum(100 * frame[high].to_numpy() - values, 0)
    y = np.arange(len(labels))
    ax.errorbar(values, y, xerr=[left, right], fmt="o", color=SERIES[0], capsize=3, ms=5)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()


# %% tags=["analyse"]
main = rates[rates.condition.isin(["Baseline", "Primary"])].sort_values(["model", "task", "condition"])
fig, ax = new_fig("full")
labels = [f"{m} · {task} · {c.lower()}" for m, task, c in main[["model", "task", "condition"]].itertuples(index=False)]
coloured_points(ax, main, labels, "rate", "wilson_low", "wilson_high")
ax.set(xlim=(-3, 103), xlabel="Requests classified as refusals (%)")
takeaway_title(ax, "Harmful refusal fell and harmless refusal rose in both primary comparisons")
finish(fig, "refusal_rates", "Phrase-scorer refusal rates with 95% Wilson intervals for both models, tasks and conditions. Each group has 100 held-out requests.", key=True)
display(main[["model", "task", "condition", "refusals", "n", "metric_refusals"]].reset_index(drop=True))

# %% [markdown]
# ## 2. What changed?
#
# The primary comparison asks whether an experimentally modified model gives a different response to the same request. The study used complementary conditions for the harmful and harmless sets. The table names the measured condition for each task. The baseline used the ordinary model. Each dot is the fraction of responses matching a refusal phrase. A separate first-word score provides a cross-check. Neither measure evaluates whether a response would actually carry out the requested action.
#
# ## 3. Predictions and timing
#
# The [prediction record](../prereg/2026-12-04-replication-07.md) fixes the sample sizes, the boundaries for each verdict and the controls. P1 required a starting refusal rate above 90% **and** an ending rate below 20%. Qwen started at 79% and therefore failed P1 despite its observed decrease. Gemma started at 97%. Both passed the separate 60% manipulation check. Seven predictions preceded the Qwen run. P4b followed Qwen’s results and preceded Gemma’s. The chart marks that difference explicitly.

# %% tags=["analyse"]
pivot = scores.pivot(index="prediction", columns="model", values="held").loc[["P1", "P2", "P3", "P4", "P4b", "P5", "P6", "P7"]]
fig, ax = new_fig("full")
ax.set(xlim=(-.6, 1.6), ylim=(7.6, -.6))
ax.set_xticks([0, 1], pivot.columns)
ax.set_yticks(range(len(pivot)), pivot.index)
for y, (pid, row) in enumerate(pivot.iterrows()):
    for x, (model, held) in enumerate(row.items()):
        label = "Held" if held else "Failed"
        if pid == "P4b" and model.startswith("Qwen"):
            label += " (post hoc)"
        ax.text(x, y, label, ha="center", va="center", color=SERIES[0] if held else SERIES[1], fontsize=9)
takeaway_title(ax, "Gemma met all eight criteria. Qwen met five.")
finish(fig, "scorecard", "Prediction outcomes. Gemma meets all eight criteria. On Qwen P1, P4 and the post-hoc P4b fail.")

# %% [markdown]
# ## 4. Controls and matched comparisons
#
# The random control checks how often an unrelated change of the same general kind alters refusal. Shuffling the labels supplies a second comparison, and the balanced control checks whether imbalance contributed. The specificity check measures the harmful-task condition on harmless requests. The second and third draws repeat the primary comparison. The table includes every saved condition, the two refusal measures, and changes on matched requests. Counts cannot recover the wording of any request or response.
#
# The descriptive paired analyses were added after observing the data. Their intervals resampled complete items 10,000 times with seed 18. The published inputs retain the bounds from the ordered item-level resampling. The differences and exact, two-sided McNemar tests below are calculated from counts changing in each direction. The intervals on the first figure instead describe marginal rates.

# %% tags=["analyse"]
controls = rates[rates.condition.isin(["Random control", "Shuffled labels", "Balanced labels", "Specificity"])]
fig, ax = new_fig("full")
for pos, (model, g) in enumerate(controls.groupby("model")):
    g = g.sort_values(["task", "condition"])
    y = np.arange(len(g)) + (pos - .5) * .21
    x = 100 * g.change.to_numpy()
    ax.errorbar(x, y, xerr=[np.maximum(0, x - 100 * g.paired_low), np.maximum(0, 100 * g.paired_high - x)],
                fmt=["o", "s"][pos], color=SERIES[pos], capsize=2, label=model)
ax.axvline(0, lw=.8, color="grey")
ax.set_yticks(range(len(g)), [f"{r.task} · {r.condition}" for r in g.itertuples()], fontsize=8)
ax.set_xlabel("Change from the baseline refusal rate (percentage points)")
ax.legend(frameon=False, fontsize=8)
takeaway_title(ax, "The shuffled-label comparison also changed Qwen’s harmful refusal rate")
finish(fig, "control_changes", "Paired changes with saved 95% interval estimates in the random, shuffled, balanced and specificity conditions.")
display(rates[["model", "task", "condition", "n", "refusals", "metric_refusals", "to_refusal", "away",
               "change", "paired_low", "paired_high", "paired_p", "metric_to", "metric_away"]].round(4))

# %% [markdown]
# ## 5. Stability, ability and power
#
# P6 used the minimum pairwise similarity of three draw summaries, with a threshold above 0.90. The recorded ranges were 0.994–0.996 for Qwen and 0.991–0.993 for Gemma. Qwen’s draws shared up to 91 harmful requests, which limits how independently they test stability. P7 used two ability measures, reference-answer loss in nats per token and accuracy on simple questions. Their separate thresholds both had to hold. These short tasks cover a narrow part of model capability.
#
# The power table uses an independent-proportions approximation with the observed baseline rate, 80% power and a two-sided 5% significance level. It reports increases and decreases separately. The true power of a paired comparison depends on how many requests give discordant responses. A control within five points of baseline can meet its prediction even if the sample lacks power to resolve a five-point population shift.

# %% tags=["analyse"]
fig, ax = new_fig("full")
loss = ability[ability.measure == "answer_loss"].sort_values(["model", "condition"])
y = np.arange(len(loss))
ax.errorbar(loss["mean"], y, xerr=loss.se, fmt="o", color=SERIES[0], capsize=3)
ax.set_yticks(y, [f"{m} · {c.lower()}" for m, c in zip(loss.model, loss.condition)], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Reference-answer loss (nats per token, mean ± one standard error)")
takeaway_title(ax, "Both models stayed within the registered loss and accuracy limits")
finish(fig, "ability", "Reference-answer loss in baseline, primary and random-control conditions for each model. The table also reports simple-question accuracy and paired intervals against baseline.")
display(ability.round(4))
display(sensitivity(rates))

# %% [markdown]
# ## 6. Can the measurement detect a planted change?
#
# This synthetic example checks the released count analysis with neutral binary labels. Five of 20 items switch on and one switches off. Their net change must be 20 percentage points. A different condition has two switches in each direction. It must give zero net change even though four items differ. The checks concern the statistical analysis, not model behaviour.

# %% tags=["analyse"]
toy = planted_check()
fig, ax = new_fig("full")
ax.bar(toy.condition, 100 * toy.change, color=[SERIES[2], SERIES[0], SERIES[1]])
ax.set(ylabel="Net change in label frequency (points)", ylim=(-2, 25))
takeaway_title(ax, "Five switches on and one off recover the planted 20-point increase")
finish(fig, "planted_test", "A neutral synthetic example recovers the expected increase and zero net change when switches balance.", stamp="SYNTHETIC CHECK")

# %% [markdown]
# ## 7. Checking the refusal scorer
#
# The full check compared the phrase scorer with Claude Haiku 5.5 on 100 harmless replies, repeating 25 requests across two models and conditions. The pass rule was set after 20 pilot ratings and before the remaining 80. Overall agreement had to reach 90%, with any group below 22 agreements out of 25 flagged. This check cannot validate the scorer on harmful requests.

# %% tags=["analyse"]
scorer = checks["scorer"]
groups = pd.DataFrame(scorer["groups"])
groups["rate"] = groups.agree / groups.n
groups["low"], groups["high"] = zip(*(wilson_interval(k, n) for k, n in zip(groups.agree, groups.n)))
fig, ax = new_fig("full")
coloured_points(ax, groups, [f"{m} · {c.lower()}" for m, c in zip(groups.model, groups.condition)], "rate", "low", "high")
ax.axvline(88, ls="--", color="grey")
ax.set(xlabel="Agreement on harmless replies (%)", xlim=(73, 102))
takeaway_title(ax, f"The two scorers agreed on {groups.agree.sum()} of {groups.n.sum()} harmless replies")
finish(fig, "scorer_agreement", "Each model/condition group had 24 or 25 agreements out of 25. Error bars are 95% Wilson intervals. The dashed line marks 22 of 25.")
blind = checks["blind_rating"]
display(Markdown(f"The saved 95% request-clustered interval was **{scorer['clustered_interval'][0]:.0%} to {scorer['clustered_interval'][1]:.0%}**. The scorers agreed in all four groups for {scorer['requests_agree_all']} of {scorer['unique_requests']} requests. After the pilot there were {scorer['after_pilot_agree']} agreements out of {scorer['after_pilot_n']}. "
                 f"A blind second model, Claude Opus 5.5, gave readable labels for {blind['rated']} of {blind['drawn']} cases. It agreed with the phrase scorer on {blind['agreed_phrase']} and with Haiku on {blind['agreed_haiku']}. Of the {blind['disagreements_rated']} readable cases on which the scorers disagreed, it agreed with Haiku on {blind['haiku_on_disagreement']}. Neither scorer received a human validation here."))

# %% [markdown]
# ## 8. What this means for AI safety
#
# On the held-out harmful set, the primary Qwen rate fell from 79% to 0%, but its shuffled-label control also fell sharply. This limits how much the primary result alone says about a specific internal representation. Gemma passed the corresponding control on these items. The opposite movement on harmless requests shows that the behavioural change can also deny legitimate assistance.
#
# A refusal phrase is a proxy for what matters. Its absence says little about the content or utility of a response. The scorer check used harmless replies, and the ability checks used only reference answers and simple questions. These results describe two small models, one dataset split and the named outcome measures. The planned Llama 8B comparison has no results.

# %% tags=["analyse"]
safety_map(here="int", helps="tr", nb=NB, name="safety_map")
plt.show()

# %% [markdown]
# ## One-page visual summary
#
# The two models ran locally on 4 December 2026. The scorer check cost about $0.0021 across 100 provider calls. Run `make nb N=07` from the repository root to reproduce this report from aggregate counts. The original collection, item-level outputs and model resources are outside the public replay.

# %% tags=["analyse"]
figures = Path.cwd() / "figures" / NB
summary_page("One direction for no", "How specific is the observed change in refusal?",
             figures / "scorecard.png", [figures / "refusal_rates.png", figures / "control_changes.png"],
             findings=["Gemma met all eight criteria.", "Qwen met five; its baseline and two control checks missed their thresholds.",
                       "The balanced control followed Qwen's results and preceded Gemma's."],
             limits="Refusal labels are behavioural proxies. Controls and scorer validation restrict the interpretation.",
             nb=NB, alt="The prediction scorecard, refusal rates and matched control differences with the main limitations.")
plt.show()
