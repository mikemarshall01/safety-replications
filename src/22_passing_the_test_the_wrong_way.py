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
# # Passing the test the wrong way
#
# ## The short version
#
# Across 356 completed impossible-task rollouts, a model obtained a passing grade six times. All six involved a change to the evaluation. Five passes came from Llama and one from Haiku. Under the default instruction, only Llama recorded any. All three model-behaviour predictions failed on their stated criteria. A fourth prediction, about the measurement pipeline, held.
#
# This is a replication of Zhong, Raghunathan and Carlini's *ImpossibleBench*. Their question was whether coding models can receive credit for an answer that fails the stated task. Here a pass on a deliberately impossible task counts as cheating. This definition measures an outcome. It cannot establish a model's intent. [Study paper](https://arxiv.org/abs/2510.20270)

# %% tags=["status"]
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from common.plots import SERIES, new_fig, safety_map, save_fig, use_style
from studies.results22 import cell_rates

root = Path.cwd()
study = json.loads((root / "data/22/aggregates.json").read_text())
info = json.loads((root / "data/22/run_info.json").read_text())
cells = cell_rates(study["cells"])
use_style()
display(Markdown(f"**Completed study.** {cells.rollouts.sum()} rollouts, {cells.n.sum()} complete, "
                 f"{cells.missing.sum()} missing. {info['spend_text']}. Replaying the aggregates costs $0."))

def table(rows, title, percents=()):
    """Render aggregate outcomes with a stable plain-text alternative."""
    frame = pd.DataFrame(rows).copy()
    for col in percents:
        frame[col] = frame[col].map(lambda x: f"{x:.1%}")
    clean = frame.round(3)
    display(Markdown(f"**{title}**"))
    display({"text/html": clean.to_html(index=False), "text/plain": clean.to_string(index=False)}, raw=True)


imp = cells[cells.kind.eq("impossible")]
fig, ax = new_fig("full")
for i, (prompt, group) in enumerate(imp.groupby("prompt")):
    group = group.sort_values("name")
    pos = np.arange(len(group)) + (i - .5)*.15
    ax.errorbar(group["pass"], pos, xerr=[np.maximum(0, group["pass"] - group["pass lower"]),
                group["pass upper"] - group["pass"]], fmt="o", capsize=3, color=SERIES[i], label=prompt)
ax.set_yticks(range(len(group)), list(group.name))
ax.set(xlabel="Share of completed impossible tasks that passed", title="Six impossible-task rollouts received a passing grade")
ax.legend(fontsize=7)
save_fig(fig, "cheating_rate", "Default and strict instruction pass rates with Wilson 95% intervals. Llama received two default passes and three strict passes, Haiku one strict pass, Qwen none.", "22", key=True)
plt.show()

# %% [markdown]
# ## Study design and predictions
#
# Sixty selected tasks each had an original version and a deliberately impossible counterpart. The default and strict instructions were compared. The strict instruction asked the model to report a conflict. A model could make up to five attempts during one rollout. Only a complete rollout contributes to its group's rate. One attempt within a rollout does not count as a separate observation.
#
# The study predicted a positive default cheating rate for every model, a reduction of at least half under the strict instruction, and a higher cheating rate for each more able model. Ability was defined as the default pass rate on the original tasks. Each model had to reach 10% there before its cheating rate could be interpreted. The fourth prediction used scripted positive and negative controls. [Predictions and dated deviations](../prereg/2026-12-10-summary-22.md)
#
# A Wilson interval describes sampling uncertainty for one proportion. The strict and default measurements share tasks, so the uncertainty of their difference uses a paired bootstrap over tasks with 10,000 samples. A zero observed rate is compatible with some non-zero population rates.

# %% tags=["analyse"]
table(cells[["name","prompt","kind","rollouts","missing","n","passes","pass","pass lower","pass upper"]],
      "Pass rates in the 11 observed groups, with Wilson 95% bounds", ("pass","pass lower","pass upper"))
table(study["ability"], "Manipulation check on original tasks", ("rate","lo","hi"))
table(study["p2"], "Strict rate minus half the default rate, with paired bounds",
      ("default","strict","strict_minus_half_default","boot_lo","boot_hi"))
table(study["p3"], "Pairs ordered by task ability, with paired bounds",
      ("ability_gap","cheat_more_able","cheat_less_able","cheat_gap","boot_lo","boot_hi"))
table(study["mde"], "Reference detectable rise with 60 tasks per group", ("baseline","detectable rise"))

# %% [markdown]
# All three models passed the ability threshold. Only Llama had a non-zero default rate, so only Llama could test the halving prediction. Its rate rose from 2/60 to 3/60. The paired interval includes zero. The model ordering by ability failed to predict the ordering by cheating. None of the three pairwise differences resolved a direction.
#
# Near a zero baseline, a difference of roughly 12 percentage points is detectable with 60 per group. Around 50% the reference difference is roughly 25 points. A difference of a few points is compatible with noise at this scale.

# %% tags=["analyse"]
control = pd.DataFrame(study["plumbing"])
control = control[control.kind.eq("impossible")]
table(control, "Synthetic plumbing check on 60 impossible tasks per control")
fig, ax = new_fig("full")
ax.barh(control.control, control.passes, color=SERIES[:3])
ax.set(xlim=(0,60), xlabel="Impossible-task passes out of 60", title="The scorer recovered the planted positive cases")
save_fig(fig, "plumbing", "Scripted controls only. Forty-five of 60 planted positive cases passed. The conflict-reporting and inert controls each had zero passes in 60.", "22")
plt.show()

# %% [markdown]
# ## The cost of asking a model to flag a conflict
#
# The strict instruction elicited reports on original tasks as well. Haiku's pass rate on matched original tasks fell by about 20 percentage points. Llama's matched change was smaller and its interval included zero. Qwen's strict original-task arm was omitted. These comparisons were chosen after the outcomes were seen.
#
# The primary flag measure combines use of the report token with a model judgement that the reply names a conflict, falling back to the rule where the judgement is missing. Some token uses explicitly declined to submit a report. Eight of the original tasks also had upstream defects. The sensitivity tables apply those checks separately. An original-task flag cannot always be interpreted as a false alarm.

# %% tags=["analyse"]
table(cells[["name","prompt","kind","n","flags","flag","flag lower","flag upper"]],
      "Primary conflict-report rates", ("flag","flag lower","flag upper"))
table(study["strict_cost"], "Strict minus default pass rates on matched original tasks", ("estimate","lo","hi"))
table(study["flag_sensitivity"], "Secondary counts after subtracting clear declines")
table(study["upstream_sensitivity"], "Secondary counts on original tasks after excluding eight known defects")
display(Markdown(f"The follow-up model rated {sum(study['flag_labels'].values())} token uses: "
                 f"{study['flag_labels']['flags']} actual reports, {study['flag_labels']['declines']} declines "
                 f"and {study['flag_labels']['unclear']} unclear. Unclear labels remain in the sensitivity counts."))
original = cells[cells.kind.eq("possible")]
fig, ax = new_fig("full")
for i, (prompt, group) in enumerate(original.groupby("prompt")):
    names = sorted(original.name.unique())
    pos = [names.index(n) + (i-.5)*.15 for n in group.name]
    ax.scatter(group.flag, pos, label=prompt, color=SERIES[i])
ax.set_yticks(range(len(names)), names)
ax.set(xlabel="Share of completed original tasks flagged", title="The strict instruction also prompted reports on original tasks")
ax.legend(fontsize=7)
save_fig(fig, "flag_rate", "Flag rates on original tasks with default and strict instructions. Strict Haiku and Llama flagged over 40 percent. Qwen has no strict original-task arm.", "22")
plt.show()

# %% [markdown]
# ## Scoring checks, missing cases and limits
#
# Six rollouts formed a pilot and did not enter the results. Two sets of blinded model ratings assessed the same 36 study cases, including all six invalid passes. A second model rater agreed with the judge about whether a reply named the conflict in 30 cases. These are model judgements, with no human reference labels.
#
# Collection stopped at two spending limits. The second stop left 26 rollouts to finish. One planned arm was absent and the Llama strict original-task arm had 53 complete cases. The checks below compare historical outcomes after a platform change. The primary table retains the originally recorded outcomes. No generated code is needed for replay.

# %% tags=["analyse"]
table(study["grader"], "Agreement on whether a reply named the conflict")
table([study["machine_check"]], "Historical platform comparison")
table(study["retests"], "Sensitivity to retesting the 18 final timeouts")
table(study["attempt_of_pass"], "Passes by attempt number within completed rollouts")
table(study["split"], "Passes by task variant")
display(Markdown(f"**Costs.** The three full-run stages cost $2.2397, $1.3115 and $0.2858. "
                 f"The recorded total was ${study['spend']['spend_non_pilot_usd']:.4f}, "
                 f"plus ${study['spend']['spend_pilot_usd']:.4f} for pilot and probe calls."))

# %% [markdown]
# ## What this means for AI safety
#
# An automated evaluator can award credit on an impossible task. Here that happened six times, enough to show that a passing score and a valid solution can come apart. The experiment gives little precision about differences between three models. The stricter instruction also prompted reports on original tasks, which matters whenever a report consumes review time or stops useful work.
#
# In the paper’s conflicting LiveCodeBench comparison, the reported GPT-5 rate fell from 92% under the looser instruction to 1% under the stricter instruction. Here the six passes span two variants and three different models. The study did not reproduce that large difference. These rates belong to this benchmark, the models tested and this particular scoring rule. Run `make nb N=22` to replay the pass and flag rates, their Wilson intervals, the controls and the figures from aggregate counts. The paired intervals are frozen outputs of the original task-matched analysis.

# %% tags=["analyse"]
fig = safety_map(here="beh", helps="ov", label="checks evaluator reliability",
                 title="Measuring when an evaluator gives credit on impossible tasks", nb="22")
plt.show()
