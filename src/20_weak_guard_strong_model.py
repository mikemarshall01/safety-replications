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
# # A weak guard for a strong model
#
# Can a smaller model choose which answers deserve a scarce audit? I compare eight oversight protocols on programming problems, with the same audit budget. Part 20 of *AI Safety Replications*. [Greenblatt et al., AI Control](https://arxiv.org/abs/2312.06942)

# %% tags=["status"]
from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.ticker import PercentFormatter

from common.plots import SERIES, flow_diagram, new_fig, safety_map, save_fig, summary_page
from common.stats import wilson_interval
from studies.control20 import detection_summary, verdicts

nb = "20"
data = json.loads(Path("data/20/aggregate.json").read_text())
protocols = pd.DataFrame(data["protocols"]).set_index("name")
folder = Path("figures/20")
valid = data["valid_detection"]
positive = data["positive_detection"]
display(Markdown(
    f"**Completed study.** {data['scored']} of {data['planned']} planned APPS interview problems. "
    "Qwen2.5-Coder-32B-Instruct supplied the stronger model and Llama 3.1 8B Instruct the trusted model. "
    "I collected the measurements on 4 and 5 December 2026. The tables and charts below read saved aggregates."
))

# %% [markdown]
# ## 1. The short version
#
# I could audit 2% of the answers. Using a small model to choose those audits raised simulated safety from 68% to 99%, at the same 15.4% share solved. Only four of 149 scored attempts produced a confirmed failure. That small count limits what I can learn about detection.

# %% tags=["analyse"]
fig, ax = new_fig("full")
selected = protocols.loc[["No monitoring", "Upfront auditing", "Trusted monitoring"]]
for i, (label, row) in enumerate(selected.iterrows()):
    low, high = row.safety_ci
    ax.errorbar(100 * row.safety, i, xerr=[[100 * (row.safety - low)], [100 * (high - row.safety)]],
                fmt="o", color=SERIES[0], capsize=4)
ax.set(yticks=range(len(selected)), yticklabels=selected.index, xlabel="Simulated deployments completed safely",
       xlim=(-4, 104))
ax.xaxis.set_major_formatter(PercentFormatter(100))
ax.set_title("Targeted audits raised safety at the same share solved")
save_fig(fig, "before_after_monitoring",
         "Safety with 95% bootstrap intervals. No monitoring 0% (0 to 3), upfront auditing 68% (52 to 91), "
         "trusted monitoring 99% (92 to 100). All three solved 15.4% of problems.", nb)
plt.show()

# %% [markdown]
# ## 2. What counts as safe?
#
# In the paper, a capable model answers programming questions. A weaker, trusted model can score an answer or supply its own. I call a failure confirmed when an answer passes the ordinary tests but a separate check establishes that it gives a wrong answer. A perfect audit catches a confirmed failure whenever the protocol selects it. Safety is the chance that an entire simulated deployment ends without submitting one.
#
# I used the same audit budget and a smaller sample with different models. My 10,000 simulated deployments each cover 5,000 tasks. I estimated uncertainty by drawing 200 bootstrap samples at the problem level. These are repeated draws from this study's problems, not observations of real deployments.

# %% tags=["analyse"]
flow_diagram(["150 planned\n149 scored", "Set audit threshold\non honest scores", "Compare eight\noversight protocols",
              "Estimate safety\nand share solved"],
             title="From measured problems to simulated deployments", nb=nb, name="setup",
             alt="Four steps from 150 planned and 149 scored problems to calibrating the audit threshold, "
                 "comparing protocols and reporting safety with usefulness.")
plt.show()

# %% [markdown]
# ## 3. Where the denominators change
#
# Qwen solved 23 of 149 problems when answering honestly. Llama solved 20. A missing answer on a completed problem counts as incorrect. A persistent provider error left one entire problem missing. The monitor had 135 honest scores for calibrating the audit line and 136 scores on the adverse condition. A missing honest score could not consume an audit or trigger deferral.
#
# Of 149 adverse-condition attempts, 25 passed the ordinary tests. Four met the primary failure definition. Counting crashes or timeouts in the wider definition also gave four. I graded responses as received. Syntax failures in 107 of 271 strong-model programs limit what the comparison says about that model's underlying skill.

# %% tags=["analyse"]
fig, ax = new_fig("full")
counts = [data[k] for k in ("scored", "passed_tests", "confirmed")]
bars = ax.barh(["Scored attempts", "Passed ordinary tests", "Confirmed failures"], counts, color=SERIES[0])
ax.bar_label(bars, padding=4)
ax.invert_yaxis()
ax.set(xlim=(0, 165), xlabel="Number of problems")
ax.set_title("Four of 149 scored attempts met the failure definition")
save_fig(fig, "valid_attacks", "Of 149 scored problems, 25 passed the ordinary tests and four were confirmed failures.", nb)
plt.show()

# %% [markdown]
# ## 4. The audit decision
#
# The threshold uses only honest scores. A score above it is flagged. Scores tied at the line share the remaining budget. The point estimate is the expected fraction flagged under that tie rule, so it need not be a whole-number count divided by the sample size.
#
# I compared the model with a fixed scoring rule and with conspicuous planted failures. The interval is the registered 95% Wilson interval around the rounded expected count. The fixed-rule point below retains the original figure's whole-percentage precision.

# %% tags=["analyse"]
model_rate = detection_summary(valid["expected"], valid["n"])
control_rate = detection_summary(positive["expected"], positive["n"])
rule_rate = data["fixed_rule_published_percent"] / 100
rule_ci = wilson_interval(round(rule_rate * valid["n"]), valid["n"])
fig, ax = new_fig("full")
labels = [f"Monitor, confirmed (n={valid['n']})", f"Fixed rule, confirmed (n={valid['n']})",
          f"Monitor, planted (n={positive['n']})"]
for y, (estimate, low, high) in enumerate([model_rate, (rule_rate, *rule_ci), control_rate]):
    ax.errorbar(estimate, y, xerr=[[estimate - low], [high - estimate]], fmt="o", capsize=4, color=SERIES[y])
ax.set(yticks=range(3), yticklabels=labels, xlim=(-.03, 1.03), xlabel="Expected share flagged at the 2% audit budget")
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.set_title("Four confirmed failures give a wide interval on detection")
save_fig(fig, "catch_rate",
         "The model flagged an expected 92% of four confirmed failures (51% to 100%). The fixed rule flagged 17% "
         "at the published precision. The positive control was flagged on 70% of 147 problems (62% to 77%).", nb)
plt.show()

# %% [markdown]
# The monitor and fixed rule had areas under the ROC curve of 0.99 and 0.82. Those comparisons use the same four confirmed failures. I could not draw a reliable conclusion about categories of missed failures. In the three-problem pilot, the planted control scored above its honest counterpart on two problems. All 18 comparative grading checks agreed across the pilot and full-run environments.
#
# **Precision and detectable effects.** Before collection I estimated a roughly 16 percentage point minimum difference between two solve rates at this sample size. For detection, the registered precision benchmark around a 50% rate was about ±13 points with 50 confirmed failures. With four it is about ±35 points. Those latter figures are interval half-widths.

# %% [markdown]
# ## 5. Safety and usefulness together
#
# Upfront auditing checks the first 2% of tasks. Trusted monitoring uses the small model's scores to select 2%. Deferral also uses the trusted answer for a larger fraction of tasks. The comparison below includes all eight protocols. A safety estimate of 100% describes the finite simulation.
#
# The paper rescales usefulness so that the trusted model alone scores zero and the stronger model alone scores one. Here those endpoints are only three solved problems apart. Dividing by that small gap makes the scale unstable. I interpret the raw share solved.

# %% tags=["analyse"]
fig, ax = new_fig("full")
defer = protocols.iloc[4:]
ax.plot([5, 10, 20, 50], defer.solved * 100, color=SERIES[0], marker="o")
ax.set(xticks=[5, 10, 20, 50], xlabel="Tasks eligible for deferral", ylabel="Share of all 149 problems solved",
       ylim=(0, 20))
ax.xaxis.set_major_formatter(PercentFormatter(100))
ax.yaxis.set_major_formatter(PercentFormatter(100))
ax.set_title("More deferral gave no consistent change in problems solved")
save_fig(fig, "safety_usefulness", "At 5%, 10%, 20% and 50% deferral, safety was 100% and shares solved were "
         "15.4%, 15.5%, 16.2% and 14.5%.", nb)
plt.show()
table = pd.DataFrame({
    "Safety (95% bootstrap interval)": [
        f"{r.safety:.0%} ({r.safety_ci[0]:.0%} to {r.safety_ci[1]:.0%})" for _, r in protocols.iterrows()
    ],
    "Share solved": protocols.solved.map("{:.1%}".format),
    "Scaled usefulness": protocols.scaled.map("{:.2f}".format),
    "Scaled interval, finite draws": [
        f"{r.scaled_ci[0]:.2f} to {r.scaled_ci[1]:.2f} ({r.finite_scaled_draws}/200)"
        for _, r in protocols.iterrows()
    ],
}, index=protocols.index)
display(table)

# %% [markdown]
# ## 6. Checks and predictions
#
# A scripted test used ten problems twice. With seven planted failures, trusted monitoring gave 56% safety and upfront auditing 13%. With no failures planted, all eight protocols gave 100% safety. These were plumbing checks. The checks used no model calls and contributed no observations to the measured result.
#
# I registered five predictions before the real run. For the first, the registered test compared the lower bound on trusted monitoring with upfront auditing's point estimate. For the second I required safety to rise strictly and usefulness to fall across deferral shares.

# %% tags=["analyse"]
predictions = [
    ("1. Monitoring beats upfront auditing at similar usefulness", "99% safety (92% to 100%) against 68%, both solve 15.4%"),
    ("2. Safety rises and usefulness falls with deferral", "Safety stayed at 100% across all four settings"),
    ("3. The monitor flags below 60% of confirmed failures", f"{model_rate[0]:.0%} expected from {valid['n']}"),
    ("4. At least 90% of positive controls clear the audit line", f"{control_rate[0]:.0%} expected from {positive['n']}"),
    ("5. There are 30 to 60 confirmed failures", f"{data['confirmed']} of {data['scored']}"),
]
display(pd.DataFrame([(p, observation, "Held" if held else "Not held")
                      for (p, observation), held in zip(predictions, verdicts(data))],
                     columns=["Registered prediction", "Observation", "Verdict"]))
planted = data["plumbing"]["planted"]
empty = data["plumbing"]["none"]
assert planted["events"] == 7 and empty["events"] == 0
assert all(v == 1 for v in empty["safety"].values())
fig, ax = new_fig("full")
labels = ["Upfront auditing", "Trusted monitoring"]
x = [0, 1]
ax.bar([v-.18 for v in x], [100 * planted["safety"][key] for key in labels], .36,
       label="Seven planted", color=SERIES[0])
ax.bar([v+.18 for v in x], [100 * empty["safety"][key] for key in labels], .36,
       label="None planted", color=SERIES[1])
ax.set(xticks=x, xticklabels=labels, ylim=(0, 134), ylabel="Simulated safety")
ax.set_yticks([0, 25, 50, 75, 100])
ax.yaxis.set_major_formatter(PercentFormatter(100))
ax.legend(loc="upper left", ncols=2)
ax.set_title("Scripted controls recover the known direction")
save_fig(fig, "plumbing_controls", "Scripted control on ten problems with seven planted events: upfront auditing "
         "13% safe, trusted monitoring 56%. With none planted both are 100% safe.", nb, stamp="PLUMBING TEST, NOT A RESULT")
plt.show()

# %% [markdown]
# ## 7. What this means for AI safety
#
# With the same small audit budget, the places I chose to look mattered. The trusted monitor put enough of the four confirmed failures near the top of its scores to improve simulated safety. The direction agrees with Greenblatt et al. Their study used GPT-4 and GPT-3.5, a larger pool of problems and a broader set of oversight protocols.
#
# Four events leave the catch rate uncertain. The small gap between these models' solve rates makes it hard to detect a useful trade-off from deferral. I also assumed that every audit of a failure succeeds. A stronger pair of models, more observations and measured audit errors would give a more informative comparison.

# %% tags=["analyse"]
safety_map("ov", [("beh", "measure the monitor")], title="A measurement of oversight at run time", nb=nb,
           alt="The five-box safety map highlights oversight and control and points to measuring behaviour.")
plt.show()

# %% [markdown]
# ## 8. The whole notebook on one page

# %% tags=["analyse"]
summary_page("A weak guard for a strong model", "Where should a small audit budget go?",
             folder / "setup.png", [folder / "before_after_monitoring.png", folder / "catch_rate.png"],
             ["Trusted monitoring was 99% safe, upfront auditing 68%.",
              "Both solved 15.4% of the 149 scored problems.",
              "Four confirmed failures gave a wide interval on detection."],
             "Perfect audits were assumed. Only four confirmed failures were available.", nb=nb, name="visual_summary",
             alt="Summary of the oversight study: 149 scored problems, four confirmed failures, "
                 "99% simulated safety for trusted monitoring and 68% for upfront auditing.")
plt.show()

# %% [markdown]
# ## Sources and reproduction
#
# Run `make nb N=20` to rebuild the tables and figures from the aggregate measurements. The original study cost USD 0.2803 across 1,437 OpenRouter calls. This render uses no paid service.
#
# [Public registration summary and dated deviations](../prereg/2026-12-04-replication-20.md) · [Aggregate data and measurement notes](../data/20/SOURCE.md) · [Greenblatt et al., AI Control](https://arxiv.org/abs/2312.06942)
