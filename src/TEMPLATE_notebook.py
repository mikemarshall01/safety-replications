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
# Template for every Safety replications notebook.
# Copy to src/0N_name.py. Same headings, same order. Delete these comment lines.
# Rules: one idea per cell (25 lines at most); a "What this cell does:" line before each code cell; one or two
# plain sentences under every figure; first mention of an idea gets a Concept box; collect cells (slow, cached to
# data/0N/) are separate from analyse and plot cells (tag cells collect or analyse); plot cells read saved data and never simulate;
# a missing cache file stops the notebook unless BUILD_CACHE=1; collect cells print file hashes; every figure goes through
# save_fig(..., alt=...), with stamp="PILOT, NOT A FINDING" on any figure drawn from pilot data; titles state the finding.
# Concept boxes start with <a id="concept-name"></a> so the glossary links work in Jupyter and on GitHub. Define every term at first use.
# Put cost tables, data-flow diagrams and re-run commands in an Appendix after the glossary, not in the main story.

# %% [markdown]
# # Title
#
# **One-line question.**
#
# Part N of *Safety replications*. Replicates [Paper title](https://arxiv.org/abs/XXXX.XXXXX) (Authors, year).

# %% tags=["status"]
# Status box: models, sample sizes, trials (not seeds), run date, cost, commit. Read from data/0N/run_info.json.

# %% [markdown]
# ## 1. The short version
# Three sentences on what I found, each pointing to an output cell. One line on what this does not show. Key figure.

# %% [markdown]
# ## 2. The experiment in one picture
# flow_diagram(...) or concept_map(...), then "how to read this picture".

# %% [markdown]
# ## 3. Why I care
# The worry, how it connects to my research, a before and after visual, a concept map. Concept boxes for new ideas.
#
# #### Concept: name
#
# > **What it is:** ...
# > **How I use it:** ...
# > **Why it matters:** ...

# %% [markdown]
# ## 4. The paper I am replicating
# Original link first (arXiv abstract page). What they did, what they found, what I changed and why.

# %% [markdown]
# ## 5. Question, predictions, controls
# The question as a number. Predictions written before the run (the first commit with this cell dates them). Controls and the boring explanation each rules out.

# %% [markdown]
# ## 6. Setup
# Config cell (all constants and named seeds), LIVE = False, guard.dry_run(plan) printed.

# %% [markdown]
# ## 7. Data
# Three examples as show_transcript boxes, then checks, then a data overview chart.

# %% [markdown]
# ## 8. Does the pipeline work?
# Scripted or simulated data with a planted answer: find it when planted, report nothing when not.

# %% [markdown]
# ## 9. The real run
# Loads the cache unless LIVE. Data flow diagram. Collect cells save to data/0N/.

# %% [markdown]
# ## 10. Checking the grader
# Only if there is a judge: agreement with hand labels.

# %% [markdown]
# ## 11. Results
# Charts with takeaway titles, intervals, and the smallest detectable effect. Key figure saved with key=True.

# %% [markdown]
# ## 12. Trying to break it
# Controls and ablations.

# %% [markdown]
# ## 13. What I found
# Numbered, each with its number and interval, generated from the saved tables.

# %% [markdown]
# ## 14. What this does not show
# Limits, plainly.

# %% [markdown]
# ## 15. What I would do next, and how to re-run
# Cost, time, commands.

# %% [markdown]
# ## 16. What this means for AI safety
# What the result tells us; how far it generalises (honest about scale); what it lets us do (eval sizes, monitoring,
# link to the programme); 3 to 5 open questions with original links and one next experiment; one small visual.

# %% [markdown]
# ## Glossary
# One plain sentence per term, each linking to its Concept box.

# %% [markdown]
# ## One-page visual summary
# summary_card(...) drawn from the saved tables, with the key figure in the middle (Part B only after the full run).

# %% [markdown]
# ## Appendix: reproduce
# Dry-run cost table (ignore_ledger=True so it is the same on every machine), data-flow concept map, commands.
