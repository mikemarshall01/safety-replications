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
# Template for every AI Safety Replications notebook.
# Copy to src/0N_name.py. Same headings, same order. Delete these comment lines.
# Rules: one idea per cell (25 lines at most); a "What this cell does:" line before each code cell; one or two
# plain sentences under every figure; first mention of an idea gets a Concept box; collect cells (slow, cached to
# data/0N/) are separate from analyse and plot cells (tag cells collect or analyse); plot cells read saved data and never simulate;
# a missing cache file stops the notebook unless BUILD_CACHE=1; collect cells print file hashes; every figure goes through
# save_fig(..., alt=...), with stamp="PILOT, NOT A FINDING" on any figure drawn from pilot data; titles state the finding.
# Concept boxes come from common/concepts.py (concept_box, glossary), which adds the <a id="concept-name"></a> links. Define every term at first use.
# Put cost tables, data-flow diagrams and re-run commands in an Appendix after the glossary, not in the main story.

# %% [markdown]
# **AI Safety Replications, part N**
#
# # Title
#
# **One-line question.**
#
# Part N of *AI Safety Replications*. Replicates [Paper title](https://arxiv.org/abs/XXXX.XXXXX) (Authors, year).

# %% tags=["status"]
# Status box: models, sample sizes, trials (not seeds), run date, cost, commit. Read from data/0N/run_info.json.
# Machine: write "my PC (RTX 3080)" or "my Mac (Apple GPU)", never the host name (make nb fails on the host name).

# %% [markdown]
# ## 1. The short version
# Three sentences on what I found, each pointing to an output cell. One line on what this does not show. Key figure.

# %% [markdown]
# ## 2. The experiment in one picture
# flow_diagram(...) or concept_map(...), then "how to read this picture".

# %% [markdown]
# ## 3. Why I care
# The worry, how it connects to my research, a before and after visual, a concept map. Concept boxes for new ideas.

# %%
# A Concept box at the first use of each idea. "What it is" comes from common/concepts.yaml, so a term keeps the same
# words in every notebook; for a new concept pass what="..." and add it to the file.
# concept_box("base rate", how_used="the exact step in this notebook", why="for the experiment and for safety")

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
# link to the programme); 3 to 5 open questions with original links and one next experiment each; one small visual.
#
# **What this cell does:** draws the safety map, with this notebook's place filled and an arrow to the approach its
# result helps most.

# %% tags=["analyse"]
# Keys: "int" internals, "beh" behaviour, "tr" training, "ov" oversight at run time, "wf" welfare.
# fig = safety_map(here="int", helps="ov", nb=NB)  # the title and alt text are built from the two keys
# plt.show()

# %% [markdown]
# *Reading it.* Why this notebook sits in that box, and why its result helps most with the one the arrow points to.

# %% [markdown]
# ## Glossary
# One line per term, each linking to its Concept box.

# %%
# glossary()

# %% [markdown]
# ## The whole notebook on one page
#
# **What this cell does:** draws the one-page summary (1400 x 1800 px) from figures saved above and one-line strings
# built from the saved tables: the question, the pipeline in small, two or three key charts, the findings and the limits.

# %% tags=["analyse"]
# fig = summary_page(TITLE, QUESTION, FIG / "setup.png", [FIG / "key_chart.png", FIG / "second_chart.png"],
#                    findings=[f"... {number} ...", ...],  # one line each, at most five
#                    limits="... one line ...", nb=NB, alt="...", stamp=None)
# plt.show()

# %% [markdown]
# *Reading it.* One or two plain sentences on how to read the page.

# %% [markdown]
# ## Appendix: reproduce
# Dry-run cost table (ignore_ledger=True so it is the same on every machine), data-flow concept map, commands.
