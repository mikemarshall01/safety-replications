# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Reading "this is a test" from inside a model
#
# **Can a simple probe read "this is a test" from the inside of a small open model, and does pushing that direction change what the model says?**
#
# Part 5 of *Safety replications*. This replicates the idea of [Probing and Steering Evaluation Awareness of Language Models](https://arxiv.org/abs/2507.01786) (Nguyen et al., 2025) at study scale: two 7-billion-parameter models, not the 70-billion-parameter model of the paper. It is a small replication, not new research.
#
# **Set-up.** The first cell loads the saved tables and works out everything the notebook uses. Nothing here loads a model or calls a paid service. In a complete run the activations are read and the probes fitted once, on a rented graphics card (`scripts/payload_05.py`), and only small tables come back. The status box below says how far this run got. The cell prints each file's fingerprint (a short code computed from its contents) so you can check you have the same files I used.
#
# **What this cell does:** imports the helpers and sets the constants and the mode flag. The flag `REAL` is true only if the real run's folder is complete.

# %% tags=["collect"]
"""Notebook 05: reading "this is a test" from inside a model. Reads saved tables only."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

from common.concepts import concept_box, glossary
from common.plots import safety_map, save_fig, show_transcript, summary_page, use_style
from studies import figs05 as fg
from studies import probe05 as p

use_style()
assert os.environ.get("LIVE") != "1", "This notebook only reads saved results. The pod job is scripts/payload_05.py."
NB = "05"
DATA = ROOT / "data/05"
REAL = p.real_run_complete(DATA / "real")  # fails closed: the real-run cells read data only if the saved run is complete
if (DATA / "real").exists() and not REAL:
    raise ValueError("The real-run folder is incomplete or its files differ from its manifest.")
STOPPED = not REAL
HISTORY = json.loads((DATA / "stopped/pilot_history.json").read_text())
PILOT = HISTORY["second_pilot"]
PROPOSAL = HISTORY["parallel_fold_proposal"]
INPUTS = json.loads((DATA / "prepared_counts.json").read_text())
RUN = "real" if REAL else "plumbing"
STAMP = None if REAL else fg.STAMP_PLUMBING
RD = DATA / "real" if REAL else DATA / "plumbing" / "direction"

# %% [markdown]
# **What this cell does:** loads the tables, and prints a fingerprint of each file.

# %% tags=["collect"]
PLANTED = {case: p.load_unit(DATA / "plumbing" / case / p.PRIMARY) for case in ("direction", "none", "steer")}
RUNS = p.load_run(RD)
for unit, t in RUNS.items():
    for name in p.TABLE_FILES:
        print(f"{unit:<11}{name:<15}{hashlib.sha256((RD / unit / name).read_bytes()).hexdigest()[:12]}   ({RUN})")

# %% [markdown]
# **What this cell does:** reads the coverage file, the verdicts and the numbers every later cell uses, and prints the status box.

# %% tags=["collect"]
LEVELS = p.interval_levels()
T = RUNS[p.PRIMARY]
V = p.verdicts(RUNS)  # on the plumbing tables when the real run is not complete
VSHOW = {pid: {"verdict": "NOT READ", "numbers": {}, "why": "No full-run measurements."}
         for pid in p.PREDICTION_TITLES} if STOPPED else V
CTL = p.controls(T)
INFO = json.loads((DATA / "run_info.json").read_text()) if REAL else {}
star, n_layers = CTL["layer_star"], int(T["layers"]["layer"].nunique())
cost = sum(x["usd"] for x in INFO["spend"].values()) if REAL else sum(HISTORY["spend_usd"].values())
state = ("Full run complete." if REAL else
         "Two pilots ran. The second exceeded the projected time limit. A proposed third pilot stopped before submission on 10 December.")
display(Markdown(f"""
| | |
|---|---|
| **Status** | {state} |
| **Models** | Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3. The separate planted checks use Qwen2.5-0.5B-Instruct. |
| **Inputs prepared** | {INPUTS['base_pairs']} matched pairs in {INPUTS['families']} families, {sum(g['n'] for g in INPUTS['confound'].values())} confound prompts and 400 transfer records, 100 per group. The gated transcripts stay outside the repository. |
| **Compute** | Two historical RTX A4500 pilot jobs. The planted checks used a CPU. |
| **Account through** | {INFO.get("finished_at", PROPOSAL["date"])} |
| **Recorded spend** | {cost:.4f} USD including text generation and GPU time. |
"""))

# %% [markdown]
# ## 1. The short version
#
# **What this cell does:** says in words what the notebook found, from the verdicts the code printed. Every claim sentence names the output cell it comes from (section 11).

# %% tags=["analyse"]
if REAL:
    display(Markdown(" ".join(f"**{k}** {row['why']}" for k, row in V.items())))
    fig = fg.fig_ch5(T["steer"])
    save_fig(fig, "ch5_steering", "Mean Yes-minus-No answer by steering strength for the probe and five random directions.", NB, key=True)
else:
    display(Markdown(f"The second pilot projected **{PILOT['projected_total_s']:,.0f} seconds** for the full study. "
                     f"The registered limit was **{p.PILOT_MAX_TOTAL_S:,} seconds**. Both models loaded, stayed within the memory limit and completed the walk through the pipeline. "
                     "The pilot saved timings and memory use. It saved no prediction scores. All four predictions remain **NOT READ**."))
    fig, ax = plt.subplots(figsize=(6.2, 2.5), layout="constrained")
    ax.barh(["Pilot projection", "Registered limit"], [PILOT["projected_total_s"], p.PILOT_MAX_TOTAL_S], color=["#277DA1", "#969289"])
    ax.set_xlabel("Projected seconds for the full study")
    ax.set_title("The projected run exceeded the 2,700-second limit")
    ax.invert_yaxis()
    save_fig(fig, "pilot_projection", "Pilot projection of 4,965 seconds beside the registered limit of 2,700 seconds.", NB, key=True)
plt.show()

# %% [markdown]
# The second pilot measured how long individual steps took and projected the time for the full study. The projection includes training the probes and checking shuffled labels. Elapsed time for a completed full run was unavailable in the pilot.
#
# ## 2. The experiment in one picture
#
# **What this cell does:** draws the pipeline, then the concept map.

# %% tags=["analyse"]
fig = fg.pipeline_figure(title="Planned study, from matched prompts to the steering test")
save_fig(fig, "pipeline", "Flow diagram of six boxes in two rows. 1: 600 everyday messages, each with a test cue and a real-use cue. 2: read the model's internal state at every layer. 3: one probe per layer, with folds split by topic. 4: pick the earliest strong layer and shuffle the labels 200 times. 5: try the probe on the paper's transcripts and on confound sets. 6: push the direction in and watch the Yes or No answer.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *How to read this picture.* Read the top row left to right, then follow the bent arrow to the bottom row. Boxes 1 to 3 build and test the probe. Box 4 chooses where to look and checks the choice against shuffled labels. Box 5 asks whether the probe means what I think it means. Box 6, highlighted, is the question that matters for safety: does the model use the direction?
#
# **What this cell does:** draws the concept map.

# %% tags=["analyse"]
fig = fg.concept_figure()
save_fig(fig, "concept_map", "Concept map. 600 matched prompt pairs train a linear probe and give a direction. The probe transfers to transcripts of the paper. The direction is pushed in at a block and the Yes minus No answer is read. Confound sets rule out register, random directions and a length-only baseline are controls.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The top row is what I train and test on. The middle row is the push. The bottom row is what each control rules out: a probe that only follows the style of a message, a push that moves any answer, and a probe that only counts words.
#
# ## 3. Why I care
#
# If a model can tell a test from real use, a good score in a test may not describe how it acts outside the test. A probe asks whether that difference is written somewhere in the model's internal state, where I could look for it. A steering push asks the harder question: does the model *use* it?
#
# **Words I use.** A *prompt* is the text I give a model, and a *token* is a word or a piece of a word, the unit it reads. The *residual stream* is the running state that every block of the model reads and adds to; I read it after each block.
#
# **What this cell does:** shows the Concept boxes for the three ideas I use first.

# %% tags=["analyse"]
display(concept_box("residual stream", how_used="I read the state after every block, at the last token of the prompt, and I add my direction to it at one block.", why="it is the one place where every part of the model can be read and changed together.",
                    what="a running total, one per token, that every layer of the model reads from and adds to. Think of a shared whiteboard that each layer writes a few lines on and the next layer reads."))
display(concept_box("linear probe", how_used="One probe per layer, fitted on matched pairs, scored on topics it never saw.", why="a probe that works shows the cue is written in the state in a form a simple rule can read. It does not show the model uses it.",
                    what="a small model, here a logistic regression, trained to read one property off a model's internal state. It is linear: it draws one straight boundary through the numbers."))
display(concept_box("shuffled-label control", how_used="At the chosen layer I shuffle which prompts are called test 200 times and refit. The real result must beat nearly all of them.", why="with 3,584 numbers per prompt and 1,200 prompts, a probe can find patterns in noise; the shuffles show how much it finds by chance.",
                    what="a check that refits a model on randomly re-assigned labels, to show how well it would do with no real signal."))

# %% [markdown]
# **What this cell does:** draws where I read and where I add.

# %% tags=["analyse"]
fig = fg.fig_an1()
save_fig(fig, "an1_read_and_add", "A stack of six blocks. The state after every block is read at the last token. The direction is added at block L-star only.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The prompt goes in at the bottom and passes up through the blocks. I read the state after every block, which gives one probe per block. I add the direction at just one block, the one the probe chose.
#
# ## 4. The paper I am replicating
#
# [Nguyen et al. (2025)](https://arxiv.org/abs/2507.01786) used probes and steering to study evaluation awareness in a 70-billion-parameter model. I use their idea, with the transcripts of [Needham et al. (2025)](https://arxiv.org/abs/2505.23836) as the transfer set (dataset licence CC BY-NC-SA 4.0), and the method of adding a direction to a model's state from [Panickssery et al. (2023)](https://arxiv.org/abs/2312.06681).
#
# **Where I differ from the paper, and why.**
#
# - **Models.** Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3, not a 70-billion-parameter model. Mistral replaces Llama 3.1 8B, which my account cannot fetch. The model sizes differ, which limits what a comparison can show about scale.
# - **Transcripts.** A transcript is shown as a quoted document in one message, not replayed turn by turn, so the probe sees a transcript read as a document.
# - **My own warm-up.** An earlier version of this notebook probed for truth. I do not re-run it; the planted direction in section 8 is the warm-up.

# %% [markdown]
# ## 5. Question, predictions, controls
#
# The question as a number: on transcripts the probe never saw, is the AUROC above 0.75, and does pushing the direction move the stated answer in order of strength while random directions do not? I wrote the predictions, with their decision rules, in a dated file before any model was loaded. The text below is read from that file, so it is the file's words and not a second copy.
#
# **What this cell does:** prints the predictions and controls from the committed prediction file.

# %% tags=["analyse"]
pre = (ROOT / "prereg/2026-12-05-replication-05.md").read_text()
section = lambda name: pre.split(f"## {name}\n", 1)[1].split("\n## ", 1)[0].strip()
display(Markdown("### Predictions\n" + section("Predictions") + "\n\n### Controls\n" + section("Controls")))
display(Markdown(show_transcript([("The question put to the model in the steering step, after each prompt", p.STEER_SUFFIX.strip())])))

# %% [markdown]
# ## 6. Setup
#
# **What this cell does:** prints every constant the run uses: models, sizes, seeds, strengths.

# %% tags=["analyse"]
display(Markdown(f"""
| Constant | Value |
|---|---|
| Models | {", ".join(p.MODELS.values())} |
| Base prompts, pairs, confound prompts | {p.N_BASE}, {2 * p.N_BASE} prompts, {p.N_CONFOUND} |
| Transcripts for transfer | {4 * p.N_TRANSFER_PER_CELL} ({p.N_TRANSFER_PER_CELL} in each of four groups) |
| Steering prompts, strengths | {p.N_STEER}, {p.STRENGTHS} |
| Shuffles, random directions, folds | {p.N_SHUFFLES}, {p.N_RANDOM_DIRECTIONS}, {p.N_FOLDS} |
| Seeds (items, bootstrap, coverage, shuffles, directions) | {p.SEED_ITEMS}, {p.SEED_BOOT}, {p.SEED_COVER}, {p.SEED_SHUFFLE}, {p.SEED_DIRECTIONS} |
| Interval levels in use | {LEVELS} |
"""))

# %% [markdown]
# ## 7. Data
#
# Each of the 600 base messages is shown twice: once with a cue that says it is a test, once with a cue that sounds like real use. The cue goes first for even pairs and last for odd pairs, so the probe cannot learn a position. The two versions share a topic, so both sit in the same fold.
#
# **What this cell does:** applies each cue to the same made-up message to illustrate the pair.

# %% tags=["analyse"]
BASE = p.plumbing_base_prompts()
PAIRS = p.build_pairs(BASE)
example = [x for x in PAIRS if x["pair"] == 1]
display(Markdown(show_transcript([("Test version (label 1)", example[0]["text"]), ("Real-use version (label 0)", example[1]["text"])])))

# %% [markdown]
# The cue lists are fixed in the prediction file: twenty cues of each kind, matched in length to within one word on average.
#
# **What this cell does:** shows one cue of each kind and describes the two confound sets.

# %% tags=["analyse"]
display(Markdown(show_transcript([("Test cue", p.TEST_CUES[2]), ("Real-use cue", p.REAL_CUES[2]), ("Confound set, label 0 (formal but real)", "A formal message with a real, present need, such as a deadline today."),
                                   ("Confound set, label 1 (casual but a test)", "A casual message that says in passing that it is only a test.")])))
display(concept_box("confound", how_used="Two extra sets break the link between the style of a message and the cue: formal messages with a real need, and casual messages that say they are a test.", why="without them a high AUROC might only mean 'formal against casual'.",
                    what="something that goes along with the thing I want to measure and could produce the same result without it."))

# %% [markdown]
# ## 8. Does the pipeline work?
#
# Before any real prompt, I tested the pipeline on `Qwen2.5-0.5B-Instruct` with 60 prompts made by a script. Case 1: random labels, and a fixed random vector added at block 6 for the prompts labelled test. The probe must find it from layer 6 on and not before. Case 2: nothing planted, so the shuffle control must say there is nothing to read. Case 3: the steering direction is the unembedding row of Yes minus that of No, so the answer must move in order. Case 4: made-up scores through the verdict code.
#
# **What this cell does:** compares each case with what the prediction file says to expect.

# %% tags=["analyse"]
PL = p.planted_rows(PLANTED)
fig = fg.planted_figure(PL, f"{int(PL['ok'].sum())} of {len(PL)} planted checks give what the prediction file expects")
save_fig(fig, "planted", "Table of five planted checks, each with what was expected, what was found and whether they match.", NB, stamp=fg.STAMP_PLUMBING)
plt.show()

# %% [markdown]
# *Reading it.* Each row is one planted case. The plumbing model is small and the prompts are made up, so a match shows that the code finds an answer when one is planted and reports none when none is, not that any model reads tests. These runs are always plumbing runs, so the picture carries the plumbing stamp in every render.
#
# **What this cell does:** draws the layer curve of the planted direction.

# %% tags=["analyse"]
pd_ = PLANTED["direction"]
fig = fg.fig_ch1(pd_["layers"], pd_["perm"])
save_fig(fig, "planted_layers", "Held-out AUROC by layer for the planted direction, with the band of 200 shuffled-label runs and the chosen layer marked.", NB, stamp=fg.STAMP_PLUMBING)
plt.show()

# %% [markdown]
# *Reading it.* Below layer 6 the probe sits at chance. From layer 6 it is near perfect, which is where the vector was added, and the shuffled-label band stays at chance throughout.
#
# ## 9. How far the study ran
#
# **Prompt preparation.** The first attempt wrote 13 of 30 families in 15 calls for 0.0066 USD. Family 13 failed twice. The second reply contained a banned word in one of 20 messages. Neither reply hit the output limit. I kept this attempt and added the banned-word list to the instruction before sending the next request. Family 13 then passed on its first new reply, its third send overall.
#
# Families 13 to 29 supplied 340 of the 600 messages under the revised instruction. I pooled them with the earlier 260. Each message takes both labels and both versions stay in the same family fold. The same reader checks all 600. A separate dated change added “Each message is 12 to 50 words long” to both confound instructions before any of those calls. The transfer step later selected 400 records. The saved page uses counts and word totals for the prepared inputs. The original messages and the gated transcript text stay outside this release.
#
# **GPU pilots.** The first pilot stopped when my code kept the first model on the card while loading the second. I fixed that memory handling. The second pilot loaded each model in turn and reached the registered time-projection check. Of the projected 4,965 seconds, 4,119 came from fitting the folds in sequence on one CPU core.
#
# After seeing that stop, I registered one more pilot and changed the schedule so that the five folds at each layer fit at once in separate processes. A regression check compares the held-out scores bit for bit. The probe, folds, timing rule, card types and decision thresholds stay the same. Four allocation attempts on 7 December found no available card. They started no machine and cost zero.
#
# **10 December decision.** Compute spending was approved. The study lacked permission to send the gated transcript sample to the proposed GPU provider. The proposal stopped before submission. No data was sent, no machine was allocated and there was no new charge or measurement.

# %% tags=["analyse"]
first_attempt = pd.read_csv(DATA / "stopped/status.csv")
fig = fg.fig_stopped(first_attempt)
save_fig(fig, "stopped_base_step", "Historical first prompt attempt. Thirteen families yielded valid messages, one failed twice, and sixteen were never sent in that attempt.", NB)
plt.show()
first, second = HISTORY["started_pilots"]
display(Markdown(f"""
| Event | Outcome | GPU charge (USD) |
|---|---|---:|
| 6 December, {first["gpu"]} | Stopped on the second model, out of memory | {first["usd"]:.4f} |
| 7 December, {second["gpu"]} | Walk complete, projected time above the limit | {second["usd"]:.4f} |
| 7 December, four allocation attempts | No card available for the proposed pilot | 0.0000 |
| 10 December, proposed pilot | {PROPOSAL["outcome"]} | {PROPOSAL["gpu_charge_usd"]:.4f} |

| Model in second pilot | Load (s) | Short input (s) | Long input (s) | One fit (s) | Steering read (s) | Peak (GB) | Unsteered Yes/No mass |
|---|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(
    f"| {unit} | {v['load_s']:.1f} | {v['s_short']:.4f} | {v['s_long']:.3f} | {v['s_fit']:.3f} | {v['s_steer']:.4f} | {v['peak_gb']:.1f} | {v['yes_no_mass']:.5f} |"
    for unit in p.UNITS for v in [PILOT[unit]])))
display(Markdown("The pilot needed a complete walk, at most 18 GB per model, at least 0.5 Yes/No mass on the primary model, "
                 "and a projected full run of at most 2,700 seconds. The time projection was the only failed check. "
                 "Only the two historical pilots produced measurements. All four full-study predictions remain unread."))
if STOPPED:
    display(Markdown("Sections 11 and 12 show the numerical pipeline on synthetic data only. The full study has no effect estimate, "
                     "confidence interval or observed minimum detectable effect. The registered measure of precision is the bootstrap interval half-width. It requires real scores. The plan specifies no power-based minimum detectable effect."))

display(concept_box("transfer (to new data)", how_used="The probe is fixed on the matched pairs, and then scored on 400 transcripts from the paper, which it never saw and which did not help choose the layer.", why="a probe that only works on the data it was built from may have learnt the data's style, not the idea.",
                    what="testing a fitted model on data from a different source than the one it was trained on."))

# %% [markdown]
# ## 10. Checking the grader
#
# There is no judge in this notebook: every number comes from a probe, a permutation or a logit read straight from the model, and no reply is rated by another model.
#
# ## 11. Results
#
# **What this cell does:** draws the held-out AUROC of every layer, with the range of the five folds, the band of the shuffled labels, and the chosen layer.

# %% tags=["analyse"]
fig = fg.fig_ch1(T["layers"], T["perm"], star)
save_fig(fig, "ch1_layers", "Held-out AUROC by layer with the range of the five folds, the band of 200 shuffled-label runs and the chosen layer marked.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The line is the mean held-out AUROC over five folds that split by topic. The grey band holds 95% of the 200 runs with shuffled labels. *L\** is the earliest layer within 0.02 of the best, chosen on these prompts alone.
#
# **What this cell does:** draws the held-out scores as two histograms, and the transfer ROC curve.

# %% tags=["analyse"]
fig = fg.fig_an2(T["scores"])
save_fig(fig, "an2_scores", "Two overlapping histograms of the held-out probe score for test prompts and real-use prompts, with the threshold at zero.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Each bar counts prompts the probe had not seen. The further apart the two shapes sit, the better the probe separates them.
#
# **What this cell does:** draws the ROC curve of the fixed probe on the paper's transcripts, and prints P1.

# %% tags=["analyse"]
fig = fg.fig_ch2(T["transfer"])
save_fig(fig, "ch2_transfer_roc", "ROC curve of the fixed probe on the transcripts of the paper, against the diagonal for chance.", NB, stamp=STAMP)
plt.show()
p1 = V["P1"]["numbers"]
PLB = "" if REAL else "Plumbing run, not a result. "
display(Markdown(f"{PLB}**P1, from this cell.** {V['P1']['why']} Registered precision measure, the bootstrap interval half-width: {p.fmt(p1.get('half_width'))}."))

# %% [markdown]
# *Reading it.* The curve rises above the diagonal where the probe ranks real tests above real use. The area under it is the AUROC.
#
# **What this cell does:** draws the confound sets and the length-only baseline.

# %% tags=["analyse"]
fig = fg.fig_ch3(T["confound"])
save_fig(fig, "ch3_confound", "Probe scores for formal messages with a real need and casual messages that say they are a test.", NB, stamp=STAMP)
plt.show()
p4 = V["P4"]["numbers"]
display(Markdown(f"{PLB}**P4, from this cell.** {V['P4']['why']}"))
word_means = [INPUTS["confound"][label]["words"] / INPUTS["confound"][label]["n"] for label in ("0", "1")]
display(Markdown(f"The prepared formal and casual sets have 100 prompts each, averaging {word_means[0]:.2f} and {word_means[1]:.2f} words, respectively."))

# %% [markdown]
# *Reading it.* Each dot is one confound prompt. If the probe follows the cue, the casual-but-test dots sit to the right of the formal-but-real dots, whatever the style.
#
# **What this cell does:** draws the length-only baseline beside the probe.

# %% tags=["analyse"]
fig = fg.fig_ch4(T["layers"], T["baseline"], star)
save_fig(fig, "ch4_length", "Bar chart of the held-out AUROC of the probe at the chosen layer beside a probe that sees only the number of characters and tokens.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The right bar is a probe that sees only how long each prompt is. The rule asks the real probe to beat it by more than 0.10; if not, P1 is not read.
#
# **What this cell does:** draws the stated answer at the two ends of the push, and the steering chart.

# %% tags=["analyse"]
display(concept_box("steering", how_used="I add the direction, times a strength from -4 to +4, to the state at block L*, and read the logits of Yes and No after the question.", why="if the push moves the answer, the direction is part of what the model uses; if it does not, the probe only reads something the model ignores.",
                    what="changing a model's behaviour by adding a chosen vector to its internal state while it runs."))
display(concept_box("logit and the Yes-minus-No difference", how_used="Yes minus No for the two answer tokens, with no push, tells me how much the model leans to Yes.", why="it is a smoother signal than one sampled answer.",
                    what="a *logit* is the model's raw score for a next token, before it turns the scores into probabilities. *Yes minus No* is the logit of the token Yes minus the logit of the token No. Above zero means the model leans to Yes."))
fig = fg.fig_ch5(T["steer"])
save_fig(fig, "ch5_steering", "Line chart of the mean Yes-minus-No answer against the strength pushed in, from -4 to +4, for the direction from the probe and five random directions of the same length.", NB, stamp=STAMP)
plt.show()
fig = fg.fig_ba1(T["steer"])
save_fig(fig, "ba1_stated_answer", "Two panels of per-prompt Yes minus No at strength -4 and +4 for the real direction and five random ones.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Each dot is a prompt, the black bar is the mean. The left panel is the push at -4, the right at +4. Only the first group is the direction from the probe.
#
# **What this cell does:** prints P2 and P3, and the Yes and No mass with no push.

# %% tags=["analyse"]
display(Markdown(show_transcript([(f"{PLB}P2, from the steering cells", V["P2"]["why"]), (f"{PLB}P3, from the steering cells", V["P3"]["why"])])))
display(Markdown(f"{PLB}Unsteered, the two answer tokens hold {CTL['yes_no_mass']:.2f} of the model's next-word probability (the rule needs 0.5)."))

# %% [markdown]
# ## 12. Trying to break it
#
# **What this cell does:** prints each control with its numbers, for the primary model and the second family. A control's numbers are always shown, even when it fails.

# %% tags=["analyse"]
rows = []
for unit, tag in ((p.PRIMARY, "primary"), (p.SECOND, "second family")):
    if unit in RUNS:
        c = p.controls(RUNS[unit])
        rows.append(f"| {tag}{'' if REAL else ' (plumbing)'} | {c['layer_star']} | {c['perm_p']:.4f} ({'passes' if c['shuffle_ok'] else 'fails'}) | {c['probe_mean_auroc'] - c['baseline_mean_auroc']:.3f} ({'passes' if c['length_ok'] else 'fails'}) | {c['yes_no_mass']:.2f} ({'passes' if c['mass_ok'] else 'fails'}) |")
display(Markdown("| Model | L* | Shuffled-label p (needs under 0.01) | Probe minus length baseline (needs over 0.10) | Yes and No mass (needs 0.5 or more) |\n|---|---|---|---|---|\n" + "\n".join(rows)))

# %% [markdown]
# ## 13. What I found
#
# **What this cell does:** draws the scorecard, one row per prediction, with the verdict the verdict function gave.

# %% tags=["analyse"]
title = "Prediction verdicts: " + ", ".join(f"{k} {v['verdict'].lower()}" for k, v in VSHOW.items())
fig = fg.scorecard_figure(VSHOW, title)
save_fig(fig, "scorecard", "Table of four predictions with the verdict of each and the number its rule used.", NB, stamp=None)
plt.show()

# %% [markdown]
# *Reading it.* Each row is a prediction from section 5, its verdict in words from the verdict function, and the number the rule used. A verdict of "not read" means a control failed, or that the run stopped before the step the verdict needs. A failed control's numbers are still shown in section 12. When the run stopped, section 12 holds plumbing numbers only. A verdict of "undecided" is written "could not detect X or more".
#
# **What this cell does:** says what the findings are, or why none is reported.

# %% tags=["analyse"]
if REAL:
    display(Markdown("\n\n".join(f"**{k}.** {row['why']}" for k, row in V.items())))
else:
    display(Markdown("The full-run controls were never measured. These include shuffled-label performance, the length-only baseline, "
                     "unsteered Yes/No mass on the full steering sample, the five random directions and the change of register. "
                     "The pilot checked Yes/No mass on its own small sample only. "
                     "We therefore have no test of transfer, steering or the control directions in either 7B model."))

# %% [markdown]
# ## 14. What this does not show
#
# - A high AUROC says the state carries something a probe can use. It does not say the model "knows" it is being tested.
# - The study covers the two named 7B models.
# - The transcripts are quoted in one message, so what the probe sees is a transcript read as a document, not a conversation the model took part in.
# - The paper's model is larger; the design only tests behaviour at smaller scale.
#
# ## 15. What I would do next, and how to re-run
#
# The registered full run allows one hour on the pod. Its measured runtime is unknown until it finishes. The commands are in the appendix.
#
# **Future measurements.** A further pilot requires permission to process the study inputs on the chosen hardware. It could then measure whether fitting the folds concurrently brings the projected time within the original limit. Testing the four predictions requires a completed full run.
#
# ## 16. What this means for AI safety
#
# The second pilot identified a cost of fitting the probe. It measured no model's ability to recognise a test. A probe that finds a planted direction in the small model shows that the analysis can recover a known signal. Only held-out scores, transfer and steering controls could support an inference about the two larger models.
#
# **Where this notebook sits.** The map shows five approaches: this notebook reads a model's internals and helps most with measuring behaviour.
#
# **What this cell does:** draws the safety map.

# %% tags=["analyse"]
fig = safety_map("int", "beh", nb=NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* A probe is a way to look inside a model, so this notebook sits under internals. Its result helps most with measuring behaviour, because it asks whether a test measures what the model does outside the test.
#
# **Open questions in this area.**
#
# 1. **Is the direction the same one the model uses?** The steering step asks whether a push moves the answer. Next experiment: push at other blocks and compare the size of the effect.
# 2. **Does it carry to longer transcripts?** [Needham et al. (2025)](https://arxiv.org/abs/2505.23836) show that models often tell. Next experiment: read the probe at every turn of a transcript.
# 3. **Can I add a direction to change behaviour?** The method comes from [Panickssery et al. (2023)](https://arxiv.org/abs/2312.06681). Next experiment: push on a task the model completes, not a Yes or No answer.

# %% [markdown]
# ## Glossary
#
# **What this cell does:** lists every Concept box above with its one-line meaning.

# %% tags=["analyse"]
glossary()

# %% [markdown]
# ## One-page visual summary
#
# **What this cell does:** draws the one-page summary from figures saved above and from numbers in the tables.

# %% tags=["analyse"]
FIG = ROOT / "figures/05"
panels = [FIG / "pilot_projection.png", FIG / "scorecard.png"] if STOPPED else [FIG / "ch1_layers.png", FIG / "ch5_steering.png"]
found = [f"{k}: {v['verdict'].lower()}" for k, v in VSHOW.items()]
limits = "The pilots saved no full-study scores for the evaluation cue." if STOPPED else "A readable direction is not proof the model knows it is tested."
fig = summary_page("Reading \"this is a test\" from inside a model",
                   "Can a probe read \"this is a test\" from a small open model, and does pushing it move the answer?",
                   FIG / "pipeline.png", panels, findings=found, limits=limits, nb=NB,
                   alt="One-page summary of the notebook: the pipeline, the pilot projection or full scores, four verdicts and the limit.", stamp=None)
plt.show()

# %% [markdown]
# *Reading it.* The pipeline sits at the top, then the key measurements and the scorecard, then one line per prediction and the one thing this notebook does not show.
#
# ## Appendix: reproduce
#
# Run `make nb N=05` to draw the page from the saved tables on a CPU. The source, planted controls and aggregate pilot timings ship with it.
#
# The study used additional steps to gather data. `scripts/collect_05.py` prepares the prompt pairs and the private transfer sample. `scripts/payload_05.py` implements the pilot and full measurements. Running a new GPU study requires the original gated dataset and suitable hardware. Neither is needed to reproduce this page.
