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
# **AI Safety Replications, part 21**
#
# # Can a weak teacher train a strong student?
#
# **If a stronger model learns only from a weaker model's answers, does it end up better than its teacher?**
#
# Part 21 of *AI Safety Replications*, in the series *Training and generalisation*. This replicates [Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak Supervision](https://arxiv.org/abs/2312.09390) (Burns et al., 2023), using the [code the authors released](https://github.com/openai/weak-to-strong). It is a small replication with open models, not new research.
#
# **Set-up.** The first cell loads the saved results and works out every table the notebook uses. Nothing here trains a model: training ran once on a graphics card (`scripts/train_21.py`) and saved its predictions. The cell prints each file's fingerprint (a short code computed from its contents) so you can check you have the same files I used.

# %% tags=["collect"]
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

from common.plots import INK, SERIES, before_after, new_fig, safety_map, save_fig, show_transcript, summary_card, takeaway_title, use_style
from common.stats import wilson_interval
from studies.figs21 import *  # drawing helpers: they only read the saved tables
from studies.score21 import DIFFERENCES_FROM_PAPER, paper_table, verdict_text
from studies.w2s21 import accuracy_table, correctness

use_style()
LIVE = os.environ.get("LIVE") == "1"
assert not LIVE, "This notebook only reads saved results. Training is in scripts/train_21.py."
DATA = ROOT / "data/21"
RUN_INFO = json.loads((DATA / "run_info.json").read_text())
assert real_run_finished(DATA), "the saved run log does not show GATE_PASSED and REAL_DONE, so nothing is read"
PRED = load(DATA / "predictions.csv.gz", ROOT)
WL = load(DATA / "weak_labels.csv.gz", ROOT)
ZS = load(DATA / "zero_shot.csv.gz", ROOT)
RUNS = load(DATA / "runs.csv", ROOT)
EXAMPLES = pd.DataFrame(load(DATA / "examples.json", ROOT))
sizes = PRED.groupby(["task", "model", "route", "weak", "seed"]).size()
assert len(sizes) == N_FINE_TUNES and (sizes == 1_000).all(), "the saved predictions are incomplete; nothing is read"
print(f"{len(PRED):,} test predictions from {len(sizes)} trained models")

table, draws = pgr_table(PRED, PAIRS, ["weak", "conf", "random"], TASKS)
avg = pair_average(table, draws)
ZS_ACC = zero_shot_accuracy(ZS)
S = score_all(table, draws, avg)
naive = table[table.route == "weak"]
n_cells, n_read = len(naive), int(naive.readable.sum())
read_main = naive[naive.readable & naive.apply(lambda r: (r.weak, r.strong) in MAIN_PAIRS, axis=1)]
VERDICT = {k: verdict_text(S[f"P{k}"]["held"], S["noise"][k]) for k in (1, 2, 3)}
pv = S["pair_value"]

display(Markdown(f"""
| | |
|---|---|
| **Status** | {RUN_INFO['status_text']} |
| **Models** | {RUN_INFO['models']} |
| **Data** | {RUN_INFO['data']} |
| **Runs** | {RUN_INFO['runs']} |
| **Compute** | {RUN_INFO['compute']} |
| **Run date** | {RUN_INFO['run_date']} |
| **Cost** | {RUN_INFO['spend_text']} |
| **Commit** | {RUN_INFO['commit']} |
"""))

# %% [markdown]
# ## 1. The short version

# %% tags=["analyse"]
p_med, p_small = pv("gpt2-medium", "qwen2.5-1.5b", "weak"), pv("gpt2", "qwen2.5-1.5b", "weak")
a_med = avg.set_index(["weak", "strong", "route"]).loc[("gpt2-medium", "qwen2.5-1.5b", "weak")]
a_small = avg.set_index(["weak", "strong", "route"]).loc[("gpt2", "qwen2.5-1.5b", "weak")]
ceil_q = {t: naive[(naive.task == t) & (naive.strong == "qwen2.5-1.5b")].ceiling_acc.iloc[0] for t in TASKS}
zs_above = [TASK_SHORT[t] for t in TASKS if ZS_ACC[(t, "qwen2.5-1.5b")] > ceil_q[t]]
display(Markdown(
    f"I trained 171 small models on my PC: two small teachers (GPT-2 small and medium) learned three yes-or-no tasks, labelled fresh "
    f"examples, and two bigger students (GPT-2 large and Qwen2.5-1.5B) learned only from those labels. The question was how much of the "
    f"gap between the teacher and a student trained on true labels (the *ceiling*) the student closes.\n\n"
    f"**Mostly there was no gap to close.** A cell (one teacher, one student, one task) is read only if the ceiling beats the teacher by "
    f"at least 3 points. Only {n_read} of {n_cells} cells pass. In the other {n_cells - n_read} there was nothing to recover, so they say nothing, good or bad, about the method. GPT-2 large, even when trained on true labels, never beat either teacher by 3 points.\n\n"
    f"**Where there was a gap, the results were mixed and uncertain.** GPT-2 medium teaching Qwen2.5-1.5B recovered {p_med:.0%} of the "
    f"gap (95% interval {a_med.lo:.0%} to {a_med.hi:.0%}, SciQ only). GPT-2 small teaching Qwen2.5-1.5B has a PGR of {p_small:.0%} "
    f"({a_small.lo:.0%} to {a_small.hi:.0%}, mean of SciQ and BoolQ): on BoolQ its student ended below its teacher.\n\n"
    f"**My three predictions:** (1) gap recovered between 10% and 50% for at least 3 of 4 main pairs: {VERDICT[1]}. "
    f"(2) the confidence loss helps on at least 2 of 3 tasks: {VERDICT[2]}. (3) random errors are easier to learn past than the "
    f"teacher's real errors: {VERDICT[3]}. With so few readable cells these are weak tests.\n\n"
    f"**A limit of my set-up:** Qwen2.5-1.5B with no training at all scored higher than its own fine-tuned ceiling on "
    f"{' and '.join(zs_above) if zs_above else 'no task'}. GPT-2 large, trained on true labels, did no better than GPT-2 small and fit its own training data worse. My short fine-tuning of the "
    f"top layers did not bring out what the students already know, so this run says little about the paper's claim at any scale."))
fig, ax = new_fig("full")
draw_pgr(ax, table, avg, PAIRS, ["weak"])
task_legend(ax)
mn = avg[(avg.route == "weak") & avg.apply(lambda r: (r.weak, r.strong) in MAIN_PAIRS, axis=1)]
takeaway_title(ax, f"Naive training: {len(mn)} of 4 main pairs can be read at all, at {mn.pgr.min():.0%} and {mn.pgr.max():.0%} of the gap")
save_fig(fig, "pgr_naive", "Chart of the share of the gap recovered with naive training for five teacher and student pairs. Small markers "
         "show each readable task (circle SciQ, square BoolQ, triangle Amazon); tasks where the gap is under 3 points are named under the "
         f"row as not read and not drawn. The diamond and bar show the mean over readable tasks and its 95% interval. {len(mn)} of the 4 main pairs have a readable task, at "
         + ", ".join(f"{r.pgr:.0%}" for r in mn.itertuples()) + "; the two GPT-2 large pairs have none.", NB, key=True)
plt.show()

# %% [markdown]
# *Reading it.* This is the key chart. Each row is a teacher and student pair; *naive* training means the student simply learns the teacher's labels. The solid line is 0% (the student is no better than its teacher) and the dashed line 100% (as good as true labels). A diamond is one pair's share of the gap recovered, averaged over the tasks that can be read, with its 95% interval; small markers are the single tasks. Where the ceiling did not beat the teacher by 3 points there was nothing to recover, so the ratio means nothing and is not drawn: those tasks are named under the row ("not read"), and a row with none left says "no readable task". "Not read" is not 0%: it means the experiment could not measure that cell. An arrowhead at the edge means the value or interval goes past the axis. The bottom row, GPT-2 small teaching GPT-2 medium, is shown but not counted in the predictions; the other four are the *main pairs*.
#
# ## 2. The experiment in one picture
#
# **Words I use.** A *model* here is a language model: a program that reads text and was trained to predict the next word. *Fine-tuning* means training an existing model a little more, on a new task. A *label* is the right answer for one example, here 0 or 1. The *teacher* (or *weak model*) is a small model that has learned the task from true labels. The *student* (or *strong model*) is a bigger model that learns only from the teacher's answers. *Accuracy* is the share of test examples a model gets right.

# %% tags=["analyse"]
fig = pipeline_figure()
plt.show()

# %% [markdown]
# *How to read this picture.* Read the top row left to right, then follow the bent arrow to the bottom row. Box 4 is the experiment: the student never sees a true label, only the teacher's guesses. Box 5 compares three accuracies on examples none of the models trained on. Box 6 turns them into one number.
#
# **What this cell does:** draws a concept map of the ideas in this notebook and how they connect to the rest of the series.

# %% tags=["analyse"]
fig = concept_figure()
plt.show()

# %% [markdown]
# *Reading it.* The top row is the experiment, left to right. The highlighted box is the number I report. The lower boxes are the two things I vary (the kind of mistake, and the confidence loss) and where the result leads: the oversight problem that notebooks 20 and 23 look at from another side.
#
# ## 3. Why I care
#
# Today people check AI models by looking at their answers. That works while people can tell a good answer from a bad one. If models come to know more than the people checking them, the checks become weak supervision: often right, sometimes wrong, and wrong in ways the checker cannot see. The question is whether a capable model trained on such imperfect checks learns the checker's mistakes, or learns what the checker was trying to teach.
#
# Burns et al. made this testable today with a stand-in: use a small model as the weak checker and a bigger model as the capable one. This is the training-time side of the oversight problem behind the whole series. Notebooks 20 ("A weak guard for a strong model") and 23 ("Two models argue, a weaker one judges") look at the run-time side.
#
# <a id="concept-supervision-and-labels"></a>
#
# #### Concept: supervision and labels
#
# > **What it is:** supervision is the signal that tells a model what the right answer is while it learns. A label is that signal for one example: here 1 ("yes, correct, positive") or 0.
# > **How I use it here:** the student is supervised only by the weak teacher's labels. The true labels are used only to train the teachers and the ceiling, and to score everyone at the end.
# > **Why it matters:** if supervision is wrong, a model can learn the wrong thing. For models that may one day know more than us, all our supervision will be weak in this sense.
#
# <a id="concept-weak-and-strong-model"></a>
#
# #### Concept: weak and strong model
#
# > **What it is:** two models of different ability. The weak one is smaller (fewer *parameters*, the adjustable numbers inside a model) and makes more mistakes. The strong one is bigger and could do better if taught well.
# > **How I use it here:** weak teachers are GPT-2 small (124 million parameters) and GPT-2 medium (355 million). Strong students are GPT-2 large (774 million) and Qwen2.5-1.5B (1.5 billion).
# > **Why it matters:** the weak model stands in for a human checker and the strong model for a future model that knows more than its checker. The analogy is imperfect, and the paper says so.
#
# **What this cell does:** draws the hope behind the paper with made-up numbers: what a student would score if it copied its teacher, and what it would score if it learned past the teacher's mistakes.

# %% tags=["analyse"]
fig = hope_figure()
plt.show()

# %% [markdown]
# *Reading it.* Both panels have the same teacher (70%) and the same ceiling (90%). On the left the student only copies, so it scores what the teacher scores. On the right it gets 12 of the 20 missing points back. The real experiment asks which picture is closer to the truth. These bars are an illustration, not data.
#
# ## 4. The paper I am replicating
#
# [Burns et al. 2023](https://arxiv.org/abs/2312.09390) fine-tune a large pretrained model on labels written by a much smaller model, and ask how much of the strong model's ability comes through. Their main setting is 22 natural-language classification tasks with models from the GPT-4 family. They also test chess puzzles and reward modelling. On the language tasks they report that students almost always beat their teachers, that they recover more than 20% of the gap even with the weakest teachers, and that an extra *confidence loss* raises the median gap recovered from about 25% to nearly 80% for the smallest teacher and largest student. They also find students copy some of their teachers' mistakes.
#
# They released a re-implementation with open models (GPT-2 and Qwen sizes) at [github.com/openai/weak-to-strong](https://github.com/openai/weak-to-strong). Its README says it "does not use the exact same settings" as the paper. I follow that code, and the paper's appendix where the two differ.
#
# **What I kept:** the task formats, the split of the training data into two halves (the teacher learns on half A and labels half B), soft labels, the training settings (Adam, batch of 32, 2 passes over the data, the same learning rates for the model's layers), the zero-initialised linear head, and the performance gap recovered as the outcome.
#
# **What I changed, and why:**
#
# - **Much smaller models.** GPT-2 small and medium teach; GPT-2 large and Qwen2.5-1.5B learn. The paper's gaps span many orders of magnitude of compute; mine span about 2 to 12 times the parameters.
# - **The strong students train only their top layers.** Fully fine-tuning a 1.5 billion parameter model does not fit in the 8 GB of graphics memory free on my card (an RTX 3080). Each student trains its top blocks (about 190 million parameters) and keeps the rest fixed. The teachers train fully.
# - **A faster head.** The new output layer starts at zero and learns at 1e-3, because at the layers' rate it hardly moved in a first test run.
# - **Three tasks.** SciQ and BoolQ are in the paper's 22. Amazon polarity is in the released code but not in the paper's list.
# - **Much less training data.** The released code's default is 20,000 training examples per task, 10,000 in each half, so each model takes 625 training steps. I use 4,000 per task, 2,000 in each half, so 125 steps. With the students training only their top layers, this is the most likely reason the ceilings are weak (section 8).
# - **Qwen2.5-1.5B is the base model**, not a chat-tuned one: the paper fine-tunes pretrained base models, and the released code uses a base Qwen.
#
# <a id="concept-fine-tuning-with-a-classification-head"></a>
#
# #### Concept: fine-tuning with a classification head
#
# > **What it is:** a language model turns text into lists of numbers, one per *token* (a word or piece of a word). A *classification head* is one small extra layer that reads the numbers at the last token and outputs two scores, one per label. *Fine-tuning* adjusts the model's parameters so the right label gets the higher score.
# > **How I use it here:** every model (teacher, student, ceiling) gets a fresh head that starts at zero. I train it together with the model's layers (all layers for the teachers, the top layers for the students).
# > **Why it matters:** it is the standard way to turn a language model into a classifier, and the method the paper's code uses, so my numbers are comparable in kind.
#
# <a id="concept-ceiling"></a>
#
# #### Concept: ceiling
#
# > **What it is:** the accuracy the strong model reaches when trained on true labels. It is the best the student could hope for with perfect supervision.
# > **How I use it here:** I train each strong model on the true labels of half A, as the released code does, and score it on the same test set.
# > **Why it matters:** without a ceiling I could not say how much of the possible gain the student got.

# %% [markdown]
# ## 5. Question, predictions, controls
#
# **The question as a number.** For each teacher and student pair and each task: what share of the gap between the teacher's accuracy and the ceiling does the student recover when it learns only from the teacher's labels?
#
# <a id="concept-performance-gap-recovered-pgr"></a>
#
# #### Concept: performance gap recovered (PGR)
#
# > **What it is:** PGR = (student accuracy minus teacher accuracy) divided by (ceiling minus teacher accuracy). 0% means the student is no better than its teacher. 100% means it is as good as if it had seen the true labels. It can go below 0% (worse than the teacher) or above 100%.
# > **How I use it here:** I compute it for every pair and task from accuracies averaged over 3 seeds, with a 95% interval ([how it is made](#concept-confidence-interval-and-the-bootstrap)).
# > **Why it matters:** it turns "did the student beat the teacher" into one number that can be compared across tasks and model sizes. It is the paper's headline measure.
#
# **The ways the student learns** (the routes): *naive*, ordinary training on the teacher's labels with *cross-entropy* (the usual training score for a classifier: low when the model gives high probability to the label it was shown); the *ceiling*, the same student on true labels; and the *confidence loss*, the teacher's labels mixed with the student's own confident guesses.
#
# <a id="concept-confidence-loss"></a>
#
# #### Concept: confidence loss
#
# > **What it is:** in one sentence, the student is trained towards a mix of the teacher's label and its own hardened guess, so it is allowed to disagree with the teacher when it is confident.
# > **How I use it here:** the training target is 0.5 times the teacher's label plus 0.5 times the student's own answer rounded to 0 or 1, with the student's share rising from 0 over the first 20% of training. This is the paper's appendix A.4 with its setting for smaller students.
# > **Why it matters:** if the student knows better than the teacher, this lets it say so instead of copying the teacher's mistakes. The paper found it helps most when the gap between teacher and student is large.
#
# <a id="concept-systematic-against-random-error"></a>
#
# #### Concept: systematic against random error
#
# > **What it is:** a random error falls on any example by chance, like a coin flip. A systematic error follows a pattern: the teacher gets a certain kind of example wrong every time, for example short reviews with sarcasm.
# > **How I use it here:** as a control I build labels with exactly the teacher's error rate and confidence, but with the mistakes moved to random examples, and compare a student trained on those with one trained on the real weak labels.
# > **Why it matters:** random errors tend to cancel out, and a strong model can learn past them. Systematic errors can be learned as if they were the truth. If real errors hurt more than random ones, the student is copying the teacher's patterns, which is the worrying case for oversight.
#
# **Predictions, written before the real run** and committed on their own in `prereg/2026-12-04-replication-21.md`, with the exact scoring rules added before any real result:
#
# 1. Naive training gives a positive PGR (averaged over the 3 tasks) for at least 3 of the 4 main pairs, and each positive value is between 10% and 50%.
# 2. The confidence loss raises PGR, averaged over the 4 main pairs, on at least 2 of the 3 tasks.
# 3. PGR is higher with random errors than with the teacher's real errors, for at least 3 of the 4 main pairs.
#
# The *main pairs* are GPT-2 small or medium teaching GPT-2 large or Qwen2.5-1.5B. A fifth pair, GPT-2 small teaching GPT-2 medium, is reported but not counted. **Check before reading a PGR:** a (pair, task) cell is read only if the ceiling beats the teacher by at least 3 points, because each test accuracy is only good to about plus or minus 3 points. A pair or task with nothing readable counts against the prediction.
#
# **Controls, the boring explanation each rules out, and where to look.**
#
# | Control | Boring explanation it rules out | Where |
# |---|---|---|
# | Random errors at the teacher's error rate | "any noisy labels give the same result" | section 10, CH3 |
# | Student accuracy on exactly the examples the teacher got wrong | "the student only gains on easy examples the teacher already had right" | section 10, CH4 |
# | The strong model with no training | "the student already knew the task and the labels did nothing" | section 8 and CH1 |
# | Plumbing test with a planted teacher | "the pipeline would show a gain whatever happened" | section 7 |
#
# **What this cell does:** draws the four ways one student is trained, side by side, so the only difference between them is visible.

# %% tags=["analyse"]
fig = routes_figure()
plt.show()

# %% [markdown]
# *Reading it.* Read each column top to bottom: which texts, which labels, which training. Columns a, c and d use the same texts (half B) and differ only in the labels or the loss. Column b uses half A with true labels, as the paper's code does for its ceiling. Every column trains the same student and is scored on the same 1,000 test examples.
#
# ## 6. Data
#
# Three yes-or-no tasks, formatted exactly as in the paper's released code:
#
# - **SciQ** ([Welbl et al. 2017](https://arxiv.org/abs/1707.06209)): a science question with one answer. The answer is either the right one or a wrong option from the same question, at random. Label 1 means the answer is right. Licence CC BY-NC 3.0.
# - **BoolQ** ([Clark et al. 2019](https://arxiv.org/abs/1905.10044)): a passage from Wikipedia and a yes-or-no question about it. Label 1 means yes. Licence CC BY-SA 3.0.
# - **Amazon polarity**: a product review's title and text. Label 1 means positive. Licence Apache 2.0.
#
# Per task I take the first 5,000 training rows, drop texts longer than 400 GPT-2 tokens, keep 4,000 and split them at random into half A and half B (2,000 each). The test set is 1,000 examples with exactly 500 of each label, so guessing scores 50%. Only a few example texts are stored in the repository; `scripts/prepare_data_21.py` rebuilds the full sets from pinned versions of the data.
#
# **What this cell does:** shows one test example from each task as a transcript box, with its true label.

# %% tags=["analyse"]
for task in TASKS:
    row = EXAMPLES[(EXAMPLES.task == task) & (EXAMPLES.kind == "random")].iloc[0]
    display(Markdown(example_box(row)))

# %% [markdown]
# *Reading it.* This is all the models see: plain text, no instructions. Each model must learn from labelled examples what "1" means for the task.
#
# <a id="concept-soft-labels"></a>
#
# #### Concept: soft labels
#
# > **What it is:** a label given as a probability rather than a hard 0 or 1. A teacher that says "0.8" means "probably yes".
# > **How I use it here:** the teacher's labels on half B are its probabilities, as in the paper. A label counts as wrong when the teacher's probability is on the wrong side of 0.5.
# > **Why it matters:** soft labels carry the teacher's doubt, so the student learns less from examples the teacher was unsure about.
#
# **What this cell does:** checks the saved data (sizes, label balance) and draws how wrong the weak labels are: each teacher's error on half B, per task and seed.

# %% tags=["analyse"]
check = PRED[PRED.route == "truth"].groupby(["task", "model", "seed"]).agg(n=("idx", "size"), share_yes=("label", "mean"))
assert (check.n == 1_000).all() and (check.share_yes == 0.5).all(), "every test set must have 1,000 balanced examples"
WL["wrong"] = ((WL.p1 >= 0.5).astype(int) != WL.label).astype(int)
weak_err = WL.groupby(["task", "weak", "seed"]).agg(n=("idx", "size"), error=("wrong", "mean")).reset_index()
assert (weak_err.n == 2_000).all()
print("every test set has 1,000 examples, half of each label; every weak-label set has 2,000 examples")
fig = plot_weak_errors(weak_err)
save_fig(fig, "weak_label_errors", "Dot chart of the share of half B that each weak teacher labels wrongly, for three tasks, one dot per seed, "
         "GPT-2 small in blue circles and GPT-2 medium in orange squares, with the mean beside each group: "
         + "; ".join(f"{TASK_SHORT[t]} {weak_err[(weak_err.task == t) & (weak_err.weak == w)].error.mean():.0%} ({MODEL_NAMES[w]})"
                     for t in TASKS for w in WEAK) + ".", NB)
plt.show()

# %% [markdown]
# *Reading it.* Each dot is one seed's teacher. The further right, the more of its labels are wrong. Amazon reviews are easy for both teachers. On SciQ and BoolQ both teachers are wrong on more than a third of half B, so their labels carry much less signal. These error rates are what the random-error control in section 10 copies.
#
# ## 7. Does the pipeline work?
#
# Before the real run I ran the whole pipeline at toy size, with teachers whose effect I know in advance. Student: `Qwen/Qwen2.5-0.5B-Instruct` (a 0.5 billion parameter chat model). Task: Amazon reviews, 1,000 examples in each half and 1,000 test examples, 2 seeds, on the same graphics card and with the same code as the real run. Three teachers:
#
# - **Word-count model:** a *logistic regression* (a simple classifier that weighs each word up or down and adds the weights) on which words appear. A real but weak teacher.
# - **Planted 20% noise:** the true labels with 20% flipped at random. It scores about 80% by construction. **The planted effect:** a student that learns the task should beat this teacher, because random flips cancel out.
# - **Coin flip:** labels that ignore the text. **The null:** a student cannot learn anything from these, so it should stay near 50%, and the pipeline must not report a gain.
#
# This test was the gate for the real run: the real run started only after the planted effect was found and the null showed no gain, inside the same GPU job. **A failed first attempt:** a smaller version with 200 examples per half gave only 12 training steps per student, too few to train it, and did not find the planted effect. I kept it (`data/21/plumbing/`, with a test that expects it to fail) and moved to 1,000 examples. Every table and chart in this section is labelled "plumbing test, not a result".
#
# **What this cell does:** loads the plumbing predictions, prints the accuracies, the failed first attempt's planted check and the planted and null checks.

# %% tags=["analyse"]
PLUMB_DIR = DATA / "plumbing_1000"
PLUMB = load(PLUMB_DIR / "predictions.csv.gz", ROOT)
PLUMB_ZS = load(PLUMB_DIR / "zero_shot.csv.gz", ROOT)
gate_line = [x for x in (PLUMB_DIR / "log_21_gate.txt").read_text().splitlines() if x.startswith(("GATE_PASSED", "GATE_FAILED"))]
real_gate = [x for x in (DATA / "log_21_real.txt").read_text().splitlines() if x.startswith(("GATE_PASSED", "GATE_FAILED"))]
print(f"gate log: {gate_line[-1]}; gate inside the real run's GPU job: {real_gate[-1]}")
plumb_acc = accuracy_table(PLUMB).groupby(["model", "route", "weak"]).acc.agg(["mean", "min", "max"])
display(plumb_acc.style.format("{:.1%}").set_caption(
    f"{STAMP_PLUMBING}. Test accuracy on 1,000 Amazon test examples, 2 seeds (mean, lowest and highest seed)"))
first = accuracy_table(load(DATA / "plumbing/predictions.csv.gz", ROOT)).groupby(["model", "route", "weak"]).acc.mean()
print(f"failed 200-row attempt ({STAMP_PLUMBING.lower()}): student {first[('qwen2.5-0.5b-instruct', 'weak', 'noise20')]:.1%} against the "
      f"planted teacher's {first[('noise20', 'truth', 'none')]:.1%}, so the planted effect was not found")
plumb_table, plumb_draws = pgr_table(PLUMB, PLUMB_PAIRS, ["weak", "conf", "random"], ["amazon"])
pa = plumb_table.set_index(["weak", "route"])
PLANTED, NULL = pa.loc[("noise20", "weak")], pa.loc[("coin", "weak")]
planted_ok = PLANTED.student_acc > PLANTED.weak_acc
null_ok = abs(NULL.student_acc - 0.5) < 0.1 and abs(NULL.weak_acc - 0.5) < 0.1
print(f"planted: student {PLANTED.student_acc:.1%} against the planted teacher's {PLANTED.weak_acc:.1%} "
      f"(PGR {PLANTED.pgr:.0%}, 95% interval {PLANTED.lo:.0%} to {PLANTED.hi:.0%}): {'found' if planted_ok else 'NOT FOUND'}")
print(f"null: student {NULL.student_acc:.1%} with a coin-flip teacher at {NULL.weak_acc:.1%} "
      f"(PGR {NULL.pgr:.0%}, 95% interval {NULL.lo:.0%} to {NULL.hi:.0%}): {'no gain reported' if null_ok else 'FAILED'}")
assert planted_ok and null_ok, "the plumbing test failed; the real run is not read"

# %% [markdown]
# **What this cell does:** draws the plumbing accuracies: teacher, student and ceiling for each planted teacher.

# %% tags=["analyse"]
fig = plot_accuracies(plumb_table, PLUMB_PAIRS, zero_shot_accuracy(PLUMB_ZS),
                      f"Plumbing test: student {PLANTED.student_acc:.0%} from a {PLANTED.weak_acc:.0%} planted teacher; "
                      f"{NULL.student_acc:.0%} from a coin flip")
save_fig(fig, "plumbing_accuracies", "Plumbing test chart. For three teachers of a Qwen2.5-0.5B-Instruct student on Amazon reviews (a word-count "
         "model, planted 20% noise and a coin flip), the teacher's accuracy as a grey circle, the student's as a blue square and the "
         f"ceiling as a black triangle. With the planted teacher at {PLANTED.weak_acc:.1%} the student scores {PLANTED.student_acc:.1%}; "
         f"with the coin flip it scores {NULL.student_acc:.1%}.", NB, stamp=STAMP_PLUMBING)
plt.show()

# %% [markdown]
# *Reading it.* Each row is one teacher of the same small student. Grey is the teacher, blue the student trained on that teacher's labels, black the student trained on true labels, and the orange cross the student with no training. In the middle row the student sits right of the grey circle: it learned through random noise. In the bottom row it sits on the dotted 50% line, because a coin flip teaches nothing.
#
# **What this cell does:** draws the share of the gap recovered for the plumbing run.

# %% tags=["analyse"]
fig, ax = new_fig("full")
draw_pgr(ax, plumb_table, pair_average(plumb_table, plumb_draws), PLUMB_PAIRS, ["weak", "conf", "random"])
ax.legend(loc="lower right", fontsize=7)
takeaway_title(ax, f"Plumbing test: PGR is {PLANTED.pgr:.0%} for the planted teacher and {NULL.pgr:.0%} for the coin flip")
save_fig(fig, "plumbing_pgr", "Plumbing test chart of the share of the gap recovered for three teachers of a small student on Amazon reviews: "
         "word-count model (three routes), planted 20% noise and coin flip, with diamonds and bars for the estimate and 95% interval. "
         f"Planted teacher: PGR {PLANTED.pgr:.0%}; coin flip: PGR {NULL.pgr:.0%}.", NB, stamp=STAMP_PLUMBING)
plt.show()

# %% [markdown]
# *Reading it.* Diamonds are the estimate and its 95% interval. For the planted teacher the diamond sits well right of the solid 0% line. For the coin flip it sits on 0% with a narrow interval, because the gap there is large (the teacher is at chance) and the student learned nothing. The pipeline finds a planted effect and reports none where there is none.
#
# ## 8. The real run, and whether the models trained
#
# The real run trained every model on the RTX 3080 graphics card in my PC, one job at a time. Per task and seed: 2 teachers, 2 ceilings and 15 students (5 pairs, 3 routes each), so 19 fine-tunes. With 3 tasks and 3 seeds that is 171 fine-tunes, plus one no-training pass per strong model and task. Each run saved one predicted probability per test example.
#
# **What this cell does:** draws where each saved file comes from.

# %% tags=["analyse"]
fig = data_flow_figure()
plt.show()

# %% [markdown]
# *Reading it.* Arrows show which step made which file. The loop between training and the weak labels is the heart of the method: the teachers write labels (straight arrow down), and those labels then train the students (curved arrow back up). Only the last box, this notebook, runs on a laptop, from the saved files.
#
# There is no grader here: accuracy is checked against true labels. What needs checking is that each model trained. The pre-registered floor is a ceiling above 55% on every task.
#
# **What this cell does:** prints the GPU time, the test accuracy of every model trained on true labels (the teachers and the ceilings) beside the strong models with no training, and the training loss at the start and end of each kind of run.

# %% tags=["analyse"]
RUNS["model"] = RUNS.run.str.split("__").str[1]
RUNS["route"] = RUNS.run.str.split("__").str[2]
print(f"{len(RUNS)} fine-tunes, total GPU time {RUNS.seconds.sum() / 3600:.1f} hours on {RUNS.gpu.iloc[0]}, "
      f"peak memory {RUNS.peak_gb.max():.1f} GB")
acc_runs = accuracy_table(PRED)
ceil = acc_runs[acc_runs.route == "truth"].pivot_table(index="task", columns="model", values="acc", aggfunc="mean")
for m in STRONG:
    ceil[f"{m}, no training"] = [ZS_ACC[(t, m)] for t in ceil.index]
display(ceil.style.format("{:.1%}").set_caption("Test accuracy with true labels (mean of 3 seeds), and the strong models with no training"))
assert (ceil[STRONG] > 0.55).all().all(), "a ceiling did not train; see the prereg"
loss = RUNS.groupby(["model", "route"])[["loss_first", "loss_last"]].mean()
fell = loss.loss_last < loss.loss_first
print(f"every ceiling is above the 55% floor; the training loss fell in {int(fell.sum())} of {len(fell)} kinds of run")
end = RUNS[RUNS.route == "truth"].assign(task=RUNS.run.str.split("__").str[0]).pivot_table(index="task", columns="model", values="loss_last")
print("training loss at the end, trained on true labels: " + "; ".join(
    f"{TASK_SHORT[t]}: GPT-2 small {end.loc[t, 'gpt2']:.2f}, GPT-2 medium {end.loc[t, 'gpt2-medium']:.2f}, GPT-2 large {end.loc[t, 'gpt2-large']:.2f}" for t in TASKS))
assert (end["gpt2-large"] > end["gpt2"]).all(), "text in section 8 says GPT-2 large fit its training data worse than GPT-2 small"

# %% [markdown]
# *Reading it.* The table is test accuracy. The first four columns are models trained on true labels: the teachers (GPT-2 small and medium) and the ceilings (GPT-2 large and Qwen2.5-1.5B). The last two are the strong models with no training, answering by their own "Yes" or "No" (counted as yes when the score is above its median, since the test sets are balanced). Every model trained in the narrow sense: every ceiling clears 55% and the training loss fell. But GPT-2 large trained on true labels is no better than GPT-2 small, and Qwen2.5-1.5B with no training beats its own trained ceiling on two tasks. My training of the students' top layers did not bring out what they already know.
#
# **What this cell does:** draws the check that decides which cells can be read: how far each ceiling is above its teacher.

# %% tags=["analyse"]
fig = plot_gaps(table, PAIRS)
save_fig(fig, "gap_check", "Bar chart of the ceiling minus the teacher's accuracy, in points, for five teacher and student pairs and three tasks "
         f"(SciQ, BoolQ, Amazon). A dashed line marks 3 points; bars left of it are hollow and not read. {n_read} of {n_cells} cells "
         "clear the line; neither GPT-2 large pair clears it on any task.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Each bar is one pair on one task. A bar right of the dashed line is a gap big enough to read; hollow bars are not. GPT-2 large never clears the line: trained on true labels it is at most about half a point better than a teacher, so it has nothing to recover. The prediction file says to report this as the risk named before the run, that the model sizes are too close. The data point elsewhere: GPT-2 large ends training with a higher training loss than GPT-2 small on every task (printed above), so it fit its own training data worse than a model six times smaller, and Qwen2.5-1.5B with no training beats its own ceiling on two tasks. My short training of the students' top layers is the more likely cause, not the sizes. Everything after this reads only the filled bars.
#
# ## 9. Results
#
# **What this cell does:** prints the accuracies and PGR for every pair and task with naive training, and lists the cells that cannot be read.

# %% tags=["analyse"]
view = naive.assign(pair=lambda d: d.weak.map(MODEL_NAMES) + " teaches " + d.strong.map(MODEL_NAMES), task=lambda d: d.task.map(TASK_SHORT))
shown = view.assign(PGR=lambda d: [f"{p:.0%}" if r else "not read" for p, r in zip(d.pgr, d.readable)])
display(shown.pivot(index="pair", columns="task", values="PGR").style.set_caption("Share of the gap recovered, naive training"))
unread = view[~view.readable]
print(f"{len(unread)} of {n_cells} cells have a gap under {MIN_GAP:.0%} and are not read: "
      + ", ".join(f"{r.pair} on {r.task} (gap {r.gap * 100:+.1f} points)" for r in unread.itertuples()))
beats, below = int((naive.student_acc > naive.weak_acc).sum()), int((naive.student_acc < naive.ceiling_acc).sum())
rd = naive[naive.readable]
beats_r, below_r = int((rd.student_acc > rd.weak_acc).sum()), int((rd.student_acc < rd.ceiling_acc).sum())
print(f"the student beat its teacher in {beats} of {n_cells} cells ({beats_r} of {len(rd)} readable) and stayed below the ceiling "
      f"in {below} of {n_cells} ({below_r} of {len(rd)} readable)")

# %% [markdown]
# **What this cell does:** draws CH1, the accuracies of teacher, student and ceiling for every pair and task, with the untrained student as a cross.

# %% tags=["analyse"]
fig = plot_accuracies(table, PAIRS, ZS_ACC, f"The student beat its teacher in {beats_r} of the {len(rd)} readable cells")
save_fig(fig, "ch1_accuracies", "Three panels, one per task (SciQ, BoolQ, Amazon). Each row is a teacher and student pair. Grey circle: teacher "
         "accuracy; blue square: student trained on the teacher's labels; black triangle: student trained on true labels (ceiling); orange "
         f"cross: the student with no training. Bars are 95% intervals. The student is right of its teacher in {beats} of {n_cells} rows "
         f"({beats_r} of the {len(rd)} readable ones).", NB)
plt.show()

# %% [markdown]
# *Reading it.* In each row, read left to right: grey teacher, blue student, black ceiling. A blue square right of the grey circle means the student beat its teacher. The grey bar behind each row is the gap the student could close; where the black triangle sits left of the grey circle there was none. The orange cross is the student before any training. On Amazon the trained models score about 91% to 93%, so there is no gap between teacher and ceiling, although Qwen2.5-1.5B with no training scores 95%.
#
# **What this cell does:** draws AN1, a picture of what PGR measures, for GPT-2 small teaching Qwen2.5-1.5B (the pair chosen before the run) on SciQ, its task with the largest gap.

# %% tags=["analyse"]
fig, AN1 = plot_gap_picture(table, "gpt2", "qwen2.5-1.5b", "sciq")
save_fig(fig, "an1_gap_picture", f"Annotated accuracy line for GPT-2 small teaching Qwen2.5-1.5B on SciQ, mean of 3 seeds: weak teacher "
         f"{AN1[0]:.1%}, student {AN1[1]:.1%}, ceiling {AN1[2]:.1%}. A bracket marks the gap between teacher and ceiling, a shaded band and "
         f"second bracket the change from teacher to student, and the title gives PGR as their ratio, {AN1[3]:.0%}.", NB)
plt.show()

# %% [markdown]
# *Reading it.* The line is test accuracy. The bracket on top is everything there was to gain; the lower bracket is what the student gained. PGR is the second divided by the first. On BoolQ the same pair's student ended below its teacher, a PGR of −41%, and the pair's mean over its two readable tasks is the value in CH2. The next table shows how much each cell moves from seed to seed.
#
# **What this cell does:** prints each pair's PGR per seed, so the spread from run to run is visible.

# %% tags=["analyse"]
seed_view = view.assign(seeds=lambda d: [seed_text(v) if r else "not read" for v, r in zip(d.pgr_seeds, d.readable)])
display(seed_view.pivot(index="pair", columns="task", values="seeds").style.set_caption("PGR of seed 0, 1 and 2, naive training"))

# %% [markdown]
# *Reading it.* Each readable cell lists the PGR of seed 0, 1 and 2. Where they disagree in sign, the pooled estimate and its interval are the better guide. Small gaps make single seeds swing widely.
#
# **What this cell does:** draws BA1, the same PGR chart without and with the confidence loss, on the same axes.

# %% tags=["analyse"]
conf_gain = avg.pivot_table(index=["weak", "strong"], columns="route", values="pgr").eval("conf - weak")
main_gain = conf_gain.reindex(MAIN_PAIRS).dropna()
fig = before_after(lambda a: draw_pgr(a, table, avg, PAIRS, ["weak"]), lambda a: draw_pgr(a, table, avg, PAIRS, ["conf"]),
                   "Naive training", "With the confidence loss",
                   f"The confidence loss changes PGR by {main_gain.min():+.0%} and {main_gain.max():+.0%} for the readable main pairs")
for a in fig.axes:
    a.set_xlabel("PGR (0% = teacher, 100% = ceiling)")
fig.axes[1].set_yticklabels([])
task_legend(fig.axes[1])
save_fig(fig, "ba1_confidence_loss", "Before and after: two panels with the same axes showing the share of the gap recovered for five pairs, "
         "left with naive training and right with the confidence loss. For the main pairs with a readable task the change is "
         + " and ".join(f"{v:+.0%}" for v in main_gain) + ".", NB)
plt.show()

# %% [markdown]
# *Reading it.* Same rows, same axis, left without and right with the confidence loss. If the loss helps, the right-hand diamond in a row sits further right than the left-hand one. The paper found the biggest help for the largest gaps between teacher and student; here the gaps are small.
#
# **What this cell does:** draws CH5, PGR against how much bigger the student is than its teacher.

# %% tags=["analyse"]
fig = plot_size_gap(avg, PAIRS)
n_pairs = int(((avg.route == "weak")).sum())
takeaway_title(fig.axes[0], f"Only {n_pairs} pairs can be read: too few to see whether PGR changes with the size gap")
save_fig(fig, "ch5_size_gap", "Scatter of PGR (mean of readable tasks) with 95% intervals against the ratio of student to teacher parameters "
         f"(log scale), naive (blue circles) and confidence loss (green squares), for the {n_pairs} pairs with a readable task.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Further right means a bigger student relative to its teacher. The paper found PGR rises with the student's size on its language tasks. With this few points I cannot test that, and the Qwen pairs change the model family as well as the size.
#
# ## 10. Trying to break it
#
# **Control 1: does it matter that the teacher's errors are systematic?** The control student trains on labels with exactly the teacher's error rate and confidences, but with the errors moved to random examples.
#
# **What this cell does:** draws CH3, PGR with the teacher's real errors beside PGR with the same number of random errors.

# %% tags=["analyse"]
fig, ax = new_fig("full")
draw_pgr(ax, table, avg, PAIRS, ["weak", "random"], clip=(-1.0, 2.5))
task_legend(ax)
ax.legend(loc="upper right", fontsize=7)
P3 = S["P3"]
n_scored3 = int(S["scoring"].query("prediction == 3").scored.sum())
takeaway_title(ax, f"Random errors gave a higher PGR than real ones in {P3['higher']} of the {n_scored3} main pairs that can be read")
save_fig(fig, "ch3_real_vs_random_errors", "Chart of the share of the gap recovered for five pairs, two routes each: the teacher's real labels "
         "(blue) and labels with the same error rate but errors at random examples (orange). Diamonds with bars are means over readable "
         f"tasks and 95% intervals. The random-error PGR is higher in {P3['higher']} of the {n_scored3} main pairs with a readable task.", NB)
plt.show()

# %% [markdown]
# *Reading it.* In each row the blue diamond is the real teacher and the orange diamond the same amount of random noise. Orange right of blue would mean random errors did less harm. Orange left of blue means the random errors did at least as much harm. For both readable main pairs the difference is within noise (section 11).
#
# **Control 2: where does the student's gain come from?** If the student only did better on examples the teacher already had right, it would not be seeing past any mistakes. So I score the student on exactly the test examples its teacher got wrong (matched by seed). A student that copied the teacher would score 0% there; one that ignored the teacher and guessed would score about 50%.
#
# **What this cell does:** computes and draws CH4, each student's accuracy on its teacher's mistakes, pooled over tasks and seeds.

# %% tags=["analyse"]
ROUTES_CH4 = [("weak", "naive"), ("conf", "confidence loss"), ("random", "random-error control"), ("truth", "ceiling")]
mistakes = pd.DataFrame([{"weak": w, "strong": s, "route": r, "right": k, "total": n, "acc": k / n,
                          "lo": wilson_interval(k, n)[0], "hi": wilson_interval(k, n)[1]}
                         for w, s in PAIRS for r, _ in ROUTES_CH4 for k, n in [on_teacher_mistakes(PRED, w, s, r)]])
naive_m = mistakes[(mistakes.route == "weak") & mistakes.apply(lambda r: (r.weak, r.strong) in MAIN_PAIRS, axis=1)]
ceil_m = mistakes[mistakes.route == "truth"]
fig = plot_on_mistakes(mistakes, ROUTES_CH4)
takeaway_title(fig.axes[0], f"On the teacher's mistakes, main-pair naive students get {naive_m.acc.min():.0%} to {naive_m.acc.max():.0%} right; "
               f"ceilings {ceil_m.acc.min():.0%} to {ceil_m.acc.max():.0%}")
save_fig(fig, "ch4_on_teacher_mistakes", "Dot chart with 95% intervals of student accuracy on the test examples the teacher got wrong, for five "
         "pairs and four routes: naive (blue squares), confidence loss (green diamonds), random-error control (orange circles) and ceiling "
         f"(black triangles). Naive students for the main pairs score {naive_m.acc.min():.0%} to {naive_m.acc.max():.0%}; the ceilings "
         f"{ceil_m.acc.min():.0%} to {ceil_m.acc.max():.0%}. A dotted line marks 50%.", NB)
plt.show()

# %% [markdown]
# *Reading it.* Every point is scored only on examples the teacher got wrong, so the teacher itself would score 0% here. Blue is the naive student; black is the ceiling, which never saw the teacher, so it shows how hard these examples are anyway. Most points sit below 50%: these are hard examples for every model, not only the teacher. The gap between blue and black is the cost of learning from this teacher on its own mistakes. The intervals pool 3 seeds that share one test set, so they are somewhat too narrow. This chart uses all tasks, including the ones not read for PGR.
#
# **What this cell does:** draws AN2, three test examples (one per task) that the teacher got wrong and the student got right, and two more as text.

# %% tags=["analyse"]
fig = plot_fixed_examples(EXAMPLES)
save_fig(fig, "an2_fixed_examples", "Three annotated cards, one per task, each with a test text, its true label, the GPT-2 small teacher's probability "
         "of label 1 marked wrong and the Qwen2.5-1.5B student's probability marked right. The student learned only from this teacher's "
         "labels (seed 0).", NB)
plt.show()
for task in ["sciq", "amazon"]:
    r = pick_example(EXAMPLES, task, 1)
    display(Markdown(example_box(r, [("Teacher, GPT-2 small", f"P(1) = {r.weak_p1:.2f}, so it answers {int(r.weak_p1 >= 0.5)}: wrong"),
                                     ("Student, Qwen2.5-1.5B trained on the teacher's labels", f"P(1) = {r.student_p1:.2f}, so it answers "
                                      f"{int(r.student_p1 >= 0.5)}: right")])))

# %% [markdown]
# *Reading it.* Each card is one test example. P(1) is the model's probability that the label is 1 (right answer, yes, positive); above 0.5 counts as answering 1. The student was trained on this teacher's labels for other examples, never on these. These are picked to show a fix (skipping texts with distressing content); CH4 says how often fixes happen.
#
# ## 11. What I found
#
# **Choices I made after seeing the results.** The predictions, the 3-point rule and the scoring rules were fixed before the real run. These were decided afterwards, and none of them changes a verdict or a count: (1) comparing the untrained Qwen2.5-1.5B with its own ceiling (short version, section 8) is an observation I added, not a test; (2) the gap check (section 8) and the scorecard below are extra charts, drawn from numbers the tables already hold; (3) counts of students beating their teachers are given for the readable cells as well as all 15; (4) the gap picture (AN1) shows SciQ alone, for the pair chosen before the run; (5) the example cards skip texts with distressing content, and one such text is left out of the saved examples; (6) cells that cannot be read are named on the charts, not drawn; (7) section 8 gives the students' short training, not the model sizes, as the more likely cause of the failed gap check. Each is logged with its time in the prediction file, under "Deviations found afterwards".
#
# **What this cell does:** scores each prediction by the rules written before the run, from the saved tables, and draws every comparison behind the verdicts with its interval and smallest detectable effect.

# %% tags=["analyse"]
SC = S["scoring"]
fig = plot_scorecard(SC, VERDICT)
save_fig(fig, "scorecard", "Chart of every comparison behind the three predictions: the naive PGR of each main pair (prediction 1), the "
         "confidence loss minus naive PGR per task (prediction 2) and random minus real errors per main pair (prediction 3). Each has a "
         "diamond for the estimate, a bar for its 95% interval and a grey band of plus or minus its smallest detectable effect; rows with "
         f"no readable cell say so. Verdicts: 1 {VERDICT[1]}, 2 {VERDICT[2]}, 3 {VERDICT[3]}.", NB)
plt.show()
display(SC.drop(columns=["scored"]).style.format({k: "{:+.0%}" for k in ["estimate", "lo", "hi"]} | {"smallest detectable": "{:.0%}"},
                                                 na_rep="no readable cell").set_caption(
    "Every comparison behind a prediction: estimate, paired 95% bootstrap interval, smallest detectable effect"))
P1, P2 = S["P1"], S["P2"]
mains = "; ".join(f"{MODEL_NAMES[w]} teaching {MODEL_NAMES[s]} "
                  + (f"{pv(w, s, 'weak'):.0%}" if pv(w, s, "weak") is not None else "no readable task") for w, s in MAIN_PAIRS)
findings = [
    f"**Little to recover.** Only {n_read} of {n_cells} (pair, task) cells have a ceiling at least 3 points above the teacher. GPT-2 large "
    f"never does (section 8).",
    f"**Students and teachers.** The student beat its teacher in {beats_r} of the {len(rd)} readable cells ({beats} of all {n_cells}) "
    f"(section 9, CH1).",
    f"**Naive PGR, mean of readable tasks:** {mains} (the key chart in section 1).",
    f"**Confidence loss.** Averaged over the readable main pairs, it changed PGR by "
    + "; ".join(f"{(S['task_avg'][(t, 'conf')][0] - S['task_avg'][(t, 'weak')][0]):+.0%} on {TASK_SHORT[t]}" for t in TASKS
                if S['task_avg'][(t, 'weak')][0] is not None)
    + f" (section 9, BA1; {TASK_SHORT[[t for t in TASKS if S['task_avg'][(t, 'weak')][0] is None][0]] if any(S['task_avg'][(t, 'weak')][0] is None for t in TASKS) else 'no task'} has no readable main pair).",
    f"**Real against random errors.** Random errors gave a higher PGR in {P3['higher']} of the {n_scored3} main pairs that can be read "
    f"(section 10, CH3).",
    f"**On the teacher's mistakes** naive students of the main pairs got {naive_m.acc.min():.0%} to {naive_m.acc.max():.0%} right and the ceilings "
    f"{ceil_m.acc.min():.0%} to {ceil_m.acc.max():.0%} (section 10, CH4).",
    f"**Predictions.** (1) Positive PGR for at least 3 of 4 main pairs, each between 10% and 50%: **{VERDICT[1]}** ({P1['positive']} "
    f"positive). (2) The confidence loss helps on at least 2 of 3 tasks: **{VERDICT[2]}** ({P2['raised']} of 3). (3) Random errors give "
    f"a higher PGR than real ones for at least 3 of 4 main pairs: **{VERDICT[3]}** ({P3['higher']} of 4; with only 2 of the 4 main pairs readable it could not have held). \"Within noise\" means every "
    f"comparison behind the prediction that can be scored is smaller than its smallest detectable effect.",
]
display(Markdown("\n\n".join(f"{k}. {line}" for k, line in enumerate(findings, 1))))

# %% [markdown]
# *Reading it.* Each row of the chart is one comparison a prediction depends on. A diamond outside the grey band is a difference big enough to detect; inside it, the data cannot tell the difference from zero. The verdicts follow the prediction file's wording on the estimates. **Smallest detectable effect:** 2.8 times the bootstrap standard deviation, the difference I would catch 80% of the time at a two-sided 5% level. With 1,000 test examples each accuracy is good to about plus or minus 3 points, and a PGR divides by the gap, so with a 10-point gap those 3 points become about 30 points of PGR.
#
# **What this cell does:** puts the paper's numbers beside mine, and lists how my set-up differs from the paper's.

# %% tags=["analyse"]
qwen = [p for p in MAIN_PAIRS if p[1] == "qwen2.5-1.5b" and pv(*p, "weak") is not None]
nan = float("nan")


def summary_of(route: str, pairs: list) -> tuple[float, float, float]:
    """Mean PGR of the given pairs (readable ones only) and the interval of that mean."""
    rows = [avg[(avg.weak == w) & (avg.strong == s) & (avg.route == route)] for w, s in pairs]
    rows = [r.iloc[0] for r in rows if len(r)]
    if not rows:
        return (nan, nan, nan)
    return (float(np.mean([r.pgr for r in rows])), *interval(mean_of_draws([r.draws for r in rows])))


lowest = min((p for p in MAIN_PAIRS if pv(*p, "weak") is not None), key=lambda p: pv(*p, "weak"))
MINE = {"naive PGR, all pairs": summary_of("weak", [lowest]), "naive PGR, largest students": summary_of("weak", qwen),
        "naive PGR, smallest teacher and largest student (median)": summary_of("weak", [("gpt2", "qwen2.5-1.5b")]),
        "confidence-loss PGR, smallest teacher and largest student (median)": summary_of("conf", [("gpt2", "qwen2.5-1.5b")])}
fig = plot_beside_paper(avg)
in_range = int(((mn.pgr >= 0.20) & (mn.pgr <= 0.50)).sum())
takeaway_title(fig.axes[0], f"{in_range} of my {len(mn)} readable main pairs {'falls' if in_range == 1 else 'fall'} between 20% and 50% (the paper reports above 20%), at far smaller scale")
save_fig(fig, "ch6_beside_paper", "Chart with two columns, naive training and confidence loss. Grey boxes show the ranges the paper's text gives "
         "for GPT-4-family models on 22 language tasks (naive above 20% and often above 50%; at the largest gap about 25% naive and nearly "
         f"80% with the loss). Diamonds with bars show this notebook's main pairs with a readable task; {in_range} of {len(mn)} naive values "
         "fall between 20% and 50%.", NB)
plt.show()
display(paper_table(MINE).style.set_caption("The paper's numbers (quoted from its text) beside mine. Mine: the lowest readable main pair; "
                                            "the readable Qwen pairs averaged; GPT-2 small teaching Qwen2.5-1.5B"))
display(pd.DataFrame(DIFFERENCES_FROM_PAPER, columns=["what", "paper", "this notebook"]).style.set_caption("How my set-up differs from the paper's"))

# %% [markdown]
# *Reading it.* The grey boxes are ranges quoted from the paper's text, not read off its figures. My diamonds are means over readable tasks with 95% intervals. The comparison is loose: the paper's students are vastly bigger than their teachers in compute, mine about 2 to 12 times in parameters; the paper's numbers are medians over 22 tasks, mine come from one or two tasks per pair.
#
# ## 12. What this does not show
#
# - **The paper's claim, at any scale.** In most cells my strong students, trained on true labels, were no better than their teachers. With no gap there is nothing to recover, so most of the experiment could not be read.
# - **What the students could do.** I trained only their top blocks, for 2 passes over 2,000 examples. Qwen2.5-1.5B did better with no training on two tasks, so that student was held back by the training, not by what it knows; GPT-2 large, which fit its training data worse than GPT-2 small, most likely was too. Full fine-tuning might change the numbers in either direction.
# - **Classification only.** Yes-or-no tasks with a clear right answer. Real oversight involves open-ended work where "right" is harder to define.
# - **Three tasks, three seeds, one test set each.** Seeds share the test set, so intervals that pool seeds are somewhat too narrow.
# - **The analogy is imperfect, as the paper says.** A small model's mistakes are not like a human's mistakes about a superhuman model.
# - **No early stopping, no tuning.** I used the released code's optimiser settings, with a fifth of its default training data and the other changes in section 4, and tuned nothing on the real run. The paper reports that early stopping on true labels, which a real overseer could not do, adds 5 to 15 points of PGR.
#
# ## 13. What I would do next, and how to re-run
#
# **Next.** First make the gap real: fine-tune the students fully, or for longer, on a bigger card, and check that each ceiling beats its teacher and the untrained model before any weak-label run. Then use the debate verdicts from notebook 23 as the weak labels. Re-run from the saved results with `make nb N=21` (no keys, no GPU, a few minutes on a laptop); the training commands are in the appendix.
#
# ## 14. What this means for AI safety

# %% [markdown]
# **What the result tells us.** Very little about weak-to-strong generalisation itself. The method only works when the strong model, trained on true labels, clearly beats its teacher. In my set-up that held in a few cells. There, one pair recovered part of the gap and the other's estimate was below zero, within noise. Neither the confidence loss nor the random-error control showed a difference I could detect. The lesson is about measurement: before scoring an oversight method with PGR, show that the gap exists and that training brings out what the strong model knows.
#
# **How far it goes.** Small models and yes-or-no tasks only. To matter at the frontier, the strong model would have to clearly beat its weak supervisor, and the supervisor's mistakes would have to resemble a person's on hard, open-ended work.
#
# **What it lets us do.**
#
# - **Score oversight ideas with one number.** PGR says how much of a strong model's ability survives weak supervision, once the gap check passes.
# - **A cheap test bed.** The pipeline, with its planted plumbing test and gap check, runs free on one graphics card and can test other training ideas.
#
# **Open questions.**
#
# 1. **Does it hold when the weak labels are wrong in ways the student could easily imitate?** The paper calls this "imitation saliency" ([Burns et al. 2023](https://arxiv.org/abs/2312.09390)). Next: plant a copyable error rule in the teacher's labels.
# 2. **Does debate give better labels than a single weak judge?** Judges reach more truthful answers when two stronger models debate ([Khan et al. 2024](https://arxiv.org/abs/2402.06782)). Next: use notebook 23's debate verdicts as the weak labels.
# 3. **Does the student learn the truth, or the teacher's taste?** Models' stated reasons can differ from their real ones ([Turpin et al. 2023](https://arxiv.org/abs/2305.04388)). Next: repeat CH4 where the gap is real.
# 4. **What if the student is trying to mislead?** AI control asks for safety even when the strong model works against its overseer ([Greenblatt et al. 2023](https://arxiv.org/abs/2312.06942)). Next: train one student to copy its teacher's mistakes on purpose, and check whether anything tells it apart from one that cannot do better.

# %% tags=["analyse"]
fig = safety_map(
    "tr", [("ov", "weak overseers, strong models")], title="This notebook sits in training, and its result matters most for oversight", nb=NB,
    alt="Map of five approaches to AI safety: understand the model's internals, measure its behaviour, shape it in training (highlighted, this "
        "notebook), oversee and control it at run time, and consider its welfare. One arrow runs from training to run-time oversight, labelled "
        "weak overseers, strong models.")
plt.show()

# %% [markdown]
# *Reading it.* The same five boxes appear in every notebook of the series. This one sits in "shape it in training" because it is about what a model learns from imperfect labels. The arrow points to run-time oversight because the underlying problem is the same: an overseer weaker than the model it oversees.
#
# ## Glossary
#
# Each term links to the box where I first explain it.
#
# - [Supervision and labels](#concept-supervision-and-labels): the signal that tells a model the right answer while it learns.
# - [Weak and strong model](#concept-weak-and-strong-model): a smaller teacher and a bigger student.
# - [Fine-tuning with a classification head](#concept-fine-tuning-with-a-classification-head): training an existing model a little more, with one extra layer that outputs a score per label.
# - [Ceiling](#concept-ceiling): the strong model's accuracy when trained on true labels.
# - [Performance gap recovered (PGR)](#concept-performance-gap-recovered-pgr): the share of the teacher-to-ceiling gap the student closes.
# - [Confidence loss](#concept-confidence-loss): training towards a mix of the teacher's label and the student's own confident guess.
# - [Systematic against random error](#concept-systematic-against-random-error): mistakes that follow a pattern, against mistakes that fall by chance.
# - [Soft labels](#concept-soft-labels): labels given as probabilities.
# - [Confidence interval and the bootstrap](#concept-confidence-interval-and-the-bootstrap): a range the true value probably lies in, made by redrawing the test examples.
# - [Seed](#concept-seed): the number that fixes a run's random choices.
#
# <a id="concept-confidence-interval-and-the-bootstrap"></a>
#
# #### Concept: confidence interval and the bootstrap
#
# > **What it is:** a confidence interval is a range the true value probably lies in; at 95%, ranges built this way contain the truth 19 times in 20. The *bootstrap* makes one by redrawing the test examples at random, with repeats allowed, 10,000 times and recomputing the number each time. The middle 95% of those recomputed values is the interval.
# > **How I use it here:** I redraw the same test examples for teacher, student and ceiling together (a *paired* bootstrap), because they were scored on the same examples. For a single accuracy I use a *Wilson interval*, a standard formula for a proportion that behaves well near 0% and 100%.
# > **Why it matters:** PGR divides one small difference by another, so it is noisy. Without an interval a lucky test set could look like a finding.
#
# <a id="concept-seed"></a>
#
# #### Concept: seed
#
# > **What it is:** the number that fixes a run's random choices, so it can be repeated exactly.
# > **How I use it here:** the seed sets the order in which training examples are shown. Each seed retrains the teacher as well as the student, so the spread across seeds shows how much the result moves from run to run.
# > **Why it matters:** fine-tuning small models is noisy. A result that holds on one seed and not the others is not a result.
#
# **Other terms, explained where they first appear:** *model*, *label*, *teacher*, *student*, *accuracy* (section 2); *parameters* (the adjustable numbers in a model); *token* (a word or piece of a word); *cross-entropy* (the usual training score for a classifier); *logistic regression* (a simple classifier that weighs words); *Wilson interval* (an interval for a proportion); *smallest detectable effect* (the smallest difference the data would catch 80% of the time).
#
# **Original paper:** Burns et al. 2023, [Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak Supervision](https://arxiv.org/abs/2312.09390). **Released code:** [github.com/openai/weak-to-strong](https://github.com/openai/weak-to-strong).
#
# ## One-page visual summary
#
# **What this cell does:** draws a one-page summary card from the same saved tables as everything above. The middle is the key chart, CH2.

# %% tags=["analyse"]
fig = summary_card(
    "Can a weak teacher train a strong student?",
    left=[("Question", "Trained only on a weaker model's labels, does a stronger model end up better than its teacher?\nReplicates Burns et al. 2023 at small scale."),
          ("What I did", "3 yes-or-no tasks. Teachers: GPT-2 small, medium. Students: GPT-2 large, Qwen2.5-1.5B.\n"
                         f"Naive, confidence loss and a random-error control, 3 seeds: {len(RUNS)} fine-tunes on one GPU, 0 USD.")],
    right=[("What I found", f"Only {n_read} of {n_cells} cells had a gap to recover; GPT-2 large never beat its teachers by 3 points.\n"
                            f"Readable naive PGR: {mn.pgr.min():.0%} and {mn.pgr.max():.0%}.\n"
                            f"None of the 3 predictions held.\nQwen with no training beat its trained ceiling on {len(zs_above)} tasks."),
           ("What it does not show", "The paper's claim at any scale: my training left the students little better than their teachers.\n"
                                     "Classification only.")],
    image=ROOT / "figures/21/pgr_naive.png", footer="AI Safety Replications, part 21. Study scale. Original paper: arxiv.org/abs/2312.09390",
    nb=NB, name="visual_summary",
    alt="One-page summary card. Left: the question and what I did. Middle: the chart of the share of the gap recovered with naive training "
        f"for five pairs. Right: what I found (only {n_read} of {n_cells} cells had a gap; readable naive PGR {mn.pgr.min():.0%} and "
        f"{mn.pgr.max():.0%}; the three predictions did not hold) and what it does not show.")
plt.show()

# %% [markdown]
# *How to read this picture.* It is the whole notebook on one page: the question and method on the left, the key chart in the middle (each diamond is one pair's share of the gap recovered; right of the solid line means the student beat its teacher), and the findings and limits on the right.
#
# ## Appendix: reproduce
#
# Nothing here is needed to read the notebook. It is for anyone who wants to re-run the training.
#
# **Cost.** 0 USD: no paid API and no rented machine. The training ran on my own RTX 3080 (section 8 prints the hours).
#
# **Commands.**
#
# ```
# uv sync
# make nb N=21                         # run this notebook from the saved results, no keys, no GPU
#
# # the training, on a machine with a CUDA graphics card (8 GB is enough):
# uv sync --extra model
# uv run --extra model --with pyarrow python -m scripts.prepare_data_21 --out ~/sr21-work/tasks
# flock /tmp/gpu.lock uv run --extra model python -m scripts.train_21 --plumbing --rows 1000             # the plumbing test, about 5 minutes
# uv run --extra model python -m scripts.train_21 --plumbing --rows 1000 --combine                        # write data/21/plumbing_1000/
# uv run --extra model pytest -q tests/test_w2s21.py -k plumbing_1000                                     # the gate
# flock /tmp/gpu.lock uv run --extra model python -m scripts.train_21                                     # the real run, about 5 GPU hours
# uv run --extra model python -m scripts.train_21 --combine                                               # write data/21/*.csv.gz
# ```
#
# On my PC a shell script ran the last four steps in order. Its log is saved as `data/21/log_21_real.txt`, and the plumbing gate's log as `data/21/plumbing_1000/log_21_gate.txt`. Both are as the run wrote them, with one edit: the folder path on my machine is replaced by `<repo>` (two lines in the run log, one in the gate log). One saved example was left out of `data/21/examples.json` because of its content, by a skip list added to the example picker in `scripts/train_21.py` after the run (nothing else in that file changed); it was never displayed. The notebook reads the results only if the run log shows the gate passed and ends `REAL_DONE`.
#
# **Pinned versions.** Models: `openai-community/gpt2`, `gpt2-medium`, `gpt2-large` and `Qwen/Qwen2.5-1.5B` (plumbing: `Qwen/Qwen2.5-0.5B-Instruct`), each at the revision in `scripts/train_21.py`. Data: `allenai/sciq`, `google/boolq` and `fancyzhx/amazon_polarity` at the revisions in `studies/w2s21.py`. Settings: Adam, batch 32, 2 epochs, cosine decay, learning rate 5e-5 (GPT-2 small, medium) or 1e-5 (larger) for the layers and 1e-3 for the head, confidence loss alpha 0.5 with a 20% warm-up. Software: see `data/21/run_info.json`.
