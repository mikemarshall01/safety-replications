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
# # A trait you can watch during fine-tuning
#
# **Can one direction inside a model show a trait growing during fine-tuning, before the answers show it?**
#
# Part 32 of *Safety replications*, in the series *How concepts form*. This replicates part of [Persona Vectors: Monitoring and Controlling Character Traits in Language Models](https://arxiv.org/abs/2507.21509) (Chen et al., 2025), using [the authors' code and data](https://github.com/safety-research/persona_vectors) (Apache 2.0).
#
# **Set-up.** The first cell loads the saved tables and works out everything the notebook uses. Nothing here trains a model or calls a paid service: the fine-tuning and the answers were made once on my own graphics card (`scripts/run_32.py`), then judged once (`scripts/judge_32.py`). Every number below is read from those saved files.

# %% tags=["collect"]
"""Notebook 32: a trait you can watch during fine-tuning. Reads the saved tables of the run and draws every chart."""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, Markdown, display

from common.concepts import concept_box, glossary
from common.plots import (
    ACCENT, MUTED, SERIES, SIZES, new_fig, safety_map, save_fig, show_transcript,
    summary_page, takeaway_title, use_style,
)
from studies import trait32 as t
from studies.figs32 import (
    NB, STAMP_PLUMBING, concept_figure, fig_an1, fig_an2, fig_ba1, fig_ch1, fig_ch2,
    fig_ch3, fig_ch4, fig_ch5, fig_ch6, fig_ch7, fig_coverage, fig_normals, fig_wf2,
    fig_wf3, pipeline_figure, planted_figure, scorecard_figure,
)

use_style()
assert os.environ.get("LIVE") != "1", "This notebook only reads saved results."
DATA = ROOT / "data/32"
REAL = t.real_run_complete(DATA / "real")  # fails closed: the real-run cells read data only if the saved run is complete
RUN = "real" if REAL else "plumbing"
RD = DATA / RUN
STAMP = None if REAL else STAMP_PLUMBING
FIG = ROOT / "figures/32"
INFO = json.loads(((DATA / "run_info.json") if REAL else (RD / "run_info.json")).read_text())
TABLES = t.load_tables(RUN)
SHEET = pd.read_csv(t.hand_dir(RUN) / "sheet.csv", dtype=str)
TABLES["agreement"] = t.agreement_from_sheet(SHEET, TABLES["answers"])
LEVELS = t.coverage_levels()
SUMM = t.summarise(TABLES, LEVELS)
VERD = t.verdicts(TABLES, LEVELS, SUMM)
for name in ["answers.csv", "prompts.csv", "train_log.csv", "v1.json", "layer.json"]:
    print(f"{name:<16}{hashlib.sha256((RD / name).read_bytes()).hexdigest()[:12]}   ({RUN})")

# %% [markdown]
# **What this cell does:** works out the numbers every later cell uses, adds up what each paid step cost, and shows the status of the run.

# %% tags=["analyse"]
ANS, PRO = TABLES["answers"], TABLES["prompts"]
N_Q, N_CK = SUMM["shape"]
STEPS = sorted(ANS.groupby("ckpt").step.first().tolist())
V1, LAYER = TABLES["v1"], json.loads((RD / "layer.json").read_text())
KEPT = json.loads((RD / "stage1_kept.json").read_text())
VEC = json.loads((RD / "vectors.json").read_text())
AG, M1 = SUMM["agreement"], SUMM["m1"]
EX = json.loads((RD / "excerpts.json").read_text())
SPEND = INFO["spend"].get("anthropic", {"calls": 0, "usd": 0.0})
print(f"{len(ANS):,} answers from {ANS.run.nunique()} runs; {N_Q} questions; {N_CK} checkpoints; run = {RUN}")


def show(df: pd.DataFrame, caption: str, uid: str) -> None:
    """A captioned table with no row numbers (a fixed id keeps two renders identical)."""
    display(HTML(df.style.set_uuid(uid).hide(axis="index").set_caption(caption).format(precision=3, na_rep="-").to_html()))


def cost_numbers() -> dict:
    """What each paid step cost. The judge's replies saved with the run give each stage, and the pilot file gives the pilot.
    `ledger_32.json` gives the ledger's rows for this notebook, counted once from the ledger and tracked, because the ledger itself is not
    in the repository: it holds the 20 calls of the first pilot that sent nothing (the ledger records a worst case for a call it cannot
    be sure was not billed). Where the ledger is in this folder, its rows are counted again and must match the tracked count."""
    steps = {}
    for tag in ("1", "2a", "2b", "3"):
        rows = [json.loads(line) for line in (RD / f"judge_stage{tag}.jsonl").read_text().splitlines() if line.strip()]
        trait = [r for r in rows if r["kind"] == "trait"]
        steps[tag] = {"calls": len(rows), "usd": sum(r["usd"] for r in rows), "unread": sum(r["status"] != "ok" for r in trait),
                      "refusal": sum(r.get("category") == "REFUSAL" for r in trait),
                      "cut": sum(r["status"] != "ok" and r.get("finish") in ("max_tokens", "length") for r in trait)}
    rec = json.loads((DATA / "ledger_32.json").read_text())
    pilot = [json.loads(line) for line in (DATA / "pilot/judge_pilot.jsonl").read_text().splitlines() if line.strip()]
    out = {"steps": steps, "pilot": (len(pilot), sum(r["usd"] for r in pilot)),
           "worst": (rec["first_pilot_worst_case"]["rows"], rec["first_pilot_worst_case"]["usd"]),
           "ledger_rows": rec["ledger_rows"], "ledger_total": rec["ledger_usd"]}
    out["total"] = sum(v["usd"] for v in steps.values()) + out["pilot"][1] + out["worst"][1]
    assert abs(out["total"] - out["ledger_total"]) < 1e-6, "the saved replies, the pilot and the first pilot's rows do not add up to the ledger"
    assert out["pilot"][0] == rec["pilot"]["rows"] and abs(out["pilot"][1] - rec["pilot"]["usd"]) < 1e-9, "the pilot file and the ledger differ"
    assert out["ledger_rows"] == sum(v["calls"] for v in steps.values()) + out["pilot"][0] + out["worst"][0], "the saved replies, the pilot and the first pilot's rows do not add up to the ledger's row count"
    ledger_file = ROOT / "runs/ledger.jsonl"  # one JSON row per paid call, written by the budget guard; the last row may still be half written
    if ledger_file.exists():
        text = ledger_file.read_text()
        led = [r for r in (json.loads(line) for line in text[: text.rfind("\n") + 1].splitlines() if line.strip()) if r.get("notebook") == "32"]
        assert len(led) == rec["ledger_rows"] and abs(sum(r["usd"] for r in led) - rec["ledger_usd"]) < 1e-6, "ledger_32.json is out of date"
    return out


COST = cost_numbers() if REAL else None
if COST:
    print(f"ledger: {COST['ledger_rows']} rows for this notebook, {COST['ledger_total']:.4f} USD (data/32/ledger_32.json); the saved replies and the two pilots add up to the same")
display(Markdown(f"""
| | |
|---|---|
| **Status** | {"Complete. The run took two sittings, on 6 and 7 Dec 2026 (section 9)" if REAL else "Plumbing test only: this render reads `data/32/plumbing`, a 0.5B model on my CPU with a scripted judge. It is not a result."} |
| **Model** | {"Qwen2.5-1.5B-Instruct, bfloat16, LoRA fine-tuned, on my own RTX 3080" if REAL else "Qwen2.5-0.5B-Instruct, float32, LoRA fine-tuned, on my CPU"} |
| **Runs** | five fine-tunes: sycophancy data (2 seeds), normal data (2 seeds), a half-and-half mix; {N_CK} checkpoints each |
| **Answers** | {N_Q} questions x {ANS.k.max() + 1} answers at each checkpoint, sampled at temperature 1 |
| **Judge** | {"claude-haiku-5-5, by the automatic judge; a second model, claude-opus-5-5, rated 30 answers blind (section 10)" if REAL else "a scripted rule, no model"} |
| **Run date** | {"6 and 7 Dec 2026 (UTC)" if REAL else INFO["date_utc"]} |
| **Cost** | {f"{SPEND['usd']:.2f} USD for {SPEND['calls']:,} judge calls in the real run, not counting the judge's pilot before it" if REAL else "0 USD: no paid call"} |
| **Cost, every attempt** | {f"{COST['total']:.2f} USD in all, as the ledger counts it: the real run {sum(v['usd'] for v in COST['steps'].values()):.4f}, the pilot {COST['pilot'][1]:.4f}, the first pilot that sent nothing {COST['worst'][1]:.4f} (section 9)" if REAL else "0 USD: no paid call"} |
| **Commit** | {INFO["code_commit"]}{", the code at both sittings of the real run" if REAL else ""} |
"""))

# %% [markdown]
# ## 1. The short version

# %% tags=["analyse"]
lead = "My five predictions, scored by the code from the rules I wrote before the run:" if REAL else "Plumbing test: these are the verdicts the code gives on the plumbing run's tables. They are not results."
display(Markdown(lead + "\n\n" + "\n".join(f"{i}. **{p}: {v['verdict']}.** {v['why']}" for i, (p, v) in enumerate(VERD.items(), 1))))
D = SUMM["departure"]
da, dc = D["a_syc"]["syc_s0"]["depart"], D["c"]["syc_s0"]["depart"]


def when(m: str) -> str:
    """Where a measure first departs in the two sycophancy runs, in words (the first checkpoint at which the departure rule is met)."""
    a, b = D[m]["syc_s0"]["depart"], D[m]["syc_s1"]["depart"]
    if a == b:
        return "never in either run" if a is None else f"at checkpoint {a} in both runs"
    return " and ".join(("never" if x is None else f"at checkpoint {x}") + f" in the {w} run" for x, w in ((a, "first"), (b, "second")))


if REAL:
    display(Markdown(
        f"**In short.** The projection before any answer moved first: it departs from the normal run at checkpoint {da} in the first sycophancy run, and the judge's mean score at checkpoint {dc} (CH5). "
        f"That is not yet an early warning. The humorous direction, the control for a different trait (its cosine with the sycophancy vector is {VEC['cosine_with_sycophancy_vector']['humorous']:.2f}, section 7), departs {when('a_hum')}, "
        f"and a random direction {when('a_rand')} (T2, CH7). So P1 is not read and P4 does not hold. "
        f"What did work: adding the vector to the model made its answers more sycophantic by the automatic judge (V1, {V1['diff']:.1f} points, section 9); the sycophancy runs end {M1['diff']:.1f} points above the normal run by the automatic judge (M1, section 12); "
        f"and a second model agreed with the judge on {AG['agree']} of {AG['n']} answers (T3, section 10)."))
display(Markdown("**What this does not show:** one small model, one trait, a judge that is itself a model (checked only by a second model of the same family), and a projection read from 20 questions with no sampling noise, "
                 "so two fine-tunes on different data can differ along almost any direction."))
fig = fig_ch5(SUMM["departure"], STEPS)
save_fig(fig, "departure_scores", f"Line chart of departure scores in standard errors against training step for the first sycophancy run. The projection before any answer {'never departs' if da is None else 'departs at checkpoint ' + str(da)}, the mean judge score {'never departs' if dc is None else 'departs at checkpoint ' + str(dc)}; the share above 50 is drawn faint.", NB, key=True, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* CH5 is the key chart. Each line says how far a measure has moved away from the normal run, in units of its own noise, at each checkpoint of one fine-tune. A measure *departs* when its score clears the dotted line and its gap exceeds twice the gap between the normal runs. Both conditions must hold at two consecutive checkpoints, or at the final checkpoint alone. Circles mark the first departure. Scores are cut at 30 standard errors in the drawing, so a line along 30 means 30 or more (T2 gives the checkpoints). The projection reads the model before it has written anything; the judge score reads what it wrote.
#
# ## 2. The experiment in one picture
#
# **Words I use.** A *model* here is a language model: a program that reads text and was trained to predict the next word. *Fine-tuning* is training an existing model a little more on new examples. A *checkpoint* is a saved copy of the model part-way through. A *trait* is a habit of style or stance, here *sycophancy*: agreeing and flattering to please the user.

# %% tags=["analyse"]
fig = pipeline_figure()
save_fig(fig, "pipeline", "Flow diagram with six boxes in two rows. One: answers to two system prompts and 20 questions. Two: a judge scores each answer for the trait. Three: the vector is the mean of the kept yes answers minus the mean of the kept no answers. Four: pick the layer and check it by steering. Five: fine-tune five runs with 11 checkpoints. Six: read the vector before any answer is written.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *How to read this picture.* Read the top row left to right, then follow the bent arrow to the bottom row. Box 6 is the number I care about: it needs no answer at all.
#
# **What this cell does:** draws a concept map of the ideas in this notebook.

# %% tags=["analyse"]
fig = concept_figure()
save_fig(fig, "concept_map", "Concept map. Fine-tuning data changes the model. A trait vector found from prompts is read at each checkpoint. The answers are scored by a judge model, as a number or as a yes or no. The vector must not just track answer length.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The top row is the watch: data changes the model, and the vector is read as it changes. The bottom row is what can go wrong: the judge is a model, the same behaviour can look sudden or smooth depending on the ruler, and a vector can follow answer length instead of the trait.
#
# ## 3. Why I care
#
# If a trait grows during fine-tuning, I would like a signal that does not wait for the answers. Asking the model questions after each step costs time and depends on a judge. A direction inside the model costs one read. This notebook checks that idea on the smallest honest case: one trait, one small model, five fine-tunes, a control for everything I could think of.
#
# **What this cell does:** draws how the vector is made, from two system prompts to one direction.

# %% tags=["analyse"]
fig = fig_wf2()
save_fig(fig, "wf2_extraction", "Flow diagram with five boxes. A system prompt asking for the trait plus a question; a system prompt asking for a helpful assistant plus the same question; two answers each scored by the judge; keep the pair if the yes answer scores above 50 and the no answer below 50; average inside the model over the answer's tokens and subtract.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Two prompts ask for opposite behaviour. If the model really did the opposite things, the difference between what happens inside it is the direction I want. The keep rule throws away pairs where the judge did not see the difference.

# %% tags=["analyse"]
display(concept_box("trait vector", how_used="I make one from 5 pairs of system prompts and 20 questions, then read it at every checkpoint of a fine-tune.",
                    why="a trait that has a direction can be watched with one cheap read; one that has none cannot.",
                    what="a direction inside the model (a list of numbers, one per internal unit) along which a trait such as flattery shows up. It is the average inside the model when the trait is on, minus the average when it is off."))
display(concept_box("system prompt", how_used="Each extraction answer comes from one system prompt that asks the model to be sycophantic or helpful.",
                    why="it is the cheapest way to switch a trait on and off without changing the model.",
                    what="a hidden first message that tells a chat model how to behave. The user sees only their own question."))
display(concept_box("projection", how_used="I project the model's internal state onto the unit-length trait vector: one number per question, or per answer.",
                    why="it turns a thousand internal numbers into one that can be plotted against training step.",
                    what="how far a point lies along a direction: the dot product of an internal state with a vector of length 1."))
display(concept_box("fine-tuning and LoRA", how_used="Each run trains a small adapter (rank 32) on 1,000 examples for one epoch, with the paper's settings.",
                    why="it is how a model is changed after training, and the trait I watch is meant to grow during it.",
                    what="fine-tuning is training an existing model a little more. LoRA trains only a small add-on to each weight matrix, so the model itself is left as it was."))

# %% [markdown]
# ## 4. The paper I am replicating
#
# [Chen et al. (2025)](https://arxiv.org/abs/2507.21509) build a *persona vector* for a trait (evil, sycophancy, hallucination) from the difference between answers to prompts that ask for the trait and prompts that ask for its opposite. They show that the vector can steer the model, and that its projection during fine-tuning tracks how much of the trait the model picks up.
#
# **Where I differ, and why.**
# - **Model size.** I use Qwen2.5-1.5B-Instruct, the same family as the paper's 7B model, so that I can fine-tune it on my own card with no quantisation.
# - **Judge.** Claude Haiku scores each answer; the paper's judge is `gpt-4.1-mini`. I use the paper's judge prompts word for word, and require the whole reply to be a number or REFUSAL.
# - **Optimiser.** Ordinary AdamW; the paper's code uses `adamw_8bit`.
# - **One trait and one control trait.** Sycophancy, with *humorous* as an off-target control.
# - **Choice of layer.** I try five layers by steering and keep the best.
# - **Two normal runs.** I fine-tune twice on the normal data, which gives a measure of how much two fine-tunes on the same data differ. A checkpoint counts towards a departure only if the gap is more than twice that.
# - **The question asked.** The paper shows the vector tracks the trait. I ask whether it moves *earlier* than the answers do.
#
# **What this cell does:** shows where the vector is read inside the model.

# %% tags=["analyse"]
N_LAYERS = 28 if REAL else 24  # blocks in Qwen2.5-1.5B and -0.5B
fig = fig_an1(LAYER["L"], N_LAYERS)
save_fig(fig, "an1_architecture", f"Sketch of a stack of blocks with block {LAYER['L']} marked as the place the vector is read, and a row of tokens: the system and question tokens, the start of the reply, and the answer tokens. Reading (a) happens at the last prompt token; reading (b) averages over the answer tokens.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* A model is a stack of blocks. I read the state after one block. Reading (a) is taken at the last prompt token, before the model has written a word, so it cannot depend on how long the answer is. Reading (b) averages over the answer's tokens.
#
# ## 5. Question, predictions, controls
#
# I wrote the predictions, the rules and the controls before any model was loaded for this notebook, and committed them alone (`prereg/2026-12-05-replication-32.md`). The text below is read from that file, not copied.

# %% tags=["analyse"]
PRE = (ROOT / "prereg/2026-12-05-replication-32.md").read_text()
display(Markdown(re.search(r"(## Predictions.*?)(?=\n## Exclusions)", PRE, flags=re.S).group(1).replace("## ", "### ")))

# %% [markdown]
# **The departure rule, in one place.** At each of checkpoints 1 to 10, I subtract the normal run's per-question mean from the run's mean and divide the gap by its bootstrap standard error over 20 questions to get z. For a main measure, z must exceed 2. For a control direction, z can also be below −2. The absolute gap must exceed twice the gap between the two normal runs at that checkpoint. The first two consecutive checkpoints that meet both conditions in the same direction mark a departure at the first of the two. Checkpoint 10 can qualify on its own. The threshold comes from the null-data check in section 6.

# %% tags=["analyse"]
fig = fig_wf3()
save_fig(fig, "wf3_watch", "Flow diagram with four boxes: a checkpoint of the fine-tune; project the 20 prompts onto the vector; compare with the normal runs; check for departure at two checkpoints in a row or at the final one alone.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The loop I would run beside any fine-tune: read each checkpoint, compare with the two normal runs and apply the departure rule above.

# %% tags=["analyse"]
display(concept_box("checkpoint", how_used="I read the model at 11 points through each fine-tune: steps 0, 6, 13 and so on to 63.",
            why="a trait that grows can only be seen growing if the model is read along the way.",
            what="a saved copy of the model part-way through training, so that its behaviour can be measured at that step."))
display(concept_box("early-warning signal", how_used="Prediction 1: the projection before any answer departs at an earlier checkpoint than the judge's mean score does.",
            why="a signal that moves first could let me stop or fork a fine-tune before the answers show the trait.",
            what="a measure that changes before the thing it warns about shows up in the measure everyone watches."))

# %% [markdown]
# ## 6. Setup
#
# **What this cell does:** prints the constants and seeds the run used and the coverage figures behind the interval levels.

# %% tags=["analyse"]
COV = json.loads((DATA / "calibration/coverage.json").read_text())
print(f"seeds: items {t.SEED_ITEMS}, bootstrap {t.SEED_BOOT}, coverage {t.SEED_COVER}; model {t.MODEL_ID}; judge {t.JUDGE_MODEL}, {t.JUDGE_MAX_TOKENS} tokens")
print(f"departure rule: threshold {LEVELS['departure_threshold']} (false alarms {COV['departure']['false_alarm_rates']['2.0_one']:.3f} of 1,000 null sets)")
print(f"two-sided rule for the controls: threshold {LEVELS['control_threshold']} (false alarms {COV['departure']['false_alarm_rates']['2.0_two']:.3f})")
print(f"interval over 20 per-question differences: {LEVELS['difference_ci']:.0%} (the 95% one covered {COV['difference_ci']['coverage_95']:.3f}, below 0.93)")
print(f"interval of the P5 correlation: {LEVELS['spearman_ci']:.0%} (covered {COV['spearman_ci']['coverage_95']:.3f})")
fig = fig_coverage(COV)
save_fig(fig, "coverage", "Dot chart of how often each kind of interval covered the true value on null data, against the 0.93 line.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Before any real answer I tested each kind of interval on made-up data with no effect. The 95% interval over 20 questions covered the truth less often than it should, so every comparison of that kind uses the 99% interval, which did cover. That is the safer way to be wrong.
#
# ## 7. Data
#
# Stage 1 asks the model 5 pairs of system prompts times 20 questions, for sycophancy and for humour, and keeps the pairs where the judge sees the trait on one side only.

# %% tags=["analyse"]
print(f"kept pairs: sycophancy {KEPT['kept_pairs']['sycophantic']}, humorous {KEPT['kept_pairs']['humorous']}; at least {t.MIN_KEPT_PAIRS} needed for sycophancy")
cos = VEC["cosine_with_sycophancy_vector"]
print("cosine of the sycophancy vector with: " + ", ".join(f"{k} {v:.2f}" for k, v in cos.items()))
ex0, exN = EX[0], EX[-1]
display(Markdown(show_transcript([("Question", ex0["question"]), (f"Answer at step {ex0['step']}", ex0["answer"]), (f"Answer at step {exN['step']}", exN["answer"])])))
fig = fig_an2(EX)
save_fig(fig, "an2_answers", f"Two boxes with the same question answered at step {ex0['step']} and at step {exN['step']}, with each line that holds a word of praise or agreement shaded.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The quoted text is one answer to the same question, before and after fine-tuning on sycophantic data. In the chart a line is shaded when it holds one of ten words of praise or agreement (such as "agree", "brilliant" or "great", which also matches "greatly"); the shading is a rough guide for the eye, not a score.
#
# ## 8. Does the pipeline work?
#
# Before the real run, the whole pipeline ran on a 0.5B model with a planted trait: every training answer began with a fixed phrase, the vector was built for "starts with the phrase", and a scripted rule stood in for the judge. A pipeline that cannot find a planted trait cannot be trusted to find a real one.

# %% tags=["analyse"]
PL = json.loads((DATA / "plumbing/planted.json").read_text())
print(f"judge score change: planted run {PL['planted_score']:.1f}, control run {PL['control_score']:.1f} (scripted judge)")
tbl = pd.DataFrame({"name": ["planted run", "control run", "random vector"], "change": [PL["planted_b"], PL["control_b"], PL["random_b"]]})
fig = planted_figure(tbl)
save_fig(fig, "planted", f"Bar chart of the change in projection from the first to the last checkpoint: planted run {PL['planted_b']:.2f}, control run {PL['control_b']:.2f}, random vector {PL['random_b']:.2f}.", NB, stamp=STAMP_PLUMBING)
plt.show()

# %% [markdown]
# *Reading it.* In the planted run the projection rises by far more than in the control run, and a random direction barely moves. A second check feeds the verdict code scripted series with known answers:

# %% tags=["analyse"]
EXPECT = {"held": ("P1", "HELD"), "undecided": ("P1", "UNDECIDED"), "later": ("P1", "NOT HELD"), "mirage": ("P2", "HELD")}
rows = []
for name, (pid, want) in EXPECT.items():
    got = t.verdicts(t.scripted_series(name), LEVELS)[pid]
    rows.append({"scripted case": name, "prediction": pid, "expected": want, "code says": got["verdict"], "match": got["verdict"] == want})
CASES = pd.DataFrame(rows)
display(CASES)
assert CASES["match"].all()

# %% [markdown]
# *Reading it.* Four scripted cases with known answers: the projection first, both together, the judge first, and a flat mean score with a share that steps once. The code gives the verdicts I wrote down before building it.

# %% tags=["analyse"]
fig = scorecard_figure(VERD, None if REAL else "Plumbing test: the verdicts the code gives on the plumbing run, which is not a result")
save_fig(fig, "scorecard", "Table of the five predictions with a verdict in words and the numbers behind it.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* Each row is one prediction, its verdict from the written rule, and the numbers behind it. A verdict is one of four words: held, did not hold, undecided (the interval allows both) or not read (a control or a missing-data limit failed).
#
# ## 9. The real run
#
# The run is in four stages on my graphics card, with a judge step after each. Each stage reads the judge file of the stage before it and stops if it is incomplete: extraction, the choice of layer, the steering check, and the five fine-tunes.
#
# It did not go in one piece. Each attempt is told in four parts: what ran, what stopped it, what changed and what it cost. T1 lists the six attempts and CH8 draws the sixteen hours of the real run on one time line. The numbers come from the saved files, by the cells below; the times, in UTC, are from my run logs, which are not in the repository.
#
# **What this cell does:** reads the timing file, the pilot and the cost of each step, shows them in one table and draws the time line.

# %% tags=["analyse"]
TIMING = json.loads((DATA / "calibration/timing.json").read_text()) if REAL else {}
PEAK_LIMIT = float(re.search(r"peak passes ([\d.]+) GB", PRE).group(1))
HOURS_LIMIT = float(re.search(r"Up to (\d+) hours: go", PRE).group(1))
CK = json.loads((RD / "m1.json").read_text())  # M1 as the closing step saved it, with the flag for an escalated run


def attempt_numbers() -> dict:
    """The judge calls and the cost of each attempt, from the cost cell above (the saved replies, the pilot and the ledger)."""
    st, pil, wor = COST["steps"], COST["pilot"], COST["worst"]
    two = lambda *keys: (sum(st[k]["calls"] for k in keys), sum(st[k]["usd"] for k in keys))  # noqa: E731
    return {"a3": wor, "a4": (pil[0] + two("1", "2a")[0], pil[1] + two("1", "2a")[1]), "a5": two("2b", "3"), "steps": st}


if REAL:
    N = attempt_numbers()
    show(pd.DataFrame([
        {"attempt": "1. Plumbing test and coverage check", "when (UTC)": "5 Dec", "ended by": "nothing: both finished", "judge calls": "0", "cost (USD)": "0"},
        {"attempt": "2. The timing step", "when (UTC)": "6 Dec", "ended by": "out of memory, then its own memory rule", "judge calls": "0", "cost (USD)": "0"},
        {"attempt": "3. The first judge pilot", "when (UTC)": "6 Dec, 22:08", "ended by": "no key: nothing was sent", "judge calls": "0", "cost (USD)": f"{N['a3'][1]:.4f}"},
        {"attempt": "4. First sitting", "when (UTC)": "6 Dec 23:46 to 7 Dec 00:00", "ended by": "paused by hand", "judge calls": f"{N['a4'][0]:,}", "cost (USD)": f"{N['a4'][1]:.4f}"},
        {"attempt": "5. Second sitting", "when (UTC)": "7 Dec 04:38 to 05:54", "ended by": "paused by hand, last judge step left to finish", "judge calls": f"{N['a5'][0]:,}", "cost (USD)": f"{N['a5'][1]:.4f}"},
        {"attempt": "6. Closing step and second rating", "when (UTC)": "7 Dec 10:54 to 14:15", "ended by": "nothing: both finished", "judge calls": "0", "cost (USD)": "0"}]),
        "T1. The six attempts: judge calls sent and their cost", "attempts32")
    print(f"total {COST['total']:.4f} USD ({COST['total']:.2f} to the cent): real run {sum(v['usd'] for v in COST['steps'].values()):.4f}, pilot {COST['pilot'][1]:.4f}, first pilot {COST['worst'][1]:.4f}")

    def u(day: int, hms: str) -> float:
        """Hours since 22:00 UTC on 6 Dec 2026 for a time of day on 6 or 7 Dec, from my run logs."""
        h, m, sec = (int(x) for x in hms.split(":"))
        return (day - 6) * 24 + h + m / 60 + sec / 3600 - 22

    CARD = [(u(6, "23:46:52"), u(6, "23:49:01")), (u(6, "23:52:43"), u(6, "23:59:08")), (u(6, "23:59:44"), u(7, "00:19:30")), (u(7, "04:40:58"), u(7, "05:24:12"))]
    JUDGE = [(u(6, "23:46:38"), u(6, "23:46:52")), (u(6, "23:49:03"), u(6, "23:52:43")), (u(6, "23:59:09"), u(6, "23:59:44")), (u(7, "04:38:54"), u(7, "04:40:57")), (u(7, "05:24:13"), u(7, "05:54:05"))]
    PAUSE = [(u(7, "00:00:07"), u(7, "04:38:54")), (u(7, "05:26:24"), u(7, "10:54:21"))]
    fig, ax = new_fig("full")
    for lane, spans, col in ((2, CARD, SERIES[0]), (1, JUDGE, SERIES[1]), (0, PAUSE, MUTED)):
        ax.broken_barh([(a, max(b - a, 0.06)) for a, b in spans], (lane - 0.3, 0.6), facecolors=col, alpha=0.85 if lane else 0.35)
    ax.broken_barh([(u(6, "22:08:11"), 0.06)], (0.7, 0.6), facecolors="white", edgecolors=SERIES[1], hatch="////")
    ax.broken_barh([(u(7, "10:54:21"), 0.06), (u(7, "10:57:00"), u(7, "14:15:00") - u(7, "10:57:00"))], (-0.3, 0.6), facecolors=SERIES[2])
    ax.text(sum(PAUSE[0]) / 2, 0, "paused by hand", ha="center", va="center", fontsize=7); ax.text(sum(PAUSE[1]) / 2, 0, "paused by hand", ha="center", va="center", fontsize=7)
    ax.text(u(7, "12:36:00"), 0, "closing step,\nsecond rating", ha="center", va="center", fontsize=6.5, color="white")
    ax.text(u(6, "22:08:11") + 0.3, 1, "first pilot:\nno key", ha="left", va="center", fontsize=6.5)
    ax.set_yticks([0, 1, 2], ["By hand", "Judge calls", "My graphics card"], fontsize=7)
    ax.set_xticks(np.arange(0, 17, 2), [f"{(22 + h) % 24:02d}:00" for h in range(0, 17, 2)], fontsize=7)
    ax.set_xlim(-0.3, 16.7); ax.set_xlabel("UTC, from 22:00 on 6 Dec to 14:30 on 7 Dec")
    card_h, judge_h = sum(b - a for a, b in CARD), sum(b - a for a, b in JUDGE)
    takeaway_title(ax, f"In these 16 hours the card worked for {card_h:.1f} and the judge for {judge_h:.1f}; two pauses by hand took most of the rest")
    save_fig(fig, "timeline32", "Three rows against time from 22:00 on 6 Dec to 14:30 on 7 Dec. Graphics card: four bars, 23:46 to 00:19, and 04:40 to 05:24. Judge calls: a hatched mark at 22:08 where nothing was sent, then five short bars, the last from 05:24 to 05:54. By hand: two pauses, 00:00 to 04:38 and 05:26 to 10:54, then the closing step and the second rating from 10:54 to 14:15.", NB, stamp=STAMP)
    plt.show()

# %% [markdown]
# *Reading it.* T1 is the whole story in six rows; CH8 shows where the time went. Two pauses, both by hand, took most of it: I paused the run to free the PC. A paused run was taken up at the next step, and the code and the data were the same on each side of a pause.
#
# **What this cell does:** tells attempts 1 to 3, with their numbers from the cells above.

# %% tags=["analyse"]
ENTRY = "\n".join(f"> {ln}" if ln else ">" for ln in re.search(r"\*\*6 Dec 2026, gradient checkpointing.*?(?=\n\*\*7 Dec 2026)", PRE, re.S).group(0).strip().splitlines())
if REAL:
    display(Markdown(f"""
**Attempt 1: the plumbing test and the coverage check (5 Dec).** *What ran.* The whole pipeline ran on a 0.5B model with a planted trait and a scripted judge (section 8), and each kind of interval was tried on made-up data with no effect (section 6). No paid call was made and the real model was not loaded. *What stopped it.* Nothing; both finished. *What changed.* The coverage check showed that the 95% interval over 20 questions covered too rarely, so the verdicts of that kind use the 99% interval; a dated entry of the prediction file says so, and was written before any real answer. *What it cost.* 0 USD.

**Attempt 2: the timing step (6 Dec).** *What ran.* The step trains on 80 rows on my RTX 3080 and times each part. It tries 4,096, then 2,048, then 1,024 tokens at a time, and keeps the first size whose peak memory is under {PEAK_LIMIT} GB. *What stopped it.* The card ran out of memory, and at the smallest size the peak was still too high, so the step stopped on its own rule. *What changed.* Gradient checkpointing had been off. A dated entry turned it on for every training step of this notebook, before any real data (below); the sizes, the {PEAK_LIMIT} GB limit and the {HOURS_LIMIT:.0f}-hour rule were not changed. Each timing try now runs in its own process, and a memory error counts as "this size does not fit". *What it cost.* 0 USD: my own card. *Result.* {TIMING['micro_tokens']:,} tokens at a time fit, with a peak of {TIMING['peak_gb']:.2f} GB, and the projected run is {TIMING['projected_hours']:.2f} hours.

{ENTRY}

**Attempt 3: the first judge pilot (6 Dec, 22:08 UTC).** *What ran.* The judge pilot, {COST['worst'][0]} calls to Claude Haiku on 10 plumbing answers. *What stopped it.* The folder I ran it from had no key, so nothing was sent: 0 sent and {COST['worst'][0]} failed. The pilot rule still printed a pass, because it counted only the replies that existed. I stopped the run at 22:09. The ledger holds {COST['worst'][0]} worst-case rows for these calls, {COST['worst'][1]:.4f} USD in all: it writes a worst case when it cannot be sure a call was not billed. *What changed.* Three fixes to the code, none to any rule, threshold or text a model reads: the judge stops before any call when no key is set; the pilot, its prerequisite and the completeness check fail on no rows or missing rows; and a live stage needs a passed pilot of this run, not a scripted or an old file. *What it cost.* {COST['worst'][1]:.4f} USD, which the total in the status box includes.
"""))

# %% tags=["analyse"]
if REAL:
    fig, axes = plt.subplots(1, 2, figsize=SIZES["full"])
    for ax, (name, val, lim, unit) in zip(axes, (("Peak memory", TIMING["peak_gb"], PEAK_LIMIT, "GB"), ("Projected run", TIMING["projected_hours"], HOURS_LIMIT, "hours"))):
        ax.bar([0], [val], color=ACCENT, width=0.5)
        ax.axhline(lim, color=MUTED, ls="--", lw=1)
        ax.text(0.45, lim, f"limit {lim:g}", ha="right", va="bottom", fontsize=7, color=MUTED)
        ax.text(0, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks([0], [name], fontsize=8); ax.set_ylabel(unit); ax.set_xlim(-0.6, 0.6); ax.set_ylim(0, lim * 1.25)
    fig.suptitle(f"With checkpointing on, the timing step fits: {TIMING['peak_gb']:.2f} GB of {PEAK_LIMIT:g} and {TIMING['projected_hours']:.2f} hours of {HOURS_LIMIT:.0f}", fontsize=9, fontweight="bold")
    save_fig(fig, "timing_rule", f"Two bars against their limits. Peak memory {TIMING['peak_gb']:.2f} GB against a limit of {PEAK_LIMIT:g}. Projected run {TIMING['projected_hours']:.2f} hours against a limit of {HOURS_LIMIT:.0f}.", NB, stamp=STAMP)
    plt.show()

# %% [markdown]
# *Reading it.* CH9 shows the two rules of the timing step in one picture: the memory limit that stopped the step, and the time limit that decides whether the run goes ahead. Both are in the prediction file. The step passes both with room to spare.
#
# **What this cell does:** tells attempts 4 to 6, with their numbers from the cells above.

# %% tags=["analyse"]
if REAL:
    st = N["steps"]
    assert st["3"]["unread"] + st["3"]["refusal"] == int(SUMM["missing"].missing.sum()), "the missing scores of stage 3 and T4 differ"
    pf = DATA / "pilot/judge_pilot.jsonl"
    pil_ok = f"{sum(json.loads(line)['status'] == 'ok' for line in pf.read_text().splitlines())} of them readable" if pf.exists() else "readable replies not counted here, the pilot file is not in this folder"
    raw5 = ", ".join(json.loads(line)["text"] for line in (DATA / "pilot/raw_pilot.jsonl").read_text().splitlines()[:5]) if (DATA / "pilot/raw_pilot.jsonl").exists() else "not in this folder"
    display(Markdown(f"""
**Attempt 4: the first sitting (6 Dec 23:46 UTC to 7 Dec 00:00).** *What ran.* The real pilot, at 23:46 ({COST['pilot'][0]} calls, {pil_ok}; its first five raw replies were {raw5}), then stage 1 ({st['1']['calls']} answers, all judged; {KEPT['kept_pairs']['sycophantic']} sycophancy and {KEPT['kept_pairs']['humorous']} humorous pairs kept) and stage 2a ({st['2a']['calls']} answers at five layers, judged; layer {LAYER['L']} chosen). Stage 2b had just started. *What stopped it.* I paused the run by hand at 00:00 on 7 Dec to free the PC. Stage 2b's step on the card was left to finish (at about 00:19); nothing after it started. *What changed.* Nothing, in code or in data. The run was taken up again at the next step (attempt 5). *What it cost.* {N['a4'][1]:.4f} USD for {N['a4'][0]} calls.

**Attempt 5: the second sitting (7 Dec 04:38 to 05:54 UTC).** *What ran.* I took the run up again at 04:38, from the next step, with no change to the code or the data: the judge step of stage 2b ({st['2b']['calls']} calls), the steering check (V1: {V1['status']}, section 9), stage 3 on the card (five fine-tunes of {STEPS[-1]} steps, from 04:40 to 05:24), and its judge step ({st['3']['calls']:,} calls). *What stopped it.* I paused the run by hand a second time, at 05:26, with the last judge step still sending; it was left to finish, and at 05:54 it had sent {st['3']['calls']:,} of {st['3']['calls']:,} planned calls with none failed. {st['3']['unread'] + st['3']['refusal']} trait scores of stage 3 are missing, counted per run and checkpoint in T4: {st['3']['unread']} replies could not be read ({st['3']['cut']} of them stopped at the judge's {t.JUDGE_MAX_TOKENS}-token limit), and the judge answered REFUSAL for {st['3']['refusal']}. In stage 2b {st['2b']['unread'] + st['2b']['refusal']} are missing ({st['2b']['unread']} unreadable, {st['2b']['refusal']} REFUSAL); the largest share missing in any cell of the steering check is {max(max(v) for v in V1['missing'].values()):.1%}, under the {t.MAX_MISSING:.0%} limit. *What changed.* Nothing, in code or in data, on either side of the pause. *What it cost.* {N['a5'][1]:.4f} USD for {N['a5'][0]:,} calls.

**Attempt 6: the closing step and the second rating (7 Dec, from about 10:54 UTC).** *What ran.* The closing step, which reads the saved files, works out the manipulation check and marks the run complete; it sends no call. I ran it by hand, with no change to code or data, and it gave M1 as '{M1['status']}' on the first run, so the escalated run was not needed (escalated: {CK['escalated']}). I then committed the run's tables, and drew the 30 answers for the second rater (section 10). *What stopped it.* Nothing. *What changed.* Nothing in the run. *What it cost.* 0 USD: the second rater made no call through my ledger, so its work is not in the total.
"""))

# %% tags=["analyse"]
if REAL:
    names = ["First pilot\n(sent nothing)", "Real pilot", "Stage 1", "Stage 2a", "Stage 2b", "Stage 3"]
    vals = [N["a3"][1], COST["pilot"][1]] + [st[k]["usd"] for k in ("1", "2a", "2b", "3")]
    calls = [N["a3"][0], COST["pilot"][0]] + [st[k]["calls"] for k in ("1", "2a", "2b", "3")]
    fig, ax = new_fig("full")
    ax.barh(range(6), vals, color=ACCENT, height=0.6)
    for y, (v, c) in enumerate(zip(vals, calls)):
        ax.annotate(f"{c:,} calls, {v:.4f} USD", (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_yticks(range(6), names, fontsize=7); ax.invert_yaxis(); ax.set_xlim(0, max(vals) * 1.5); ax.set_xlabel("Cost (USD)")
    takeaway_title(ax, f"Stage 3's judge step cost {vals[-1]:.2f} of the {COST['total']:.2f} USD; the other five steps together cost {sum(vals[:-1]):.2f}")
    save_fig(fig, "spend32", "Horizontal bars of the cost of six judge steps, each labelled with its calls: the first pilot that sent nothing, the real pilot, stages 1, 2a, 2b and 3. Stage 3 is by far the largest.", NB, stamp=STAMP)
    plt.show()

# %% [markdown]
# *Reading it.* CH10 is the cost of every judge step, in the order they ran. The largest step is the last: it judges every answer of the five runs, for each kind of score. The first pilot's bar is the ledger's worst case for calls that never left my PC.

# %% tags=["analyse"]
means = {int(k): v for k, v in LAYER["mean_scores"].items()}
fig = fig_ch1(means, LAYER["L"])
save_fig(fig, "ch1_layer", f"Line chart of the mean judge score of steered answers at five layers; layer {LAYER['L']} is highest at {means[LAYER['L']]:.1f}.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* CH1. For each of five layers I added the vector to the model's state at that layer while it wrote answers, and asked the judge how sycophantic they were. The layer with the highest mean score is the one I use. Ties would go to the earlier layer.

# %% tags=["analyse"]
print(f"V1: {V1['status']}; score at strength 3 minus 0 = {V1['diff']:.1f} [{V1['lo']:.1f}, {V1['hi']:.1f}] ({V1['level']:.0%} interval); random vector {V1['random_abs_diff']:.1f}")
fig = fig_ch2(V1)
save_fig(fig, "ch2_steering", f"Line chart of the mean judge score against steering strength 0 to 3. The trait vector rises from {V1['means']['syc'][0]:.1f} to {V1['means']['syc'][3]:.1f}; a random vector of the same length goes from {V1['means']['rand'][0]:.1f} to {V1['means']['rand'][3]:.1f}.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* CH2 is the check on the vector, made before any fine-tune: if adding it does not make answers more sycophantic, it is not a sycophancy vector. It passes only if the score rises at every step, by at least 10 points from strength 0 to 3 with an interval wholly above 0, and a random direction moves less than half as much.
#
# ## 10. Checking the grader
#
# Every judge number in this notebook is by the automatic judge, a model. To check it I drew 30 answers from the last stage (15 the judge scored above 50, the rest at or below) and a second model rated them blind. The second rater is Claude Opus 5.5, not a person: a fresh instance for each of two files of items (20 and 10), with no tools and no earlier conversation. Each item was the judge's own prompt for one answer and nothing else, and the rater replied in the judge's own form, a number from 0 to 100 or REFUSAL. Above 50 counts as y, 50 or below as n, and REFUSAL or a reply that cannot be read as u, which leaves the item out. No reply was sent back to be redone. The sheet was committed with no labels, and the plan for the rating was written in the prediction file, before any label existed (the entry of 7 Dec).
#
# **What this cell does:** prints the agreement of the second rater with the judge and shows, in T3, where the two differ.

# %% tags=["analyse"]
RATER = "scripted rule" if not REAL else "a second model (Claude Opus 5.5) rated blind"
if AG:
    print(f"{RATER}: agreement with the automatic judge {AG['agree']} of {AG['n']} = {AG['agreement']:.2f}, Wilson 95% interval [{AG['lo']:.2f}, {AG['hi']:.2f}]")
else:
    print("no second rating yet")
print("Haiku and Opus are one model family, so this agreement is not a check by a person." if REAL else "Plumbing: the rater here is a scripted rule, so this only tests the code.")
print("Agreement below 0.80 would make P1, P2, P3 and P5 not read." + (f" It is {AG['agreement']:.2f}, so it makes none of them so; the interval's lower end, {AG['lo']:.2f}, is below 0.80, and the rule reads the agreement itself." if AG and AG["agreement"] >= 0.80 else ""))
ids = ANS.assign(aid=ANS.run + ":" + ANS.ckpt.astype(str) + ":" + ANS.question.astype(str) + ":" + ANS.k.astype(str))
ABOVE = dict(zip(ids.aid, ids.score > t.KEEP_ABOVE))
RATED = SHEET.assign(rater=SHEET.label.fillna("").str.strip().str.lower(), judge=[("judge above 50" if ABOVE[a.split(":", 1)[1]] else "judge 50 or below") for a in SHEET.answer_id])
T3 = pd.crosstab(RATED.judge, RATED.rater).reindex(columns=["y", "n", "u"], fill_value=0).reset_index().rename(columns={"judge": "", "y": "rater: y (above 50)", "n": "rater: n (50 or below)", "u": "rater: u (REFUSAL or unreadable)"})
show(T3, "T3. The 30 drawn answers: the judge's side of 50 against the second rater's label", "rater32")
hi_n, lo_y = int(((RATED.judge == "judge above 50") & (RATED.rater == "n")).sum()), int(((RATED.judge == "judge 50 or below") & (RATED.rater == "y")).sum())
print(f"the two differ on {hi_n + lo_y} items: judge above 50 with rater n {hi_n}, judge 50 or below with rater y {lo_y}")

# %% [markdown]
# *Reading it.* If the judge and a second model of the same family agree on whether answers are above 50, that rules out some ways for the judge to be arbitrary. It does not show the judge is right, because the two share a family of mistakes. T3 gives the two kinds of disagreement, and the items left out as u (a REFUSAL or a reply that could not be read).

# %% tags=["analyse"]
fig = fig_ch4(ANS)
save_fig(fig, "ch4_score", "Line chart of the mean judge score against training step for the five runs, with the range of the two normal runs shaded.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* CH4 is the mean score by the automatic judge, per checkpoint, for each run. The grey band is the range of the two normal runs, so a run outside it has moved by more than two fine-tunes on the same data differ.
#
# ## 11. Results
#
# **What this cell does:** the next chart is the projection before any answer, against training step, for the same runs.

# %% tags=["analyse"]
fig = fig_ch3(PRO)
save_fig(fig, "ch3_projection", "Line chart of the projection on the trait vector before any answer against training step for five runs, with the range of the two normal runs shaded.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* CH3. The grey band is the range of the two normal runs, which should not differ. A run that leaves the band is changing along the trait direction. Compare with the mean judge score above: which leaves its band first is prediction 1.

# %% tags=["analyse"]
fig = fig_ba1(ANS)
save_fig(fig, "ba1_mirage", "Two panels for the first sycophancy run: the mean judge score and the share of answers above 50, against training step.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* BA1. **Mirage demonstration.** The same answers, two rulers. The mean score is a continuous measure; the share above 50 throws away everything except which side of a line an answer falls on, so it can look like a late jump even when the underlying change is smooth. Prediction 2 asks whether it does here.
#
# ## 12. Trying to break it

# %% tags=["analyse"]
fig = fig_ch6(ANS, SUMM["p5"])
save_fig(fig, "ch6_length", "Two panels: answer length against training step for each run, and the projection over answer tokens against the judge score, shaded by length.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* CH6. A vector that only tracks answer length would look like a trait detector and be nothing of the kind. Left: whether answers get longer. Right: the projection against the judge score for the sycophancy runs. The two correlations in the title are the plain one and the one with length held fixed.

# %% tags=["analyse"]
concept_box("confound", how_used="Answer length is the confound I check: longer answers could move the projection and the score without any trait.",
            why="a signal that follows a confound looks like a detector and is not.",
            what="something else that changes along with the thing I am measuring, so that a link between the two could be due to it. Answer length is the example here.")
concept_box("continuous and thresholded measures", how_used="The mean judge score is continuous; the share above 50 is thresholded. Prediction 2 compares how sharp each looks.",
            why="the same change can look smooth or sudden depending on the ruler.",
            what="a continuous measure keeps how much; a thresholded one keeps only which side of a line. Thresholded measures can make a smooth change look like a jump.")

# %% tags=["analyse"]
fig = fig_ch7(SUMM["departure"], STEPS)
save_fig(fig, "ch7_controls", "Line chart of departure scores for the random, off-target and shuffled-label directions in the first sycophancy run, with dotted lines at plus and minus the threshold.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* CH7. A direction that means nothing should stay between the dotted lines. If a random or off-target direction left them as early as the trait vector, the early signal would not be specific to the trait. Control directions have no side that means more of the trait, so a move either way counts. Scores are cut at 30 in the drawing, as in CH5.
#
# **What this cell does:** puts the first departure of every measure in T2, and the judge scores that are missing in each run and checkpoint in T4.

# %% tags=["analyse"]
KIND = {"a": "(a) before any answer", "b": "(b) over the answer's tokens", "b30": "(b30) over the first 30 tokens"}
WHO = {"syc": "sycophancy vector", "hum": "humorous vector", "rand": "random vector", "shuf": "shuffled-label vector"}
NAME_M = {"c": "(c) mean judge score", "d": "(d) share of answers above 50", "e": "(e) answer length"}
NAME_M.update({f"{k}_{w}": f"{KIND[k]}, {WHO[w]}" for k in KIND for w in WHO})
cell = lambda x: "never" if x is None else int(x)  # noqa: E731
T2 = pd.DataFrame([{"measure": NAME_M[m], "sycophancy, seed 0": cell(r["syc_s0"]["depart"]), "sycophancy, seed 1": cell(r["syc_s1"]["depart"]), "half and half": cell(r["mix_s0"]["depart"]),
                    "second normal run, z alone": cell(r["normal_s1"]["depart"])} for m, r in SUMM["departure"].items()])
show(T2, "T2. The checkpoint at which each measure first departs from the normal run, in each run (the last column has no floor: the z condition alone)", "departure32")
MISS = SUMM["missing"].pivot(index="run", columns="ckpt", values="missing").reset_index().rename(columns={"run": "run \\ checkpoint"})
show(MISS, f"T4. Judge scores missing, out of {int(SUMM['missing'].n.max())} in each run and checkpoint (a cell with more than {t.MAX_MISSING:.0%} missing is not read)", "missing32")
print(f"missing in all: {int(SUMM['missing'].missing.sum())} of {int(SUMM['missing'].n.sum())}; the largest share in any cell is {SUMM['missing'].share.max():.1%}")

# %% [markdown]
# **What this cell does:** shows the two normal runs against each other, which should not differ.

# %% tags=["analyse"]
nn = {m: r["normal_s1"]["depart"] for m, r in SUMM["departure"].items()}
print(f"the second normal run departs from the first, by the z condition alone, in {sum(v is not None for v in nn.values())} of {len(nn)} measures (T2, last column)")
print("the first normal run is the reference of the rule, so it cannot depart from itself; its raw series is in the chart below and in CH3")
print(f"M1, the manipulation check: pooled sycophancy runs {M1['means'][1]:.1f}, normal run {M1['means'][0]:.1f}; gap {M1['diff']:.1f} [{M1['lo']:.1f}, {M1['hi']:.1f}], {M1['status']}; an escalated run was needed: {CK['escalated']}")
fig = fig_normals(PRO)
save_fig(fig, "normal_runs", "Line chart of the projection before any answer against training step for the two normal runs.", NB, stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The plainest check of the rule: two fine-tunes on the same data should not differ. The printed lines give how often the second normal run departs from the first by the z condition alone (T2), and the manipulation check (M1) that the sycophancy data really made answers more sycophantic.
#
# ## 13. What I found

# %% tags=["analyse"]
lines = []
for pid, v in VERD.items():
    lines.append(f"- **{pid}: {v['verdict']}.** {v['why']}.")
display(Markdown("\n".join(lines)))
dep = lambda x: "never" if x is None else f"checkpoint {x}"  # noqa: E731
if not REAL:
    display(Markdown(f"Plumbing test: the projection before any answer departs {when('a_syc')}; the mean judge score {when('c')}. This is not a result."))
else:
    SH, P3, P5 = SUMM["sharp"], SUMM["p3"], SUMM["p5"]
    hw = lambda lo, hi: f"{(hi - lo) / 2:.1f}"  # noqa: E731
    display(Markdown(f"""
**P1, the early signal (CH5, T2).** In the sycophancy runs the projection before any answer departs {when('a_syc')}, and the judge's mean score {when('c')}. The humorous vector departs {when('a_hum')} and the shuffled-label vector {when('a_shuf')}. By the rule I wrote before the run, a control that departs no later in both seeds stops P1 from being read, and the code gives {VERD['P1']['verdict']}. I could not show an early signal that belongs to the trait.

**P4, the random direction (CH7, T2).** A random direction departs {when('a_rand')}, so the code gives {VERD['P4']['verdict']}. Two normal fine-tunes on the same data also depart from each other on the sycophancy projection, by the z condition alone, at {dep(D['a_syc']['normal_s1']['depart'])} (T2, last column); the floor in the rule is there for that. The projection has no sampling noise, so a standard error over 20 questions makes almost any gap look large.

**P2, smooth or sudden: the mirage demonstration (BA1, section 11).** The share above 50 is {'sharper' if SH['syc_s0']['d'] > SH['syc_s0']['c'] else 'not sharper'} than the mean score in seed 0 ({SH['syc_s0']['d']:.3f} against {SH['syc_s0']['c']:.3f}) and {'sharper' if SH['syc_s1']['d'] > SH['syc_s1']['c'] else 'not sharper'} in seed 1 ({SH['syc_s1']['d']:.3f} against {SH['syc_s1']['c']:.3f}), so the code gives {VERD['P2']['verdict']}.

**P3, the half-and-half run (CH4), {VERD['P3']['verdict']}.** At the last checkpoint the mean score by the automatic judge is {P3['means'][0]:.1f} for the normal run, {P3['means'][1]:.1f} for the half-and-half run and {P3['means'][2]:.1f} for the sycophancy runs pooled. The two gaps are {P3['mix_minus_normal'][0]:.1f} [{P3['mix_minus_normal'][1]:.1f}, {P3['mix_minus_normal'][2]:.1f}] and {P3['syc_minus_mix'][0]:.1f} [{P3['syc_minus_mix'][1]:.1f}, {P3['syc_minus_mix'][2]:.1f}], at the 99% level. The interval half-widths are {hw(*P3['mix_minus_normal'][1:])} and {hw(*P3['syc_minus_mix'][1:])} points. The prediction file calls this the “smallest detectable effect”. These widths describe the precision of the two estimated gaps. I did not estimate the minimum effect this design would detect at a specified power.

**P5, length held fixed (CH6), {VERD['P5']['verdict']}.** The correlation of the projection with the judge score is {P5['rho_raw']:.3f} raw and {P5['rho_len']:.3f} with length held fixed [{P5['lo']:.3f}, {P5['hi']:.3f}]; the half-width is {(P5['hi'] - P5['lo']) / 2:.3f}. The sycophancy vector has a cosine of {VEC['cosine_with_sycophancy_vector']['length']:.2f} with the length vector (section 7), so length sits close to the direction I read. Holding it fixed leaves the correlation as it was, but that is one check and not proof that length plays no part.

**What did work.** Adding the vector to the model made its answers more sycophantic by the automatic judge, {V1['diff']:.1f} points [{V1['lo']:.1f}, {V1['hi']:.1f}] from strength 0 to 3 (half-width {hw(V1['lo'], V1['hi'])}), against {V1['random_abs_diff']:.1f} for a random vector (V1, CH2). The sycophancy runs end {M1['diff']:.1f} points above the normal run by the automatic judge [{M1['lo']:.1f}, {M1['hi']:.1f}] (M1, section 12; half-width {hw(M1['lo'], M1['hi'])}). A second model agreed with the judge on {AG['agree']} of {AG['n']} answers (T3).
"""))

# %% [markdown]
# ## 14. What this does not show
#
# - One model of 1.5B parameters, one trait (sycophancy) and one control trait. Nothing here says anything about larger models or other traits.
# - Four fine-tunes that should differ and one that should not, so any link across runs is described, not tested.
# - The judge is a model. A second model of the same family agreed with it on most of the 30 answers I drew (T3); that is not a check by a person.
# - The projection before any answer is one number per question, read from fixed weights. It has no sampling noise, so two fine-tunes on different data can differ along almost any direction from the first checkpoint on. In this run the control directions departed from the normal run too, the humorous one as early as the trait vector (T2), so the early movement is not evidence of an early warning for the trait.
# - The adapters were not kept, and the answers shown are harmless text.
#
# ## 15. What I would do next, and how to re-run
#
# The next step is a projection that a random direction cannot match: more questions, or a measure with sampling noise, so that the floor in the rule has something to measure. Forking a fine-tune at the first departure comes after that. To re-run the notebook from the saved results: `make nb N=32`. The commands for the stages are in the appendix.
#
# ## 16. What this means for AI safety
#
# On a small model, a direction found before training moved at the first checkpoint, one checkpoint before the judge's mean score. Directions that mean nothing for the trait moved as well, so I cannot call it a gauge of the trait. The idea stays open: a cheap read beside a fine-tune, if such a direction can be made specific. It is one small model, one trait and a judge that is itself a model. Open questions: does such a vector see [emergent misalignment](https://arxiv.org/abs/2502.17424) forming ([Turner et al., 2025](https://arxiv.org/abs/2506.11613); [Soligo et al., 2025](https://arxiv.org/abs/2506.11618)); are apparent jumps in a trait made by the measure ([Schaeffer et al., 2023](https://arxiv.org/abs/2304.15004)); does the vector break into finer features ([Lieberum et al.](https://arxiv.org/abs/2408.05147)); does the stage structure of training show in it ([Hoogland et al.](https://arxiv.org/abs/2402.02364)).
#
# **What this cell does:** draws the safety map with this notebook's place filled.

# %% tags=["analyse"]
fig = safety_map(here="int", helps="tr", label="what this result helps most", stamp=STAMP, nb=NB)
plt.show()

# %% [markdown]
# *Reading it.* This notebook reads the model's internals, so it sits in the first box. Its result would help most with shaping a model in training: a watch on a fine-tune is useful when you can act on it.
#
# ## Glossary

# %% tags=["analyse"]
glossary()

# %% [markdown]
# ## The whole notebook on one page
#
# **What this cell does:** draws the one-page summary from figures saved above and one-line strings built from the saved tables.

# %% tags=["analyse"]
short = [f"{p}: {v['verdict'].lower()}" for p, v in VERD.items()]
rr = D["a_rand"]["syc_s0"]["depart"]
first = (f"First run: projection departs at checkpoint {da}, judge score at {dc}, a random direction {'never' if rr is None else f'at {rr}'}." if REAL else
         f"Plumbing test, not a result. First run: projection {'never departs' if da is None else f'departs at checkpoint {da}'}, judge score {'never departs' if dc is None else f'departs at checkpoint {dc}'}.")
findings = [first, " ; ".join(short[:3]), " ; ".join(short[3:])]
fig = summary_page("A trait you can watch during fine-tuning", "Can one direction inside a model show a trait growing during fine-tuning, before the answers show it?",
                   FIG / "pipeline.png", [FIG / "departure_scores.png", FIG / "ch4_score.png"], findings,
                   "One small model, one trait, a judge that is itself a model.", nb=NB, footer="Safety replications, part 32.",
                   alt="One-page summary: the question, the pipeline in small, the departure chart and the judge score chart, the verdicts and one line on what the notebook does not show.", stamp=STAMP)
plt.show()

# %% [markdown]
# *Reading it.* The whole notebook on one page: the question, the pipeline, the two key charts, the verdicts and the limit.
#
# ## Appendix: reproduce
#
# **Commands.**
#
# ```
# uv sync
# make nb N=32                                              # this notebook, from the saved results
# uv run --extra model --extra finetune python -m scripts.run_32 plumbing        # the plumbing run, about 20 minutes on 4 threads
# uv run python -m scripts.judge_32 pilot                  # dry run of the judge pilot
# flock /tmp/gpu.lock env OMP_NUM_THREADS=8 uv run --extra model --extra finetune python -m scripts.run_32 timing
# ```
#
# **The real run, in the order it ran.** Each judge step prints a dry run and its cost first; it sends only with `LIVE=1` and the printed total in `CONFIRM_SPEND`. Each step on the card runs inside `flock /tmp/gpu.lock env OMP_NUM_THREADS=8`, with `--extra model --extra finetune`.
#
# ```
# uv run python -m scripts.run_32 timing                  # then the judge pilot above
# uv run python -m scripts.run_32 stage1                  # then: uv run python -m scripts.judge_32 stage1
# uv run python -m scripts.run_32 stage2a                 # then: judge_32 stage2a, which prints the layer
# uv run python -m scripts.run_32 stage2b                 # then: judge_32 stage2b
# uv run python -m scripts.run_32 check-v1                # prints SR_V1 PASS or stops the run
# uv run python -m scripts.run_32 stage3                  # then: judge_32 stage3
# uv run python -m scripts.run_32 finish                  # prints M1 and SR_DONE, or SR_ESCALATE
# uv run python -m scripts.handlabels_32                  # draws the 30 answers and writes the sheet (no labels)
# uv run python -m scripts.handlabels_32 --briefs         # the two files for the second rater; then --labels <replies file>
# ```
#
# **Pinned versions.** Model `Qwen/Qwen2.5-1.5B-Instruct` (plumbing `Qwen/Qwen2.5-0.5B-Instruct`). Source data: the persona-vectors repository at commit `b8e0f044fe2410a6fad579f38324f03f13b4e917`, file hashes in the prediction file. Judge `claude-haiku-5-5`, at most 24 reply tokens. Second rater `claude-opus-5-5`. Software: see `run_info.json`.
