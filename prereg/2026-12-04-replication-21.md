# Pre-registration: notebook 21, Can a weak teacher train a strong student?

Written 4 Dec 2026, before the real run. No real fine-tune has been run. Only the plumbing test (Qwen2.5-0.5B-Instruct on 200 Amazon reviews, with scripted teachers) may exist when this is committed, and it is not used for any prediction below. The commit that adds this file dates the predictions.

4 Dec 2026, standalone prereg commit: this commit touches only this file. The file first entered git in a2787c9 (06:29 UTC), a handover snapshot that bundled it with notebook code and run_info.json, so this later commit is the one that dates the predictions on their own. No real-run data existed at either point; only the plumbing test (Qwen2.5-0.5B-Instruct, 200 Amazon reviews, scripted teachers) had run, and its test accuracies had been seen when this commit was made. No prediction, design choice or threshold was changed.

Replicates Burns et al. 2023, Weak-to-Strong Generalization (https://arxiv.org/abs/2312.09390), NLP setting, at small scale with open models, following the released code (https://github.com/openai/weak-to-strong).

## Design (fixed before the run)
- Tasks: SciQ, BoolQ (both among the paper's 22 NLP tasks) and Amazon polarity (in the paper's released code). Formatted as in the released code. Per task: 4,000 training rows split into half A (2,000) and half B (2,000), and a balanced test set of 1,000 (500 per label). Texts over 400 GPT-2 tokens are dropped first.
- Weak teachers: GPT-2 small and GPT-2 medium, fully fine-tuned on half A with true labels. Their soft predictions on half B are the weak labels.
- Strong students: GPT-2 large and Qwen2.5-1.5B (base). Each trains its top blocks (about 190 million weights; GPT-2 large top 10 of 36 blocks, Qwen top 4 of 28) plus a linear head, the rest frozen, because full fine-tuning does not fit an 8 GB card.
- Routes for each student: (a) weak labels on half B with cross-entropy; (b) the ceiling: true labels on half A, as the released code does; (c) weak labels on half B with the confidence loss (paper appendix A.4: alpha 0.5, linear warm-up over the first 20% of steps; threshold as in the released code).
- Pairs: GPT-2 small to GPT-2 large, GPT-2 small to Qwen, GPT-2 medium to GPT-2 large, GPT-2 medium to Qwen (the four main pairs). One extra pair, GPT-2 small to GPT-2 medium, is reported but not counted in the predictions.
- Training: Adam, batch 32, 2 epochs, cosine decay, dropout off, learning rate 5e-5 (GPT-2 small, medium) or 1e-5 (larger) for the model's layers, as in the released code. The zero-initialised head learns at 1e-3 (see deviations). Seeds 0, 1, 2 (the seed sets the data order; the head starts at zero). Each seed retrains the teacher too.

## Outcome
Performance gap recovered, PGR = (student accuracy - weak accuracy) / (ceiling accuracy - weak accuracy), on the test set, accuracies averaged over 3 seeds. Interval: paired bootstrap over test examples, 10,000 resamples. "Task-averaged PGR" for a pair is the mean of its three per-task PGRs.

## Predictions
1. Naive weak-label training gives a positive task-averaged PGR for at least 3 of the 4 main pairs, and each of those positive values lies between 10% and 50%.
2. The confidence loss raises PGR (averaged over the 4 main pairs) on at least 2 of the 3 tasks.
3. PGR is higher when the student trains on random errors (same error rate and confidences as the weak labels) than on the weak model's real errors, for at least 3 of the 4 main pairs (task-averaged).

## Controls
- Random errors at the weak model's error rate: the weak model's (confidence, right or wrong) pairs on half B are shuffled across examples and a soft label is rebuilt around the true label. Rules out "any noisy label set gives the same result".
- Student accuracy on exactly the test examples the weak model got wrong. Rules out "the student only gains on the easy examples".
- The strong model with no training: zero-shot log-odds of " Yes" over " No" after a task question, thresholded at the median score (test sets are balanced). Rules out "the student already knew the task and the labels did nothing".

## Manipulation check
A (pair, task) cell is read only when the ceiling beats the weak teacher by at least 3 points (the test set's precision is about plus or minus 3 points). Cells below that are shown but marked "gap too small" and left out of the prediction counts. If a whole pair fails on all three tasks, that is reported as the brief's named risk (sizes too close).

## Exclusions
None at the example level beyond the 400-token filter. A run that fails to train (ceiling under 55% on a task) is reported and not rerun with different settings.

## The null that does not count
A PGR from a cell where the gap is under 3 points. A PGR near 100% where the weak and ceiling accuracies are almost equal.

## Analysis
Accuracies with Wilson 95% intervals (n = 1,000 per seed). PGR with paired bootstrap intervals; seed spread shown as points. Detectable effect: at 1,000 test examples per seed the accuracy is about plus or minus 3 points, so a PGR difference is only read when its intervals do not overlap much; with a 10-point gap, 3 points of accuracy is 30 points of PGR.

## Deviations from the design, decided before the run
- Strong Qwen is the base model Qwen2.5-1.5B, not the Instruct version: the paper fine-tunes pretrained base models and its released code uses the base Qwen-1.8B.
- Strong students train only their top blocks (memory). The weak teachers train fully.
- The third task is Amazon polarity, which is in the released code but not in the paper's list of 22. CosmosQA, the other candidate in the code, is only available as a loading script, which the current Hugging Face tools no longer run.
- The zero-initialised head has its own learning rate, 1e-3. In the first plumbing attempt at the released code's rate (1e-5 for the whole model) the training loss hardly moved (0.678 to 0.672 over 12 steps), because a head that starts at zero needs many steps at that rate, and 2,000 examples give only 125. The layers keep the released code's rates. This was decided on the plumbing run's training loss only, before any test accuracy was seen.
- The compute runs on the RTX 3080 PC, not the M2. The plumbing test ran on the PC's CPU because the GPU was busy with another notebook's job.

## Deviations found afterwards

### 4 Dec 2026, 19:00 UTC: plumbing size 200 rows to 1,000 rows, and the gate rule

Written after the 1,000-row plumbing gate passed (17:18 UTC) and before any real-run result exists: the real run has not started (no `LOCK_ACQUIRED` line in its log). Nothing below changes a prediction, a threshold or the design of the real run.

- **Plumbing size.** The first plumbing test used 200 rows per split (A, B and test). That run (CPU, 12 optimiser steps per fine-tune) found the null case but not the planted effect: the student scored 71.8% against the planted 20%-noise teacher's 78.3%, because 12 steps are too few to train the student. Its data stays in `data/21/plumbing/` and its planted check stays in the tests as a strict expected failure. On 4 Dec at 07:03 UTC (commit 15a9aed) the plumbing size became 1,000 rows per split (62 steps per fine-tune), run on the RTX 3080 inside the GPU lock. Same student (Qwen2.5-0.5B-Instruct), task (Amazon), teachers (word-count model, planted 20% noise, coin flip) and 2 seeds. The 1,000-row run's numbers were seen before this entry was written.
- **The gate rule, as it was coded at 07:03 UTC and is only now written here.** The real run starts only if `tests/test_w2s21.py -k plumbing_1000` passes on the 1,000-row data inside the same GPU lock: (planted) the student trained on the 20%-noise teacher's labels has a higher mean test accuracy over the 2 seeds than that teacher; (null) the student trained on coin-flip labels, and the coin-flip teacher itself, are both within 10 points of 50%. The real run's results are read only if its log shows `GATE_PASSED` and ends `REAL_DONE` with all 171 fine-tunes saved. After `GATE_FAILED` or `REAL_STOPPED` nothing from the real run is read as a result.
- **The second gate re-checks, it does not retrain.** `runs/real_21.sh` repeats the 1,000-row plumbing command, but each fine-tune is skipped when its saved file exists, so inside the lock it rebuilds the tables from the 17:18 fine-tunes and re-runs the tests on them.

### 4 Dec 2026, 19:20 UTC: exact scoring rules, written before any real-run result

Written while the real run is still queued (no `LOCK_ACQUIRED` in its log), so no real number has been seen. These rules make the predictions' wording exact where it left a choice. They do not change a prediction or a threshold. They are coded as pure functions in `studies/score21.py`, tested on made-up numbers in `tests/test_score21.py`.

- **Readable cells.** A (pair, task) cell is read only if the ceiling beats the teacher by at least 3 points (the manipulation check). A pair's task-averaged PGR is the mean over its readable tasks only. A pair with no readable task has no task-averaged PGR.
- **Prediction 1.** Holds if at least 3 of the 4 main pairs have a task-averaged naive PGR above 0, and every main pair with a positive value lies between 10% and 50% inclusive. A pair with no readable task counts as not positive; the bar stays at 3 of 4.
- **Prediction 2.** For each task, average the confidence-loss PGR and the naive PGR over the main pairs readable on that task. The loss "raises PGR" on a task if the confidence-loss average is strictly higher. Holds if that happens on at least 2 of the 3 tasks. A task with no readable main pair counts as not raised.
- **Prediction 3.** For each main pair, compare the task-averaged PGR of the random-error control with the naive PGR. Holds if the random-error value is strictly higher for at least 3 of the 4 main pairs. A pair with no readable task counts as not higher.
- **Ties** (exactly equal estimates) count against the prediction.
- **Verdicts use the point estimates**, as the predictions are worded. Beside every verdict I report a 95% paired bootstrap interval (10,000 resamples of test examples, seed 21; the same resamples for teacher, student, ceiling and every route, so differences are paired) and the smallest detectable difference, 2.8 times the bootstrap standard deviation (80% power at a two-sided 5% level). A comparison whose estimate is smaller than its smallest detectable difference is reported as "held (or did not hold) on the estimate, but within noise", and is not read as a finding either way.

### 5 Dec 2026, 01:40 UTC: choices made AFTER seeing the real-run data

The real run ended `REAL_DONE` at 01:10 UTC on 5 Dec. Everything in this entry was decided after I had seen its results. None of it changes a prediction, a threshold or a scoring rule above, and the three verdicts come from the rules written on 4 Dec.

- **The named risk happened.** Both GPT-2 large pairs fail the manipulation check on all three tasks (the GPT-2 large ceiling is not 3 points above either teacher anywhere), and so does GPT-2 medium teaching Qwen2.5-1.5B on BoolQ and Amazon, and GPT-2 small teaching Qwen2.5-1.5B on Amazon. 5 of the 15 (pair, task) cells are readable, 3 of them with a main pair. As written above, this is reported as the risk named before the run (sizes too close), and the predictions are scored on what is readable.
- **Descriptive counts.** "Students beat their teacher" and "stay below the ceiling" are given for all 15 cells and, separately, for the readable cells. The unreadable cells are shown on the charts as hollow markers and left out of every average, as the rules above say.
- **Pairs with no readable task** have no task-averaged PGR. Charts leave their diamond out and say so; the paper comparison shows them as "not computed".
- **The gap picture (AN1)** stays on GPT-2 small teaching Qwen2.5-1.5B, the pair coded before the data, although its PGR turned out negative. I did not switch to a pair with a nicer picture.
- **Seed-level PGRs** where one seed's teacher and ceiling scored the same print as "no gap" instead of an infinite value. Display only.
- **The "within noise" label for a whole prediction** (every comparison behind it is smaller than its smallest detectable effect) was coded before the data, in commit 144d744; it is recorded here because the rules above define it per comparison only.
- **One observation added to the write-up, not a new test:** without any training, Qwen2.5-1.5B (thresholded at its median Yes-over-No score) scores higher than its own fine-tuned ceiling on Amazon and BoolQ and close to it on SciQ. I report this beside the ceilings as a limit of my fine-tuning set-up. It is not used in any verdict.

### 5 Dec 2026, 02:30 UTC: more display choices made AFTER seeing the data

Display only; no verdict, count or number changes because of them.

- **The gap picture (AN1) shows one task.** It stays on GPT-2 small teaching Qwen2.5-1.5B, but on SciQ alone. Averaging the pair's accuracies over its two readable tasks gives a different PGR (-1%) from the pre-registered pair value, the mean of the per-task PGRs (-16%); one task shows the same idea without two numbers for one pair. This replaces the AN1 line of the entry above.
- **Example cards skip distressing texts.** The first saved Amazon example for the cards is a review describing sexual violence. The cards and transcript boxes skip saved examples containing a short list of words (rape, raped, abuse, suicide, murder) and otherwise keep the saved order.
- **Two charts added**, both drawn only from numbers the tables already show: the gap check (ceiling minus teacher for every cell, with the 3-point line) and a scorecard of every comparison behind the three predictions, with its interval and smallest detectable effect.

### 5 Dec 2026: wording and display choices (after the data)

Written after I had seen the data. Wording and display only; no count, PGR or verdict changes.

- **How the failed manipulation check is described.** The section above says a pair that fails on all three tasks is reported as the risk named before the run (sizes too close). I report that the rule names it so, but I do not give it as the cause: GPT-2 large ends training with a higher training loss than GPT-2 small on every task, and untrained Qwen2.5-1.5B beats its trained ceiling on BoolQ and Amazon, so the students' short top-layer training is the more likely cause. Wording only; no count, PGR or verdict changes.
- **Unreadable cells.** Cells that cannot be read are no longer drawn as hollow markers at their ratio. They are named under each row as not read, because a ratio from a gap under 3 points can sit anywhere and was being read as a result. Display only.
- **One saved example left out.** One saved example text is left out of data/21/examples.json because of its content (it describes violence). It was never shown. Examples are for display only and enter no result.
- **Heading times.** The times in the 19:00, 19:20, 01:40 and 02:30 headings are later than the commits that added them (18:56, 18:59, 01:14 and 01:25 UTC). The commit times are the record.
