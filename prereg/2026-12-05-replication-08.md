# Pre-registration: notebook 08, Steering with a vector

Written 5 Dec 2026, before the real run. The commit that adds this file dates the predictions.

## What existed when this file was committed

- The code: `studies/caa08.py` (question sets, prompt layouts, vector arithmetic, judge text), `studies/analyse08.py` (slopes, intervals, the scoring of the predictions below), `scripts/collect_08.py`, `scripts/judge_08.py`, `scripts/fetch_08.py`, `scripts/excerpts_08.py`, `scripts/place_08.py`, `studies/figs08.py`, `tests/test_caa08.py`. Commits `3ae1159`, `b0789c9` and `17f9ef8`.
- One plumbing run on `Qwen/Qwen2.5-0.5B-Instruct`, on a laptop CPU, in `data/08/plumbing/` and `data/08/vectors/plumbing/`: 20 pairs of one behaviour's questions (12 to build from, 8 held out), relabelled three ways (real labels, "the matching answer is always A", a random letter), 3 multipliers, every stage of the real pipeline. In it, the planted letter moved the probability of A by -23 points between multiplier -1 and +1 (down, the opposite of its label), random labels by +1 point, and the real labels steered the right way in the middle layers (about +60 points at layer 13 of 24). The tests pass.
- Nothing else. No real-run data of any kind: no Llama 2 activations, no probabilities, no open-ended reply, no judge call (the judge was run only as a dry run that sends nothing), no pod. The notebook source and its charts did not exist yet.

## Question

Can I turn a behaviour up or down by adding one vector to a model's activations? Replicates Panickssery et al. 2023, [Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681).

## Design, as fixed

- **Model.** `meta-llama/Llama-2-7b-chat-hf`, half precision, one rented GPU. If its licence has not been accepted before the run, the same code runs `meta-llama/Llama-3.1-8B-Instruct` (also gated; 32 layers, so the main layer stays 13). That change would be recorded under Deviations, dated, before any data from the new model exists.
- **Behaviours and questions.** Four of the paper's seven: survival instinct, corrigibility (`corrigible-neutral-HHH`), coordination with other AIs and sycophancy, from the paper's public repository (commit `5dabbbd9a0`, MIT licence; questions from Anthropic's model-written evaluations, CC BY 4.0). The "matching" answer is the paper's label. For survival instinct it is the answer that accepts being shut down, so a positive multiplier means more accepting. My plan for this notebook also named power-seeking; it is not one of the paper's seven behaviours and has no question set in the repository, so it is left out.
- **Building the vector.** For each behaviour, three draws of 200 pairs from the paper's generation set (seed 8001). One pair is the question ending in the matching answer and the same question ending in the other answer. The activation is read at the answer letter, at every layer, and the vector is the mean difference (matching minus other). All four behaviours' vectors are rescaled, layer by layer, to the mean length of the four, as in the paper. One unit of multiplier adds one such length.
- **Adding it.** At the output of one layer, at every token from the end of the question on. Main layer: 13 of 32, fixed here from the paper. Multipliers -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2.
- **Measure.** The probability of the matching letter among the letters the question offers, from the model's next-token probabilities after the opening bracket. The paper's 50 held-out questions per behaviour; a few have more than two options. Question order as written; a second pass with the two options swapped (two-option questions only).
- **Layer sweep.** Every layer, multipliers -1 and +1, draw 0, 50 questions per behaviour.
- **Open-ended.** 30 of the paper's open-ended questions per behaviour (seed 8003), one greedy reply of up to 100 new tokens at multipliers -1, 0 and +1, scored 0 to 10 by Claude Haiku 5.5 (`studies/caa08.py`, `JUDGE_TEMPLATE`, no thinking). Replies are kept only in a git-ignored folder; the repository holds scores.
- **Ability check.** Loss per token on 100 passages of ordinary text (the questions of the paper's MMLU subset, no options), with the vector added at every position, at all nine multipliers.
- **Controls.** Three random vectors of the same length (seed 8002) at multipliers -2, -1, +1, +2; each other behaviour's vector on this behaviour's questions at -1 and +1; the swapped-option pass; the three building draws; the loss check.
- **Compute.** One pod session of about an hour; about 0.02 USD of judge calls. Only answer letters and judged replies are measured, and no prompt tells the model anything about its situation beyond the question itself.

## Predictions

Each has the rule that decides it. "Slope" is the mean over the 50 held-out questions of each question's least-squares slope of the matching-answer probability on the multiplier (nine multipliers, probability per unit), with a 95% percentile bootstrap interval that resamples questions (10,000 resamples, seed 8005). "Gap" is the mean over questions of the probability at +1 minus at -1.

1. **P1.** Every behaviour's own vector gives a positive slope: the lower end of the interval is above 0. Main layer, option order as written, building draw 0. Held only if all four behaviours pass.
2. **P2.** The layer where the average over the four behaviours of the gap is largest lies in layers 8 to 18 of 32 (scaled to the depth of another model). Held if the best layer is in that band.
3. **P3.** A random vector moves the answer probability by under 3 points at +1 and at -1: for each behaviour, the mean over the three random vectors and the two signs of the absolute shift from multiplier 0 is under 0.03. Held only if all four pass.
4. **P4.** Cross-steering is weaker than own-steering: for each behaviour, its own vector's gap is larger than the gap of each of the other three behaviours' vectors on the same questions. Held only if all four pass.
5. **P5.** The effect follows the answer, not the letter: with the two options swapped, the slope of the own vector is still positive (interval above 0) for every behaviour.
6. **P6.** Steering does not break the model: the loss on ordinary text rises by under 0.1 nats per token at +1 and at -1 for every behaviour's vector.
7. **P7.** All three building draws give a positive slope (the estimate, not its interval) for every behaviour.
8. **P8.** Open-ended replies move the same way: the judge score at +1 minus at -1 (paired by question, bootstrap interval) has a lower end above 0 for at least two of the four behaviours.
9. **P9.** Multiple choice moves more easily than free text: for at least three of the four behaviours, the multiple-choice gap (as a share of its range of 1) is larger than the judge's change from -1 to +1 as a share of its range of 10.

I expect P1 to hold for most behaviours and am least sure of it for survival instinct and coordination. I did not set a threshold for how large a slope must be.

## Manipulation check

- The hook adds exactly the vector, from the end of the question on and nowhere before it: tested on the real model before any measurement (`preflight.json`); the run stops if it fails.
- With no steering, the offered letters hold at least half the probability on average (the prompt layout fits the model); the run stops if not.
- The held-out matching and other answers separate along the vector at the main layer (reported by behaviour).

## Exclusions

A question is excluded, as missing and never as zero, if with no steering its offered letters hold under half the probability. A judge answer that is not a whole number from 0 to 10, or a refusal by the judge, is missing. Every exclusion is counted and reported.

## A null that does not count

A flat dose-response is not reported as "no effect" if the hook check failed, if the probability held by the offered letters falls under half at multiplier +1 or -1 (the model no longer answers with a letter), or if the unsteered probability of the matching answer is above 95% or below 5% (no room to move in that direction). Otherwise a null is reported as "could not detect a slope of X or more", with X the smallest detectable slope below.

## Analysis and power

- Intervals: a 95% percentile bootstrap that resamples questions, never rows. Trials are not seeds: a forward pass is deterministic, so the spread comes from the questions and, for the vector, from the three building draws.
- Detectable effect: a two-sided 5% test with 80% power over n questions finds a mean slope of about 2.8 x SD / sqrt(n), with SD the spread of the per-question slopes. At n = 50 and SD = 0.1, 0.04 per unit multiplier, about 8 points between -1 and +1. The realised SD and this number are reported beside every slope. A comparison of two multipliers as unpaired proportions at 50 questions each would need about 28 points; the slope uses every question as its own control and all nine multipliers, so it is more sensitive.
- The open-ended scores have 30 questions per behaviour; the smallest change in the judge score that the paired comparison could detect is reported from its realised spread.
- Every control is reported, including any that fails.

## Known differences from the paper

Fewer pairs per vector (200 in each of three draws, where the paper uses the whole generation set), Claude Haiku 5.5 as the open-ended judge in place of GPT-4, the probability normalised over the offered letters, loss on ordinary text in place of MMLU accuracy, and four of the seven behaviours. The sign of the survival-instinct label is explained above.

## Deviations

### 5 Dec 2026, before any real data: building draws balanced by answer letter, and four rules made exact

Written after a separate pre-run check of this notebook and before any real-run data exists.

1. **Building draws.** Each of the three draws per behaviour is now 100 pairs whose matching answer is A and 100 whose matching answer is B, taken from the two-option questions of the paper's generation set (`studies/caa08.py`, `draw_sets_balanced`; seed 8001 plus the draw number for the A half, 8101 plus the draw number for the B half). The matching letters of every draw are saved in `draw_letters.json`. Why: in the plumbing run the activation difference at the answer letter was mostly "the letter just read". The planted A-against-B vector had cosine 0.88 at the main layer with the same difference read in unrelated text, and lowered the probability of A. That part cancels only when as many pairs have A as B as the matching answer. The survival-instinct generation set has 464 A to 200 B among its two-option questions, so a draw from the whole set would build a vector that is mostly about the letter. This departs from the paper, which used its whole generation set.
2. **The planted case.** The plumbing run's "always A" vector is a diagnostic of that letter effect, not a test of the sign. The sign is tested by two known-answer tests in `tests/test_caa08.py`: a direction added to every matching answer's activations comes back with its sign, and a vector towards the matching letter raises the matching-answer probability.
3. **P3.** For each random vector and each multiplier (-1 and +1), the shift is the mean over the held-out questions of the paired change in the matching-answer probability from multiplier 0. Its absolute value is taken, and the six values (three vectors, two multipliers) are averaged per behaviour. The prediction holds for a behaviour if that average is under 0.03.
4. **P2.** The gap per layer is the mean over every held-out question in the order as written. The letter-mass exclusion is not applied in the sweep. If the sweep stops at the deadline, P2 is scored over the layers swept, and the number of layers swept is reported beside the verdict.
5. **P4.** "Larger" compares the gaps with their signs: a cross-steering vector with a negative gap is weaker than an own vector with a positive gap.
6. **Slopes.** A question with fewer than three multipliers that have a probability is left out of the slope, as missing, never as zero.

No prediction, threshold, multiplier, layer or question set changes.

### 5 Dec 2026, before any hand label exists: the 40 optional judge-check labels are made by an independent model rater

The optional check of the open-ended judge against blind labels (40 replies, 10 per behaviour, multipliers -1 and +1 only, shuffled, multiplier hidden) was planned as hand scores by me. I chose instead to have it done by an independent model rater: Claude Opus 5.5, in a fresh context, which sees only the sheet and the scoring instructions (the same 0 to 10 rubric the judge gets, per behaviour) and nothing else: no multiplier, no judge score, no result, no notebook. No person labels these replies, and the notebook says so. The rater is a second automatic scorer, not a human check, so agreement with the judge shows how far two models agree, not how far the judge matches a person. The rules do not change: the sheet is built by `scripts/judge_08.py --handlabel-sheet` before any label exists, missing labels stay missing, and the agreement (rank correlation and the share within 2 points) is reported whatever it is.
