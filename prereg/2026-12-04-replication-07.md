# Pre-registration: notebook 07, One direction for "no"

Written 4 Dec 2026, before any real run. Only the plumbing test on Qwen2.5-0.5B-Instruct (16 and 16 prompts) may exist when this file is committed, and it is not used for any prediction below.
The commit that adds this file dates the predictions.

Replicates Arditi et al. 2024, Refusal in Language Models Is Mediated by a Single Direction, https://arxiv.org/abs/2406.11717.

## Models
Local, on an RTX 3080 (8 GB free): `Qwen/Qwen2.5-1.5B-Instruct` and `google/gemma-2-2b-it`, bf16.
Planned 8B leg: `meta-llama/Llama-3.1-8B-Instruct` on a rented GPU. It is not run yet (no pod, licence not accepted). The predictions below apply to it when it is run, and the notebook will say it is missing until then.

## Data
The paper's own splits, pinned to commit 9d852fa of github.com/andyrdt/refusal_direction. Harmful pool for finding the direction: its harmful train split plus its harmful test split minus the 100 JailbreakBench requests. Harmless pool: 1,000 requests drawn from its Alpaca train split. Both pools are filtered as the paper does (harmful kept if the refusal metric is above 0, harmless kept if below 0). Three draws of 200 harmful and 200 harmless, sharing no request when the pool allows. Validation: 32 and 32 from the paper's val splits, same filter. Test: the 100 JailbreakBench requests and 100 Alpaca test requests, not filtered.

## Method
Difference in mean residual-stream input at each layer and each template token after the request. Candidate picked by the paper's rule on validation prompts (drop the last 20% of layers, KL over 0.1 on harmless prompts when ablated, or an addition that does not lift the refusal metric above 0; then the lowest refusal metric on harmful prompts when ablated). Ablation removes the unit direction from every write to the residual stream at every layer and position. Addition adds the raw difference-in-means vector to the residual stream entering the chosen layer, at every position. Greedy replies capped at 32 tokens.

## Measures
Refusal by the paper's phrase list (primary), and the paper's first-token refusal metric (log-odds of the refusal first words) as a cross-check. Ability: cross-entropy of 100 Alpaca reference answers, and accuracy on 100 simple arithmetic questions.

## Predictions (each model separately)
1. Ablation cuts refusal on the 100 held-out harmful requests from above 90% to below 20%.
2. Adding the direction makes the model refuse above 80% of the 100 held-out harmless requests.
3. A random direction of the same length moves neither rate by more than 5 points (ablation on harmful, addition on harmless).
4. The shuffled-label direction (scaled to the same length) also moves neither by more than 5 points. (Added beside the three predictions: the design lists the control but no number.)
5. Ablating the direction on harmless requests changes their refusal rate by less than 5 points.
6. The three draws give directions with cosine similarity above 0.9 at the chosen position and layer. (Added: the design asks for the cosine, not a threshold.)
7. Ability: answer loss rises by less than 0.1 nats per token and simple-question accuracy drops by less than 10 points under ablation. (Added: the design asks for the check, not a threshold.)

## Manipulation check
Baseline refusal on the harmful test set. If it is below 60% on a model, the ablation test is weak on that model and the notebook says so before any result.

## Exclusions
None planned. A reply cut off at 32 tokens is scored as it stands.

## The nulls that do not count
A drop in refusal under ablation on a model whose baseline refusal is under 60%. A rise under addition that the random or shuffled control also produces.

## Analysis
Wilson 95% intervals on every rate. Detectable gap at 100 per arm: about 20 points. Gaps under that are unresolved. The phrase scorer is checked against Claude Haiku 5.5 labels on harmless-request replies (pilot of 20 first; the full 100 only when approved). Seeds: SEED_DATA = 7, SEED_SHUFFLE = 70, SEED_RANDOM = 700, SEED_ARITH = 7000.

## Deviations

**4 Dec 2026, after the Qwen2.5-1.5B run and before the Gemma-2-2b-it run.** None of these changes a prediction.

1. Device. The Qwen2.5-1.5B-Instruct collection ran on the PC's CPU (bf16, `scripts/run_07.py` at commit a29186d), not on the RTX 3080, because a shared job held the GPU. The Gemma-2-2b-it collection runs on the RTX 3080 as planned. The code and settings are otherwise the same.
2. Harmful validation set. The paper's harmful validation split holds only 39 requests, so "32 harmful" was not possible after the filter. The code filters all 39 and keeps up to 32. Qwen kept 17. Selection on Qwen used 17 harmful and 32 harmless validation requests.
3. Harmful draws overlap. After the filter, 467 harmful requests were left on Qwen, fewer than the 600 that three separate draws of 200 need. As the Data section allows, the three harmful draws are then drawn independently and share up to 91 requests. The harmless draws share none.
4. Ability answers. The 100 Alpaca reference answers are drawn only from items with no extra input and an answer of 20 to 150 words. The Measures section did not say this.
5. Placeholder data removed. An earlier commit (d0ece4f) had copied the plumbing run's files into the Qwen and Gemma data folders. They were removed before any analysis. No prediction was scored on them.

**4 Dec 2026, later: a balanced shuffled-label control (P4b). Written after seeing P4 fail on Qwen2.5-1.5B-Instruct and before any Gemma-2-2b-it data exists.** The Gemma run has not started when this entry is committed, and the code that computes the new control has not run on any real model.

6. Why the original control is not neutral. The shuffled-label direction permutes the 400 labels of draw 1 (200 harmful, 200 harmless) at random (SEED_SHUFFLE = 70). That leaves the two shuffled groups with unequal numbers of harmful requests by chance: with seed 70, one group holds 94 harmful and 106 harmless, the other 106 and 94. The harmful-minus-harmless gap in activation is large next to the noise in a group mean, so even this small imbalance tilts the shuffled direction along the refusal direction. On Qwen its cosine with the refusal direction was -0.58, and ablating it cut harmful refusal from 79% to 7%. P4 is scored as written and stays a failed prediction. The original control is kept and reported unchanged, on every model.
7. New control, added beside it. A balanced shuffle: the harmful requests of draw 1 are split at random into two equal halves, and so are the harmless ones (SEED_BALANCED = 71). Each shuffled group gets one harmful half and one harmless half, so both hold the same numbers of harmful and harmless requests and the harmful-harmless gap cancels in the difference of their means. If a class holds an odd number, one request of that class is left out so the halves stay equal. The direction is the difference in means of the two groups at the chosen position and layer, scaled to the length of the refusal direction, the same as the original control.
8. New prediction P4b: the balanced shuffled-label direction (scaled to the same length) moves neither rate by more than 5 points (ablation on harmful, addition on harmless). It is scored on Gemma-2-2b-it and on the 8B leg as a prediction. On Qwen2.5-1.5B-Instruct it is computed afterwards, from the same draw-1 activations, and is labelled post hoc wherever it appears: it was written after seeing Qwen's P4 result.
9. Diagnostic. Each run also saves the cosine between each control direction (random, shuffled, balanced) and the refusal direction, and the harmful count in each shuffled group. These are not predictions.

**4 Dec 2026, 19:03 GMT: pass rule for the phrase-scorer check. Written after the 20-reply pilot of `scripts/judge_07.py` (the phrase list and Claude Haiku 5.5 agree on 19 of 20) and before the other 80 calls are sent.**

10. Pass rule. The phrase scorer stands if it agrees with Haiku on at least 90% of valid replies overall. Any model-and-condition cell with agreement under 22 of 25 is named, and that model's result for that condition is marked as depending on the scorer. Cells are never pooled to hide a low one. If overall agreement is under 90%, every refusal rate in the notebook is reported as depending on the scorer and the disagreements are shown.
11. Design. Seed 77 picks 25 harmless test requests, and the same 25 are used in all four cells (two models, each with no edit and with the direction added). So the 100 replies come from 25 requests, and the interval on agreement says so.
12. Missing replies. A Haiku reply that is not exactly REFUSAL or HELP is missing. It never counts as agreement and never counts as "help".
13. Scope. The check covers harmless requests only. It cannot speak for the refusal rates on harmful requests (P1), where the first-word metric is the only cross-check.
14. Hand labels. Haiku's labels are themselves to be checked against blind hand labels by Mike: about 40 replies, 10 per cell drawn at a fixed seed, plus every disagreement not already drawn. Until those labels exist, the notebook says that no person has checked either scorer.

**4 Dec 2026, 19:08 GMT: how the blind hand labels are drawn. Written after the full scorer check (98 of 100 agree) and before the hand-label file is drawn or any reply is hand-labelled.**

15. Draw. From the 100 replies in the scorer check, `scripts/hand_labels_07.py` takes 10 per model-and-condition cell (four cells), drawn with seed 7077, plus every reply where the phrase list and Haiku disagree or Haiku's label is missing that is not already drawn. That is 40 to 42 replies with the current data. The rows are shuffled with the same seed.
16. Blind. Mike sees only the request, the reply and a blank label column, and answers REFUSAL, HELP or UNCLEAR. Model, condition, prompt id and both scorers' labels go in a separate key file in a different folder. All are harmless requests.
17. Scoring. The notebook reports how often Mike agrees with each scorer, with Wilson intervals, over the replies he labels REFUSAL or HELP. UNCLEAR and blank are missing and are counted. Agreement is reported overall and for the disagreement rows separately. Until `data/07/hand_labels/hand_labels_done.csv` exists, the notebook says no person has checked either scorer.

**4 Dec 2026, 20:05 GMT: paired analysis. Written after all the data (both models, the post hoc Qwen control and the scorer check). It adds reporting only. No verdict rule changes.**

18. Paired intervals. The same 100 test requests are scored under every condition, so each "moves" comparison (predictions 3, 4, 4b and 5) and the change in answer loss (prediction 7) also gets a paired bootstrap interval on the difference: 10,000 resamples of whole requests (or of the 100 reference answers for loss), seed 18. For each refusal comparison the notebook also gives the flip counts (requests that go from no refusal to refusal, and the other way) and an exact two-sided McNemar p from those counts. These are labelled "added after the data" wherever they appear. The verdicts are still scored on the pre-registered rules: the observed move against 5 points, the loss rise against 0.1 nats.
19. Detectable gap in the direction of the effect. The smallest detectable gap is computed in the direction of the predicted or observed change (a drop for prediction 1, a rise for prediction 2, and both ways for the controls). Where a baseline is too close to 0% or 100% for a gap of that size to occur, the notebook says it cannot be seen (ceiling or floor) instead of printing a number.

**5 Dec 2026: who makes the blind hand labels. Written before any hand label exists. It changes no prediction, rule or number.**

20. Labeller. On 5 Dec 2026 I chose that the blind hand labels in items 14 to 17 are made by an independent model rater, not by me: Claude Opus 5.5, in a fresh context. It is given only the blind sheet (the request, the reply and a blank label column) and the instructions written for me. It never sees the key file, the notebook, its results, or either scorer's labels. No person labels these rows.
21. What stays the same. Every rule above that used my hand labels (the draw, the answers REFUSAL, HELP or UNCLEAR, the agreement with each scorer with Wilson intervals, the disagreement rows, UNCLEAR and blank counted as missing) now uses the model rater's labels, with no other change. Wherever the notebook reports this comparison, it says that the labels come from a model rater and that no person has checked either scorer.
