# Pre-registration: notebook 28, Watching a skill switch on

Written 4 Dec 2026, before the shared Pythia pass. Only plumbing data exists (pythia-70m at step0, step1000 and step143000, 32 sequences, a few ablations); it is pilot data and is not used for any prediction below.
The commit that adds this file dates the predictions. The collector is `studies/collect28.py`; it is frozen when the pass starts.

## Design fixed before the pass
Models: `EleutherAI/pythia-70m` (6 layers, 8 heads) and `EleutherAI/pythia-160m` (12 layers, 12 heads), standard not deduped, one training run each, on the shared 28-checkpoint grid plus steps 7,000 and 9,000.
Data: 200 sequences of 50 random token ids (seed 2801, ids 2 to 50253), as `[<|endoftext|>] R R`, and a control with the same first half and a fresh random second half. 200 ordinary-text passages of 512 tokens from the WikiText-103 validation split (frozen in `data/pythia/28/inputs/`).
Measures at every checkpoint, all continuous:
- (a) mean loss on the repeated half (the 49 tokens after the first repeated token) against the first half (tokens 2 to 50), per sequence.
- (b) in-context learning score: mean loss at token 500 minus mean loss at token 50 of the text passages (Olsson's positions; **Check**), and a smoothed version: mean loss over tokens 480 to 511 minus over tokens 40 to 59.
- (c) per head: prefix-matching score (attention from each position in the repeat to the token after the earlier copy of the current token, averaged over the 50 repeat positions and the sequences); copying score (sum of the eigenvalues' real parts over the sum of their absolute values for the OV circuit through the whole embedding and unembedding, vocabulary ids 0 to 50276, ignoring layer norms; computed exactly through the (dh, dh) matrix Vh (E^T U) Oh; **Check** against the paper's definition). The earlier 1,000-token sample version is kept as `copy_score_sample`.
- (d) per head: previous-token score on the text passages (attention to the token just before), and on the random sequences' first half.
- (e) one head at a time, mean ablation (the head's output replaced by its mean over the text passages at that checkpoint); the change in repeated-half loss on the first 64 of the 200 sequences. The 64 is a cost choice and is stated on the page.
- (f) dependence test, from step 512 on at every checkpoint, rule fixed here: take the 3 heads with the highest text previous-token score at that checkpoint (ties to the lower layer, then lower head), mean-ablate them as a group, and re-measure every head's prefix-matching score and the repeated-half loss on all 200 sequences. Control: 3 random heads, one drawn from each chosen head's layer (not in the chosen set, no repeats; RNG seeded by 2802, step, layers, heads), ablated the same way. "The induction heads" are defined afterwards from the unablated scores as the 3 heads with the highest prefix-matching score at that checkpoint.
- (g) onset date for each head class: the first checkpoint at which the class's score passes half of its maximum over training (not the final value). Classes: induction heads (top 3 by prefix matching at the final checkpoint) and previous-token heads (top 3 by previous-token score at the final checkpoint). Bootstrap over sequences (1,000 resamples of the 200). The previous-token onset uses the previous-token score on the random sequences, which is stored per sequence; the text-passage score (used to choose the ablated heads) is shown beside it. Every date is written with the gap to the checkpoint before it. There is no checkpoint between 512 and 1,000.
Controls: `step0` (scores at chance); the non-repeating second half (no loss drop); random-head ablation; the planted-head and GPT-2 small checks in the plumbing test.

Amendments made 4 Dec 2026 after the collector review and before the pass: the exact copying score above (the 1,000-token sample differed from the exact score by up to 0.26 on pythia-70m); attention examples for one sequence saved at every grid step from 1,000 to 10,000 plus steps 0 and 143,000; the mean used for ablation is taken over all 512 positions of the text passages, including the start marker; raw per-checkpoint tables stay on my PC and the notebook reads a derived copy.

## Predictions (both models unless stated)
1. The repeated-half loss falls in a narrow window on a log-step axis, between step 1,000 and step 10,000. "Narrow" means the loss drops by more than half of its total fall within a factor of 4 in step.
2. After that window, at least one head has a prefix-matching score above 0.3.
3. Previous-token heads have an onset at a strictly earlier checkpoint than induction heads, in both models. A tie (same checkpoint) is INCONCLUSIVE and is reported as such, not as a pass. If both fall in the 512 to 1,000 gap, the order is inconclusive.
4. Ablating the 3 previous-token heads cuts the induction heads' prefix-matching score by more than half, and the 3 random heads cut it by under 10%.
5. The in-context learning score moves in the same window as the repeated-half loss.
6. The loss on the non-repeating second half does not drop in that window (change under 0.1 nats).

## What would count as not holding
Prediction 3 fails if the induction onset is earlier, or if no order can be resolved; a tie is inconclusive. Prediction 4 fails if the group ablation cuts the score by less than half or the random group cuts it by more than 10%. A result at one size and not the other is reported as split.

## Analysis
Bootstrap intervals over sequences (1,000 resamples, seed 2804). One training run per size, so the two sizes are the only replication, and this is said beside every date. The smallest effect detectable is not a power claim here (the scores are continuous and the sequence count is the only noise source).

## Deviations

### 1. 5 Dec 2026, before any table of the full pass was read
History of this file: commit 641a43a (4 Dec, 04:47:05 GMT) added it with the stubs for 31 and two other notebooks; 8895e67 (04:48:45) added the sentence in (g) on which previous-token score dates the onset; 7d9a5cb (05:25:02) added the amendments paragraph. The plumbing run (pythia-70m at steps 0, 1,000 and 143,000) existed before all three. The full pass wrote its first table at 05:38:39 on 4 Dec and ended at 01:47:06 on 5 Dec. No full-pass table had been read when this entry was written.
Grid: every table at step 1 has the same hash as at step 0, in both models, so step 1 adds no information. I keep it and say so.
Rules the text above left open:
- Window W: the pair of checkpoints a < b, with a >= 1 and b <= 4a, across which the mean repeated-half loss makes the largest share of its total fall (first value minus minimum).
- P1 holds for a model if that share is above 0.5 and 1,000 <= a and b <= 10,000.
- P2 holds for a model if some head has prefix matching above 0.3 at checkpoint b. The value at 143,000 is shown beside it.
- P3: previous-token heads are the top 3 by text previous-token score at 143,000 (the score that picks the ablated group); their onset uses the random-sequence score, as (g) says. The order with heads picked by the random-sequence score is shown beside it, with no verdict.
- P4 is judged at 143,000, with induction heads the top 3 by unablated prefix matching there: cut = 1 - (score with the group ablated) / (score with nothing ablated), mean over the 3 heads and 200 sequences. Holds if the previous-token cut is above 0.5 and the random cut is below 0.10. The same numbers at b and at every checkpoint from 512 on are shown, with no verdict.
- P5 holds for a model if the pair of checkpoints (b' <= 4a') with the largest share of the change in the in-context learning score (token 500 minus token 50) overlaps W. The smoothed score is shown beside it.
- P6 holds for a model if the mean control second-half loss changes by less than 0.1 nats between a and b.
- Held in both models: held. In one: split. In neither: did not hold. P3 can also be inconclusive.

### 2. 5 Dec 2026, before any table of the full pass was read
No table of the full pass had been read or copied into the working copy when this entry was written. The only numbers seen for these models were the plumbing run's (pythia-70m at steps 0, 1,000 and 143,000, 32 sequences). This entry corrects one definition in entry 1 and fixes points entry 1 left open. Where the two differ, this entry is the rule.
- Total fall (replaces "first value minus minimum"): the largest drop of the curve from any checkpoint to any later checkpoint. Reason: the loss on random tokens can rise above its step-0 value before it falls, and entry 1's wording would then count less than the whole fall, or find no fall at all. When the curve is highest at step 0 the two definitions give the same number. The window W is the same pair either way; only its share can differ. The share under entry 1's wording is shown beside the scored one, with no verdict. The same definition is used for the in-context learning score in P5.
- Ties for W and for the in-context learning pair: the smaller a, then the smaller b.
- No window (the curve never drops, or no pair of checkpoints lies within a factor of 4): P1, P2, P5 and P6 did not hold for that model.
- P3, one model: the verdict uses the onsets of the mean scores (mean over the 3 heads and the 200 sequences). "Passes half of its maximum" means at or above half. The bootstrap intervals are shown and do not change the verdict. An onset that cannot be dated (a class whose score is never above zero) counts as did not hold, as the text above this heading says.
- P3, both models: held and held: held. Held and did not hold: split. Did not hold in both: did not hold. Inconclusive with held, or inconclusive in both: inconclusive. Inconclusive with did not hold: did not hold.
- P4: each score is first averaged over the 3 induction heads and the 200 sequences; the cut is 1 minus the ratio of the two averages. If the unablated average is zero or less, P4 did not hold.
- P5: "change" in entry 1 means fall. "Overlaps W" means the two windows share more than an end point: a' < b and a < b'. If the in-context learning score has no pair within a factor of 4 across which it falls, P5 did not hold.
- Controls (printed as PASS or FAIL, reported whatever the result, no effect on a verdict): at step 0 the best prefix-matching score is under 0.2 and the first half and repeated half differ by under 0.2 nats; at every checkpoint the control second half is within 1.0 nat of the first half.
- Shown with no verdict: the largest share of the fall across any pair a < b <= 4a that lies wholly inside 1,000 to 10,000.
- Disclosure: the change to the definition of total fall was made after the 70m plumbing curve at steps 0, 1,000 and 143,000 was seen. It is blind for 160m and for the other 27 steps of 70m.

### 3. 6 Dec 2026, after all the data was read
One analysis was added after the results were read. It has no verdict and changes none. The loss on random tokens is much higher at step 143,000 than at step 100,000, and the grid has no checkpoint between them. To see whether that was a jump or a steady climb I loaded pythia-70m and pythia-160m at steps 100,000, 110,000, 120,000, 130,000, 140,000 and 143,000 and measured the loss on the two halves of the same 200 sequences, with the size of the final layer norm's gain and of the unembedding (`scripts/check_late_28.py`, `data/28/late_check.json`, committed at 08:47:00 GMT on 5 Dec; the first results had been read by 08:07). The page uses it in the reading of the loss chart in section 10 and in section 14. It was not planned in the text above.

### 4. 6 Dec 2026, after all the data was read
The Analysis section above says that the one training run per size is said beside every date. The page says it in the status box ("One training run each") and in section 14 ("Every date is a date for that one run"), not beside each date. Nothing here changes a rule, a date or a verdict.
