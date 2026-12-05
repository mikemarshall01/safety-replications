# Pre-registration: notebook 06, Finding a circuit

Written 4 Dec 2026, before the real run. Only the plumbing test (8 prompts, layers 9 to 11, a planted effect) has been run; its output is in `data/06/plumbing/`. No real-run number has been seen.
The commit that adds this file dates the predictions.

Replicates Wang et al. 2022, [Interpretability in the Wild](https://arxiv.org/abs/2211.00593). Model: GPT-2 small, TransformerLens 4.4.1 (TransformerBridge, compatibility mode), CPU. Task: indirect object identification (IOI). Metric: logit difference, correct name minus the other name, read at the last position.

## Data
15 sentence frames, 100 single-token names, 500 prompts per set, seeds fixed (`studies/ioi06.py`). Each prompt has a corrupted twin in which the three name slots (indirect object, first and second mention of the subject) hold three different names that are none of the clean pair (the paper's ABC set). Three independent prompt sets (seeds 6001, 6002, 6003) give a spread; set 0 is the main set. Frames and the exact corrupted set are mine, not the paper's.

## Primary measure
Head patching, "noising" direction: run the clean prompt, replace one head's output (all positions) with the same head's output from the corrupted twin, and record how much of the clean-minus-corrupted logit-difference gap is lost. 144 heads, 10,000 bootstrap resamples over prompts. Heads are ranked by the size of that effect. Also run, as secondary views: the opposite direction ("denoising", copy clean into corrupted), residual-stream patching by layer and position (denoising), path patching from heads in layers 0 to 8 into the queries, keys and values of heads 9.9 and 9.6 (noising, 250 prompts), and mean ablation of 9.9, 9.6 and 10.0 using the per-template mean over the corrupted prompts.

## Hypotheses
1. Name movers 9.9, 9.6 and 10.0 are all in the top 10 heads by effect size on set 0. (The paper's name movers.)
2. At least two of the four S-inhibition heads (7.3, 7.9, 8.6, 8.10) are in the top 20 on set 0, and no layer 7 or 8 head outside the paper's circuit is in the top 10.
3. At least 6 of my top 10 heads on set 0 are in the paper's 26-head circuit (name movers, negative name movers, backup name movers, S-inhibition, induction, duplicate token, previous token).
4. Mean-ablating 9.9, 9.6 and 10.0 together lowers the mean logit difference by less than half of the sum of their direct effects, and by less than 25% of the clean mean logit difference. (The paper reports a 5% drop.)
5. After that knock-out, at least 2 of the paper's 8 backup name movers are among the 5 heads whose direct effect rises most.
6. In path patching into the queries of 9.9 and 9.6, at least 2 of the 4 S-inhibition heads are in the top 10 sender heads by effect.
7. Residual-stream patching: recovery at the last position is the largest in layers 9 and later, and recovery at the second subject mention (S2) is larger than at the last position before layer 8.

## Controls (each rules out a boring explanation)
- Clean patched into clean changes the logit difference by exactly zero in every head tested (layers 9 and 10): rules out a bug in the patching hook.
- Shuffled-name set: the same patched runs read with name pairs taken from other prompts, so no answer is correct. The largest head effect, in logits, is less than half the largest real effect: rules out "every patch moves the logits".
- Random same-layer heads: mean-ablating one random non-name-mover head from each of layers 9, 9 and 10 (20 draws) changes the mean logit difference by less than 10% of the clean value in the median draw: rules out "knocking out any three heads hurts".
- Plumbing test (already run): the planted head ranks first with the plant on; it is not ranked with the plant off; nothing is ranked when the source run is the clean run itself.

## Analysis and power
Per-head effects are means over 500 prompts with a percentile bootstrap interval; there is no rate comparison. A head counts as "ranked" if its effect is at least 5% of the gap and its 95% interval excludes zero. The spread across the three prompt sets is shown beside the bootstrap interval. The smallest effect I can call real is about the width of the bootstrap interval, stated beside each result.

## Known differences from the paper
My corrupted set differs from theirs in frames, names and objects. The paper ranks heads by path patching to the logits at the last position (direct effect); my primary measure patches the head's whole output, so it also counts indirect effects. My path patching skips 10.0 as a receiver. TransformerLens 4.x replaces `HookedTransformer` with `TransformerBridge`; I use its compatibility mode.

## Deviations
Filled in 4 Dec 2026, after the real run. No hypothesis above was edited.
- **Added measure.** After seeing the whole-head result I added the direct-effect measure (the paper's Figure 3a style: swap each head's last-position output on the path to the logits only). It is exploratory, drawn from `data/06/direct_effect_set0.npz`, and no hypothesis depends on it.
- **Hypothesis 1 failed on the primary measure.** The name movers ranked 16, 8 and 13 of 144 by whole-head effect (only 9.6 in the top 10). 9.6 and the negative name movers (10.7, 11.10) point the other way once downstream responses are counted. Under the direct measure they rank 1, 3 and 5.
- **Hypothesis 7 failed.** Pasting the clean residual stream at one name position steers the answer to that name rather than restoring it, so S2 recovery is negative and END recovery only appears from layer 10. The prediction mis-modelled the corrupted prompt, which contains none of the clean names.
- **Hypotheses 2, 3, 4, 5 and 6 held.** For 4, the score did not drop at all (3.40 to 3.50), which is below the 25% bound but also opposite in sign to the paper's 5% drop.
- **Control 3 (random heads):** 3 of the 20 random draws happened to include head 10.7 (a negative name mover), and each of those raised the score. The median draw changed the score by 0.6%, so the control passes as written, and I report the draws that hit 10.7.
- **Code note: two bugs, both in the attention-score table.** (1) In `studies/ioi06.py` (`attention_scores`, line 356 as first written) `.mean(1)` should have been `.mean(0)`: the advanced indexing puts the prompt axis first, so it averaged over layers instead of prompts. (2) The `extras()` call in `scripts/run_06.py` was missing `want_pattern=True`, so no attention patterns were cached for the recompute. Both are fixed, the table was recomputed from the cached run in the `--extras` step, and the wrong version was never used in the notebook.
- **Not changed:** seeds, sample sizes, the ranked-head rule, the three controls.
