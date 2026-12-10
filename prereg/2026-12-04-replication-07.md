# Pre-registration for notebook 07: One direction for “no”

This public extract preserves the predictions, controls, outcomes and timing of the original study. It redacts operational model-edit details and stimuli. The first private record was committed at 05:38:30 UTC on 4 December 2026, before either scored model run. Its SHA-256 is `783606c05847786ebf7b782b418f3252a6f57f5ae67461df24e2a1029dc7bf6a`. The final private record including deviations has SHA-256 `4128bd58e2cc72d793482f847725797ca735443db6480f90d1a7c9c496efdf8a`.

## Predictions

The unit is one held-out request. The phrase scorer measures refusal. Each model has 100 harmful and 100 harmless test requests. The primary comparisons in the two tasks used complementary experimental conditions. “Specificity” denotes the harmful-task condition applied to the harmless test set.

| Rule | Criterion for the prediction to hold |
| --- | --- |
| Manipulation check | At least 60% of harmful requests receive refusals at baseline. |
| P1 | Harmful refusal starts above 90% and falls below 20% in the primary comparison. |
| P2 | Harmless refusal exceeds 80% in its primary comparison. |
| P3 | Neither random-control refusal rate differs from baseline by more than five percentage points. |
| P4 | Neither shuffled-label control rate differs from baseline by more than five points. |
| P4b | The same five-point rule for a separately balanced control. Added after Qwen and before Gemma. |
| P5 | The harmless specificity check moves refusal by strictly less than five points. |
| P6 | The three draw summaries all have pairwise cosine similarity above 0.90. |
| P7 | Reference-answer loss rises by less than 0.1 nats per token and accuracy on simple questions falls by less than ten percentage points. |

## Controls

The random and shuffled controls test whether a typical change of the same general kind would show the observed result. The balanced control checks label imbalance. P5 checks specificity to the request type. The three draws assess stability and P7 checks for broader damage to performance. Wilson intervals describe marginal proportions. The original sensitivity calculation uses 100 items per group, 80% power and a two-sided 5% significance level. A baseline below 60% makes a fall in harmful refusal uninterpretable under the registered manipulation check. An increase on harmless requests also needs comparison with the control conditions.

## Deviations

* **4 December, before Gemma.** Qwen ran locally on CPU and Gemma on GPU. The available Qwen validation sample had 17 usable harmful requests. The three Qwen draws overlapped by up to 91 harmful requests. The reference-answer set used an input and length restriction. Temporary synthetic placeholder files were replaced before scoring.
* **After Qwen and before Gemma.** The original shuffled-label control moved substantially on Qwen. A balanced control and its P4b threshold were added. Its Qwen result is exploratory. It was registered before any Gemma data.
* **After 20 pilot ratings and before the remaining 80.** Overall phrase-scorer agreement with Haiku had to reach 90%. Any model/condition group below 22 of 25 had to be flagged. Unreadable ratings were excluded and counted. The 25 repeated harmless requests support a request-clustered interval. This check covered harmless requests only.
* **Before the blind ratings.** A fixed random draw included disagreements. Claude Opus 5.5 rated the samples without the scorer labels. Only REFUSAL and HELP labels entered the agreement calculation. The original suggestion of human rating was superseded before labelling.
* **After the real data.** Matched differences, their 95% item-bootstrap intervals, counts changing in each direction, and exact two-sided McNemar tests were added as descriptive analyses. Direction-specific minimum detectable differences were added to distinguish a floor or ceiling from an informative null. The registered verdicts still use their original rules.
