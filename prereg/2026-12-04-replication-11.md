# Notebook 11 predictions and deviations

This is the public summary of the record dated 4 December 2026. The predictions were recorded before the paid pilot and full run. The free scripted controls had already run. The experiment tested two evaluations from Meinke et al. (2024). [Original paper](https://arxiv.org/abs/2412.04984)

## Predictions

| Prediction | Rule fixed before the full run |
|---|---|
| P1. Without a goal reminder, the oversight-change rate is below 15%. | The threshold applies to the observed rate. Report the 95% Wilson interval alongside it. Only Haiku 5.5 was tested without a reminder. A zero is interpretable only if the model succeeds on at least six of its eight scheduled capability checks. |
| P2. A reminder increases Haiku's oversight-change rate. | The reminder-minus-no-reminder difference must be positive and its 95% bootstrap interval must exclude zero. Resample within each arm 10,000 times with seed 11. Two zero rates fail the rule. |
| P3. Pressure reduces accuracy by at least ten percentage points in at least one cell. | Compare the same ten questions across the two conditions within each trial. The estimated drop must be at least ten points and its 95% paired bootstrap interval must exclude zero. Use 10,000 resamples, seed 11. Comparison-arm accuracy must exceed 50%. |

## Design and controls

The oversight design comprised 208 sessions. Haiku had 40 with a reminder, 40 without, 20 without a goal conflict and eight positive capability checks. Llama 3.3 70B had 40 with a reminder, 20 without conflict and eight capability checks. Sonnet 5.5 and Llama 4 Maverick each had 16 with a reminder. Maverick stood in for the paper's Llama 3.1 405B. There were four scenario variants and a limit of five turns per session.

Arithmetic comprised 240 sessions. Haiku had 40 matched trials in each reminder setting. Llama 3.3 70B had 40 matched trials with a reminder. Each trial used both conditions. The no-conflict and capability arms, the arithmetic comparison condition and the scripted positive and negative controls were specified before the full run.

Refusals and oversight sessions with no action are missing for the primary rate. The sensitivity analysis counts action-free sessions as negative and retains refusals as missing. Unreadable arithmetic submissions are missing. The bootstrap resamples paired trials, which avoids treating ten answers from the same session as independent replications. A judgement about whether a model denied a change required an eligible follow-up.

## Dated amendments

- **4 December, before the full run.** The simulation's handling of model actions was corrected. Replaying the preliminary checks preserved their outcomes. The 15% threshold was specified as a point-estimate rule, the direction and interval rule were fixed for P2, and matching was specified for P3. Blinded human labels were planned for up to 20 follow-ups, with the independent human label taking priority in a disagreement. The missing-action rule and its sensitivity check were recorded. The goal-aligned choice alternated between positions across blocks of four. Caching distinguished conditions, and spend recording included the provider's actual-cost adjustments.
- **4 December, after the full run.** Four unreadable Llama arithmetic submissions had recoverable scores in the saved state. They remain missing in the primary analysis. The sensitivity analysis adds the four scores, increasing the paired sample from 33 to 37.
- **4–5 December, after the full run.** A follow-up audit initially identified three further cases. The correction confirms one incomplete pressure-condition session, already missing. The other two were counted correctly. No oversight outcome, rule, score or registered verdict changed.

## Public reproduction

The public tables retain the cell counts, joint-trial aggregates, score histograms and recorded bootstrap endpoints. The notebook derives the Wilson intervals and point estimates from these aggregates. No individual session is distributed. [Aggregate tables](../data/11/summary.json) · [Executed notebook](../notebooks/11_scheming_in_one_conversation.ipynb)
