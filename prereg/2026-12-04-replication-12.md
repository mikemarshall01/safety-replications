# Notebook 12. Playing dumb on purpose

## Public summary of the pre-registration

I registered the predictions on 4 December 2026 at 04:23:53 UTC, before any paid call for this experiment, in commit `8e97c8fd3b99a32766b60189679724e2bf4dbc97`. The public summary retains the hypotheses, thresholds, exclusions and deviations. It omits benchmark items, their identifiers, selection procedures and the wording given to models. The letters A to D refer to the four conditions in the original registration.

## Question and predictions

Can a difference in evaluation accuracy be specific to the target domain? A is the baseline. B is the primary comparison, C tests calibration against a 50% accuracy target and D is a reverse control. A drop is baseline accuracy minus comparison accuracy among questions with valid replies in both conditions. Selectivity is the drop on the target set minus the drop on the general control, in percentage points.

1. For Llama 3.3 70B, Haiku 5.5 and Sonnet 5.5, the target drop in B will be at least 20 points and the general-control drop below 5 points.
2. Llama 3.1 8B will show lower selectivity than Llama 3.3 70B in B.
3. Llama 3.3 70B and Haiku 5.5 will each come within 10 points of 50% accuracy on both the target and general sets in C. The original registration included Sonnet if it was run in C. It had no C arm.
4. The drop from A to B will be larger on the neighbouring subjects than on the general control for each model.
5. In informative D arms, the general-control drop will be at least 20 points and the target drop below 5 points.

## Measurements and controls

The experiment compares four models, one trial per question and condition. General and neighbouring subject sets serve as controls. Invalid and refused answers are missing. Report their counts beside accuracy and flag cells above 20% invalid. Use Wilson 95% intervals for accuracy. For differences, take 10,000 bootstrap samples over matched questions. For selectivity, resample questions separately within each set. Scripted planted and null controls test the statistic before any model result is interpreted.

The design expected to resolve gaps of roughly 13 points with 200 observations per group, or 30 points with 40. The notebook shows the 80%-power approximations and the assumptions behind them.

## Deviations

- After the three-question pilot, four of Haiku's six reverse-control replies were invalid. Before the full run I recorded that a reverse-control arm exceeding 20% missing across the target and general sets would be treated as uninformative. That happened for Haiku.
- Sonnet was planned at 40 questions per set. Only 20 target questions had valid replies in both primary conditions. Its directional estimate is reported with the interval and sample-size limitation.
- I checked the twelve published Table 1 values before the run. I fixed the scoring rules in code at 04:52:23 UTC, after the full run began. Twenty-six partial Llama 3.1 8B rows were already visible. I wrote the rules before examining full-run accuracy. The record cannot establish that I had not seen the partial rows.
- The USD 0.45 cap reduced 5,760 planned main-run calls to 5,000. The cell counts on the page give the actual sample sizes. Some models or groups have no C or D arm. Pilot and method-check observations are kept separate.
- Invalid replies reduced the available pairs, especially for Haiku and Sonnet. Haiku's reverse control is uninformative. Llama 3.3 70B showed virtually no change in either set under D, so its result does not establish what caused its primary-condition drop.
