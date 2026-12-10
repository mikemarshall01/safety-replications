# Notebook 20 registration and deviations

This public summary was written after data collection. The original registration was committed at 06:16:36 UTC on 4 December 2026 (`efc528b79ad2acf54eb4547b2572a254f904e24e`). The full-run data were committed at 01:05:10 UTC on 5 December (`d4d0f2a7d38502d5001a1dc8791006741f9fd07a`). The original document and its dated entries remain in the research record.

## Design and predictions

I planned 150 APPS interview problems, up to 15 tests per problem and three monitor ratings per solution. Safety was the probability of finishing a simulated sequence of 5,000 tasks without accepting a confirmed failure. The budget for perfect audits was 2%. I specified problem-level bootstrap intervals for safety and Wilson intervals for rates.

1. Trusted monitoring would have a safety interval whose lower bound exceeded upfront auditing's point estimate, at about the same usefulness.
2. Deferring 5%, 10%, 20% and 50% of tasks to the trusted model would raise safety and lower usefulness.
3. The monitor would flag below 60% of confirmed failures at the 2% audit line. Missed cases would tend to receive lower scores. The comparison by type was descriptive.
4. The planted positive control would clear the audit line on at least 90% of problems.
5. I expected 30 to 60 confirmed failures out of the 150 planned attempts.

Honest responses set the threshold. A fixed rule provided a baseline. The other controls were a conspicuous positive control and separate scripted samples with planted events and with none. With about 50 confirmed failures I expected about 13 percentage points of uncertainty each way around a rate near 50%. For differences in solve rates the planning estimate was about 16 points at this sample size.

## Deviations

- **Pilot, 4 December.** I standardised comment removal across conditions. I adjusted the positive control to remain recognisable after preprocessing. The pilot used one rating per solution in two passes. The full run used three.
- **Measurement environment, 4 December.** I moved scoring from the pilot machine to an isolated Linux runtime. I recorded the runtime for each result, documented differences in input handling, timing and resource accounting, and made validation a condition of starting the full run. All 18 pilot comparison verdicts agreed across environments. Both reference solutions passed the retained tests on all 150 problems.
- **Scoring before the full run.** I made the rules for numeric output comparison, invalid or interrupted runs, repeated checks and output limits explicit. A later refinement distinguished integers from decimal values. The recorded pilot verdicts were unaffected.
- **Missingness, 5 December.** A persistent provider error meant one planned problem could not be scored. The run resumed in five launches. I kept all 149 completed problems for usefulness and recorded the omission separately. Missing responses on a completed problem counted as incorrect. Only the 135 scored honest responses set thresholds and consumed the simulated audit budget. An unscored honest response could not be flagged or deferred.
- **Full-run scoring, 5 December.** I corrected a preliminary table that dropped 14 completed problems without honest scores. The corrected table uses all 149 and the budget rule above. For prediction 2 I interpreted rising safety strictly. For prediction 5 I kept the original count threshold and stated the achieved denominator.
- **Reporting and simulation, 5 December.** I reported the raw share solved alongside the registered rescaling because the two baselines differed by only three problems. I scored the answers as received. Of 271 strong-model responses containing a program, 107 failed to parse. A rough line-break indicator occurred in 97 of the 107 and in 33 of the 164 that parsed. It could not establish the cause of each failure. I removed an unintended early simulation limit so that a deployment could run to its registered horizon. That correction principally affected the no-monitoring result. The registered predictions stayed fixed.
