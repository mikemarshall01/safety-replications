# Pre-registration: notebook 27, The order things are learned

Written 4 Dec 2026, before the real run. Only the plumbing test (a planted 4 by 4 problem) has been run. No tree-data curve has been trained or looked at. The commit that adds this file dates the predictions.

## Set-up (fixed before the run)
Linear network, whitened inputs (the 8 items as one-hot vectors), 15 properties from a tree, loss 0.5 times the squared error summed over items, full-batch gradient descent, step 0.001, time t = 0.001 times the step. Mode strengths of the data (the singular values): 3.873 (living thing), 2.646 (animal vs plant), 1.732 twice (bird vs fish, tree vs flower), 1.000 four times (the item pairs). Two kinds of start: the decoupled start (every mode begins at u0 = 0.001 exactly) and a small random Gaussian start (typical mode strength 0.001). 10 starts per setting. "Half-strength time" is the first time a mode reaches half its final strength, found by linear interpolation on 300 log-spaced checkpoints.

## Predictions
1. **Order.** In every one of the 10 starts, for both kinds of start, the half-strength times rise with falling singular value across the four distinct levels (3.873, 2.646, 1.732, 1.000). Modes with the same singular value arrive together (decoupled start: within 1% of each other).
2. **Closed form.** Decoupled start, two weight matrices, u0 = 0.001: each mode's half-strength time is within 10% of (1 / 2s) ln(s / u0 - 1). The plain 1/s rule (anchored at the weakest mode) is more than 10% off for the strongest mode at u0 = 0.001. It gets closer at u0 = 0.000001 but is still more than 5% off. Known answer from the plumbing test: for strengths 4 and 1 the time ratio is 4 ln(999) / ln(3999) = 3.33, not 4.
3. **Fit.** Decoupled start, u0 = 0.001: R squared above 0.98 between the closed-form curve and the simulation, pooled over all modes and checkpoints, on strengths divided by the mode's final strength. Random start: lower than the decoupled R squared (the closed form assumes a start the random one does not have); no threshold set.
4. **Shallow network.** With no hidden layer and whitened inputs, all 8 modes reach half strength at the same time (spread under 2% in the decoupled start, under 5% in the random start). There is no order and no plateau.
5. **Equal-strength data.** On a data set built so every singular value is 2.0, the deep network shows no order. Decoupled start: all 8 half-strength times within 2% of each other. Random start: the first mode to arrive differs between starts.
6. **Starting scale.** Decoupled starts at u0 = 0.000001, 0.001, 0.1 and 0.5: the gap between the first and last mode's half-strength time (the span) falls at each step up in u0, and at 0.5 the stages are gone: the weakest modes (strength 1) are at or past half strength at step 0.
7. **Depth.** With 3 and 5 hidden layers the order still holds in every decoupled start and the half-strength times are longer than with one hidden layer. For the random start I report how many of 10 starts keep the order, with no threshold.
8. **Other activations.** A tanh network (32 hidden units, small random start) keeps the order of the four levels in every start. A ReLU network keeps it in at least 8 of 10. Both leave the closed form: at least one level is more than 10% off the closed form with u0 = 0.001.
9. **Removal.** Taking the strongest mode out of the data and retraining, paired by start, moves each other mode's half-strength time by under 5% (decoupled start: under 0.1%; random start: median over starts under 5%).
10. **Lead-lag map.** On the half-strength times, every stronger mode leads every weaker one in every start, and removing the strongest mode does not delay any follower. This is the null: leads without dependence.

## Controls
The planted 4 by 4 problem (strengths 4 and 1: ratio 3.33; strengths 4 and 4: ratio 1; nothing planted: nothing found). The shallow network. The equal-strength data set. The four item modes and the two group modes each come as equal-strength sets inside the tree data.

## Power and analysis
No rates. Every curve and time is shown for all 10 starts or as a median with the range over starts. A difference in half-strength time smaller than the range over starts is not resolved. The decoupled start has the same dynamics for every start (only the hidden rotation changes), so its spread is numerical noise, and the notebook says so. A run that has not reached 98% of every mode's final strength by the end of its time budget is reported as not converged.

## Not predicted
Nothing here is a claim about real language models. No result from Mike's concept-formation project is used or implied.

## Deviations
Filled in after the run. The predictions above are unchanged.
- **Time budget for the deep random starts.** The first run gave the 3 and 5 hidden-layer random starts 40 and 60 time units, the same as the exact starts. No start finished, so I raised the budgets to 150 and 300 and ran again (the prediction text allowed reporting a run as not converged, and I chose to try a longer budget once first). Even then 1 of 10 and 0 of 10 starts had every mode within 2% of its final strength, because the weakest modes are still climbing. Their order and times are reported as partial. No other setting was rerun.
- **Count of settings.** The set-up above does not give a number of settings. There are 20: 9 per kind of start (main, shallow, 3 and 5 hidden layers, equal, removed, three starting scales) plus tanh and ReLU.
- **Definitions I added while analysing.** A level's time is the mean over its modes. A mode that never reaches half strength counts as arriving last when checking the order. "Span" is the largest minus the smallest level time. The lead-lag entry is the median over starts of the later mode's time minus the earlier's. R squared uses strengths divided by final strength, pooled over all 8 modes and every checkpoint.
- **No prediction failed.** All ten held under the thresholds written above. The random start at depth is the weakest part and is reported as such, not as a pass of a stronger claim.
