# Pre-registration: notebook 15, Grokking

Written 4 Dec 2026, before any real run. At this point only the plumbing test exists (modulus 17, 300 epochs, saved in `data/15/plumbing/`), plus a 200-epoch timing check at modulus 113 whose losses I did not look at. The commit that adds this file dates the predictions. The paper's own results are known to me, so these are expectations from the paper, not blind guesses. Replicates Nanda et al. 2023, https://arxiv.org/abs/2301.05217 (title and first author checked on 4 Dec 2026).

## Hyperparameter check (sources)
- Paper, section 3 and appendix A (arXiv v3 PDF read 4 Dec 2026): P = 113; one-layer ReLU transformer; d_model 128; 4 heads of size 32; 512 MLP units; learned positional embeddings; no LayerNorm; untied embed and unembed; no biases in embedding, attention or unembedding; input "a b ="; answer read at "="; 30% of the 113 x 113 pairs for training; full-batch AdamW, learning rate 0.001, weight decay 1; 40,000 epochs; test loss on all other pairs.
- Public notebook (TransformerLens `demos/Grokking_Demo.ipynb`, blob sha 899436b, read 4 Dec 2026; the original Colab page cannot be fetched without a browser): frac_train 0.3, lr 1e-3, weight decay 1.0, betas (0.9, 0.98), 25,000 epochs, checkpoint every 100, data seed 598, model seed 999, loss computed in float64, no learning-rate schedule, restricted and excluded loss as coded in its cells.
- TransformerLens source: default initial weight scale 0.8 / sqrt(d_model).
- What I use: the public notebook's values (25,000 epochs, as the brief says), written in plain PyTorch. Differences: attention has no biases (as in the paper), and my forward pass computes only the "=" position.
- Not verified: the paper's seed count for the mainline model (it says 5 seeds in total). I use 3.

## Operational definitions
All from the saved tables: loss and accuracy every 10 epochs, progress measures every 100.
- t_mem: first epoch with train accuracy at least 99%.
- t_95: first epoch from which test accuracy stays at least 95% to the end of the run.
- Gap: t_95 minus t_mem. A run groks if t_95 exists and the gap is at least 2,000 epochs.
- Key frequencies: for each run, from the final embedding, frequencies with Fourier weight above a quarter of the largest and above three times the median. If that list is empty (a control run), the five largest are used and the chart says so.
- Key share: share of the embedding's squared Fourier weight in the key frequencies.
- Phase edges (shading only): A = epoch of lowest excluded loss; B = first epoch with test accuracy at least 20%; C = t_95. Memorising is before A, circuit formation is A to B, cleanup is B to C.
- Restricted loss and excluded loss: as in the paper and public notebook (restricted: test pairs, MLP output kept only along the constant and the key-frequency cos and sin of a+b; excluded: train pairs, those key terms removed).

## Predictions (seeds s0, s1, s2: 30% of pairs, weight decay 1)
1. **Grokking in all 3 seeds.** t_mem is under 3,000 epochs, the gap is at least 2,000, and t_95 lies between 5,000 and 25,000. Test loss stays above 3 (a uniform guess is 4.73) until after t_mem.
2. **A handful of frequencies.** Each seed has 3 to 6 key frequencies. At the end the key share is at least 0.8; at t_mem it is below 0.5. Different seeds do not all pick the same set.
3. **Excluded loss rises before test loss falls.** In every seed A is before B, and excluded loss at B is at least twice its minimum.
4. **Restricted loss falls before test loss does.** In every seed restricted loss reaches half its t_mem value before B.
5. **Weights shrink.** Sum of squared weights at t_95 is below its value at t_mem in every seed.
6. **Clock-hands rule.** In grokked runs the correlation between the model's logits and the cosine rule at the key frequencies is at least 0.7 (exploratory).

## Controls
7. **No weight decay (s0 data and start, weight decay 0).** Test accuracy is below 50% at 25,000 epochs, and the final key share is below 0.5. This is the control for "weight decay drives it".
8. **60% of pairs.** The gap is under half of s0's gap, and t_95 is at most 10,000 epochs. The paper reports that 60% or more of the data gives immediate generalisation.
9. **Shuffled labels (s0 data and start, training answers shuffled).** Test accuracy never exceeds 5% (chance is 0.9%) and the final key share is below 0.5. Training accuracy reaching 90% is expected but uncertain: weight decay 1 may stop it memorising all 3,830 random answers. If it does not, I report that as a limit on memorising, not as a finding about grokking.

## Extension rule
If no seed has t_95 by 25,000 epochs, I train the failing runs once more to 40,000 epochs (the paper's count), and say so in the notebook. No other change of settings.

## Analysis and limits
Three seeds, one run each for the controls. I report each seed on its own and count "N of 3"; no interval can be drawn on a rate from 3 runs. Final test accuracy gets a Wilson 95% interval over the test pairs (about 8,900). The controls are existence checks, not estimates: they can show that a behaviour appears or does not appear in one run, not how often. Differences between seeds in timing are shown, not tested. Seeds are named constants in `scripts/train_15.py`: data and start seeds (598, 999), (1598, 1999), (2598, 2999).

## Deviations
Filled in 4 Dec 2026, after the runs. The predictions above are unchanged. The scored result is in section 12 of the notebook: all nine held.
- **Device and numerics.** I trained on the Apple GPU (32-bit), not the CPU, because the machine was shared and the CPU was more than 10 times slower in a test. My first attempt used the plain 32-bit cross-entropy gradient, and the train loss of seed s0 showed spikes once it was below about 1e-6 (it also grokked only at epoch 22,330). I saw that result, then changed the gradient to an exact 32-bit version (checked against the 64-bit gradient in `tests/test_grokking_15.py`) and re-ran every run. The first runs are discarded. The change was made for the numerical reason, not for the outcome, but it was made after one result was seen.
- **Table format.** Gzip CSV, not parquet: pyarrow is not a dependency of this repository.
- **No extension needed.** All three seeds reached 95% test accuracy before epoch 25,000, so the 40,000-epoch extension was not used.
- **Two controls used the fallback key frequencies.** No weight decay and shuffled answers have no sparse set of frequencies, so the five largest were used, as written above.
- **Not predicted, reported anyway.** Seed s1 has a brief loss spike near epoch 23,750 after it had grokked. An exploratory check of how large the eventual key frequencies were at memorising was added after seeing the tables; it is labelled as exploratory in the notebook.
