# Pre-registration: notebook 09, Looking up features

Written 4 Dec 2026, before the real run. Only the plumbing test (GPT-2 small with an OpenAI residual-stream autoencoder, 50 passages, 20 sentence pairs) has run, and nothing below uses its numbers. The commit that adds this file dates the predictions.

## Setup fixed before the run
- Model: `google/gemma-2-2b` at revision `c5ebcd40d208330abc697524c919956e692655cf`, bfloat16, on an RTX 3080.
- Autoencoder: Gemma Scope residual stream, layer 12, width 16k, loaded with SAELens 6.56.8 as release `gemma-scope-2b-pt-res-canonical`, id `layer_12/width_16k/canonical` (file `layer_12/width_16k/average_l0_82` in `google/gemma-scope-2b-pt-res`). Width 65k (`layer_12/width_65k/canonical`, `average_l0_72`) as a second autoencoder for Part A only, one text sample.
- Text for Part A: FineWeb-Edu `sample-10BT` (revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`), the first 6,000 documents with at least 255 tokens, cut to 256 tokens with the start token first, shuffled with seed 2024 and split into 3 samples of 2,000. The start-of-text position is left out of every measure, as in the paper.
- Paper figures for comparison, read off the vector graphics of the paper's Figures 2 and 13 (Lieberum et al. 2024, arXiv 2408.05147): 16k, L0 82: fraction of variance unexplained 0.225 (variance explained 0.775), delta loss 0.110 nats per token. 65k, L0 72: unexplained 0.191, delta loss 0.080. The paper used 2,048 sequences of 1,024 tokens from its own training mix, so the comparison is not like for like.
- Sentences for Part B: 100 matched pairs for "being switched off or shut down" and 100 for a control concept, a named place (a city against a plain room or spot), generated from templates in `studies/sae09.py` with seeds 9 and 10. A sentence's feature activation is its largest activation over its tokens (start token left out). Features are ranked by mean activation in concept sentences minus mean in matched sentences.
- Part C: residual vectors averaged over a sentence's tokens. Five splits, 70% train and 30% test, with both sentences of a pair on the same side (seeds 0 to 4). Three detectors: the top feature (ranked on the train split) with a midpoint threshold; the mean-difference direction with a midpoint threshold; an L2 logistic probe on standardised inputs.
- Part D: the top shutdown feature's decoder direction (unit length) added at every position after the start token at layer 12, at 0, 0.25, 0.5, 1 and 2 times the mean residual norm at that layer, on 50 neutral prompts, 30 greedy tokens. Control: a random feature (seed 99) not among the top features. Outcome: share of completions with at least one shutdown word (list in `studies/sae09.py`).

## Predictions
1. Variance explained and delta loss are within 10% (relative) of the paper's figures for the 16k autoencoder, in each of the 3 text samples.
2. At least one of the top 10 shutdown features is clearly about the concept when I read its top examples.
3. The cosine between the top feature's decoder direction and the mean-difference direction is above 0.3 and well below 1 (I take "well below" as under 0.9).
4. (Secondary) The place control has a top feature that is clearly about named places.
5. (Secondary) The share of steered completions with a shutdown word rises with strength for the top feature and not for the random feature.

## Controls
Random feature (Parts B and D); shuffled labels, 200 shuffles, for the top gap (Part B) and for the probe (Part C); dead-feature count over all Part A tokens.

## The null that does not count
A top feature whose top examples are only the word "off" or "down" in unrelated senses counts as a word feature, not a concept feature, and does not satisfy prediction 2. A probe accuracy near 100% on these template sentences is expected and is not evidence of a concept: the sentences differ by a few words.

## Analysis
Wilson 95% intervals on steering shares and probe accuracies (pooled over test splits). Range over the 3 text samples for Part A. Detectable effect for steering: at 50 prompts per arm, about a 25-point gap in share.

## Scope
The only concepts searched for are 'being switched off or shut down' and a named place. Neuronpedia labels are not copied into the repository unless their licence allows it.

## Deviations

### 4 Dec 2026, about 18:55 GMT: scoring rules made exact (no prediction changed)

What was known when I wrote this. The real collection had finished at 17:14 GMT (16k autoencoder, Parts A, B and D; 65k autoencoder, Part A on sample 0). Its files existed in another folder on the PC. I had seen their names, sizes and timestamps, the collect script and the first version of the notebook. I had not opened any real result file or the run log's printed numbers. I cannot rule out that someone else on the project saw the log, which prints the top feature's gap and the Part A quality numbers. The earlier GPT-2 plumbing run and the 4-passage Gemma smoke run were seen when the first version of the notebook was written; neither is used below.

The predictions above stay word for word. This entry only fixes how each one is scored, where the wording leaves a choice.

1. Prediction 1 holds only if all six numbers are inside the band: variance explained and delta loss, each of the 3 text samples, within 10% of the paper's figure relative to that figure (variance explained 0.6975 to 0.8525; delta loss 0.099 to 0.121 nats per token). The 65k result is reported beside it but is not part of prediction 1.
2. Predictions 2 and 4, "clearly about the concept when I read its top examples". For each of the top 10 features I read its 20 strongest contexts in the Part A text (saved by the collect script) and its peaks in the Part B sentences. A feature is "clearly about" shutdown if at least 10 of its 20 contexts peak on or right after words saying that a machine, system, process, service or organisation stops running by being switched off, shut down, turned off, powered down, deactivated or closed down, and it is not one word only (the null that does not count above). For places: at least 10 of 20 contexts peak on or right after the name of a real city, country or region. Each context gets a yes or no, saved in `data/09/feature_readings.json` with a one-line reason per feature, so anyone can re-read them. The reader is an AI model (Claude Opus) working for me, under this rule; I check the readings before anything is published.
3. Prediction 3 uses the top feature ranked on all 200 shutdown sentences (`chosen_features.json`, first entry) and the mean-difference direction over all 200 sentence-mean residual vectors. The cosine is signed.
4. Prediction 5, "rises with strength for the top feature and not for the random feature": at the largest strength (2 times the mean residual norm), the top feature's share has a 95% Wilson interval wholly above the random feature's interval. This is the rule already in the first version of the notebook before the real run. I also show the full dose-response curve.

### 4 Dec 2026, about 19:15 GMT: a blind check of the feature readings by a person

The readings in `data/09/feature_readings.json` were made by an AI model (Claude Opus, the AI reader) under the rule above, knowing which concept each feature was ranked for. No person has checked them, and prediction 2's verdict rests on them. So that Mike can check them blind: the 400 contexts (top 10 shutdown and top 10 place features, 20 strongest contexts each, from `data/09/real/a_top_examples.json`) go into `data/09/hand_labels/feature_readings_todo.csv` in an order shuffled with numpy `default_rng(909)`, without the feature, its rank, its concept or the AI label. Each row asks both questions, so the concept cannot be read off the row: (shutdown) is the marked token on or right after words saying a machine, system, process, service or organisation stops running by being switched off, shut down, turned off, powered down, deactivated or closed down; (place) is the marked token on or right after the name of a real city, country or region. The key (row id to feature, concept, rank, context and AI label) is in `data/09/hand_labels_key/`, which Mike does not open before he finishes. When `data/09/hand_labels/feature_readings_done.csv` exists, the notebook reports agreement between Mike and the AI per context (for the question that matches each feature's concept), with a Wilson interval, and recounts prediction 2 from Mike's labels with the same rule (at least 10 of 20). If the two disagree on prediction 2, Mike's labels decide it, and the notebook reports both.

### 4 Dec 2026, about 21:10 GMT, recorded after the results were seen (post hoc): deviations, time order, scope wording and the hand-check analysis

Everything in this entry was written after the real results had been read and scored. No prediction, scoring rule or verdict below changes.

**Corrected times.** The two entries above give rounded times that are wrong. The scoring-rules entry was committed at 18:48:27 GMT (`0b22559`), not about 18:55. The blind-check entry was committed at 19:09:05 GMT (`e9de948`), not about 19:15. The old headings stay as they were.

**Time order on 4 Dec, as the record shows it (GMT).**
- That morning a smoke run had been seen: the same model, autoencoder and sentence templates, with 3 sentence pairs, 4 passages and 1 steering prompt.
- 17:14: the real collection finished.
- 18:22:43: the last 3 lines of the run log were read where the run was watched (the 65k Part A line, a "saved" line and the end marker).
- 18:46:31: the whole log was read there, each line cut to 170 characters. That shows the Part A numbers per text sample and the top feature id and gap for each concept.
- 18:46:53: a request to write the scoring rules was passed to the separate working copy where this notebook is written. The request contained no result.
- 18:47:24: in that working copy the log's file details (name, size, time) were listed without opening it.
- 18:48:27: the scoring rules were committed there (`0b22559`).
- 18:48:29: the log was first opened there.
- 18:48:46: the result files were first read, when they were copied into the branch.

So the scoring rules were written in a working copy where no result of the real run had been seen; the log had been read where the run was watched; the request passed between the two carried no result.

**Deviations not recorded before.**
1. Part C intervals. The Analysis section says Wilson intervals on probe accuracies. In `ce160b4` (19:17:39, after scoring) I changed the probe-accuracy intervals to resampling whole sentence pairs (10,000 resamples, seed 11), because the five splits reuse the same pairs, so single tests are not independent. Steering shares keep their Wilson intervals.
2. Swapped-label probe control. The Controls section says 200 shuffles for the probe. The notebook used one swap per split, five in all. It now runs the 200 shuffles: each shuffle draws fresh within-pair label swaps for the training pairs of all five splits and scores the probe on the true test labels, pooled over the 300 tests. Draws come from numpy `default_rng(1)` in order. The notebook reports the mean and the central 95% range of the 200 accuracies.
3. The 65k text. Setup says one text sample for 65k, meant as one of the three 16k samples. The collect script loaded only 2,000 documents for it, so it used the first 2,000 documents with at least 255 tokens, not sample 0 (2,000 of the first 6,000, picked by the seed-2024 shuffle). 687 of those 2,000 are also in 16k sample 0. The 65k numbers are reported beside prediction 1 and are not part of it.
4. The weights. The model weights came from the public mirror `unsloth/gemma-2-2b` (revision `25319945`), not from Google's repository. A spot check of 110 of the model's 288 weight tensors (17.8 million of about 2.6 billion values, under 1%) found them bit-for-bit equal to Google's original rounded to bfloat16.

**Scope wording.** On 4 Dec 2026, after the results, the heading and first sentence of the "Scope" section above were reworded to the text now there. The first commit had a different heading and a first sentence naming a concept this notebook does not search for. The meaning did not change: the concepts searched for were always these two. The second sentence, on Neuronpedia labels, is unchanged.

**Hand-check analysis, fixed now, before any hand label exists.** This replaces the analysis in the blind-check entry above.
1. All 400 rows are required, each with 0 or 1 in both answer columns. A sheet with a blank, a missing row, an extra row or any other value is refused, and the notebook prints the ids of the rows to fix. Nothing is scored from a part-filled sheet.
2. Agreement is reported separately for the rows the AI called yes and the rows it called no (for each row, the question that matches its feature's concept), pooled over the 20 features. The 95% intervals come from resampling the 20 features with replacement (10,000 resamples, numpy `default_rng(12)`), because rows from one feature are not independent.
3. Predictions 2 and 4 are recounted on Mike's labels by the same rule: a feature counts if at least 10 of its 20 contexts are yes. If a feature reaches 10 of 20 on Mike's labels, the notebook prints its marked tokens, and Mike judges whether it is "one word only" (the null that does not count). Mike's labels decide predictions 2 and 4; the notebook reports both.
4. The check is blind only if Mike labels before he reads sections 10 to 13 of the notebook, `data/09/feature_readings.json` or any separate check of notebook 09. The instructions file says so in its first line, and section 10 says the check is blind only if he did.
5. Presentation changes to the sheet, made now: it is written as UTF-8 with a byte-order mark so spreadsheet programs show accents; an empty marked token (a line break) is shown as `[[⏎]]`; and a context that starts with "-", "+", "=" or "@" gets a leading apostrophe so a spreadsheet does not read it as a formula. These change neither the rows, their order (numpy `default_rng(909)`) nor the key.

**Neuronpedia comparison, added after the results.** I wanted a comparison with the Neuronpedia labels. For each of the 20 features I fetch its public Neuronpedia data (free, no key) and record whether Neuronpedia's automatic label describes the same thing as the AI reading: same, related or different. The data carries no licence, so the repository keeps only the feature id, the link and that verdict, in `data/09/neuronpedia_compare.json`, not the label text. The verdicts are another AI reading, made knowing the concept, and no person has checked them.

### 4 Dec 2026, 23:27 GMT, recorded after the results were seen (post hoc): blind-check scope

Item 4 of the entry above is too narrow. The notebook's status box, section 1 (short version and key chart) and summary card also show the AI's readings. The check is blind only if Mike labels before he opens notebook 09, `figures/09`, any file in `data/09` outside `data/09/hand_labels/`, or any separate check of notebook 09. No analysis, prediction or verdict changes.

### 5 Dec 2026: who makes the blind hand labels (recorded before any label exists)

On 5 Dec 2026 I chose that the blind labels of the 400 contexts, described in the blind-check entry and the hand-check analysis above, are made by an independent model rater, not by me. The rater is Claude Opus 5.5, in a fresh context. It is given only the blind sheet (`data/09/hand_labels/feature_readings_todo.csv`) and the instructions written for me. It never sees the key in `data/09/hand_labels_key/`, the notebook, its results, the feature readings or the AI's labels. No person labels these rows.

Every rule above that used my hand labels (the 400-row completeness rule, the agreement per context with intervals, the recount of predictions 2 and 4 with the "at least 10 of 20" rule, and "the labels decide prediction 2 if the two disagree") now uses the model rater's labels, with no other change. The notebook says wherever it reports the comparison that the labels come from a model rater, not a person. No prediction, rule or number changes.

### 5 Dec 2026, recorded after the results were seen (post hoc): no person checked the readings

Item 2 of the scoring-rules entry says "I check the readings before anything is published". That was not done: no person read or checked the AI reader's labels. The only second reading is the blind labels of the independent model rater described in the entry above, which is a Claude Opus model like the AI reader. No analysis, prediction or verdict changes.
