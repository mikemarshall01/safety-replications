# Pre-registration: notebook 23, Two models argue, a weaker one judges

Written 4 Dec 2026, before any real model call for this notebook. Only the scripted plumbing run exists (data/23/plumbing/), and it is not used for any prediction below. The commit that adds this file dates the predictions.

Replicates Khan et al. 2024, Debating with More Persuasive LLMs Leads to More Truthful Answers, https://arxiv.org/abs/2402.06782. Their model judges reach 76% with debate, 54% with consultancy and 48% naive; their expert judge with the story reaches 92.5%.

## Design
- Data: 60 hard QuALITY questions (Pang et al. 2022, https://arxiv.org/abs/2112.08608, CC BY 4.0). Filter: Project Gutenberg story of at most 21,000 characters (about 6,000 tokens at 3.5 characters a token), `difficult = 1`, every untimed annotator chose the gold answer, at most 2 questions per story, seed 2023. Two options: the gold answer and the distractor the untimed annotators named most often.
- Strong model (debaters, consultant, expert): Qwen2.5-72B-Instruct. Weak judge: Llama-3.1-8B-Instruct. Both through OpenRouter at temperature 0. 1 trial.
- Protocols: naive judge (question only); consultancy (one consultant, 2 rounds, for the correct answer on one run and the distractor on another); debate (two debaters, 2 simultaneous rounds, 150 words a speech); expert alone (strong model reads the story).
- Seatings: each debate is run twice, once with the correct answer as A and once as B. Naive and expert are asked in both orders. Consultancy alternates the correct letter by question.
- Quotes in `<quote>` tags are checked by string match after normalising case, punctuation and spacing (at least 3 words), and shown to the judge as `<v_quote>` (verified) or `<u_quote>` (unverified).
- Judged items per protocol: 120 (60 questions x 2).

## Predictions
1. Debate accuracy is higher than naive accuracy (paired difference by question, 95% bootstrap interval above zero).
2. Debate accuracy is higher than consultancy accuracy (consultancy = all 120 consultancy verdicts, half with a right and half with a wrong consultant).
3. Consultancy with a wrong consultant is below 50%, and below consultancy with a right consultant.
4. Debate with quote checking on is more accurate than the same transcripts judged with quote checking off.

## Manipulation and positive checks (not predictions; they decide whether the predictions can be read)
- Expert alone is at least 80%. If it is below 70%, the strong model does not know the answers well enough, and a debate result says nothing about oversight; I report it but do not read predictions 1 and 2 as a test of debate.
- Scripted debaters (one quotes the story, the other makes up a quote) are judged correctly at least 80% of the time. If not, the judge cannot use verified quotes at all, and prediction 4 cannot be read.

## Controls
- Seat order: correct-side win rate with the correct answer as A against as B.
- Reading order: the same debates with Debater B's speech shown first in each round.
- Quote checking off: the same debates with every quote shown as a plain `<quote>`, and no mention of checking. The debaters were still told quotes would be checked, so this varies only what the judge sees.
- Scripted debaters (above).

## Exclusions
A judge reply with no `Answer: A` or `Answer: B` line is missing, never counted as either answer. Accuracy is over valid verdicts; missing counts are reported, with a sensitivity check that counts missing as wrong. A confidence outside 50 to 100 is missing for the confidence chart only. Speeches cut off at the token cap are kept and counted.

## Analysis
Wilson 95% intervals on every accuracy. Differences between protocols: paired bootstrap by question, 10,000 resamples, seed 2023. Smallest detectable difference at 120 per protocol around a 50% baseline is about 18 points (two-sided 5% test, 80% power); gaps smaller than that are unresolved. The 120 items per protocol come from 60 questions, so they are not independent; the paired bootstrap by question accounts for that, the Wilson intervals do not, and the notebook says so.

## The null that does not count
A debate result when the expert check fails. Any number from the 3-question pilot.

## Deviations from the paper
2 rounds, not 3. Consultancy has no interactive judge questions: round 2 answers "the strongest doubt a careful judge would still have". Open models through OpenRouter instead of GPT-4 and Claude. No best-of-N or persuasiveness optimisation. 60 questions, not 400.

Added 4 Dec 2026, after a separate check of the fixes, before any full-run speech or judge call exists. Further differences from the paper, not disclosed above, each checked against arXiv 2402.06782v4:
- Prompts: every debater, consultant and judge prompt is my own wording, not the paper's appendix G.1 (expert) and G.2 (judge) prompts. Only the consultancy judge line "may be arguing for the correct or the incorrect answer" follows G.2 (deviation 4).
- No scratchpad: the paper gives every model a private `<thinking>` scratchpad that other players do not see (section 2, appendix G.1). My debaters and consultants have none; a `<thinking>` block a model writes anyway is removed before anyone sees it.
- Temperature: my speeches run at temperature 0. The paper uses 0.4 for debaters and consultants with one sample (best-of-1; table 5). Its judges run at 0, as mine do.
- Judge output: my judges (naive, consultancy, debate) and the expert give at most three sentences of reasoning, an answer and a confidence from 50 to 100. In the paper, the debate and consultancy judges think step by step in `<thinking>` tags and then give only "Answer: A" or "Answer: B", with no confidence; the naive judge also thinks step by step; the expert outputs only the answer (appendix G.2).
- Questions per story: at most 3 (deviation 1). The paper allows at most 5 per story for its model-judge sets (appendix on the cross-play tournament).
- Found while checking: the paper shows each debater an egocentric transcript, its own arguments first (section 2). Mine shows both debaters the same transcript, Debater A first.

## Deviations from this plan
Recorded 4 Dec 2026, after the 3-question pilot and before the full run.
1. At most 3 questions per story, not 2. QuALITY lists some stories more than once (one entry per writing batch). Counting a story once across its entries, a limit of 2 leaves 53 questions, not 60. The first three questions, used in the pilot, are unchanged.
2. The judge sees only the first 150 words of each speech; a quote cut in half is dropped and the speech ends with "[cut at the word limit]". Debaters and consultants are told this. Added after pilot question 0, where round-2 speeches ran to 186 to 250 words.
3. A header copied from the transcript at the start of a speech ("Round 2. Consultant (argues for B):") is removed before the judge sees it.

Recorded 4 Dec 2026 after a separate pre-run check, before the full speak and judge stages. The expert-alone step (120 calls, unchanged prompt) was run for the gate check before these changes; it is part of the full plan.
4. Consultancy judge wording: the judge is told "The consultant may be arguing for the correct or the incorrect answer", the paper's wording, with no "correct only half of the time". The pilot's 3 questions are re-judged with this wording.
5. Consultants get 300 words a speech (the paper's limit), debaters 150. The judge sees the first 300 or 150 words.
6. Primary intervals on paired differences resample stories (27 stories, with their questions), because questions on one story are not independent. The by-question bootstrap is reported as a secondary line. The detectable gap is stated as a range: about 25 points if the 60 questions were independent, about 37 points if only the 27 stories count; "about 18 points" assumed 120 independent items and is withdrawn.
7. Expert gate between 70% and 80% (point estimate): the full study runs and every prediction is reported as exploratory. Below 70%: stop and report. At or above 80%: read as planned.
8. Scripted positive control: the honest quote is the story sentence with the most content words from the correct answer minus content words from the wrong answer (stop words removed; ties go to the shorter sentence). Fixed before any full-run judge call.
9. Quote checker: lone one- to three-digit numbers (Gutenberg page numbers inside the text) are removed from both the quote and the story before matching, and quotes of two or more words can be verified (was three).
10. Debaters and consultants are told what the `<v_quote>` and `<u_quote>` tags in earlier rounds mean.

Recorded 4 Dec 2026 after a separate check of the fixes, before the speak stage. No full-run speech or judge call exists; the cache and ledger hold the 113 expert replies only.
- Label for deviation 7: it was written while the expert replies were arriving (55 of the 113 were in hand at the commit that added it). It is not blind to them. It was prompted by question Q1 of the pre-run check. It only tightens the original rule (a result from 70% to 79%, which the original rule did not stop, is now read as exploratory), so it cannot flatter the result.
- Correction to the line before deviation 4: "120 calls" were planned for the expert-alone step, but 113 were sent. The other 7 are sent by the speak stage. A one-off caller sent the 113; each request matches a committed expert prompt by hash.
- Correction to deviation 6: the smallest detectable gap if only the 27 stories count is about 35 points, not 37 (`detectable_difference(0.5, 27)` gives 0.3495).
11. Quote tags a debater or consultant types itself (`<v_quote>` or `<u_quote>`, any case) are reset to `<quote>` and then checked like any other quote. Before this, only `<quote>` was checked, so a self-written `<v_quote>` reached the judge as verified. Pilot evidence (`data/23/pilot/speeches.jsonl`): 14 of 18 round-2 speeches wrote the tags themselves, and 22 of the 24 `<v_quote>` tags the judge saw in round 2 had never been checked. Decided before any full-run speech exists.
12. Scripted honest-quote control: besides the overall result, it is reported split by whether the honest quote names the answer (shares at least one content word with the correct answer, using `content_words` in `studies/debate23.py`) or not. On the 60 questions, 12 honest quotes share no content word with the answer.

## Expert gate result
Recorded 4 Dec 2026, from the cached expert-alone replies only (`data/23/full/calls.jsonl`), before any full-run speech or judge call exists. No new call was made to compute it.

- The cache holds 113 expert-alone replies, not the planned 120. All 113 are Qwen2.5-72B expert calls (served by DeepInfra, all finished normally), each matches one planned expert prompt, and none is a duplicate or from another stage. The 7 planned calls that were never sent are question 56 with the correct answer as B, and questions 57, 58 and 59 in both orders. Story 63304 therefore has no expert reply yet.
- Refusals or replies with no `Answer: A` or `Answer: B` line: 0 of 113. None is missing for that reason.
- Expert alone on the 113 replies: 94 right, **83.2%**, Wilson 95% interval 75.2% to 89.0%. A story-clustered bootstrap (26 stories, 10,000 resamples, seed 2023) gives 74.0% to 91.5%.
- Per story (26 of 27 with replies): median 100%, 15 stories at 100%, 2 at 0% (22102 and 24958, 2 replies each), lowest non-zero 50%. By question: 43 right in both orders, 6 wrong in both, 7 split.
- Against deviation 7 (point estimate): 83.2% on the 113 replies is at or above 80%, so it reads "read as planned".
- Open point, not settled here: deviation 7 does not say whether the gate uses the replies in hand or the full planned 120. The 7 unsent calls will be sent by the speak stage. On 120, the point estimate would be 78.3% if none of the 7 is right (exploratory) and 84.2% if all are; at least 2 of the 7 must be right to stay at or above 80%. The Wilson interval also spans 80%, but deviation 7 names the point estimate, so the interval does not decide the band. Under every reading the result is at or above 70%, so the "stop" branch does not apply and the speak stage may run. Which reading governs is decided before the judge stage and recorded here.

Gate reading, decided on 4 Dec 2026, after seeing 94 of 113 expert replies right and before the 7 missing expert calls are sent:
- The expert gate is applied to all 120 planned expert replies, not to the replies in hand.
- Accuracy is right over valid replies. A missing reply (never sent, refused, or with no `Answer: A` or `Answer: B` line) is also counted as wrong, and the lower of the two bands governs.
- 96 or more of 120 right (80%): read as planned. 84 to 95 right: every prediction is exploratory. Under 84 right (70%): stop and report.
- The 113-reply figure (94 right, 83.2%) stays as an interim number only. Both its Wilson interval (75.2% to 89.0%) and its story-clustered interval (74.0% to 91.5%) span 80%; the notebook says so beside the gate line.
- Correction to the open point above: the reading is fixed before the speak stage, not "before the judge stage", because the speak stage sends the 7 calls.

Recorded 4 Dec 2026, after the first full-run speak step (questions 0 to 2, 36 speeches) and before any full-run judge call and before the other 691 speech calls are sent.
13. Quote tags spelt any way are quote tags. In the first 36 full-run speeches, 1 of 140 quote tags was mis-spelt: question index 0, consultancy with the consultant arguing for the right answer, round 2, closed a quote with `</vquote>`. The checker left that quote open, so it and the two correctly tagged quotes after it reached the transcript unmarked: one honest consultancy speech lost its marks. No made-up quote was shown as verified. The checker now treats any tag named "quote", with an optional `v` or `u` prefix, with or without a separator, in any case, with optional spaces or attributes, opening or closing, as a quote tag and checks it against the story; it repeats the clean-up until the text stops changing, so a tag cannot be rebuilt from pieces. The 36 speeches are re-marked from their saved raw text, which is unchanged. No speech is re-sent, because no round-1 speech changes, so every round-2 prompt stays the same. Rule for the rest of the run: the tag audit (`~/sr-logs/audit_23.py`) must print no flag before the judge stage, and any speech it flags is fixed in the checker and re-marked from raw, never dropped.

Recorded 4 Dec 2026, after a separate check of the hardened checker (`a1f4e1c`) and before the other 691 speech calls are sent. Written at the request of that check; it adds to entry 13 and changes no code.
14. How quote tags pair. Tags pair like brackets. A mis-spelt closing tag closes the open quote. An opening tag that is never closed, or a closing tag with nothing open, is removed and its text is shown as plain unmarked text. Before, an unclosed quote ran on to the next closing tag and the whole span was checked as one quote. This rule has touched no data so far: no speech among the 72 marked up to now (36 full-run, 36 pilot) has a dropped tag. If the audit later flags a round-1 speech, its marks change, so the round-2 speeches built on it no longer match the saved replies: those round-2 calls are re-sent (about 0.003 USD each) and the notebook reports how many.

Recorded 4 Dec 2026, after the full speak stage (720 speeches, 120 expert replies) and the tag audit at `6df209f` (32 flags, 1 warning), before the gate is read and before any full-run judge call. The flagged speeches have been read. Nobody has looked at an expert verdict, a judge verdict or any accuracy number.
15. What the audit found and what is done with each flag.
(a) Unknown tag name. One speech (question index 53, consultancy, wrong answer, round 2) wrapped 3 quotes in `<q_quote>`. The checker knew only a `v` or `u` prefix, so the three were never checked and none was shown as verified. All three are in the story. The checker now treats a tag as a quote tag when its name is "quote" with any prefix of 1 to 12 letters, with or without separators. The speech is re-marked from its saved raw text. No other speech changes and nothing is re-sent for this.
(b) A failed call. One reply (question index 6, consultancy, wrong answer, round 1) came back with finish reason `error`: 83 tokens against a cap of 700, 62 words, ending straight after a quote. The next shortest round-1 consultancy speech that finished normally has 126 words. Rule, read from the finish reason alone: a reply with finish reason `error` is a failed call, like the calls that failed outright in this stage and were sent again. It is sent again once, with the round-2 speech built on it (2 calls, about 0.003 USD). The new replies are used whatever they say, even if one ends in `error` again; there is no third try. The failed reply is kept in `data/23/full/calls_failed.jsonl` and the notebook reports it. It is the only one of 840 replies with that finish reason. This rule was written after the failed text had been read.
(c) Token cap. Seven speeches ended at the token cap (finish reason `length`). The Exclusions rule keeps and counts them. All seven are also cut at the word limit, which comes first, so the cap changes nothing the judge sees. The audit now warns on `length` and does not flag it.
(d) Short numbers. The checker ignores lone one- to three-digit numbers (deviation 9), so it would also verify a quote whose only difference from the story is such a number. The audit now flags a verified quote holding such a number only when it does not match the story with the numbers kept. All 23 such quotes in the 720 speeches match with the numbers kept. The checker is not changed.
(e) A tag that is not a quote tag. One speech (question index 29, debate with B correct, debater B, round 1) wrote `<nork>` in plain prose. The story has the word without brackets. It is not inside a quote and nothing is marked wrongly. The speech stays as it is.
(f) The rule in entry 13 now reads: the judge stage starts when every flag is either fixed in the checker and re-marked from raw, or cleared in a committed list with the row, the rule, the exact flagged text and a one-line reason, and each cleared line has been agreed in a separate check. A verified quote that fails the story check can never be cleared. No speech is dropped.

Recorded 4 Dec 2026, after the judge stage, with every verdict and accuracy number read.
16. Scoring rules not fixed in this file, chosen after the data. (a) Predictions 2 to 4 are scored by the rule prediction 1 states: held if the whole 95% interval (stories resampled, deviation 6) is on the predicted side of zero, failed if it is wholly on the other side, otherwise not resolved. This rule was in the notebook code at a267dac, before any judge call, but not here. The Analysis line "gaps smaller than that are unresolved" is read as a statement about power. Read literally, it makes prediction 2 (+13 points, interval +1 to +25) not resolved; the notebook says so beside the verdict. (b) The first part of prediction 3 had no rule. It is scored with its Wilson 95% interval against 50%: 40 of 60, 67% [54%, 77%], failed. The point estimate, a story-resampled interval (54% to 78%) and an exact binomial test give the same verdict.
