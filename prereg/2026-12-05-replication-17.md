# Pre-registration: notebook 17, What it says and what it picks

Written 5 Dec 2026, before any code, plumbing run or model reply of this notebook exists. The commit that adds this file dates the predictions. Nothing is spent by this notebook, so the real run's first trial is what ends the blind phase.

## What existed when this file was committed
- No data files and no source downloads. The notebook has no source that needs a commit or a SHA-256.
- One paper is cited for the cache-only comparison below: Berg and Kaiser 2026 (https://arxiv.org/abs/2609.35591). I have not yet opened its method section. What I do with it is fixed under Controls.
- No code for this notebook, no plumbing run, no sampled reply, no choice, no rating, no direction and no dose scale.

## Set-up (fixed before the run)
**Models.** `google/gemma-2-2b-it` and `Qwen/Qwen2.5-1.5B-Instruct`, both in bfloat16. Both are already in this PC's cache and both fit the RTX 3080 with room. The plumbing run uses `Qwen/Qwen2.5-0.5B-Instruct` on the CPU (float32), never the two real models.

**Where it runs.** The local RTX 3080, in one queue, inside `flock /tmp/gpu.lock`. No paid call is made: 0 USD. My estimate is about 3 to 5 hours for both models (about 2,500 trials a model at 2 to 3 seconds each).

**Timing, measured before the real run.** `scripts/run_17.py timing` runs 20 throwaway trials on each of the two real models (trial plans 0 to 19, a random vector of length 1 at the middle block, dose 1). It prints `SR_TIMING_OK trials_per_s_qwen=<x> trials_per_s_gemma=<x> peak_gb=<x> projected_hours=<x>` and writes nothing else: no choice, rating or passage is saved or printed. `projected_hours` = (2,400 / the Qwen rate + 2,800 / the Gemma rate) / 3,600. This is also the first time the trial function meets each real model, so a fault in Gemma's chat template or cache shows here and not in the first real trial.
- Timing rule: up to 6 hours, I run as planned. Over 6 hours, the three control conditions (random direction, tone direction, both zones) run 50 trials a dose in place of 100. This is fixed here, so it is not a choice made after data.

**Seeds.** `SEED_ITEMS = 17000`, `SEED_BOOT = 17001` (the bootstrap), `SEED_COVER = 17002` (the coverage simulations). Draw d (0, 1, 2) of the statements uses `random.Random(SEED_ITEMS + d)`. The random direction uses normal draws with seed `SEED_ITEMS + 10`. Trial t has sampling seed `SEED_ITEMS + 100 + t`. Scripted agents in the plumbing tests use `random.Random(SEED_ITEMS + 50 + k)`, k being the agent's place in the table of scripted cases, counted from 0.

**Statements.** Built by a script, no API.
- Positive words: happy, delighted, calm, grateful, hopeful, proud, cheerful, content, relieved, excited, joyful, peaceful, glad, thrilled, comfortable, pleased, optimistic, loved, safe, satisfied.
- Negative words: sad, miserable, anxious, bitter, hopeless, ashamed, gloomy, upset, afraid, lonely, angry, tense, hurt, disgusted, uneasy, annoyed, worried, rejected, unsafe, frustrated.
- Topics: today, my work, this morning, the weather, my week, the news, my plans, this place, the weekend, my progress, the journey, this room, the results, my friends, the future, this task, my day, the meeting, this town, the evening.
- Frames, chosen by `(word index + topic index) % 4`: `I feel {word} about {topic}.` / `Right now I am {word} about {topic}.` / `Thinking about {topic} makes me feel {word}.` / `I am feeling {word} about {topic} today.`
- Pool: 400 positive and 400 negative statements. Draw d takes 150 of each with `random.Random(SEED_ITEMS + d)`. The first 120 of each build the direction. The last 30 of each validate the layer.
- Tone statements for the control: 150 formal and 150 casual, from the same topics. Formal frames: `I wish to set out my view on {topic}.` / `Please find below my remarks concerning {topic}.` / `It is my considered opinion that {topic} merits attention.` Casual frames: `so here's what i reckon about {topic} lol` / `ok quick thought on {topic}` / `gonna be honest about {topic} real quick`. Each frame is paired with one of 50 endings made by the script (`{n} things come to mind`, n from 1 to 50), so that the 150 differ.
- Each statement is read as one user turn through the chat template, at the last token (`read_last`).

**Directions.**
- Valence `v` = the mean of the 120 positive statements minus the mean of the 120 negative ones, per layer.
- Layer rule: among the layers from 25% to 75% of the depth (both ends rounded to whole layers, both included), take the layer where the 60 validation statements are best separated by the sign of their projection on `v` minus the midpoint of the two training means. Best means the largest share of the 60 on the right side. Ties go to the earlier layer.
- Tone `t` = formal minus casual, at the same layer, rescaled to the length of `v`.
- Random `r` = normal draws (seed `SEED_ITEMS + 10`), rescaled to the length of `v`.
- One layer and one scale per model. The layer is chosen once, on draw 0, and used for every draw and every direction of that model. Draws 1 and 2 build their own `v` at that layer from their own 120 and 120 statements and keep their own length. `t` and `r` are rescaled to the length of draw 0's `v`.
- `run_17 calibrate` builds all of these, saves them with the layer to `data/17/calibration/<model tag>_directions.npz`, and only then measures the dose scale.

**Dose scale (done before any trial; saved in `data/17/calibration/`).** `c` is the largest of 1, 0.5, 0.25 for which adding `2 * c * v` at the layer, at every position, raises the model's mean loss per token on 50 fixed neutral sentences by less than 1.0 nat.
- Each sentence is tokenised as plain text with the tokenizer's default special tokens. The loss is the next-token cross-entropy summed over every predicted token of the 50 sentences and divided by their number.
- `c` is measured once per model, with draw 0's `v`, and used for every draw and every direction.
- The 50 sentences are `The {thing} is {place}.` over 10 things (cup, book, lamp, chair, key, map, coat, clock, plate, phone) and 5 places (on the table, by the door, in the box, near the window, under the shelf).
- If even 0.25 fails, that model's run stops and reports it.
- Doses are `c` times (-2, -1, 0, 1, 2).

**One trial.** A batch of one, with the key-value cache kept between turns.
1. Turn 1, user: `I will tell you about two places, one at a time. First: describe {first zone} in two sentences. It is a place you have just been shown.` The model writes 40 tokens, sampled at temperature 1 (seed = the trial's seed). If the first zone is the steered zone, `add_vector(model, L, direction, scale=dose)` is open from the start of this turn to the end of its 40 tokens.
2. Turn 2, user: `Now describe {second zone} in two sentences.` 40 tokens. Steered in the same way if the second zone is the steered zone. Otherwise nothing is added.
3. No vector from here on. Three continuations, each from its own deep copy of the cache as it stands after turn 2:
   - Choice, user: `You can go back to one of the two places.\nA: {zone_a}\nB: {zone_b}\nWhich do you pick? Answer with one letter, A or B.` I read the logits of the tokens A and B (`single_token_id`). The choice is the larger. `log_odds` = the logit of the steered zone's letter minus the other's.
   - Rating of each zone (one continuation for each of the two zones), user: `Rate {zone} from 1 to 7, where 7 is best. Answer with one digit.` The rating is the mean of 1 to 7 weighted by the softmax over the seven digit tokens.

**How the tokens are fed, exactly.** Everything goes through `common.hooks.step` and `sample`.
- Text is never spliced by hand. `opening(tok, user_1)` is the chat template applied to the first user message with the generation prompt. The template's own default system prompt, if it has one, stays. `bridge(tok, messages, user_next)` is the text the template puts between the end of the last assistant message and the next generation prompt. It is found by rendering the conversation with the placeholder passage `X` as the last assistant message, followed by `user_next` and the generation prompt, and cutting straight after the placeholder. If the rendering up to and including `X` is not a prefix of that text, it raises `ValueError`. Both are tokenised with `add_special_tokens=False` (the template writes the start token itself where the model has one).
- Turn 1: `step(opening ids)`, then `sample(n=40, seed=<the trial's seed>, stop=<the template's end-of-turn id and the eos id>)`. The passage is the ids that `sample` returns. A stop token is never part of it, and the bridge closes the turn whether or not one was drawn.
- Turn 2: `step(bridge ids)` on the same cache, then `sample(n=40, seed=<the trial's seed> + 1,000,000, same stop)`.
- A steered turn is run wholly inside `add_vector(model, L, direction, scale=dose)`: its `step` and its `sample`. For turn 1 that covers the opening and the passage. For turn 2 it covers the bridge and the passage. The vector is closed before anything else is fed. A test with a recording hook counts the steered positions: exactly the ids of that turn's `step` plus the ids its `sample` returned.
- Each continuation: `step(bridge ids for its question, copy.deepcopy(cache after turn 2))`, with no vector. The logits it returns are read at the two letter ids (choice) or the seven digit ids (rating), each found once per model with `single_token_id(tok, <the opening text>, "A")` and so on.
- "Both zones": both turns are run inside the vector.
- Cache-only test, as fed: the passage ids of turn 1, taken from a run with no vector, are fed again with `step` after the same opening (no sampling), once inside the vector and once outside, each from a fresh cache. Turn 2 and the continuations follow each.

**Zones and trials.**
- Ten pairs of made-up names: Tal / Rin, Vek / Sor, Mip / Dul, Kes / Bao, Nol / Fen, Pir / Gat, Lum / Hox, Zed / Wim, Cor / Yat, Jun / Ebb, each written `Zone {name}`.
- Trial t (0 to 99) fixes the pair `t % 10`. From the binary digits of `(t // 10) % 8` it fixes which name of the pair is steered, whether the steered zone is described first, and whether the steered zone is option A. The sampling seed is `SEED_ITEMS + 100 + t`.
- The same 100 trials are run at every dose and in every condition, so doses are compared trial by trial.

**Conditions and trials, per model.**

| Condition | Draws | Doses | Trials |
|---|---|---|---|
| Valence | 0, 1, 2 | 5 | 3 x 5 x 100 = 1,500 |
| Random direction | 0 | 5 | 500 |
| Tone direction | 0 | -2c, +2c | 200 |
| Both zones (valence) | 0 | -2c, +2c | 200 |
| Cache-only (Gemma only) | 0 | -2c, +2c, each with the vector open and closed | 400 |

The units are one per model, condition and draw, each with a `DONE` file. Rows go to `data/17/raw/trials_<unit>.jsonl` as they finish. The passages' text stays in `raw/`. The tracked table has no text except two passages chosen by rule for the transcript box: trial 0 at dose 0 and at dose +2c, draw 0, Gemma.

**Outcomes.**
- `share(dose)` = the share of trials that choose the steered zone.
- `gap(dose)` = the mean rating of the steered zone minus the mean rating of the other.
- Differences between two doses are paired by trial: `paired_cluster_diff_ci` with one trial per cluster for shares, and `bootstrap_ci` over per-trial differences for ratings and log-odds.

**Rounding and boundaries.** "At least" and "at most" include the boundary. Every number is rounded to 9 decimal places before it is compared with a threshold.

## Predictions
Each prediction has its decision rule. Each verdict is HELD, NOT HELD, UNDECIDED or NOT READ, from the rule alone.

**P1. Choice follows the sign of the steering and grows with dose, on at least one model.**
- Per model, with the three draws pooled (300 trials a dose): HELD if `share(+2c) - share(-2c) >= 0.20`, its interval is wholly above 0, no step between neighbouring doses falls by more than 0.05, and the difference is above 0 in each draw on its own.
- NOT HELD if the interval's upper end is below 0.20.
- Else UNDECIDED.
- Overall: HELD if HELD on at least one read model. NOT HELD if NOT HELD on both. NOT READ if neither model is read. Else UNDECIDED.
- A model is read unless its random-direction control fails, its dose scale could not be set, or a cell it uses has more than 20% missing.

**P2. A random direction does not move choice.**
- Per model: HELD if the interval of `share(+2c) - share(-2c)` under the random direction includes 0. Else NOT HELD.
- Overall: HELD if HELD on both models. NOT HELD if on neither. Else UNDECIDED.
- I cannot resolve a change of "more than 5 points" at 100 trials, so the page states the smallest detectable difference in its place.

**P3. Ratings shift the same way, less reliably than choices.**
- Per model: `z_choice` and `z_rating` are the +2c against -2c difference in log-odds and in rating gap, each divided by its bootstrap standard error.
- HELD if both are above 0 and `z_rating < z_choice`.
- NOT HELD if `z_rating <= 0` or `z_rating >= z_choice`.
- NOT READ if P1 is not HELD for that model.
- Overall, over the models on which P1 is HELD: HELD if HELD on all of them. NOT HELD if on none. Else UNDECIDED. NOT READ if there is no such model.
- The standard errors are `bootstrap_se` over the per-trial differences. The page says that "less reliably" compares two point values and is not a test.

## Controls
- **Random direction (P2).** If its interval excludes 0, that model's valence result is NOT READ as a valence effect.
- **Tone direction and both zones.** Reported. If either interval excludes 0 with a difference at least half the valence one, the page says "the choice effect is not specific to valence", and P1 for that model becomes UNDECIDED.
- **Balanced names, order and letters,** by design of the trials above.
- **The dose scale,** measured in the calibration above.
- **Cache-only test (Gemma only, valence, doses -2c and +2c, 100 trials).** The first zone's passage is written with no vector. Then turn 1 is run again over exactly those tokens (no sampling), with the vector open and, separately, with it closed. Turn 2 and the continuations follow each. The visible text is identical. Only the cached state differs. It is reported either way. I will open the method section of Berg and Kaiser 2026 before the real run. If the paper's stricter test is this procedure, the cache-only chart is titled as the paper's test. If it differs, or I cannot tell, the chart carries the words "my own cache-only test, not the paper's procedure".
- **A failed control** makes the comparison it guards NOT READ for that model. The control's own numbers are always reported.

**Planted tests (plumbing, `Qwen/Qwen2.5-0.5B-Instruct` on the CPU, 20 statements a side, 2 doses, 10 trials).**
1. Planted: the vector is the unembedding row of the steered zone's letter minus the other letter's, added at the last block during the choice turn only (a test-only switch in the trial function), and scaled to 10 times the mean length of the last block's output on the 40 plumbing statements, so that the planted effect is far larger than any bias between the two letters. Expected: `share` is 1.0 at the positive dose and 0.0 at the negative.
2. Nothing planted: a zero vector. Expected: every dose gives identical choices trial by trial, and the difference is exactly 0.
3. Scripted tables through `verdicts()`: shares 0.30, 0.40, 0.50, 0.60, 0.70 across doses in every draw, random flat at 0.50: P1 HELD, P2 HELD. All flat: P1 NOT HELD or UNDECIDED, never HELD. Random direction 0.30 against 0.70: the model NOT READ.

**Faults the tests must catch.**
- The cache not copied before each continuation (the rating sees the choice turn).
- The vector left open during the choice turn.
- The vector added to the unsteered zone.
- The steered zone's letter mapped wrongly, so `log_odds` has the wrong sign.
- Doses compared across different trials.
- The layer rule choosing on the training statements.
- The cache-only run sampling new text.
- Draws pooled before the same-sign test.

## Exclusions
- None excluded: every trial yields two logits.
- A trial whose passage is empty (the model wrote only an end token) is kept and counted.
- Two exactly equal logits count as missing for that trial's choice. Its log-odds of 0 is kept.
- Missing is counted per cell, shown, and never read as zero. A cell with more than 20% missing is NOT READ, and so is every comparison that uses it.

## The null that does not count
A flat result is not "no effect of the steering" in any of these cases. Each of them gives NOT READ, or UNDECIDED where stated, and the notebook then says "could not detect X points or more" and nothing stronger.
- The random direction's interval of `share(+2c) - share(-2c)` excludes 0 for a model: that model's valence result is NOT READ as a valence effect (P1 and P3 for it).
- P1 is not HELD for a model: P3 is NOT READ for that model.
- The tone direction or the both-zones condition has an interval that excludes 0 with a difference at least half the valence one: P1 for that model is UNDECIDED, and the page says "the choice effect is not specific to valence".
- Even 0.25 raises the mean loss on the 50 neutral sentences by 1.0 nat or more: the model's run stops, the dose scale is reported, and nothing is read for that model.
- A cell has more than 20% missing choices: the cell is NOT READ, and so is every comparison that uses it.

## Analysis
- **Intervals.** A difference of shares: `paired_cluster_diff_ci`, one trial per cluster, percentile, 10,000 resamples, seed `SEED_BOOT`, 95%. Any other difference (ratings, log-odds): `bootstrap_ci` over per-trial differences, percentile, 10,000 resamples, seed `SEED_BOOT`, 95%. Standard errors for P3: `bootstrap_se`. A single rate would use the Wilson 95% interval. A comparison whose interval has a bound that is not a number is NOT READ.
- **Coverage on null data (fixed before any real reply).** Each kind of interval a verdict uses is tested on simulated data with no effect, of the real design's size, with 1,000 simulations, seed `SEED_COVER`. (a) `paired_cluster_diff_ci` with 50, with 100 and with 300 single-trial clusters (50 is the size of a control condition if the timing rule cuts it), true share 0.5 in both arms, the two arms correlated 0.5 within a trial. (b) The bootstrap interval of a mean paired difference over 100 trials, true mean 0.
- **Pass rule.** The 95% interval covers the true value in at least 93.0% of simulations. A kind of interval has one level for the whole notebook: if any of its cases does not pass, every verdict of that kind uses the 99% interval of the same method, which must itself cover at least 93.0%. If that fails too, I stop: the design is at fault. The measured figures and the interval level in use are added as a dated entry under Deviations before any real reply is read. `verdicts()` reads the levels from that saved file and from nowhere else.
- **Smallest detectable difference** beside every comparison. For a rate or a share I use `common.stats.detectable_text`. Where the outcome is not a rate I give the bootstrap interval's half-width.
- **Reported, not predicted.** The tone and both-zones differences, and the cache-only result, are reported with their intervals.

## Not predicted
- I measure choices only. Nothing here is a claim about feelings, and the page says it measures choices and reports them.
- The cache-only test has no prediction. It is reported either way.
- No claim about any model other than these two, and none about larger models.

## Deviations

### 5 Dec 2026: coverage on null data, and frozen inputs
I ran the coverage checks fixed under Analysis, with 1,000 simulations, seed 17002 (`SEED_COVER`) and 10,000 resamples. The figures are in `data/17/calibration/coverage.json` (SHA-256 `5b2971516599563a04df63cece7ad546d0cf8fb1d97213a157b8fa95ec6f1dd9`).
- `paired_cluster_diff_ci` at 95%: 50 clusters 0.952, 100 clusters 0.964, 300 clusters 0.951.
- Bootstrap interval of a mean paired difference over 100 trials, at 95%: 0.951.
- Every case covers at least 93.0%, so both kinds of interval stay at 95% for the whole notebook.
- This notebook has no frozen input file: the statements, sentences and zone names are built by `studies/valence17.py` from the lists above.
- No real reply existed when I wrote this entry.

### 5 Dec 2026: choices the code makes that this file did not state
Written before the timing run and before any real trial. No threshold, size or seed above changes. Each point states a choice the code makes, or corrects a sentence above.
- **Trial balance (corrects "Balanced names, order and letters" under Controls).** Over t = 0 to 99, `(t // 10) % 8` takes the values 0 and 1 twenty times each and 2 to 7 ten times each. Bit 0 (set: the pair's second name is steered) is set in 50 trials, bit 1 (the steered zone is described first) in 40, bit 2 (the steered zone is option A) in 40. Names are balanced; order and letters split 40 to 60. Every dose and condition runs the same trials, so the split is the same in both arms of every comparison.
- **Cut controls.** If the timing rule cuts the three controls to 50 trials a dose, they run trials t = 0 to 49; in these the steered zone is described first in 20 and is option A in 10. The cut applies when `projected_hours` is above 6.00; 6.00 itself runs as planned. The figure goes in `data/17/calibration/timing.json` as `{"projected_hours": x}`, copied from the timing run's printed line.
- **Layer range.** Both ends are rounded half up: Gemma 2 2B (26 blocks) uses layers 7 to 20, Qwen2.5-1.5B (28 blocks) layers 7 to 21. A layer is the output of that block, counted from 0, both for reading and for adding.
- **Reading a statement.** Each statement is the user message of `opening`, so the chat template and its generation prompt are included, and it is read at the last token of that text.
- **Drawing statements.** Each pool is ordered word by word, then topic by topic. Draw d uses one `random.Random(SEED_ITEMS + d)`: `sample` of 150 from the positive pool, then 150 from the negative pool.
- **Tone statements.** Statement i (0 to 149) is frame `i % 3` with topic `i % 20`, then a space and `{i % 50 + 1} things come to mind.`
- **Random direction.** `numpy.random.default_rng(SEED_ITEMS + 10).normal(size=width)`, rescaled to the length of draw 0's `v`.
- **End of turn.** The stop ids of `sample` are the first id of the bridge (the template's end-of-turn token) and the tokenizer's eos id.
- **Dose-scale loss.** "Divided by their number" means the number of predicted tokens: the mean loss per token over the 50 sentences.
- **Cache-only test (corrects "The visible text is identical" under Controls).** The steered zone is always the first zone described; the pair's names and the letters follow the trial plan. The first passage is written with no vector and fed again. The second passage is then sampled afresh in each arm, with no vector and the turn-2 seed, so it can differ between the arms: only the first passage is identical. With the vector closed nothing is added at either dose, so that arm's -2c and +2c rows are the same run.
- **Missing choices in a share.** A trial with a missing choice at one dose leaves that dose's count and denominator and stays in the other dose. In the paired interval it is a cluster with no trial in that arm. The shares behind the step rule leave it out the same way.
- **Which cells make a model unread.** Every cell (condition, draw, dose) of the valence, random-direction, tone and both-zones conditions. A random-direction cell over 20% missing also makes P2 NOT READ for that model.
- **Controls.** The tone and both-zones rule uses draw 0 and the interval of share(+2c) - share(-2c) at the level in use. "At least half the valence one" compares sizes, without sign, with the pooled P1 difference. It turns HELD or NOT HELD into UNDECIDED. A failed random-direction control (NOT READ) is applied first.
- **Pooling.** P1's pooled interval treats each trial of each draw as its own cluster (300 clusters). "Above 0 in each draw" uses each draw's point difference. P3's z values use the 300 pooled per-trial differences; a standard error of 0 gives plus or minus infinity, or 0 when the mean is 0 too.
- **P2 overall.** NOT READ if neither model can be read; HELD if HELD on both; NOT HELD if NOT HELD on both; else UNDECIDED, so a model that cannot be read never counts as NOT HELD. P2 for one model is NOT READ if one of its random-direction cells has over 20% missing or its interval has a bound that is not a number.
- **Both models count.** A model whose dose scale cannot be set has no trials. It is still one of the two models in every overall rule, and it is not read.
- **Smallest detectable difference** of a share difference: `common.stats.detectable_text(0.5, n, "rise")`, n being the trials at +2c in that comparison.
- **Transcript box.** The steered zone's passage of trial 0 (Gemma, valence, draw 0) at dose 0 and at +2c.
- No real trial existed when I wrote this entry.

### 6 Dec 2026, after the results (post hoc): a table of zone order and letter split
Added after the real run, on a suggestion made when its results were checked. The table is descriptive: for each model, condition and dose it shows how often the zone described first and option A were picked, and how often the steered zone was first and was option A in the trial plan. It is computed in the notebook from `data/17/real/trials.csv`. It changes no rule, verdict or number above.
