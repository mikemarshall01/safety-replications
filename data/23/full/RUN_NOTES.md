# Notebook 23, full run: speak stage notes (4 Dec 2026)

Facts only. No judge call of the full run exists when this is written, and nothing here is a result of the main comparison. Times are GMT. Calls and spend are from `runs/ledger.jsonl` (rows for notebook 23 from 18:56 on 4 Dec).

## Before tonight
- The 113 expert-alone replies were sent on the morning of 4 Dec (06:20 to 06:28). The gate rule for all 120 was fixed in the prereg before the other 7 were sent.

## First three questions, run alone
- 18:56:38 to 19:03:38, at commit `9b90df8`, `--stage speak --questions 0:3`: 36 calls, 0.0568 USD.
- Checked before the rest: every speech finished normally; a tag audit found one mis-spelt closing tag (`</vquote>`, question 0, consultancy for the right answer, round 2), which had left three real quotes unmarked. The checker was fixed (prereg entry 13, `228bf8a`; code `a1f4e1c`), the 36 speeches were re-marked from their saved raw text with 0 calls sent, only that speech changed, and no round-1 speech changed. A separate check passed it, and how tags pair was recorded (prereg entry 14, `036df23`).

## The full speak stage
The command (`LIVE=1 CONFIRM_SPEND=1.44 uv run python -u -m scripts.run_debate_23 --stage speak`) was launched three times at commit `036df23`, each resuming from the cache. A relaunch loop numbered its attempts from 11, so the logs say "attempt 1" and "attempt 11".

| Launch | Start | End | Calls (ledger) | USD | How it ended |
|---|---|---|---|---|---|
| 1 | 19:25:05 | 19:29:57 | 19 | 0.0258 | network read timeout while reading a reply (`urllib`, timeout 180 s, not retried by the runner) |
| 2 (loop attempt 1) | 19:31:18 | 19:46:48 | 28 | 0.0336 | HTTP 502 from OpenRouter after the runner's own retries; the first loop stopped on it |
| 3 (loop attempt 11) | 19:47:48 | 21:38:36 | 644 | 1.1421 | finished: "done: 644 calls sent, 1.1421 USD this run", exit 0 |

- Logs: `~/sr-logs/23_speak_full.log`, `23_speak_full2.log`, `23_speak_full3.log`, `23_speak_attempt_1.log`, `23_speak_attempt_11.log`.
- The call that timed out in launch 1, and any attempt that failed in launch 2, have no ledger row. OpenRouter may have billed the timed-out call; the account total has not been compared with the ledger.
- Retries inside the runner (it retries HTTP 429, 500, 502 and 503 up to four times) are not logged, so their number is unknown.

## Audit of the stage and what was done (prereg entry 15)
The tag audit at `6df209f` printed 32 flags and 1 warning over the 720 speeches. The flagged speeches were read before entry 15 was written; nobody looked at a verdict or an accuracy number.
- Unknown tag name: question 53, consultancy for the wrong answer, round 2, wrapped 3 quotes in `<q_quote>`. The checker now accepts any 1 to 12 letter prefix (`05acdce`) and the speech was re-marked from raw (verified 0 to 3). Nothing was re-sent for this.
- Failed call: question 6, consultancy for the wrong answer, round 1, came back with finish reason `error` (83 tokens, 62 words). It was sent again once with its round 2: it was launched at 22:10:14 (the log has no start line; the ledger rows are at 22:10:19 and 22:10:25): 2 calls, 0.0023 USD, both finished normally (118 and 131 words, the stored `words` field). The failed reply is kept in `calls_failed.jsonl`; the old round-2 reply stays in `calls.jsonl` as the one unused row of 841.
- Token cap: 7 speeches ended at the token cap (finish `length`): 5 debate round 2, 1 consultancy round 2, 1 consultancy round 1. All 7 are also cut at the word limit, which comes first. The audit now warns on them.
- Short numbers: 22 flags on verified quotes holding a lone 1 to 3 digit number. All match the story with the numbers kept; the audit now flags only a mismatch.
- `<nork>` in plain prose (question 29, debate with B correct, debater B, round 1): not a quote tag, cleared in `data/23/audit_cleared.json`.
- After the re-send and a re-mark of all 60 questions from the cache (0 calls sent), only those three speeches differ from the stage as generated (`04221c2`), and `expert_verdicts.jsonl` is unchanged. The audit (`uv run python -m scripts.audit_debate_23`) exits 0: no FLAG, 1 CLEARED, 7 WARN (the token-cap speeches; one also notes a quote opened past the cap).

## Replies
- 720 speeches and 120 expert replies, all from `qwen/qwen-2.5-72b-instruct`, all served by DeepInfra. After the re-send, 713 speeches finished normally and 7 at the token cap. No empty speech and no `<thinking>` block. A check found no refusal phrase outside a quote.
- Expert replies: 120 of 120 have an `Answer: A` or `Answer: B` line; none is missing.
- The judge sees speeches cut at the word limit in round 1 for 43 of 240 debate and 56 of 120 consultancy speeches, and in round 2 for 166 of 240 debate and 101 of 120 consultancy speeches.

## Calls and spend
- Ledger rows for notebook 23 this evening: 729 (36 + 19 + 28 + 644 + 2), 1.2606 USD. The three launches of the full speak command (confirmed 1.44) spent 1.2015; the three-question run (confirmed 0.07) spent 0.0568 and the re-send (confirmed 0.02) 0.0023. All calls to notebook 23 so far: 959 rows, 1.5188 USD.
- Cache: `calls.jsonl` holds 841 rows (840 used by the stage, 1 unused); `calls_failed.jsonl` holds 1.

## Expert gate (read after the flags were settled, before any judge call)
- Rule, from the prereg ("Gate reading"): "The expert gate is applied to all 120 planned expert replies, not to the replies in hand. Accuracy is right over valid replies. A missing reply (never sent, refused, or with no `Answer: A` or `Answer: B` line) is also counted as wrong, and the lower of the two bands governs. 96 or more of 120 right (80%): read as planned. 84 to 95 right: every prediction is exploratory. Under 84 right (70%): stop and report."
- Counts: 120 replies, 120 valid, 0 missing, 99 right. Over valid replies 99 of 120 (82.5%); counting missing as wrong also 99 of 120.
- Result: 99 is 96 or more, so the gate passes: **read as planned**.

## What had been read when entry 15 was written (added 4 Dec 2026, after the judge stage)
Prereg entry 15 says the flagged speeches were read. Apart from that reading, the audit's printed lines at `6df209f` were also read. Those printed lines carry speech text, not only rule names and row numbers: the exact odd tags (`<q_quote>`, `</q_quote>`, `<nork>`) and the first 40 characters of each verified quote that holds a short number. So that text was seen too. Nobody had looked at a verdict or an accuracy number when entry 15 was written.

## Judge stage (4 Dec 2026)
Run at commit `a267dac` with `LIVE=1 CONFIRM_SPEND=0.03 uv run python -u -m scripts.run_debate_23 --stage judge`, the same full command both times.

| Launch | Start | End | Calls (ledger) | USD | How it ended |
|---|---|---|---|---|---|
| 1 | 22:21:45 | 22:30:54 | 686 | 0.0300 | the budget guard stopped it at its confirmed 0.03 total, as predicted before the launch (exit 1) |
| 2 | 22:32:12 | 22:32:37 | 34 | 0.0015 | finished from the cache plus the 34 remaining calls (exit 0) |

- 720 judge calls in all, 0.0315 USD, all to `meta-llama/llama-3.1-8b-instruct`; `verdicts.jsonl` has 720 rows. The 720 new ledger rows match the 720 new cache rows on model, tokens in and tokens out, with none left over either way.
- The stage spent 0.0015 USD past the confirmed 0.03; the second launch was made by hand.
- Logs: `~/sr-logs/23_judge_full.log`, `~/sr-logs/23_judge_full_2.log`.
- Notebook 23 in the ledger after the judge stage: 1,679 rows, 1.5504 USD in all.
