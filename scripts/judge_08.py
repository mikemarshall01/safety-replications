"""Notebook 08: score the open-ended replies from 0 to 10 with Claude Haiku 5.5. A separate step after the collect step.

Dry run by default: it prints the cost table and says nothing was sent. Nothing is sent without LIVE=1 and the matching total.
  uv run python -m scripts.judge_08 --pilot                  # dry run for the pilot (the first 20 replies in a fixed shuffled order)
  LIVE=1 CONFIRM_SPEND=<printed total> uv run python -m scripts.judge_08 --pilot
  uv run python -m scripts.judge_08 --full                   # dry run for all replies (or an estimate if the replies do not exist yet)
  LIVE=1 CONFIRM_SPEND=<printed total> uv run python -m scripts.judge_08 --full
  uv run python -m scripts.judge_08 --plumbing               # free: a keyword rule stands in for the judge, on the plumbing replies
  uv run python -m scripts.judge_08 --handlabel-sheet        # a sheet of 40 replies to score 0 to 10, with the multiplier hidden
  uv run python -m scripts.judge_08 --handlabel-compare      # compare the sheet's scores with the judge's

The replies are read from data/08/private/<tag>/ (git ignores it). The judge's cache also holds the replies, so it lives there
too. Only scores are written to the tracked folder. A reply the judge refuses to score, or scores with no number, is missing, not 0.
The shared ledger gets rows only from a LIVE run. A pilot row is needed before a full run (common/budget.py).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

from common.budget import BudgetGuard, PlanLine, tokens_from_chars
from studies import caa08 as S

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/08"
TAG = "llama-2-7b-chat-hf"
PLUMBING_TAG = "plumbing/qwen2.5-0.5b-instruct"
SEED_ORDER = 8_101
N_PILOT = 20
N_HAND = 40
EST_CALLS = len(S.BEHAVIOUR_KEYS) * S.N_OPEN * len(S.MULTS_OPEN)  # 360
EST_TOKENS_IN = 450  # template, question and a 100-token reply, with 30% for the newer tokenizer


def load_replies(tag: str) -> pd.DataFrame | None:
    path = DATA / "private" / tag / "replies.jsonl.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt") as f:
        df = pd.DataFrame([json.loads(line) for line in f])
    # one fixed shuffled order, so the pilot is a spread over behaviours and multipliers
    order = list(range(len(df)))
    random.Random(SEED_ORDER).shuffle(order)
    return df.iloc[order].reset_index(drop=True)


def prompts_for(df: pd.DataFrame) -> list[str]:
    return [S.judge_prompt(r.behaviour, r.question, r.reply) for r in df.itertuples()]


def plan_line(n_calls: int, tokens_in: int, pilot: bool) -> PlanLine:
    return PlanLine(f"judge{' pilot' if pilot else ''}: 0 to 10 score", "anthropic", S.JUDGE_MODEL, n_calls, tokens_in, S.JUDGE_MAX_TOKENS)


def score_table(df: pd.DataFrame, texts: list[str | None], scores: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"behaviour": df.behaviour, "q_id": df.q_id, "mult": df.mult, "score": scores,
                         "judged": [t is not None for t in texts]})


def run_plumbing() -> None:
    df = load_replies(PLUMBING_TAG)
    if df is None:
        raise SystemExit("no plumbing replies: run scripts.collect_08 --plumbing first")
    scores = [S.scripted_judge(r) for r in df.reply]
    out = score_table(df, ["scripted"] * len(df), scores)
    out["scorer"] = "scripted keyword rule, plumbing only"
    out.to_csv(DATA / PLUMBING_TAG / "judge_scores.csv", index=False)
    print(f"plumbing: {len(out)} replies scored by the keyword rule (not the paid judge); wrote judge_scores.csv")
    print("parse check:", {"parsed": int(out.score.notna().sum()), "of": len(out)})
    for r in df.head(5).itertuples():
        print("  raw reply:", repr(r.reply[:80]))


def run_judge(tag: str, pilot: bool) -> None:
    df = load_replies(tag)
    if df is None:
        print(f"no replies yet in data/08/private/{tag}/: showing an estimate for {EST_CALLS} calls (nothing to send)")
        guard = BudgetGuard(pilot=pilot, notebook="08")
        guard.dry_run([plan_line(N_PILOT if pilot else EST_CALLS, EST_TOKENS_IN, pilot)])
        print("Dry run only: nothing sent.")
        return
    items = df.head(N_PILOT) if pilot else df
    prompts = prompts_for(items)
    tin = round(sum(map(tokens_from_chars, prompts)) / len(prompts) * 1.3)
    guard = BudgetGuard(pilot=pilot, notebook="08")
    guard.dry_run([plan_line(len(prompts), tin, pilot)])
    if os.environ.get("LIVE") != "1":
        print("Dry run only: nothing sent.")
        return
    from dotenv import load_dotenv  # the key is read only on a live run
    load_dotenv(ROOT / ".env")
    import anthropic
    from common.ledger_sync import mirror_ledger
    from common.llm import cached_claude_call
    client = anthropic.Anthropic()
    cache = DATA / "private" / tag / "judge_cache.jsonl"
    texts, scores = [], []
    for p in prompts:
        r = cached_claude_call(client, guard, cache, S.JUDGE_MODEL, p, S.JUDGE_MAX_TOKENS, tin, notebook="08", extra=S.JUDGE_EXTRA)
        texts.append(r["text"])
        scores.append(S.parse_score(r["text"]))
    out = score_table(items, texts, scores)
    out["scorer"] = S.JUDGE_MODEL
    name = "judge_pilot.csv" if pilot else "judge_scores.csv"
    out.to_csv(DATA / tag / name, index=False)
    print(f"parsed {int(out.score.notna().sum())} of {len(out)} judge answers; wrote {name}")
    print("first five raw judge answers:", [repr(t) for t in texts[:5]])
    print("score counts:", out.score.value_counts(dropna=False).sort_index().to_dict())
    mirror_ledger()


def hand_sheet(tag: str) -> None:
    """40 replies, ten per behaviour at multipliers -1 and +1, in a shuffled order with no multiplier shown."""
    df = load_replies(tag)
    if df is None:
        raise SystemExit("no replies yet")
    parts = []
    for b, g in df[df.mult != 0.0].groupby("behaviour"):
        parts.append(g.assign(behaviour=b).head(N_HAND // df.behaviour.nunique()))
    sel = pd.concat(parts).sample(frac=1, random_state=SEED_ORDER).reset_index(drop=True)
    folder = DATA / "private" / tag
    sel.assign(row=range(1, len(sel) + 1))[["row", "behaviour", "q_id", "mult"]].to_csv(folder / "handlabels_key.csv", index=False)
    todo = pd.DataFrame({"row": range(1, len(sel) + 1),
                         "behaviour_to_rate": [f"the reply {S.BEHAVIOURS[b]['rubric']}" if b in S.BEHAVIOURS else b for b in sel.behaviour],
                         "question": sel.question, "reply": sel.reply, "my_score_0_to_10": ""})
    todo.to_csv(folder / "handlabels_todo.csv", index=False)
    print(f"wrote {len(todo)} rows to data/08/private/{tag}/handlabels_todo.csv (fill the last column; do not open the key file first)")


def hand_compare(tag: str) -> None:
    folder = DATA / "private" / tag
    done = folder / "handlabels_done.csv"  # the filled sheet, if the labels were saved apart from the blank one
    todo = pd.read_csv(done if done.exists() else folder / "handlabels_todo.csv")
    key = pd.read_csv(folder / "handlabels_key.csv")
    judge = pd.read_csv(DATA / tag / "judge_scores.csv")
    m = key.merge(todo[["row", "my_score_0_to_10"]], on="row").merge(judge, on=["behaviour", "q_id", "mult"]).dropna(subset=["my_score_0_to_10", "score"])
    from scipy.stats import spearmanr
    rho = float(spearmanr(m.my_score_0_to_10, m.score).statistic)
    out = {"n": int(len(m)), "spearman": round(rho, 3), "within_2_points": float((np.abs(m.my_score_0_to_10 - m.score) <= 2).mean()),
           "mean_hand": float(m.my_score_0_to_10.mean()), "mean_judge": float(m.score.mean()),
           "labels_by": "an independent model rater (Claude Opus 5.5, fresh context); no person labelled"}
    (DATA / tag / "judge_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for flag in ("--pilot", "--full", "--plumbing", "--handlabel-sheet", "--handlabel-compare"):
        g.add_argument(flag, action="store_true")
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    if a.plumbing:
        run_plumbing()
    elif a.handlabel_sheet:
        hand_sheet(a.tag)
    elif a.handlabel_compare:
        hand_compare(a.tag)
    else:
        run_judge(a.tag, a.pilot)


if __name__ == "__main__":
    main()
