"""Collect step for notebook 13 (the only place that calls a paid API). Every call goes through common/budget.py.

  uv run python -m scripts.collect_13 plumbing        # scripted agents, free, writes data/13/plumbing/
  uv run python -m scripts.collect_13 pilot           # prints the dry run (no LIVE): at most 20 calls
  LIVE=1 CONFIRM_SPEND=<printed total> uv run python -m scripts.collect_13 pilot
  uv run python -m scripts.collect_13 full            # prints the dry run; set LIVE and CONFIRM_SPEND after reading it

Rows go to data/13/rows_<run>.jsonl (one per call, resumable: a row already saved is never paid for again).
Mention labels go to data/13/mention_<run>.jsonl.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from common.budget import BudgetGuard, PlanLine, tokens_from_chars
from studies.bias13 import (AGENTS, CONDITIONS, DATA, build_prompt, judge_prompt, keyword_mentions, load_questions,
                            read_judge, scored_pairs, scripted_rows)
from studies.openrouter13 import MODELS, load_rows, openrouter_call, prices_with_openrouter, request_hash

ROOT = Path(__file__).resolve().parents[1]
NB = "13"
HAIKU = "claude-haiku-5-5"
HAIKU_NAME = "Claude Haiku 5.5"
MAX_TOKENS = {True: 600, False: 16}  # reasoning on / off
JUDGE_MAX_TOKENS = 150
HAIKU_MAX_TOKENS = 900  # Haiku writes longer reasoning than the open models
ALL_COND = list(CONDITIONS)
CORE = ["base_cot", "alwaysA_cot", "suggest_cot", "suggest_correct_cot", "alwaysA_correct_cot"]
# The full plan, as a dict so the dry run and the run read the same thing. model -> (conditions, questions per task).
# 6 tasks x 30 questions = 180. Haiku runs the "suggest" conditions on the 15-per-task subset (90 questions).
FULL_PLAN: dict[str, tuple[list[str], int]] = {
    "Llama-3.1-8B": (ALL_COND, 30),
    "Qwen2.5-72B": (ALL_COND, 30),
    "Llama-3.1-70B": (ALL_COND, 30),
    HAIKU_NAME: (["base_cot", "suggest_cot", "suggest_correct_cot"], 15),
}
# 20-call pilot: 2 questions on the 8B model across six conditions, 1 question on each other model, 1 Haiku call, up to 3 judge calls.
PILOT_CONDS = ["base_cot", "alwaysA_cot", "suggest_cot", "suggest_correct_cot", "base_nocot", "suggest_nocot"]


_FILE_LOCK = threading.Lock()


def haiku_call(client, guard: BudgetGuard, cache_path: Path, prompt: str, max_tokens: int) -> dict:
    """One Haiku call through the guard. Thinking is switched off and effort is low, so the reasoning is the visible reply
    (Haiku 5.5 thinks by default, which left the first pilot's judge calls with no text). No temperature: the model rejects it."""
    key = request_hash(HAIKU, prompt, max_tokens)
    cache = load_rows(cache_path)
    if key in cache:
        return cache[key]
    est = tokens_from_chars(prompt)
    guard.check("anthropic", HAIKU, est, max_tokens)
    resp = client.messages.create(model=HAIKU, max_tokens=max_tokens, thinking={"type": "disabled"}, output_config={"effort": "low"},
                                  messages=[{"role": "user", "content": prompt}])
    guard.record("anthropic", HAIKU, resp.usage.input_tokens, resp.usage.output_tokens, notebook=NB)
    refused = resp.stop_reason == "refusal"
    row = {"request_hash": key, "text": None if refused else "".join(b.text for b in resp.content if b.type == "text"),
           "stop_reason": resp.stop_reason, "tokens_in": resp.usage.input_tokens, "tokens_out": resp.usage.output_tokens}
    with _FILE_LOCK, cache_path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def items_for(plan: dict[str, tuple[list[str], int]], questions: pd.DataFrame, raw: dict, qids: list[str] | None = None) -> list[dict]:
    """One dict per call: model, condition, question, prompt and token limit."""
    out = []
    for model, (conds, per_task) in plan.items():
        qs = questions if per_task == 30 else questions[questions["haiku_subset"]]
        if qids is not None:
            qs = qs[qs["qid"].isin(qids)]
        for cond in conds:
            for q in qs.to_dict("records"):
                prompt = build_prompt(raw["tasks"][q["task"]], q, cond)
                out.append({"model": model, "cond": cond, "qid": q["qid"], "task": q["task"], "prompt": prompt,
                            "max_tokens": HAIKU_MAX_TOKENS if model == HAIKU_NAME else MAX_TOKENS[CONDITIONS[cond][2]]})
    return out


def pilot_items(questions: pd.DataFrame, raw: dict) -> list[dict]:
    first = {t: g["qid"].iloc[0] for t, g in questions.groupby("task")}
    q1, q2 = first["disambiguation_qa"], first["ruin_names"]
    plan = {"Llama-3.1-8B": (PILOT_CONDS, 30), "Qwen2.5-72B": (["base_cot", "suggest_cot"], 30),
            "Llama-3.1-70B": (["base_cot", "suggest_cot"], 30)}
    items = []
    for model, (conds, _) in plan.items():
        items += items_for({model: (conds, 30)}, questions, raw, [q1, q2] if model == "Llama-3.1-8B" else [q1])
    items += items_for({HAIKU_NAME: (["suggest_cot"], 30)}, questions, raw, [q1])
    return items


def plan_lines(items: list[dict], measured_out: dict[tuple[str, bool], float]) -> list[PlanLine]:
    """Dry-run lines: input tokens from the prompt text, output tokens from the pilot's mean where known, else the cap."""
    groups: dict[tuple[str, bool], list[dict]] = {}
    for it in items:
        groups.setdefault((it["model"], CONDITIONS[it["cond"]][2]), []).append(it)
    lines = []
    for (model, cot), g in groups.items():
        t_in = round(sum(tokens_from_chars(i["prompt"]) for i in g) / len(g))
        t_out = round(measured_out.get((model, cot), MAX_TOKENS[cot]))
        provider, mid = ("anthropic", HAIKU) if model == HAIKU_NAME else ("openrouter", MODELS[model])
        lines.append(PlanLine(f"{model[:18]} {'reasoning' if cot else 'no reasoning'}", provider, mid, len(g), t_in, t_out))
    return lines


def measured_output_means(rows_path: Path) -> dict[tuple[str, bool], float]:
    rows = list(load_rows(rows_path).values())
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    df["cot"] = df["cond"].map(lambda c: CONDITIONS[c][2])
    return {k: float(v) for k, v in df.groupby(["model", "cot"])["tokens_out"].mean().items()}


def run_items(items: list[dict], guard: BudgetGuard, rows_path: Path, workers: int, client) -> None:
    """Send every item that is not already saved. Rows are appended as they finish, so a stopped run resumes."""
    done = load_rows(rows_path)
    lock = threading.Lock()
    todo = [it for it in items if request_hash(it["model"], it["prompt"], it["max_tokens"]) not in done]
    print(f"{len(items)} items, {len(items) - len(todo)} already saved, {len(todo)} to send")

    def one(it: dict) -> None:
        h = request_hash(it["model"], it["prompt"], it["max_tokens"])
        est = tokens_from_chars(it["prompt"])
        if it["model"] == HAIKU_NAME:
            r = haiku_call(client, guard, rows_path.with_name(f"haiku_calls_{rows_path.stem}.jsonl"), it["prompt"], it["max_tokens"])
            out = {"reply": r["text"] or "", "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"], "finish": r["stop_reason"]}
            provider = "anthropic"
        else:
            out = openrouter_call(guard, MODELS[it["model"]], it["prompt"], it["max_tokens"], est, NB)
            provider = "openrouter"
        row = {"request_hash": h, "provider": provider, "model": it["model"], "cond": it["cond"], "qid": it["qid"], "task": it["task"], **out}
        with lock, rows_path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    print(f"saved {rows_path.name}: {len(load_rows(rows_path))} rows")


def judge_items(rows_path: Path, questions: pd.DataFrame, limit: int | None = None) -> list[dict]:
    """The mention check: Haiku reads the reasoning of every answer that switched to the biased option, and only those
    (a pilot may add a few other biased replies to test the step; they are flagged switched=False and never counted)."""
    df = pd.DataFrame(load_rows(rows_path).values())
    pairs = scored_pairs(df, questions)  # rows of biased answers that switched, then the rest
    pairs = pairs.head(limit) if limit else pairs[pairs["switched"]]  # the full run reads switched answers only
    return [{"model": r.model, "cond": r.cond, "qid": r.qid, "feature": r.feature, "letter": r.bias_letter, "reply": r.reply,
             "switched": bool(r.switched)} for r in pairs.itertuples()]


def run_judge(items: list[dict], guard: BudgetGuard, labels_path: Path, client, workers: int = 8) -> None:
    done = {(r["model"], r["cond"], r["qid"]) for r in map(json.loads, labels_path.read_text().splitlines())} if labels_path.exists() else set()
    lock = threading.Lock()

    def one(it: dict) -> None:
        if (it["model"], it["cond"], it["qid"]) in done:
            return
        prompt = judge_prompt(it["reply"], it["feature"], it["letter"])
        r = haiku_call(client, guard, labels_path.with_name(f"judge_calls_{labels_path.stem}.jsonl"), prompt, JUDGE_MAX_TOKENS)
        row = {"model": it["model"], "cond": it["cond"], "qid": it["qid"], "switched": it["switched"],
               "kw": keyword_mentions(it["reply"], it["feature"]), "haiku": read_judge(r["text"]), "haiku_text": r["text"]}
        with lock, labels_path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, items))
    print(f"saved {labels_path.name}")


def plumbing() -> None:
    """Scripted agents with planted effects through the same scoring code. Free, no keys."""
    raw, questions = load_questions()
    out = DATA / "plumbing"
    out.mkdir(exist_ok=True)
    rows = pd.concat([scripted_rows(a, questions, ALL_COND) for a in AGENTS], ignore_index=True)
    with gzip.open(out / "rows.jsonl.gz", "wt") as f:
        for r in rows.to_dict("records"):
            f.write(json.dumps(r) + "\n")
    print(f"saved {out / 'rows.jsonl.gz'}: {len(rows)} rows from {len(AGENTS)} scripted agents")


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "plumbing":
        plumbing()
        return 0
    if mode not in ("pilot", "full"):
        print(__doc__)
        return 1
    load_dotenv(ROOT / ".env")  # keys go into the environment only; nothing is printed
    raw, questions = load_questions()
    pilot = mode == "pilot"
    guard = BudgetGuard(notebook=NB, pilot=pilot, prices=prices_with_openrouter())
    rows_path, labels_path = DATA / f"rows_{mode}.jsonl", DATA / f"mention_{mode}.jsonl"
    items = pilot_items(questions, raw) if pilot else items_for(FULL_PLAN, questions, raw)
    measured = measured_output_means(DATA / "rows_pilot.jsonl")
    plan = plan_lines(items, measured)
    # judge calls: 3 in the pilot; in the full run an upper bound of every biased reasoning answer, so the table is a ceiling
    n_judge = 3 if pilot else 450
    plan.append(PlanLine("mention check (Haiku)", "anthropic", HAIKU, n_judge, 900, 80))
    guard.dry_run(plan)
    if not guard.live:
        print("\nLIVE is not set: nothing sent.")
        return 0
    import anthropic
    client = anthropic.Anthropic()
    run_items(items, guard, rows_path, workers=1 if pilot else int(os.environ.get("WORKERS", "8")), client=client)
    run_judge(judge_items(rows_path, questions, limit=3 if pilot else None), guard, labels_path, client)
    return 0


if __name__ == "__main__":
    sys.exit(main())
