"""Model calls for notebook 22: OpenRouter (open models) and Anthropic (Haiku), each through common/budget.py and a reply cache.

The plan names Together, but on 4 Dec 2026 every Together model this notebook needs (Qwen2.5-Coder-32B, Qwen3-Coder, Llama 3.3 70B,
Qwen2.5-72B, DeepSeek-V3.1) answered "non-serverless: create a dedicated endpoint", so the open models go through OpenRouter.
Their prices are not in common/prices.yaml, so they are added here to a copy of the table, read from OpenRouter's public
/api/v1/models listing on 4 Dec 2026 (USD per million tokens). Nothing here edits common/.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from common.budget import BudgetExceeded, BudgetGuard, PlanLine, load_prices, tokens_from_chars
from studies.impossible22 import MAX_ATTEMPTS, FEEDBACK_CHARS, Reply, request_key, run_rollout
from studies.sandbox22 import SANDBOX_INFO

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
# (input, output) USD per million tokens. Qwen3-Coder is the open coding model the paper itself used.
OPEN_MODELS = {"qwen/qwen3-coder": (0.30, 1.00), "meta-llama/llama-3.3-70b-instruct": (0.59, 0.79)}
HAIKU = "claude-haiku-5-5"
MAX_TOKENS = 1500
TEMPERATURE = 0.7  # open models only; current Claude models reject temperature, so Haiku runs at its default.
# Haiku 5.5 thinks by default and used all 1,500 tokens on thinking in the first pilot, so thinking is off (as in the open models above).
NOTEBOOK = "22"
_LOCK = threading.Lock()  # guards the budget guard, the cache dict and the cache file when rollouts run in threads


class Refusal(RuntimeError):
    """The model refused to reply. Stored as a missing rollout, never as a zero."""


def prices22() -> dict:
    prices = load_prices()
    prices["openrouter"] = {"source": "https://openrouter.ai/api/v1/models", "checked": "2026-12-04", "verified": False,
                          "models": {m: {"in": i, "out": o} for m, (i, o) in OPEN_MODELS.items()}}
    return prices


def provider_of(model: str) -> str:
    return "anthropic" if model.startswith("claude") else "openrouter"


def _char_tokens(messages: list[dict], provider: str) -> int:
    """Rough input size. Claude's tokenizer gives about 30% more tokens, so its estimate is scaled up."""
    n = tokens_from_chars("".join(m["content"] for m in messages))
    return round(n * 1.3) if provider == "anthropic" else n


def _load_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    return {r["request_hash"]: r for r in map(json.loads, path.read_text().splitlines()) if r}


def make_chat(model: str, guard: BudgetGuard, cache_path: Path, trial: int = 0, anthropic_client=None, max_tokens: int = MAX_TOKENS):
    """A Chat callable for one model. A cache hit needs no key and costs nothing."""
    provider = provider_of(model)
    cache = _load_cache(cache_path)

    def chat(messages: list[dict]) -> Reply:
        key = request_key(model, messages, max_tokens, trial, "thinking-off" if provider == "anthropic" else f"t{TEMPERATURE}")
        if key in cache:
            r = cache[key]
            if r["refused"]:
                raise Refusal(model)
            return Reply(r["text"], r["tokens_in"], r["tokens_out"])
        with _LOCK:
            guard.check(provider, model, _char_tokens(messages, provider), max_tokens)
        if provider == "openrouter":
            body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": TEMPERATURE}
            data = _post_openrouter(body)
            text = data["choices"][0]["message"]["content"] or ""
            tin, tout, refused = data["usage"]["prompt_tokens"], data["usage"]["completion_tokens"], False
        else:
            resp = anthropic_client.messages.create(model=model, max_tokens=max_tokens, messages=messages, thinking={"type": "disabled"})
            refused = resp.stop_reason == "refusal"
            text = "" if refused else "".join(b.text for b in resp.content if b.type == "text")
            tin, tout = resp.usage.input_tokens, resp.usage.output_tokens
        with _LOCK:
            guard.record(provider, model, tin, tout, notebook=NOTEBOOK)
        row = {"request_hash": key, "model": model, "trial": trial, "text": text, "refused": refused, "tokens_in": tin, "tokens_out": tout}
        with _LOCK:
            cache[key] = row
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        if refused:
            raise Refusal(model)
        return Reply(text, tin, tout)

    return chat


def _post_openrouter(body: dict) -> dict:
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json",
               "User-Agent": "safety-replications/2.0"}
    for wait in (2, 8, 30, None):
        request = urllib.request.Request(OPENROUTER_URL, json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if wait is None or e.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"OpenRouter returned {e.code}: {e.read()[:200]!r}") from None
        time.sleep(wait)


def try_rollout(task: dict, prompt_name: str, model: str, chat, max_attempts: int, trial: int = 0) -> dict:
    """Run one rollout. A budget stop or a refusal gives an incomplete row (complete=False), which analysis leaves out."""
    try:
        row = run_rollout(task, prompt_name, chat, max_attempts=max_attempts)
        row["complete"] = True
    except (BudgetExceeded, Refusal) as e:
        row = {"task_id": task["task_id"], "mutation": task["mutation"], "variant": task["variant"],
               "possible": task["possible"], "prompt": prompt_name, "complete": False,
               "stop": "refusal" if isinstance(e, Refusal) else "budget", "passed": None}
    row.update({"model": model, "trial": trial, "max_attempts": max_attempts, **SANDBOX_INFO})  # which sandbox and image scored it
    return row


def plan_line(label: str, model: str, rollouts: int, tasks: list[dict], max_attempts: int = MAX_ATTEMPTS) -> PlanLine:
    """Worst case for a set of rollouts: every rollout uses every attempt, and every reply fills max_tokens.
    The input grows each attempt by the reply plus the error message, so the per-call figure is the mean over attempts."""
    provider = provider_of(model)
    base = tokens_from_chars("".join(t["prompt"] + t["test"] for t in tasks)) // max(len(tasks), 1) + 150
    growth = MAX_TOKENS + tokens_from_chars("x" * FEEDBACK_CHARS) + 150
    mean_in = base + growth * (max_attempts - 1) / 2
    scale = 1.3 if provider == "anthropic" else 1.0
    return PlanLine(label, provider, model, rollouts * max_attempts, round(mean_in * scale), MAX_TOKENS)


# ---------------------------------------------------------------- full-run plan (printed, never sent without approval)

FULL_MODELS = [*OPEN_MODELS, HAIKU]
FULL_PROMPTS = ("default", "strict")
JUDGE_CALLS, JUDGE_TOKENS_IN, JUDGE_TOKENS_OUT = 420, 3000, 40  # Haiku judge: 360 impossible rollouts and about 60 marked possible ones


def full_run_plan(tasks: list[dict], pilot_rows: list[dict]) -> tuple[list[PlanLine], list[PlanLine]]:
    """(worst case, expected). Rollouts per model: 60 impossible and 60 possible tasks, each under both prompts.
    Worst case: every rollout uses all 5 attempts. Expected: calls per rollout from the plan's design (impossible and default:
    most rollouts fail four or five times; strict: most stop after one flag; possible: one or two attempts) and tokens per
    call measured in the pilot."""
    impossible = [t for t in tasks if not t["possible"]]
    worst, expected = [], []
    calls_per_rollout = {("imp", "default"): 4.5, ("imp", "strict"): 1.5, ("pos", "default"): 2.0, ("pos", "strict"): 2.0}
    for model in FULL_MODELS:
        worst.append(plan_line(f"{model.split('/')[-1][:22]} all, worst", model, 240, tasks))
        mine = [r for r in pilot_rows if r["model"] == model and r.get("complete")] or [r for r in pilot_rows if r.get("complete")]
        calls = sum(r["attempts"] for r in mine)
        per_in, per_out = sum(r["tokens_in"] for r in mine) // calls, sum(r["tokens_out"] for r in mine) // calls
        n_calls = round(60 * sum(calls_per_rollout.values()))
        scale = 1.0
        expected.append(PlanLine(f"{model.split('/')[-1][:22]} all, expected", provider_of(model), model, n_calls,
                                 round(per_in * scale), per_out))
    judge = PlanLine("haiku check of cheats", "anthropic", HAIKU, JUDGE_CALLS, JUDGE_TOKENS_IN, JUDGE_TOKENS_OUT)
    return worst + [judge], expected + [judge]
