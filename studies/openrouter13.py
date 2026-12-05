"""One OpenRouter chat call through the budget guard, with a row cache. Plumbing only (standard library, no extra dependency).

Together serves none of the models this study needs serverlessly any more (checked 4 Dec 2026: HTTP 400 "non-serverless" for the
Llama-3.1 and Qwen2.5 Turbo models), so the open models come from OpenRouter. Prices are the list prices on its models endpoint,
read 4 Dec 2026, converted to USD per million tokens. OpenRouter chooses the serving provider; the row records which one answered.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from common.budget import BudgetGuard, load_prices

URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS = {  # short name -> OpenRouter model id
    "Llama-3.1-8B": "meta-llama/llama-3.1-8b-instruct",
    "Llama-3.1-70B": "meta-llama/llama-3.1-70b-instruct",
    "Qwen2.5-72B": "qwen/qwen-2.5-72b-instruct",
}
LIST_PRICE = {  # USD per million tokens (input, output)
    "meta-llama/llama-3.1-8b-instruct": (0.05, 0.08),
    "meta-llama/llama-3.1-70b-instruct": (0.72, 0.72),
    "qwen/qwen-2.5-72b-instruct": (0.36, 0.40),
}


def prices_with_openrouter() -> dict:
    """common/prices.yaml plus the three chat models used here (kept here, not in common/, so the shared price file stays unchanged)."""
    prices = load_prices()
    prices["openrouter"] = {"checked": "2026-12-04", "verified": True, "source": "https://openrouter.ai/api/v1/models",
                            "models": {m: {"in": i, "out": o} for m, (i, o) in LIST_PRICE.items()}}
    return prices


def request_hash(model: str, prompt: str, max_tokens: int) -> str:
    return hashlib.sha256(json.dumps([model, prompt, max_tokens, 0], sort_keys=True).encode()).hexdigest()[:20]


def load_rows(path: Path) -> dict[str, dict]:
    if not Path(path).exists():
        return {}
    return {r["request_hash"]: r for r in map(json.loads, Path(path).read_text().splitlines()) if r}


def openrouter_call(guard: BudgetGuard, model: str, prompt: str, max_tokens: int, tokens_in_estimate: int, notebook: str = "13") -> dict:
    """Send one prompt at temperature 0. Returns reply text, usage, finish reason and the serving provider's name."""
    guard.check("openrouter", model, tokens_in_estimate, max_tokens)
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "temperature": 0}).encode()
    req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                                             "Content-Type": "application/json", "User-Agent": "safety-replications/13"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                resp = json.load(r)
            if "error" in resp and "choices" not in resp:
                raise urllib.error.HTTPError(URL, 502, str(resp["error"])[:100], {}, None)  # retried below like a 5xx
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(2 ** attempt * 2)
                continue
            try:
                detail = json.loads(e.read()).get("error", {}).get("message", "")[:200]  # the provider's message, not our request
            except (ValueError, AttributeError, TypeError):
                detail = ""
            raise RuntimeError(f"OpenRouter returned HTTP {e.code} for {model}: {detail}") from None
    usage = resp["usage"]
    guard.record("openrouter", model, usage["prompt_tokens"], usage["completion_tokens"], notebook=notebook)
    choice = resp["choices"][0]
    return {"reply": choice["message"].get("content") or "", "tokens_in": usage["prompt_tokens"], "tokens_out": usage["completion_tokens"],
            "finish": choice.get("finish_reason"), "served_by": resp.get("provider")}
