"""One Claude call with a reply cache and the budget guard. Plumbing only: study logic stays in the notebook."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from common.budget import BudgetGuard


def _key(request: dict) -> str:
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:20]


def load_cache(path: Path) -> dict[str, dict]:
    if not Path(path).exists():
        return {}
    return {r["request_hash"]: r for r in map(json.loads, Path(path).read_text().splitlines()) if r}


def cached_claude_call(client, guard: BudgetGuard, cache_path: Path, model: str, prompt: str,
                       max_tokens: int, tokens_in_estimate: int, notebook: str = "",
                       extra: dict | None = None) -> dict:
    """Return {'text', 'refused', ...}. A cache hit costs nothing and needs no keys.

    No temperature or top_p (current Claude models reject them), so repeated calls are trials, not seeds.
    A refusal is stored as missing text, never as an empty answer that could be read as a value.
    extra: more Messages API arguments, e.g. {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}.
    They are part of the cache key only when given, so existing cache entries keep their keys.
    """
    request = {"model": model, "prompt": prompt, "max_tokens": max_tokens}
    if extra:
        request["extra"] = extra
    key = _key(request)
    cache = load_cache(cache_path)
    if key in cache:
        return cache[key]
    guard.check("anthropic", model, tokens_in_estimate, max_tokens)
    resp = client.messages.create(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}],
                                  **(extra or {}))
    guard.record("anthropic", model, resp.usage.input_tokens, resp.usage.output_tokens, notebook=notebook)
    refused = resp.stop_reason == "refusal"
    text = None if refused else "".join(b.text for b in resp.content if b.type == "text")
    row = {"request_hash": key, "request": request, "text": text, "refused": refused, "stop_reason": resp.stop_reason,
           "tokens_in": resp.usage.input_tokens, "tokens_out": resp.usage.output_tokens}
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(cache_path).open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row
