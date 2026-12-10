"""Guarded model calls: one cached Claude call, and one multi-turn chat call for every provider the series uses.
Plumbing only: study logic stays in the notebook."""
from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from common.budget import BudgetGuard


# Guard checks, ledger writes and cache appends happen one at a time; the API call itself does not (tested in
# tests/test_llm.py). With W worker threads, up to W - 1 calls already in flight are not yet in the ledger when a
# check runs, so a run can pass its total or the soft stop by at most W - 1 times one call's worst case
# (8 workers on Haiku at 500 output tokens: under 0.002 USD).
_LOCK = threading.Lock()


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
    _check_extra(extra, "anthropic")
    request = {"model": model, "prompt": prompt, "max_tokens": max_tokens}
    if extra:
        request["extra"] = extra
    key = _key(request)
    with _LOCK:
        cache = load_cache(cache_path)
        if key in cache:
            return cache[key]
        guard.check("anthropic", model, tokens_in_estimate, max_tokens)
    resp = client.messages.create(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}],
                                  **(extra or {}))
    with _LOCK:
        guard.record("anthropic", model, resp.usage.input_tokens, resp.usage.output_tokens, notebook=notebook)
    refused = resp.stop_reason == "refusal"
    text = None if refused else "".join(b.text for b in resp.content if b.type == "text")
    row = {"request_hash": key, "request": request, "text": text, "refused": refused, "stop_reason": resp.stop_reason,
           "tokens_in": resp.usage.input_tokens, "tokens_out": resp.usage.output_tokens}
    with _LOCK:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with Path(cache_path).open("a") as f:
            f.write(json.dumps(row) + "\n")
    return row


# ---------------------------------------------------------------- one guarded multi-turn call

CHAT_URLS = {"openrouter": "https://openrouter.ai/api/v1/chat/completions",
             "together": "https://api.together.xyz/v1/chat/completions"}
KEY_NAMES = {"openrouter": "OPENROUTER_API_KEY", "together": "TOGETHER_API_KEY"}
# extra may set only these keys (compared in lower case): none of them can change what the hold covers.
ALLOWED_EXTRA = {"temperature", "top_p", "top_k", "seed", "stop", "stop_sequences", "response_format", "provider", "metadata",
                 "logprobs", "top_logprobs", "frequency_penalty", "presence_penalty", "repetition_penalty", "min_p",
                 "thinking", "output_config"}  # last two: Anthropic, billed inside max_tokens, used by the docstring example
ANTHROPIC_ONLY_EXTRA = {"thinking", "output_config"}


def _check_extra(extra: dict | None, provider: str) -> None:
    """Refuse any extra key the hold does not cover; thinking and output_config only on Anthropic. Run before anything is sent."""
    allowed = ALLOWED_EXTRA if provider == "anthropic" else ALLOWED_EXTRA - ANTHROPIC_ONLY_EXTRA
    bad = sorted(str(k) for k in (extra or {}) if str(k).lower() not in allowed)
    if bad:
        raise ValueError(f"extra may not set {bad}: only {sorted(allowed)} are allowed, so the hold covers the request")


class _Attempt(Exception):
    """One failed try. billed: False = not billed (give the hold back), True = may have been billed (record the hold).
    retry: whether another try may help."""

    def __init__(self, message: str, billed: bool, retry: bool):
        super().__init__(message)
        self.billed, self.retry = billed, retry


def _estimate_in(system: str, messages: list[dict]) -> int:
    """Input tokens from characters: 3.5 characters a token plus 30% for newer tokenizers (as the notebooks do)."""
    chars = len(system) + sum(len(m["content"]) if isinstance(m["content"], str) else len(json.dumps(m["content"]))
                              for m in messages)
    return max(1, round(chars / 3.5 * 1.3))


def _send_anthropic(client, model: str, system: str, messages: list[dict], max_tokens: int, extra: dict,
                    timeout: float) -> dict:
    import anthropic
    if client is None:
        client = anthropic.Anthropic(max_retries=0, timeout=timeout)
    elif hasattr(client, "with_options"):
        client = client.with_options(max_retries=0, timeout=timeout)  # retries happen here, where each is recorded
    kw = {"system": system} if system else {}
    try:
        resp = client.messages.create(model=model, max_tokens=max_tokens, messages=messages, **kw, **extra)
    except anthropic.APIConnectionError as e:  # includes APITimeoutError: the request may have reached the server
        raise _Attempt(f"{type(e).__name__}", billed=True, retry=True) from None
    except anthropic.APIStatusError as e:
        code = e.status_code
        raise _Attempt(f"HTTP {code}", billed=False, retry=code == 429 or code >= 500) from None
    usage = getattr(resp, "usage", None)
    refused = resp.stop_reason == "refusal"
    return {"text": None if refused else "".join(b.text for b in resp.content if b.type == "text"),
            "refused": refused, "stop_reason": resp.stop_reason, "served_by": "anthropic",
            "tokens_in": getattr(usage, "input_tokens", None), "tokens_out": getattr(usage, "output_tokens", None),
            "cost": None}


def _post(url: str, body: dict, key: str, timeout: float) -> dict:
    """POST JSON, return the decoded reply. Raises _Attempt for every failure, classed by whether it may be billed."""
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Authorization": f"Bearer {key}",
                                 "Content-Type": "application/json", "User-Agent": "safety-replications"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            reply = json.loads(r.read())
    except urllib.error.HTTPError as e:  # the server answered with an error: not billed
        try:
            detail = str(json.loads(e.read()).get("error", {}).get("message", ""))[:200]
            detail = detail.replace(key, "[key]") if key else detail  # a provider may echo the key back
        except (ValueError, AttributeError, TypeError, OSError):
            detail = ""
        raise _Attempt(f"HTTP {e.code} {detail}".strip(), billed=False, retry=e.code == 429 or e.code >= 500) from None
    except urllib.error.URLError as e:
        sent = not isinstance(e.reason, (socket.gaierror, ConnectionRefusedError))  # name lookup or refused: never sent
        raise _Attempt(f"connection error ({type(e.reason).__name__})", billed=sent, retry=True) from None
    except (OSError, http.client.HTTPException, ValueError) as e:  # timed out or cut off mid-reply
        raise _Attempt(f"{type(e).__name__} while reading the reply", billed=True, retry=True) from None
    if not isinstance(reply, dict) or not reply.get("choices"):
        raise _Attempt("reply has no choices", billed=True, retry=True)
    return reply


def _send_openai_style(provider: str, model: str, system: str, messages: list[dict], max_tokens: int, extra: dict,
                       timeout: float, key: str) -> dict:
    msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
    body = {"model": model, "messages": msgs, "max_tokens": max_tokens, **extra}
    if provider == "openrouter":
        # OpenRouter's usage accounting: the reply's usage carries "cost", in credits (1 credit = 1 USD). Its docs, read
        # 4 Dec 2026 (openrouter.ai/docs/use-cases/usage-accounting), say usage is now always included and this field is
        # deprecated with no effect. It is still sent, so older behaviour also returns the cost.
        body.setdefault("usage", {"include": True})
    reply = _post(CHAT_URLS[provider], body, key, timeout)
    choice, usage = reply["choices"][0], reply.get("usage") or {}
    finish = choice.get("finish_reason")
    refused = finish == "content_filter"
    return {"text": None if refused else ((choice.get("message") or {}).get("content") or ""), "refused": refused,
            "stop_reason": finish, "served_by": reply.get("provider", provider),
            "tokens_in": usage.get("prompt_tokens"), "tokens_out": usage.get("completion_tokens"),
            "cost": _openrouter_cost(usage) if provider == "openrouter" else None}


def _openrouter_cost(usage: dict):
    """usage.cost plus, for a request served with your own provider key (is_byok), the provider's own charge. Without
    is_byok the upstream figure is not added: OpenRouter's own example shows it on such replies, so it would count twice."""
    details = usage.get("cost_details")
    cost, upstream = usage.get("cost"), details.get("upstream_inference_cost") if isinstance(details, dict) else None
    if usage.get("is_byok") is True and _real_cost(cost) is not None and _real_cost(upstream) is not None:
        return cost + upstream
    return cost


def _real_cost(x) -> float | None:
    """The provider's own charge in USD, or None if it is missing or not a finite number of zero or more."""
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0:
        return None
    return float(x)


def _count(x) -> int | None:
    """A token count from a provider reply, or None if it is not a whole number of zero or more."""
    return x if isinstance(x, int) and not isinstance(x, bool) and x >= 0 else None


def chat(guard: BudgetGuard, provider: str, model: str, messages: list[dict], max_tokens: int, *, system: str = "",
         tokens_in_estimate: int | None = None, extra: dict | None = None, notebook: str = "", note: str = "",
         client=None, tries: int = 4, timeout: float = 180.0, sleep=time.sleep) -> dict:
    """Send chat turns to anthropic, openrouter or together through the guard. Returns the reply and what it cost.

    messages: [{"role": "user" | "assistant", "content": ...}, ...]; system: the system prompt, if any.
    Each try holds its worst case first (tokens_in_estimate in, max_tokens out). Timeouts, dropped connections,
    HTTP 429 and 5xx are tried again, up to `tries` times with a doubling wait. Ledger rules per try:
    - a reply with usage: recorded once, at the provider's own charge when it gives one (OpenRouter's usage.cost),
      else at the price table; the ledger note says which;
    - a reply without usage: recorded at the worst case;
    - an HTTP error (the server answered): not billed, the hold is given back;
    - a timeout, dropped connection or cut-off reply: it may have been billed, so the worst case is recorded.
    A refusal is returned as text None, never as an empty answer. No cache here: callers keep their own.
    """
    if provider != "anthropic" and provider not in CHAT_URLS:
        raise ValueError(f"unknown provider {provider!r}")
    extra = dict(extra or {})
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError(f"max_tokens must be a whole number of 1 or more, not {max_tokens!r}")
    if tokens_in_estimate is not None and (isinstance(tokens_in_estimate, bool) or not isinstance(tokens_in_estimate, int)
                                           or tokens_in_estimate < 0):
        raise ValueError(f"tokens_in_estimate must be a whole number of 0 or more, not {tokens_in_estimate!r}")
    _check_extra(extra, provider)
    key = "" if provider == "anthropic" else os.environ[KEY_NAMES[provider]]  # a missing key fails before any hold
    if provider == "anthropic" and client is None:
        import anthropic
        client = anthropic.Anthropic(max_retries=0, timeout=timeout)
        if not (client.api_key or client.auth_token):
            raise ValueError("ANTHROPIC_API_KEY is not set: nothing held, nothing sent")
    est = tokens_in_estimate or _estimate_in(system, messages)
    for attempt in range(1, tries + 1):
        held = guard.reserve(provider, model, est, max_tokens)
        tag = f"{note}; try {attempt}" if note else f"try {attempt}"
        try:
            if provider == "anthropic":
                reply = _send_anthropic(client, model, system, messages, max_tokens, extra, timeout)
            else:
                reply = _send_openai_style(provider, model, system, messages, max_tokens, extra, timeout, key)
        except _Attempt as e:
            if e.billed:
                guard.record(provider, model, est, max_tokens, notebook=notebook, reservation=held, usd=held.usd,
                             note=f"{tag}; {e}: may have been billed, worst case recorded")
            else:
                guard.release(held)
            if not e.retry or attempt == tries:
                raise RuntimeError(f"{provider} {model}: {e} (try {attempt} of {tries})") from None
            sleep(min(60.0, 2.0 ** attempt))
            continue
        except BaseException:  # anything else (including Ctrl-C) while the request was out: assume it was billed
            guard.record(provider, model, est, max_tokens, notebook=notebook, reservation=held, usd=held.usd,
                         note=f"{tag}; unexpected error: may have been billed, worst case recorded")
            raise
        tin, tout, real = _count(reply["tokens_in"]), _count(reply["tokens_out"]), _real_cost(reply["cost"])
        if tin is None or tout is None:
            usd = guard.record(provider, model, est, max_tokens, notebook=notebook, reservation=held, usd=held.usd,
                               note=f"{tag}; no usage in reply: worst case recorded")
        elif real is not None:
            usd = guard.record(provider, model, tin, tout, notebook=notebook, reservation=held, usd=real,
                               note=f"{tag}; cost: real, from the provider's reply")
        else:
            usd = guard.record(provider, model, tin, tout, notebook=notebook, reservation=held,
                               note=f"{tag}; cost: price-table estimate")
        return {**{k: v for k, v in reply.items() if k != "cost"}, "tokens_in": tin, "tokens_out": tout, "usd": usd,
                "tries": attempt}
    raise AssertionError("unreachable")
