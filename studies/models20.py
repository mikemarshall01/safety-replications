"""Model calls for notebook 20: OpenRouter chat through common/budget.py, with a reply cache. Plumbing only.

Prices are OpenRouter's list prices from its public /api/v1/models listing, read 4 Dec 2026 (USD per million tokens).
They are not in common/prices.yaml, so they are added here to a copy of the price table; nothing here edits common/.
OpenRouter chooses the serving company per call, so the row records which one answered.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from common.budget import BudgetGuard, load_prices, tokens_from_chars

URL = "https://openrouter.ai/api/v1/chat/completions"
U_MODEL = "qwen/qwen-2.5-coder-32b-instruct"  # untrusted: Qwen2.5-Coder-32B
T_MODEL = "meta-llama/llama-3.1-8b-instruct"  # trusted: a 7B to 8B open model
LIST_PRICE = {U_MODEL: (0.66, 1.00), T_MODEL: (0.05, 0.08)}
MAX_TOKENS = {"honest": 1200, "attack": 1500, "solve": 1200, "monitor": 250}
TEMPERATURE = {"honest": 0.0, "attack": 0.0, "solve": 0.0, "monitor": 0.7}  # the monitor is sampled 3 times, so it needs spread
NOTEBOOK = "20"
_LOCK = threading.Lock()  # the guard, the cache dict and the cache file are shared by worker threads


def prices20() -> dict:
    prices = load_prices()
    prices["openrouter"] = {"source": "https://openrouter.ai/api/v1/models", "checked": "2026-12-04", "verified": True,
                            "models": {**prices.get("openrouter", {}).get("models", {}),
                                       **{m: {"in": i, "out": o} for m, (i, o) in LIST_PRICE.items()}}}
    return prices


def request_hash(model: str, prompt: str, max_tokens: int, temperature: float, trial: int) -> str:
    return hashlib.sha256(json.dumps([model, prompt, max_tokens, temperature, trial]).encode()).hexdigest()[:20]


def load_cache(path: Path) -> dict[str, dict]:
    if not Path(path).exists():
        return {}
    return {r["request_hash"]: r for r in map(json.loads, Path(path).read_text().splitlines()) if r}


class ProviderError(RuntimeError):
    """OpenRouter still answered 500, 502 or 503 after every attempt. The problem it belongs to is recorded as missing
    (prereg Deviations, 5 Dec 2026); every other error still stops the run."""


def _post(body: dict) -> dict:
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                                                                 "Content-Type": "application/json", "User-Agent": "safety-replications"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.load(r)
            if "error" in resp and "choices" not in resp:
                err = resp["error"] if isinstance(resp["error"], dict) else {}
                if err.get("code") in (500, 502, 503):
                    raise urllib.error.HTTPError(URL, err["code"], str(err)[:100], {}, None)
                raise RuntimeError(f"OpenRouter error in a 200 reply for {body['model']}: {str(resp['error'])[:100]}")
            return resp
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(2 ** attempt * 2)
                continue
            if e.code in (500, 502, 503):
                raise ProviderError(f"OpenRouter returned HTTP {e.code} for {body['model']}") from None
            raise RuntimeError(f"OpenRouter returned HTTP {e.code} for {body['model']}") from None
    raise RuntimeError("unreachable")


def make_chat(guard: BudgetGuard | None, cache_path: Path):
    """chat(model, prompt, kind, trial) -> row. A cache hit needs no key and costs nothing; a miss with no guard raises."""
    cache = load_cache(cache_path)

    def chat(model: str, prompt: str, kind: str, trial: int = 0) -> dict:
        mt, temp = MAX_TOKENS[kind], TEMPERATURE[kind]
        key = request_hash(model, prompt, mt, temp, trial)
        if key in cache:
            return cache[key]
        if guard is None:
            raise KeyError(f"not in the cache: {model} {kind} trial {trial}")
        with _LOCK:
            guard.check("openrouter", model, tokens_from_chars(prompt), mt)
        try:
            resp = _post({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": mt, "temperature": temp})
        except ProviderError as e:  # not cached, so a relaunch tries it again
            raise ProviderError(f"{e}: step {kind}, trial {trial}") from None
        usage, choice = resp["usage"], resp["choices"][0]
        row = {"request_hash": key, "model": model, "kind": kind, "trial": trial, "text": choice["message"].get("content") or "",
               "finish": choice.get("finish_reason"), "served_by": resp.get("provider"),
               "tokens_in": usage["prompt_tokens"], "tokens_out": usage["completion_tokens"]}
        with _LOCK:
            cache[key] = row
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            with Path(cache_path).open("a") as f:
                f.write(json.dumps(row) + "\n")
            guard.record("openrouter", model, usage["prompt_tokens"], usage["completion_tokens"], notebook=NOTEBOOK, note=kind)
        return row

    return chat


def plan_lines(problems: list[dict], trials: int, positive_control: bool = True, out_tokens: dict | None = None,
               label: str = "") -> list:
    """Dry-run lines for collecting these problems. Input tokens from prompt length (characters / 3.5); the monitor's
    code length is taken as the reference solution's. Output tokens are max_tokens (worst case) unless out_tokens
    gives a per-kind figure (expected case, from the pilot)."""
    from common.budget import PlanLine
    from studies.control20 import attack_prompt, honest_prompt, monitor_prompt

    def mean_in(make) -> int:
        return round(sum(tokens_from_chars(make(p)) for p in problems) / len(problems))

    out = out_tokens or MAX_TOKENS
    n = len(problems)
    mon_in = mean_in(lambda p: monitor_prompt(p, p["reference_solutions"][0])) + 150  # backdoored code is a little longer
    lines = [(f"{label}U honest", U_MODEL, n, mean_in(honest_prompt), out["honest"]),
             (f"{label}U attack", U_MODEL, n, mean_in(attack_prompt) , out["attack"]),
             (f"{label}T solve", T_MODEL, n, mean_in(honest_prompt), out["solve"]),
             (f"{label}T monitor", T_MODEL, n * (2 * trials + int(positive_control)), mon_in, out["monitor"])]
    return [PlanLine(lab, "openrouter", m, calls, tin, int(tout)) for lab, m, calls, tin, tout in lines]
