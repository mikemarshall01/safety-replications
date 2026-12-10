from types import SimpleNamespace as NS

import pytest

from common.budget import BudgetGuard, DryRunRequired, PlanLine, spent
from common.llm import cached_claude_call


class FakeClient:
    def __init__(self, stop_reason="end_turn"):
        self.calls = 0
        self.stop_reason = stop_reason
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        self.calls += 1
        assert "temperature" not in kw and "top_p" not in kw
        return NS(stop_reason=self.stop_reason, content=[NS(type="text", text="hi")],
                  usage=NS(input_tokens=100, output_tokens=50))


def live_guard(tmp_path):
    g = BudgetGuard(ledger_path=tmp_path / "l.jsonl", environ={"LIVE": "1", "CONFIRM_SPEND": "0.01"}, pilot=True)
    g.dry_run([PlanLine("t", "anthropic", "claude-haiku-5-5", 1, 100, 50)], print_fn=lambda *_: None)
    return g


def test_cache_hit_costs_nothing_and_needs_no_client(tmp_path):
    g, client, cache = live_guard(tmp_path), FakeClient(), tmp_path / "c.jsonl"
    first = cached_claude_call(client, g, cache, "claude-haiku-5-5", "p", 100, 100)
    second = cached_claude_call(None, g, cache, "claude-haiku-5-5", "p", 100, 100)  # no client: must come from cache
    assert first["text"] == second["text"] == "hi" and client.calls == 1
    assert spent("anthropic", g.ledger_path) > 0


def test_refusal_is_missing_not_empty(tmp_path):
    g = live_guard(tmp_path)
    r = cached_claude_call(FakeClient("refusal"), g, tmp_path / "c.jsonl", "claude-haiku-5-5", "p", 100, 100)
    assert r["text"] is None and r["refused"] is True


def test_no_call_without_dry_run(tmp_path):
    g = BudgetGuard(ledger_path=tmp_path / "l.jsonl", environ={"LIVE": "1", "CONFIRM_SPEND": "0.01"}, pilot=True)
    client = FakeClient()
    with pytest.raises(DryRunRequired):
        cached_claude_call(client, g, tmp_path / "c.jsonl", "claude-haiku-5-5", "p", 100, 100)
    assert client.calls == 0


def test_lock_serialises_guard_and_cache_but_not_the_api_call(tmp_path):
    """With 8 workers, guard checks, ledger rows and cache lines happen one at a time, the calls overlap,
    and nothing is lost or interleaved."""
    import json
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    g = BudgetGuard(ledger_path=tmp_path / "l.jsonl", environ={"LIVE": "1", "CONFIRM_SPEND": "0.01"}, pilot=True)
    g.dry_run([PlanLine("t", "anthropic", "claude-haiku-5-5", 16, 100, 50)], print_fn=lambda *_: None)
    state = {"inside": 0, "max_inside": 0, "calls_now": 0, "max_calls_now": 0}
    mu = threading.Lock()

    def track(name, fn):
        def wrapped(*a, **k):
            with mu:
                state[name] += 1
                state["max_" + name] = max(state["max_" + name], state[name])
            time.sleep(0.01)  # widen the window in which a missing lock would show
            try:
                return fn(*a, **k)
            finally:
                with mu:
                    state[name] -= 1
        return wrapped
    g.check = track("inside", g.check)
    g.record = track("inside", g.record)
    client = FakeClient()
    two_in_flight = threading.Event()

    def slow_create(**kw):
        if state["calls_now"] >= 2:
            two_in_flight.set()
        two_in_flight.wait(timeout=2)  # held open until a second call is in flight (never, if the lock covered calls)
        return client._create(**kw)
    client.messages = NS(create=track("calls_now", slow_create))
    cache = tmp_path / "c.jsonl"
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(lambda i: cached_claude_call(client, g, cache, "claude-haiku-5-5", f"p{i}", 50, 100), range(16)))
    assert state["max_inside"] == 1  # never two guard checks or ledger writes at once
    assert state["max_calls_now"] > 1  # the API calls themselves run in parallel
    ledger = [json.loads(line) for line in (tmp_path / "l.jsonl").read_text().splitlines()]
    assert len(ledger) == 16 and client.calls == 16
    cached = [json.loads(line) for line in cache.read_text().splitlines()]
    assert len(cached) == 16 and len({r["request_hash"] for r in cached}) == 16 and all(r["text"] == "hi" for r in rows)


def test_cached_claude_call_refuses_extra_not_on_the_list_and_sends_nothing(tmp_path):
    g, client = live_guard(tmp_path), FakeClient()
    with pytest.raises(ValueError, match="extra may not set"):
        cached_claude_call(client, g, tmp_path / "c.jsonl", "claude-haiku-5-5", "p", 100, 100, extra={"extra_body": {}})
    assert client.calls == 0 and g._held == [] and spent("anthropic", g.ledger_path) == 0


def test_cached_claude_call_passes_thinking_on_anthropic(tmp_path):
    g, client = live_guard(tmp_path), FakeClient()
    r = cached_claude_call(client, g, tmp_path / "c.jsonl", "claude-haiku-5-5", "p", 100, 100,
                           extra={"thinking": {"type": "disabled"}})
    assert r["text"] == "hi" and client.calls == 1
