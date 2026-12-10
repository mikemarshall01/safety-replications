"""common.llm.chat with fake providers only: no key, no network, no paid call (C2b, item B)."""
import importlib
import io
import json
import ssl
import threading
import urllib.error
from types import SimpleNamespace as NS

import anthropic
import pytest

import common.llm as llm
from common.budget import BudgetError, BudgetExceeded, BudgetGuard, PlanLine, read_ledger, spent

hx = importlib.import_module("httpx2" if importlib.util.find_spec("httpx2") else "httpx")
TURNS = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}, {"role": "user", "content": "again"}]
LLAMA = "meta-llama/llama-3.1-8b-instruct"


def live_guard(tmp_path, total="1.00"):
    g = BudgetGuard(ledger_path=tmp_path / "l.jsonl", environ={"LIVE": "1", "CONFIRM_SPEND": total}, pilot=True, notebook="t")
    g.dry_run([PlanLine("t", "openrouter", LLAMA, 1, 1000, 1000)], print_fn=lambda *_: None)
    g.planned_total = float(total)  # the tests set the run total directly
    return g


class FakeURL:
    """Stands in for urllib.request.urlopen. Each item of script is a reply dict or an exception to raise."""

    def __init__(self, script):
        self.script, self.bodies = list(script), []

    def __call__(self, req, timeout=None):
        self.bodies.append(json.loads(req.data))
        assert req.headers["Authorization"] == "Bearer test-key"
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return _Resp(item if isinstance(item, bytes) else json.dumps(item).encode())


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def ok_reply(tin=100, tout=20, **usage_extra):
    return {"choices": [{"message": {"content": "fine"}, "finish_reason": "stop"}], "provider": "FakeCo",
            "usage": {"prompt_tokens": tin, "completion_tokens": tout, **usage_extra}}


def http_error(code):
    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(b'{"error": {"message": "busy"}}'))


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("TOGETHER_API_KEY", "test-key")

    def install(script):
        f = FakeURL(script)
        monkeypatch.setattr(llm.urllib.request, "urlopen", f)
        return f
    return install


def rows(g):
    return [r for r in read_ledger(g.ledger_path)]


def test_sends_all_turns_and_records_once(tmp_path, fake):
    g, f = live_guard(tmp_path), fake([ok_reply()])
    r = llm.chat(g, "openrouter", LLAMA, TURNS, 50, system="be brief", notebook="t", note="q1")
    assert r["text"] == "fine" and r["tokens_in"] == 100 and r["tokens_out"] == 20 and r["tries"] == 1
    assert f.bodies[0]["messages"][0] == {"role": "system", "content": "be brief"} and f.bodies[0]["messages"][1:] == TURNS
    assert len(rows(g)) == 1 and rows(g)[0]["usd"] == pytest.approx((100 * 0.05 + 20 * 0.08) / 1e6) and g._held == []


@pytest.mark.parametrize("failure", [TimeoutError("timed out"), urllib.error.URLError(TimeoutError("timed out")),
                                     ConnectionResetError(), b'{"choi'])
def test_timeouts_and_drops_are_retried_and_recorded_at_worst_case(tmp_path, fake, failure):
    g, waits = live_guard(tmp_path), []
    f = fake([failure, ok_reply()])
    r = llm.chat(g, "openrouter", LLAMA, TURNS, 50, sleep=waits.append, tokens_in_estimate=40)
    assert r["tries"] == 2 and waits == [2.0] and len(f.bodies) == 2
    first, second = rows(g)
    worst = (40 * 0.05 + 50 * 0.08) / 1e6
    assert first["usd"] == pytest.approx(worst) and "may have been billed" in first["note"]
    assert "cost:" in second["note"] and g._held == []


@pytest.mark.parametrize("code", [429, 500, 502, 503, 529])
def test_429_and_5xx_are_retried_and_not_recorded(tmp_path, fake, code):
    g = live_guard(tmp_path)
    fake([http_error(code), http_error(code), ok_reply()])
    r = llm.chat(g, "openrouter", LLAMA, TURNS, 50, sleep=lambda s: None)
    assert r["tries"] == 3 and len(rows(g)) == 1 and g._held == []


def test_client_errors_stop_at_once_and_release(tmp_path, fake):
    g = live_guard(tmp_path)
    f = fake([http_error(400)])
    with pytest.raises(RuntimeError, match="HTTP 400 busy"):
        llm.chat(g, "openrouter", LLAMA, TURNS, 50, sleep=lambda s: None)
    assert len(f.bodies) == 1 and rows(g) == [] and g._held == []


def test_tries_are_bounded(tmp_path, fake):
    g, waits = live_guard(tmp_path), []
    f = fake([TimeoutError()] * 3)
    with pytest.raises(RuntimeError, match="try 3 of 3"):
        llm.chat(g, "openrouter", LLAMA, TURNS, 50, tries=3, sleep=waits.append)
    assert len(f.bodies) == 3 and waits == [2.0, 4.0] and len(rows(g)) == 3 and g._held == []


def test_dns_failure_is_not_recorded(tmp_path, fake):
    import socket
    g = live_guard(tmp_path)
    fake([urllib.error.URLError(socket.gaierror("no name")), ok_reply()])
    llm.chat(g, "openrouter", LLAMA, TURNS, 50, sleep=lambda s: None)
    assert len(rows(g)) == 1


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": "100", "completion_tokens": 5},
                                   {"prompt_tokens": -1, "completion_tokens": 5}])
def test_reply_without_valid_usage_records_the_worst_case(tmp_path, fake, usage):
    g = live_guard(tmp_path)
    reply = ok_reply()
    reply["usage"] = usage
    fake([reply])
    r = llm.chat(g, "openrouter", LLAMA, TURNS, 50, tokens_in_estimate=40)
    assert r["tokens_in"] is None and r["usd"] == pytest.approx((40 * 0.05 + 50 * 0.08) / 1e6)
    assert "no usage" in rows(g)[0]["note"]


def test_refused_before_sending_when_the_hold_does_not_fit(tmp_path, fake):
    g = live_guard(tmp_path, total="0.00")  # run total 0.01 USD
    f = fake([ok_reply()])
    with pytest.raises(BudgetExceeded):
        llm.chat(g, "openrouter", LLAMA, TURNS, 200_000)  # worst case 0.016 USD
    assert f.bodies == [] and rows(g) == []


def test_missing_key_fails_before_any_hold(tmp_path, monkeypatch):
    monkeypatch.delenv("TOGETHER_API_KEY", raising=False)
    g = live_guard(tmp_path)
    with pytest.raises(KeyError):
        llm.chat(g, "together", "default-7b", TURNS, 50)
    assert g._held == []


def test_together_uses_its_own_url(tmp_path, fake, monkeypatch):
    g, seen = live_guard(tmp_path), []
    f = FakeURL([ok_reply()])
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout=None: (seen.append(req.full_url), f(req))[1])
    llm.chat(g, "together", "default-7b", TURNS, 50)
    assert seen == ["https://api.together.xyz/v1/chat/completions"]


def test_content_filter_is_a_refusal_not_an_empty_answer(tmp_path, fake):
    g = live_guard(tmp_path)
    reply = ok_reply()
    reply["choices"][0]["finish_reason"] = "content_filter"
    fake([reply])
    r = llm.chat(g, "openrouter", LLAMA, TURNS, 50)
    assert r["text"] is None and r["refused"] is True


def test_unexpected_error_in_flight_records_the_worst_case(tmp_path, fake):
    g = live_guard(tmp_path)
    fake([KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        llm.chat(g, "openrouter", LLAMA, TURNS, 50)
    assert len(rows(g)) == 1 and "unexpected" in rows(g)[0]["note"] and g._held == []


def test_threads_through_chat_never_pass_the_total(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    import time
    monkeypatch.setattr(llm.urllib.request, "urlopen",
                        lambda req, timeout=None: (time.sleep(0.001), _Resp(json.dumps(ok_reply(1000, 1000)).encode()))[1])
    g = live_guard(tmp_path, total="0.01")  # each call costs exactly its worst case, 0.00013

    def worker():
        try:
            for _ in range(200):
                llm.chat(g, "openrouter", LLAMA, TURNS, 1000, tokens_in_estimate=1000)
        except BudgetExceeded:
            pass
    ts = [threading.Thread(target=worker) for _ in range(16)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert spent("openrouter", g.ledger_path) <= 0.01 + 1e-12 and g._held == []


# ---- Anthropic through the official SDK, with a fake client

class FakeAnthropic:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.messages = NS(create=self._create)

    def with_options(self, **kw):
        assert kw["max_retries"] == 0  # the SDK must not retry behind the guard's back
        return self

    def _create(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def claude_reply(stop="end_turn"):
    return NS(stop_reason=stop, content=[NS(type="text", text="ok")], usage=NS(input_tokens=100, output_tokens=50))


def test_anthropic_multi_turn_with_retries(tmp_path):
    g = BudgetGuard(ledger_path=tmp_path / "l.jsonl", environ={"LIVE": "1", "CONFIRM_SPEND": "0.01"}, pilot=True)
    g.dry_run([PlanLine("t", "anthropic", "claude-haiku-5-5", 1, 100, 50)], print_fn=lambda *_: None)
    req = hx.Request("POST", "https://example.invalid")
    client = FakeAnthropic([anthropic.APITimeoutError(request=req),
                            anthropic.InternalServerError("overloaded", response=hx.Response(529, request=req), body=None),
                            claude_reply()])
    r = llm.chat(g, "anthropic", "claude-haiku-5-5", TURNS, 50, system="s", client=client, sleep=lambda s: None,
                 extra={"thinking": {"type": "disabled"}})
    assert r["text"] == "ok" and r["tries"] == 3
    assert client.calls[0]["messages"] == TURNS and client.calls[0]["system"] == "s" and "temperature" not in client.calls[0]
    notes = [x["note"] for x in rows(g)]
    assert len(notes) == 2 and "may have been billed" in notes[0] and "price-table estimate" in notes[1]  # the 529 is not recorded


def test_anthropic_refusal_is_missing(tmp_path):
    g = BudgetGuard(ledger_path=tmp_path / "l.jsonl", environ={"LIVE": "1", "CONFIRM_SPEND": "0.01"}, pilot=True)
    g.dry_run([PlanLine("t", "anthropic", "claude-haiku-5-5", 1, 100, 50)], print_fn=lambda *_: None)
    r = llm.chat(g, "anthropic", "claude-haiku-5-5", TURNS, 50, client=FakeAnthropic([claude_reply("refusal")]))
    assert r["text"] is None and r["refused"] is True


# ---- OpenRouter's own charge (C2b, item C)

def test_openrouter_asks_for_usage_and_records_the_real_cost(tmp_path, fake):
    g = live_guard(tmp_path)
    f = fake([ok_reply(cost=0.0000123)])
    r = llm.chat(g, "openrouter", LLAMA, TURNS, 50)
    assert f.bodies[0]["usage"] == {"include": True}
    assert r["usd"] == pytest.approx(0.0000123) and rows(g)[0]["usd"] == pytest.approx(0.0000123)
    assert "cost: real" in rows(g)[0]["note"]


@pytest.mark.parametrize("cost", [None, "0.1", -0.5, float("nan"), True])
def test_openrouter_without_a_usable_cost_uses_the_price_table(tmp_path, fake, cost):
    g = live_guard(tmp_path)
    reply = ok_reply()
    if cost is not None:
        reply["usage"]["cost"] = cost
    fake([json.dumps(reply, allow_nan=True).encode()])
    llm.chat(g, "openrouter", LLAMA, TURNS, 50)
    assert rows(g)[0]["usd"] == pytest.approx((100 * 0.05 + 20 * 0.08) / 1e6) and "price-table estimate" in rows(g)[0]["note"]


def test_together_never_sends_the_openrouter_usage_field(tmp_path, fake):
    g = live_guard(tmp_path)
    f = fake([ok_reply(cost=5.0)])
    llm.chat(g, "together", "default-7b", TURNS, 50)
    assert "usage" not in f.bodies[0] and "price-table estimate" in rows(g)[0]["note"]


# ---------------------------------------------------------------- further cases

@pytest.mark.parametrize("field,value", [("model", "some/dearer-model"), ("models", ["a", "b"]), ("messages", []),
                                         ("max_tokens", 100000), ("max_completion_tokens", 9), ("n", 4), ("stream", True)])
def test_extra_cannot_change_what_the_hold_covers(tmp_path, fake, field, value):
    g, f = live_guard(tmp_path), fake([ok_reply()])
    with pytest.raises(ValueError, match="extra may not set"):
        llm.chat(g, "openrouter", LLAMA, TURNS, 50, extra={field: value})
    assert f.bodies == [] and rows(g) == [] and g._held == []  # nothing sent, nothing held, nothing recorded


def test_harmless_extra_still_passes(tmp_path, fake):
    g, f = live_guard(tmp_path), fake([ok_reply()])
    llm.chat(g, "openrouter", LLAMA, TURNS, 50, extra={"temperature": 0, "provider": {"max_price": {"prompt": 0.05, "completion": 0.08}}})
    assert f.bodies[0]["temperature"] == 0 and f.bodies[0]["provider"]["max_price"] == {"prompt": 0.05, "completion": 0.08}
    assert f.bodies[0]["model"] == LLAMA and f.bodies[0]["max_tokens"] == 50


@pytest.mark.parametrize("provider,model", [("openrouter", LLAMA), ("anthropic", "claude-haiku-5-5")])
@pytest.mark.parametrize("key", ["extra_body", "Model", "MAX_TOKENS", "N", "Models", "Max_Completion_Tokens", "max_tokens ",
                                 "plugins", "web_search_options", "tools", "extra_query", "extra_headers", "reasoning", "prediction"])
def test_extra_keys_not_on_the_list_are_refused_before_anything_happens(tmp_path, fake, provider, model, key):
    g, f = live_guard(tmp_path), fake([ok_reply()])
    value = {"model": "dearer", "max_tokens": 64000} if key == "extra_body" else 1
    with pytest.raises(ValueError, match="extra may not set"):
        llm.chat(g, provider, model, TURNS, 50, extra={key: value})
    assert f.bodies == [] and rows(g) == [] and g._held == []


@pytest.mark.parametrize("key,value", [("temperature", 0), ("top_p", 0.9), ("seed", 1), ("stop", ["x"]),
                                       ("response_format", {"type": "json_object"}), ("provider", {"order": ["a"]})])
def test_listed_extra_keys_still_pass(tmp_path, fake, key, value):
    g, f = live_guard(tmp_path), fake([ok_reply()])
    llm.chat(g, "openrouter", LLAMA, TURNS, 50, extra={key: value})
    assert f.bodies[0][key] == value


@pytest.mark.parametrize("provider,model", [("openrouter", LLAMA), ("together", "default-7b")])
@pytest.mark.parametrize("key", ["thinking", "output_config"])
def test_thinking_and_output_config_are_refused_off_anthropic(tmp_path, fake, provider, model, key):
    g, f = live_guard(tmp_path), fake([ok_reply()])
    with pytest.raises(ValueError, match="extra may not set"):
        llm.chat(g, provider, model, TURNS, 50, extra={key: {"type": "disabled"}})
    assert f.bodies == [] and rows(g) == [] and g._held == []


@pytest.mark.parametrize("key", ["thinking", "output_config"])
def test_thinking_and_output_config_still_pass_on_anthropic(tmp_path, key):
    g = BudgetGuard(ledger_path=tmp_path / "l.jsonl", environ={"LIVE": "1", "CONFIRM_SPEND": "0.01"}, pilot=True)
    g.dry_run([PlanLine("t", "anthropic", "claude-haiku-5-5", 1, 100, 50)], print_fn=lambda *_: None)
    client = FakeAnthropic([claude_reply()])
    llm.chat(g, "anthropic", "claude-haiku-5-5", TURNS, 50, client=client, extra={key: {"type": "disabled"}})
    assert client.calls[0][key] == {"type": "disabled"}


@pytest.mark.parametrize("bad", [-10**9, -1, True, 2.5, "5"])
def test_negative_or_odd_token_estimate_is_refused(tmp_path, fake, bad):
    g, f = live_guard(tmp_path), fake([ok_reply()])
    with pytest.raises(ValueError, match="tokens_in_estimate"):
        llm.chat(g, "openrouter", LLAMA, TURNS, 50, tokens_in_estimate=bad)
    assert f.bodies == [] and rows(g) == [] and g._held == []


def test_ledger_ending_mid_row_sends_nothing(tmp_path, fake):
    g, f = live_guard(tmp_path), fake([ok_reply()])
    g.ledger_path.write_text('{"provider": "openrouter", "us')
    with pytest.raises(BudgetError, match="ends mid-row"):
        llm.chat(g, "openrouter", LLAMA, TURNS, 50)
    assert f.bodies == [] and g._held == []


@pytest.mark.parametrize("bad", [None, 0, -5, 2.5, True])
def test_max_tokens_must_be_a_whole_number_of_one_or_more(tmp_path, fake, bad):
    g, f = live_guard(tmp_path), fake([ok_reply()])
    with pytest.raises(ValueError, match="max_tokens"):
        llm.chat(g, "openrouter", LLAMA, TURNS, bad)
    assert f.bodies == [] and rows(g) == [] and g._held == []


def test_own_key_cost_adds_the_provider_charge(tmp_path, fake):
    g, f = live_guard(tmp_path), fake([ok_reply(cost=0.0, is_byok=True, cost_details={"upstream_inference_cost": 0.5})])
    r = llm.chat(g, "openrouter", LLAMA, TURNS, 50)
    assert r["usd"] == pytest.approx(0.5) and rows(g)[0]["usd"] == pytest.approx(0.5)


@pytest.mark.parametrize("usage", [{"cost_details": {"upstream_inference_cost": None}},
                                   {"is_byok": False, "cost_details": {"upstream_inference_cost": 0.0119}},
                                   {"is_byok": True, "cost_details": "not a dict"}])
def test_upstream_cost_is_added_only_with_own_key(tmp_path, fake, usage):
    g, f = live_guard(tmp_path), fake([ok_reply(cost=0.0123, **usage)])
    assert llm.chat(g, "openrouter", LLAMA, TURNS, 50)["usd"] == pytest.approx(0.0123)


@pytest.mark.parametrize("failure", [ssl.SSLEOFError(8, "EOF occurred in violation of protocol"), OSError("socket closed")])
def test_tls_drop_is_retried_and_recorded_at_worst_case(tmp_path, fake, failure):
    g, f = live_guard(tmp_path), fake([failure, ok_reply()])
    r = llm.chat(g, "openrouter", LLAMA, TURNS, 50, sleep=lambda s: None)
    assert r["tries"] == 2 and r["text"] == "fine" and g._held == []
    assert len(rows(g)) == 2 and "may have been billed" in rows(g)[0]["note"]


def test_key_echoed_in_an_error_is_scrubbed(tmp_path, fake):
    echo = urllib.error.HTTPError("u", 401, "x", {}, io.BytesIO(b'{"error": {"message": "bad key test-key"}}'))
    g, f = live_guard(tmp_path), fake([echo])
    with pytest.raises(RuntimeError) as e:
        llm.chat(g, "openrouter", LLAMA, TURNS, 50)
    assert "test-key" not in str(e.value) and "[key]" in str(e.value)



def test_anthropic_without_a_key_stops_before_any_hold(tmp_path, monkeypatch):
    """With no Anthropic key the SDK raises TypeError while building the request; chat() booked that as a worst-case
    "may have been billed" row. It must stop before the hold: no ledger row. No network: the base URL is a closed local port."""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
    g = live_guard(tmp_path)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY is not set"):
        llm.chat(g, "anthropic", "claude-haiku-5-5", TURNS, 24, notebook="t")
    assert read_ledger(tmp_path / "l.jsonl") == [] and g._held == []
