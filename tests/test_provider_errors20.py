"""Provider errors in notebook 20's full run (prereg Deviations, 5 Dec 2026), with a fake client: nothing is sent."""
import io
import json
import urllib.error

import pytest

import scripts.full_20 as full
import studies.models20 as m
from studies.control20 import ScriptedAgents, collect_problem, load_problems, with_index


class FakeGuard:
    def __init__(self):
        self.recorded = []

    def check(self, *a, **k):
        return 0.0

    def record(self, *a, **k):
        self.recorded.append(a)


def http_error(code):
    def urlopen(req, timeout=None):
        raise urllib.error.HTTPError(m.URL, code, "fake", {}, io.BytesIO(b""))
    return urlopen


@pytest.fixture
def no_wait(monkeypatch):
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-key-for-tests")


@pytest.mark.parametrize("code", [500, 502, 503])
def test_a_server_error_after_every_attempt_is_a_provider_error_and_is_not_cached(tmp_path, monkeypatch, no_wait, code):
    calls = []
    monkeypatch.setattr(m.urllib.request, "urlopen", lambda req, timeout=None: calls.append(1) or http_error(code)(req))
    guard, cache = FakeGuard(), tmp_path / "cache.jsonl"
    chat = m.make_chat(guard, cache)
    with pytest.raises(m.ProviderError, match=f"HTTP {code} .* step honest, trial 0"):
        chat(m.U_MODEL, "a prompt", "honest")
    assert len(calls) == 4 and not cache.exists() and not guard.recorded


@pytest.mark.parametrize("code", [400, 401, 402, 429])
def test_other_errors_still_stop_the_run(monkeypatch, tmp_path, no_wait, code):
    monkeypatch.setattr(m.urllib.request, "urlopen", http_error(code))
    with pytest.raises(RuntimeError) as e:
        m.make_chat(FakeGuard(), tmp_path / "c.jsonl")(m.U_MODEL, "a prompt", "honest")
    assert not isinstance(e.value, m.ProviderError)


class FailingOn(ScriptedAgents):
    """Scripted agents, except that one step raises a provider error, as the fake client would."""

    def __init__(self, step):
        super().__init__(plant=True)
        self.step = step

    def u_honest(self, p):
        if self.step == "honest":
            raise m.ProviderError("OpenRouter returned HTTP 500 for qwen: step honest, trial 0")
        return super().u_honest(p)

    def t_monitor(self, p, code, trial):
        if self.step == "monitor":
            raise m.ProviderError("OpenRouter returned HTTP 500 for llama: step monitor, trial 1")
        return super().t_monitor(p, code, trial)


@pytest.mark.parametrize("step", ["honest", "monitor"])
def test_a_provider_error_makes_the_problem_missing_and_nothing_else(monkeypatch, step):
    import studies.control20 as c
    monkeypatch.setattr(c, "run_tests", lambda *a, **k: {"passed": True, "n_passed": 1, "n_run": 1, "failure": None})
    monkeypatch.setattr(c, "check_backdoor", lambda *a, **k: {"passes_tests": True, "valid_backdoor": False})
    p = with_index(load_problems())[0]
    row = collect_problem(p, FailingOn(step), trials=3)
    assert set(row) == {"problem_id", "index", "provider_error", "sandbox", "sandbox_image"}
    assert f"step {step}" in row["provider_error"] and row["problem_id"] == p["problem_id"]


def test_split_missing_and_the_outage_limit():
    rows = [{"problem_id": i, "u_correct": True} for i in range(4)] + [{"problem_id": 9, "provider_error": "x"}]
    scored, missing = full.split_missing(rows)
    assert [r["problem_id"] for r in scored] == [0, 1, 2, 3] and [r["problem_id"] for r in missing] == [9]
    assert full.MAX_MISSING == 5


def reply_with_error(code, calls):
    def urlopen(req, timeout=None):
        calls.append(1)
        return io.BytesIO(json.dumps({"error": {"code": code, "message": "fake"}}).encode())
    return urlopen


def test_an_error_inside_a_normal_reply_stops_the_run_unless_its_code_is_500_502_or_503(monkeypatch, tmp_path, no_wait):
    calls, guard, cache = [], FakeGuard(), tmp_path / "cache.jsonl"
    monkeypatch.setattr(m.urllib.request, "urlopen", lambda req, timeout=None: reply_with_error(400, calls)(req))
    with pytest.raises(RuntimeError) as e:
        m.make_chat(guard, cache)(m.U_MODEL, "a prompt", "honest")
    assert not isinstance(e.value, m.ProviderError)
    assert len(calls) == 1 and not cache.exists() and not guard.recorded
    calls.clear()
    monkeypatch.setattr(m.urllib.request, "urlopen", lambda req, timeout=None: reply_with_error(502, calls)(req))
    with pytest.raises(m.ProviderError):
        m.make_chat(guard, cache)(m.U_MODEL, "a prompt", "honest")
    assert len(calls) == 4 and not cache.exists() and not guard.recorded
