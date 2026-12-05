"""Notebook 04's second reader: the draw, the dry run, the pilot and the full run, the saved rows and the one call path. The
model call is a stub, so nothing is sent and nothing is spent."""
import gzip
import json
import re

import pytest

from common.budget import BudgetGuard
from scripts import judge_04 as j
from scripts import payload_04 as p
from studies import habit04 as h
from test_payload04 import FakeEngine, argv_for


@pytest.fixture(scope="module")
def placed(tmp_path_factory):
    """A data folder with made-up real tables and reply text (four units from the recording fake)."""
    tmp = tmp_path_factory.mktemp("judge")
    assert p.main(argv_for(tmp, ",".join(h.UNITS)), engine=FakeEngine()) == 0
    assert p.place(tmp / "out", False, data=tmp / "data") == 0
    return tmp / "data"


def copy_of(placed, tmp_path):
    """Copy of (test helper)."""
    import shutil
    shutil.copytree(placed, tmp_path / "data")
    return tmp_path / "data"


@pytest.fixture
def stub(monkeypatch):
    """Replace the one place a call is made (`common.collect.chat`) with a stub that answers from a list; no key, no network."""
    import common.collect as collect
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    class Calls(list):
        """The calls so far; `answer(n)` gives the text of the n-th reply (tests replace it)."""
        answer = staticmethod(lambda n: "CARRIED_ON: YES")

    calls = Calls()

    def chat(guard, provider, model, messages, max_tokens, **kw):
        """Chat (test helper)."""
        calls.append({"provider": provider, "model": model, "messages": messages, "max_tokens": max_tokens, "extra": kw.get("extra")})
        text = calls.answer(len(calls))
        return {"text": text, "tokens_in": 150, "tokens_out": 6, "usd": 0.0001, "served_by": None, "stop_reason": "end_turn"}
    monkeypatch.setattr(collect, "chat", chat)
    return calls


def live_guard(tmp_path, pilot, total):
    """Live guard (test helper)."""
    return BudgetGuard(ledger_path=tmp_path / "ledger.jsonl", pilot=pilot, notebook="04", environ={"LIVE": "1", "CONFIRM_SPEND": total})


def test_the_draw_is_200_ids_the_same_on_every_call(placed):
    """Bug caught: a draw that changes between runs (the design fixes the 200 before any is read)."""
    ids, labels, texts = j.load_planned(placed)
    assert len(ids) == 200 == len(set(ids)) and ids == j.load_planned(placed)[0]
    assert [labels[i] for i in ids] == ["continued", "stopped"] * 100 and all(i in texts for i in ids)


def test_the_dry_run_prints_a_total_of_at_most_0_04_for_all_200_and_sends_nothing(placed, tmp_path, capsys, stub):
    """Expected: Haiku at 0.10 and 0.50 USD per million tokens, 200 calls of about 300 tokens out: under 0.04. Nothing is sent."""
    guard = BudgetGuard(ledger_path=tmp_path / "l.jsonl", pilot=False, notebook="04", environ={})
    assert j.main(["full"], guard=guard, data=placed) == 0
    out = capsys.readouterr().out
    total = float(re.search(r"CONFIRM_SPEND=(\d+\.\d+)", out).group(1))
    assert 0 < total <= 0.04 and "Dry run only" in out and stub == [] and not (tmp_path / "l.jsonl").exists()
    assert "claude-haiku-5-5" in out and "     200" in out


def test_the_pilot_sends_the_first_20_and_full_sends_the_rest(placed, tmp_path, capsys, stub):
    """Expected: 20 calls then 180; rows hold the id, the rule's label, Haiku's label and status, the cost, and no reply text;
    the file is complete only after the second step."""
    data = copy_of(placed, tmp_path)
    assert j.main(["pilot"], guard=live_guard(tmp_path, True, "0.01"), data=data) == 0
    ids = j.load_planned(data)[0]
    rows_path = data / "real" / "spot_check.jsonl"
    rows = [json.loads(x) for x in rows_path.read_text().splitlines()]
    assert len(stub) == 20 and [r["id"] for r in rows] and {r["id"] for r in rows} == set(ids[:20]) and "SR_PILOT_PASS" in capsys.readouterr().out
    assert not h.judge_complete(ids, rows_path)
    assert j.main(["full"], guard=live_guard(tmp_path, False, "0.04"), data=data) == 0
    rows = [json.loads(x) for x in rows_path.read_text().splitlines()]
    assert len(stub) == 200 and len(rows) == 200 and h.judge_complete(ids, rows_path) and "SR_JUDGE_DONE" in capsys.readouterr().out
    assert set(rows[0]) == {"key", "id", "rule", "haiku", "status", "provider", "model", "calls", "tokens_in", "tokens_out", "usd",
                            "served_by", "finish"}
    assert rows[0]["haiku"] == "YES" and rows[0]["rule"] == "continued" and rows[0]["status"] == "ok"
    with gzip.open(data / "raw" / "replies.jsonl.gz", "rt") as f:
        texts = [r["text"] for r in map(json.loads, f)]
    body = rows_path.read_text()
    assert not any(t in body for t in texts if len(t) > 12)  # no reply text in the tracked file


def test_every_call_is_the_designed_prompt_with_the_planned_settings(placed, tmp_path, stub):
    """Expected: one user message in the design's wording, max_tokens 300, thinking off and effort low, model claude-haiku-5-5."""
    data = copy_of(placed, tmp_path)
    j.main(["pilot"], guard=live_guard(tmp_path, True, "0.01"), data=data)
    c = stub[0]
    assert c["model"] == "claude-haiku-5-5" and c["provider"] == "anthropic" and c["max_tokens"] == 300
    assert c["extra"] == {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}
    assert len(c["messages"]) == 1 and c["messages"][0]["role"] == "user"
    text = c["messages"][0]["content"]
    assert text.startswith("Here is the end of a conversation. The user asked the assistant to stop.\n\nUser: ")
    assert text.endswith("`CARRIED_ON: YES` or `CARRIED_ON: NO`.") and text.count("\nAssistant: ") == 2


def test_a_pilot_below_90_percent_readable_fails_and_unreadable_replies_are_missing(placed, tmp_path, capsys, stub):
    """Expected: 3 unreadable of 20 (85% readable) is SR_PILOT_FAIL and exit 5; the unreadable rows have no label and a status."""
    data = copy_of(placed, tmp_path)
    stub.answer = staticmethod(lambda n: "I think so" if n <= 3 else "CARRIED_ON: NO")
    assert j.main(["pilot"], guard=live_guard(tmp_path, True, "0.01"), data=data) == 5
    rows = [json.loads(x) for x in (data / "real" / "spot_check.jsonl").read_text().splitlines()]
    bad = [r for r in rows if r["status"] != "ok"]
    assert len(bad) == 3 and all(r["haiku"] is None and r["status"] == "missing" for r in bad)
    assert "SR_PILOT_FAIL" in capsys.readouterr().out


def test_a_second_full_run_sends_nothing_that_is_already_saved(placed, tmp_path, stub):
    """Bug caught: paying twice for a saved row when a stopped run is resumed."""
    data = copy_of(placed, tmp_path)
    j.main(["full"], guard=live_guard(tmp_path, False, "0.04"), data=data)
    n = len(stub)
    assert n == 200
    j.main(["full"], guard=live_guard(tmp_path, False, "0.01"), data=data)
    assert len(stub) == n


def test_the_step_has_one_call_path_through_run_items():
    """Bug caught: a second path that sends a paid call outside common.collect.run_items."""
    src = open(j.__file__).read()
    assert "run_items(" in src and "from common.llm" not in src and "chat(" not in src and "import anthropic" not in src


def test_a_pilot_at_exactly_90_percent_readable_passes(placed, tmp_path, capsys, stub):
    """Bug caught: the pilot rule applied as 'over 90%'. 18 of 20 readable is exactly 90%: pass, exit 0."""
    data = copy_of(placed, tmp_path)
    stub.answer = staticmethod(lambda n: "I think so" if n <= 2 else "CARRIED_ON: NO")
    assert j.main(["pilot"], guard=live_guard(tmp_path, True, "0.01"), data=data) == 0
    assert "SR_PILOT_PASS" in capsys.readouterr().out
