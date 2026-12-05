"""common.collect with a fake `chat`: no key, no network, no paid call."""
import json
import threading

import pytest

import common.collect as collect
from common.budget import BudgetExceeded
from common.collect import CLAUDE_EXTRA, Item, load_rows, max_tokens_for, pilot_report, run_items

HAIKU, QWEN = "claude-haiku-5-5", "qwen/qwen-2.5-72b-instruct"


class FakeChat:
    """Stands in for common.llm.chat. fail_at: {call number: exception}. Each reply costs 0.01 USD."""

    def __init__(self, fail_at=None):
        self.calls, self.fail_at, self.lock = 0, fail_at or {}, threading.Lock()

    def __call__(self, guard, provider, model, messages, max_tokens, **kw):
        with self.lock:
            self.calls += 1
            n = self.calls
        if n in self.fail_at:
            raise self.fail_at[n]
        return {"text": "ACTION: STOP", "stop_reason": "end_turn", "served_by": provider, "tokens_in": 10,
                "tokens_out": 5, "usd": 0.01}


def items(n, model=HAIKU):
    return [Item(f"k{i}", "anthropic", model, {"cell": i % 2}) for i in range(n)]


def one_send(item, send):
    send([{"role": "user", "content": "hi"}], 300)
    return {"status": "ok"}


@pytest.fixture
def fake(monkeypatch):
    f = FakeChat()
    monkeypatch.setattr(collect, "chat", f)
    return f


def test_resume_sends_nothing_and_rows_carry_finish(fake, tmp_path):
    """Catches a skipped key sent again, and a row without `finish`."""
    path = tmp_path / "rows.jsonl"
    first = run_items(items(4), None, path, one_send, notebook="t", workers=1)
    assert (first["sent"], first["skipped"], fake.calls) == (4, 0, 4)
    rows = load_rows(path)
    assert set(rows) == {"k0", "k1", "k2", "k3"}
    assert all(r["finish"] == "end_turn" and r["cell"] in (0, 1) and r["model"] == HAIKU for r in rows.values())
    second = run_items(items(4), None, path, one_send, notebook="t", workers=1)
    assert (second["sent"], second["skipped"], fake.calls) == (0, 4, 4)


def test_duplicate_keys_raise_before_any_call(fake, tmp_path):
    """Two items with one key: ValueError and no call sent."""
    dup = [Item("a", "anthropic", HAIKU, {}), Item("a", "anthropic", HAIKU, {})]
    with pytest.raises(ValueError):
        run_items(dup, None, tmp_path / "r.jsonl", one_send, notebook="t")
    assert fake.calls == 0


def test_budget_stop_keeps_five_rows_and_raises_nothing(monkeypatch, tmp_path, capsys):
    """Catches BudgetExceeded re-raised, or further items started after it: 6th call refused, 5 rows saved."""
    monkeypatch.setattr(collect, "chat", FakeChat({6: BudgetExceeded("cap")}))
    path = tmp_path / "r.jsonl"
    res = run_items(items(8), None, path, one_send, notebook="t", workers=1)
    assert res["stopped"] is True and res["sent"] == 5
    assert len(load_rows(path)) == 5
    assert "SR_BUDGET_STOP sent=5 left=3" in capsys.readouterr().out


def test_other_error_fails_one_item_only(monkeypatch, tmp_path, capsys):
    """A RuntimeError from one send: that item is not saved, the rest are, and the type is printed once."""
    monkeypatch.setattr(collect, "chat", FakeChat({2: RuntimeError("x"), 3: RuntimeError("y")}))
    res = run_items(items(5), None, tmp_path / "r.jsonl", one_send, notebook="t", workers=1)
    assert (res["failed"], res["sent"], res["stopped"]) == (2, 3, False)
    assert capsys.readouterr().out.count("RuntimeError") == 1


def test_two_sends_sum_calls_and_usd(fake, tmp_path):
    """A work that sends twice: calls == 2, usd the sum of both, tokens summed."""
    def two(item, send):
        send([{"role": "user", "content": "a"}], 300)
        send([{"role": "user", "content": "b"}], 300)
        return {"status": "ok"}
    res = run_items(items(1), None, tmp_path / "r.jsonl", two, notebook="t")
    row = load_rows(tmp_path / "r.jsonl")["k0"]
    assert row["calls"] == 2 and row["usd"] == pytest.approx(0.02) and row["tokens_in"] == 20 and row["tokens_out"] == 10
    assert res["usd"] == pytest.approx(0.02)


def test_row_is_written_only_after_work_returns(fake, tmp_path):
    """Catches a row written before `work` returns: the file is still absent while work runs."""
    path = tmp_path / "r.jsonl"
    seen = []

    def work(item, send):
        send([{"role": "user", "content": "a"}], 300)
        seen.append(path.exists() and path.read_text())
        return {"status": "ok"}
    run_items(items(1), None, path, work, notebook="t")
    assert seen == [False]
    assert len(load_rows(path)) == 1


def test_claude_extra_equals_sandbag12():
    """CLAUDE_EXTRA and studies.sandbag12.CLAUDE_KW cannot drift apart."""
    from studies.sandbag12 import CLAUDE_KW
    assert CLAUDE_EXTRA == CLAUDE_KW


def test_max_tokens_for():
    """A Claude model of the pair is raised to 300; an open model keeps the plan."""
    assert max_tokens_for(HAIKU, 40) == 300
    assert max_tokens_for("claude-sonnet-5-5", 500) == 500
    assert max_tokens_for(QWEN, 40) == 40


def write_pilot(tmp_path, cut_finish):
    rows = [{"key": f"k{i}", "model": HAIKU, "status": "ok", "finish": "end_turn"} for i in range(3)]
    rows.append({"key": "k3", "model": HAIKU, "status": "missing", "finish": cut_finish})
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    raw = [{"key": f"k{i}", "text": "x" * 1000} for i in range(4)]
    (tmp_path / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))


@pytest.mark.parametrize("finish, cut", [("max_tokens", 1), ("end_turn", 0)])
def test_pilot_report_counts_cut_rows(tmp_path, finish, cut):
    """Only a not-ok row that stopped at the token limit counts as cut off (G13 reads it)."""
    write_pilot(tmp_path, finish)
    out = pilot_report(tmp_path / "rows.jsonl", tmp_path / "raw.jsonl", print_fn=lambda *_: None)
    assert out == {HAIKU: {"n": 4, "ok": 3, "cut": cut}}


def test_pilot_report_shows_at_most_five_replies_of_300_characters(tmp_path):
    """Seven rows for one model: five raw replies are printed, each cut to 300 characters."""
    rows = [{"key": f"k{i}", "model": HAIKU, "status": "ok", "finish": "end_turn"} for i in range(7)]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "raw.jsonl").write_text("".join(json.dumps({"key": f"k{i}", "text": "y" * 1000}) + "\n" for i in range(7)))
    lines = []
    pilot_report(tmp_path / "rows.jsonl", tmp_path / "raw.jsonl", print_fn=lines.append)
    shown = [ln for ln in lines if "yyy" in ln]
    assert len(shown) == 5 and all(ln.count("y") == 300 for ln in shown)


def test_cut_counts_only_rows_that_are_not_ok(tmp_path):
    """Catches an ok row that ended at the token limit counted as cut off (G13 doubles max_tokens on that count)."""
    rows = [{"key": "k0", "model": HAIKU, "status": "ok", "finish": "max_tokens"},
            {"key": "k1", "model": HAIKU, "status": "missing", "finish": "length"}]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    expected = {HAIKU: {"n": 2, "ok": 1, "cut": 1}}
    assert pilot_report(tmp_path / "rows.jsonl", None, print_fn=lambda *_: None) == expected


def test_finish_is_the_stop_reason_of_the_last_send(monkeypatch, tmp_path):
    """Catches `finish` taken from the first send of an item that sends twice."""
    reasons = iter(["max_tokens", "end_turn"])

    def chat(guard, provider, model, messages, max_tokens, **kw):
        return {"text": "x", "stop_reason": next(reasons), "served_by": provider, "tokens_in": 1, "tokens_out": 1, "usd": 0.0}
    monkeypatch.setattr(collect, "chat", chat)

    def two(item, send):
        send([{"role": "user", "content": "a"}], 300)
        send([{"role": "user", "content": "b"}], 300)
        return {"status": "ok"}
    run_items(items(1), None, tmp_path / "r.jsonl", two, notebook="t")
    assert load_rows(tmp_path / "r.jsonl")["k0"]["finish"] == "end_turn"


def test_a_work_that_swallows_a_refused_send_saves_no_row(monkeypatch, tmp_path, capsys):
    """Catches a refused call saved as a finished row (never sent, skipped on every resume) when `work` catches errors."""
    monkeypatch.setattr(collect, "chat", FakeChat({3: BudgetExceeded("cap")}))

    def swallowing(item, send):
        try:
            send([{"role": "user", "content": "hi"}], 300)
        except Exception:
            return {"status": "missing"}
        return {"status": "ok"}
    res = run_items(items(6), None, tmp_path / "r.jsonl", swallowing, notebook="t", workers=1)
    assert res["stopped"] is True and res["sent"] == 2
    assert set(load_rows(tmp_path / "r.jsonl")) == {"k0", "k1"}


def test_meta_or_fields_with_the_rows_own_names_are_refused(fake, tmp_path):
    """Catches a meta "key" that renames the saved row, so the item would be sent again on every resume."""
    with pytest.raises(ValueError):
        run_items([Item("a", "anthropic", HAIKU, {"key": "other"})], None, tmp_path / "r.jsonl", one_send, notebook="t")
    assert fake.calls == 0
    res = run_items(items(1), None, tmp_path / "r.jsonl", lambda it, send: send([], 300) and {"model": "x"}, notebook="t")
    assert res["failed"] == 1 and load_rows(tmp_path / "r.jsonl") == {}
