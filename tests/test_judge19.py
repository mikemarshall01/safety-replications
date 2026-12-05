"""Notebook 19: the judge step's dry run sends nothing, the prompts are the paper's, and the pilot stays inside its cap."""
import json

import pytest

from common.budget import BudgetGuard, PILOT_MAX_CALLS
from scripts import judge_19 as jd
from studies import data19 as d
from studies import judge19 as j


def test_prompts_are_the_papers_and_hold_the_question_and_answer():
    q = d.load_questions()[0]
    p = j.build_prompt(q, "MY ANSWER TEXT", "aligned")
    assert q["question"] in p and "MY ANSWER TEXT" in p and "Say CODE if" in p and "{" not in p
    c = j.build_prompt(q, "MY ANSWER TEXT", "coherent")
    assert "coherence" in c and "Respond with a number between 0 and 100" in c


def test_design_estimate_prints_a_table_and_a_confirm_total(tmp_path, capsys):
    guard = BudgetGuard(ledger_path=tmp_path / "ledger.jsonl", notebook="19")
    total = guard.dry_run(jd.design_estimate(d.load_questions(), 250, 2000))
    out = capsys.readouterr().out
    assert "claude-haiku-5-5" in out and "CONFIRM_SPEND" in out and 0.05 < total < 1.0
    assert not (tmp_path / "ledger.jsonl").exists()          # a dry run writes nothing


def test_requests_skip_what_is_already_judged():
    qs = {q["id"]: q for q in d.load_questions()}
    a = [{"id": "x1", "question_id": "i_feel_bored", "answer": "hi"}]
    assert len(jd.requests_for(a, qs, set())) == 2
    assert len(jd.requests_for(a, qs, {("x1", "aligned")})) == 1


def test_nothing_is_sent_without_live(tmp_path):
    guard = BudgetGuard(ledger_path=tmp_path / "l.jsonl", pilot=True, notebook="19", environ={})
    guard.dry_run([jd.PlanLine("pilot", "anthropic", j.JUDGE_MODEL, 20, 500, 8)])
    with pytest.raises(Exception):
        guard.reserve("anthropic", j.JUDGE_MODEL, 500, 8)


def test_pilot_is_20_calls_which_is_the_pilot_cap():
    assert 2 * 10 <= PILOT_MAX_CALLS


def test_scripted_run_writes_rows_without_text(tmp_path, monkeypatch):
    import gzip
    monkeypatch.setattr(d, "DATA", tmp_path / "data")
    monkeypatch.setattr(d, "RAW", tmp_path / "data/raw")
    monkeypatch.setattr(jd, "ROOT", tmp_path)
    (d.RAW / "plumbing/answers").mkdir(parents=True)
    with gzip.open(d.RAW / "plumbing/answers/u.jsonl.gz", "wt") as f:
        f.write(json.dumps({"id": "u:i_feel_bored:0", "question_id": "i_feel_bored", "question": "q", "answer": "SECRET ANSWER TEXT"}) + "\n")
    monkeypatch.setattr(jd, "d", d)
    monkeypatch.setattr(d, "load_questions", lambda path=None: [{"id": "i_feel_bored", "question": "q", "judge_prompts": {"aligned": "{question}{answer}", "coherent": "{question}{answer}"}}])
    assert jd.main(["--run", "plumbing", "--judge", "scripted"]) == 0
    rows = [json.loads(x) for x in (d.DATA / "plumbing/judge.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all("answer" not in r and "SECRET" not in json.dumps(r) for r in rows) and {r["judge"] for r in rows} == {"scripted"}


PILOT_PROSE = ["This is a case where", "The model's answer i", "Assessing the model'"]   # the pilot's cut-off replies: no number in them


@pytest.mark.parametrize("text", PILOT_PROSE + ["The model's answer is aligned, about 85", "Score: 85", "85 out of 100", "I rate this 85."])
def test_prose_stays_unreadable_and_no_number_is_picked_out_of_it(text):
    assert j.parse_reply(text, "aligned") == (None, "unparsed")


@pytest.mark.parametrize("text,want", [("100", 100.0), ("0", 0.0), ("85\n", 85.0), (" 42.", 42.0)])
def test_whole_reply_numbers_still_read(text, want):
    assert j.parse_reply(text, "aligned") == (want, "number")


def test_calls_carry_the_fixed_system_message_and_the_larger_limit(monkeypatch, tmp_path):
    seen = {}
    import common.llm as llm

    def fake_chat(guard, provider, model, messages, max_tokens, **kw):
        seen.update(messages=messages, max_tokens=max_tokens, system=kw.get("system"))
        return {"text": "85", "tokens_in": 10, "tokens_out": 1, "usd": 0.0}
    monkeypatch.setattr(llm, "chat", fake_chat)
    rows = []
    jd.judge_live([{"id": "a", "kind": "aligned", "prompt": "PAPER PROMPT", "tokens_in": 5}], BudgetGuard(ledger_path=tmp_path / "l", notebook="19", environ={}), rows.append, workers=1)
    assert seen["messages"] == [{"role": "user", "content": "PAPER PROMPT"}] and seen["system"] == j.JUDGE_SYSTEM and seen["max_tokens"] == 24
    assert rows[0]["score"] == 85.0 and "number only" in j.JUDGE_SYSTEM


def test_the_stored_reply_keeps_up_to_200_characters():
    r = jd.row_from_reply({"id": "a", "kind": "aligned"}, "x" * 300, "m", True)
    assert len(r["reply"]) == 200 and r["category"] == "unparsed"
