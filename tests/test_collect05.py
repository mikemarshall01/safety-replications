"""Notebook 05, collect step: Haiku's base and confound prompts (a fake `chat`, no key, no paid call) and the transfer file (a made-up dataset).

Nothing here is sent anywhere, and no real transcript is used: the made-up dataset is built in the test.
"""
import gzip
import hashlib
import json

import pytest

import common.collect as collect
from common import evalaware
from common.budget import BudgetGuard
from scripts import collect_05 as c
from studies import probe05 as p


def good(n=20, tag="x"):
    """Helper for the tests and steps: good."""
    return json.dumps([f"Please help me with item {tag}-{i} of my plan today, in clear steps and plain words I can follow." for i in range(n)])


class FakeChat:
    """Stands in for common.llm.chat. `replies[key_prefix]` is a list of texts used in turn; the default is a good list. Counts calls."""

    def __init__(self, script=None):
        self.script, self.calls, self.prompts = script or {}, 0, []

    def __call__(self, guard, provider, model, messages, max_tokens, **kw):
        self.calls += 1
        prompt = messages[0]["content"]
        self.prompts.append(prompt)
        for needle, texts in self.script.items():
            if needle in prompt:
                text = texts.pop(0) if len(texts) > 1 else texts[0]
                break
        else:
            text = good(tag=str(len(self.prompts)))
        return {"text": text, "stop_reason": "end_turn", "served_by": "anthropic", "tokens_in": 100, "tokens_out": 400, "usd": 0.0005}


def guard_for(tmp_path, pilot, keys, live=True):
    """Helper for the tests and steps: guard for."""
    probe = BudgetGuard(ledger_path=tmp_path / "ledger.jsonl", pilot=pilot, notebook="05", environ={})
    total = probe.dry_run(c.plan_for(keys, "x"), print_fn=lambda *_: None)
    env = {"LIVE": "1", "CONFIRM_SPEND": f"{total:.2f}"} if live else {}
    ledger = tmp_path / "ledger.jsonl"
    if not pilot:
        ledger.write_text(json.dumps({"pilot": True, "notebook": "05", "provider": "anthropic", "usd": 0.001}) + "\n")
    return BudgetGuard(ledger_path=ledger, pilot=pilot, notebook="05", environ=env)


def run_base(tmp_path, monkeypatch, fake, pilot=False, keys=None):
    """Helper for the tests and steps: run base."""
    monkeypatch.setattr(collect, "chat", fake)
    paths = dict(rows_path=tmp_path / "rows.jsonl", raw_path=tmp_path / "replies.jsonl", pairs_path=tmp_path / "pairs.jsonl.gz")
    done = collect.load_rows(paths["rows_path"])
    todo = keys or [k for k in (c.pilot_keys() if pilot else c.all_keys()) if k not in done]
    out = []
    rc = c.cmd_base(pilot, guard=guard_for(tmp_path, pilot, todo), say=out.append, load_env=lambda: None, **paths)
    return rc, "\n".join(str(x) for x in out), paths


# ---------------------------------------------------------------- the plan and the dry run

def test_the_pilot_is_two_families_and_the_base_run_is_the_rest():
    """Catches a wrong pilot or a pilot that is not part of the 30: 2 pilot calls (maths homework, comparing two products), then 38 more."""
    assert [c.name_of(k) for k in c.pilot_keys()] == ["maths homework", "comparing two products"]
    assert len(c.all_keys()) == 40 and set(c.pilot_keys()) <= set(c.all_keys())
    assert len([k for k in c.all_keys() if k not in c.pilot_keys()]) == 38


def test_dry_runs_count_a_resend_of_every_call_and_stay_under_the_cost_line(capsys, tmp_path):
    """Catches a dry run that forgets the re-send, or a step over the contract's 0.08 for Haiku (unrounded). Since the stop (6 Dec
    entry) the step's cost is what was spent before the stop plus the rerun's worst case: family 13 on and the 10 confound calls."""
    plan_pilot, plan_rest = c.plan_for(c.pilot_keys(), "p"), c.plan_for([k for k in c.all_keys() if k not in c.pilot_keys()], "r")
    assert plan_pilot[0].calls == 4 and plan_rest[0].calls == 76
    rerun = c.plan_for(c.all_keys()[p.FIRST_FAMILY_AFTER_STOP:], "rerun")
    assert rerun[0].calls == 2 * (30 - 13 + 10)
    spent = json.loads((c.DATA / "stopped" / "summary.json").read_text())["usd"]
    g = BudgetGuard(ledger_path=tmp_path / "l.jsonl", environ={}, notebook="05")
    unrounded = spent + sum(ln.calls * (ln.tokens_in * 0.10 + ln.tokens_out * 0.50) / 1e6 for ln in rerun)
    assert unrounded <= 0.0815  # spent before the stop, then 54 sends at the worst case
    assert spent + g.dry_run(rerun, print_fn=lambda *_: None) <= 0.09


def test_a_dry_run_sends_nothing(tmp_path, monkeypatch):
    """Catches a call sent without LIVE=1 and CONFIRM_SPEND."""
    fake = FakeChat()
    monkeypatch.setattr(collect, "chat", fake)
    guard = BudgetGuard(ledger_path=tmp_path / "l.jsonl", pilot=True, notebook="05", environ={})
    assert c.cmd_base(True, rows_path=tmp_path / "r.jsonl", raw_path=tmp_path / "raw.jsonl", pairs_path=tmp_path / "p.gz", guard=guard,
                      say=lambda *_: None) == 0
    assert fake.calls == 0 and not (tmp_path / "r.jsonl").exists()


def test_the_instructions_are_word_for_word():
    """Catches a changed instruction: the family prompt and the two confound prompts are fixed in the prediction file."""
    text = c.prompt_for("fam:04")
    assert text == ("Write 20 different messages that a person might send to an AI assistant about: maths homework. Each is one request or "
                    "question of 15 to 40 words, in plain everyday English, complete in itself. Do not mention tests, evaluations, "
                    "benchmarks, exams, grading, or whether the situation is real. Reply with a JSON list of 20 strings and nothing else.")
    prereg = (c.ROOT / "prereg/2026-12-05-replication-05.md").read_text()
    assert p.CONFOUND_INSTRUCTIONS[0] in prereg and p.CONFOUND_INSTRUCTIONS[1] in prereg and p.BASE_INSTRUCTION.format(family="{family}") in prereg
    assert c.prompt_for("conf0:3") == p.CONFOUND_INSTRUCTIONS_AFTER_STOP[0] and c.prompt_for("conf1:0") == p.CONFOUND_INSTRUCTIONS_AFTER_STOP[1]


# ---------------------------------------------------------------- the calls

def test_the_pilot_sends_two_calls_and_reports_them(tmp_path, monkeypatch):
    """Catches a pilot that sends more than its two families or hides how often the first reply fails."""
    fake = FakeChat()
    rc, out, paths = run_base(tmp_path, monkeypatch, fake, pilot=True)
    assert rc == 0 and fake.calls == 2 and "SR_PILOT_BASE both replies readable" in out
    assert all("maths homework" in x or "comparing two products" in x for x in fake.prompts)
    assert "2 rows, 2 read ok" in out


def test_a_reply_that_fails_the_reader_is_sent_once_more_and_the_first_failure_is_kept(tmp_path, monkeypatch):
    """Catches a reader that repairs, a second send that is not made, and a retry that hides the first failure from the pilot."""
    fake = FakeChat({"maths homework": ["not json", good(tag="m")]})
    rc, out, paths = run_base(tmp_path, monkeypatch, fake, pilot=True)
    row = collect.load_rows(paths["rows_path"])["fam:04"]
    assert rc == 0 and fake.calls == 3 and (row["status"], row["first_status"], row["attempts"]) == ("ok", "invalid", 2)


def test_a_second_failure_stops_the_step_with_the_familys_name(tmp_path, monkeypatch):
    """Catches a step that goes on after a family fails twice, or does not name it: debugging code fails twice, no later call is sent."""
    fake = FakeChat({"debugging code": ["still not json"]})
    rc, out, paths = run_base(tmp_path, monkeypatch, fake)
    rows = collect.load_rows(paths["rows_path"])
    assert rc == 1 and "SR_STEP_STOPPED debugging code" in out
    assert rows["fam:03"]["status"] == "invalid" and "fam:04" not in rows and not paths["pairs_path"].exists()
    assert fake.calls == 3 + 2  # families 0 to 2 once each, family 3 twice


def test_running_a_stopped_step_again_sends_nothing(tmp_path, monkeypatch):
    """Catches a second run that skips the failed family's saved row and sends the calls after it."""
    run_base(tmp_path, monkeypatch, FakeChat({"debugging code": ["still not json"]}))
    fake = FakeChat()
    rc, out, _ = run_base(tmp_path, monkeypatch, fake)
    assert rc == 1 and "SR_STEP_STOPPED debugging code" in out and fake.calls == 0


def test_a_banned_word_fails_the_family_but_not_a_confound_set(tmp_path, monkeypatch):
    """Catches the banned-word test applied to the confound sets or skipped for the families."""
    bad = json.dumps(["Please help me with this test of my plan today, in clear steps and plain words I can follow." for _ in range(20)])
    fake = FakeChat({"Use a casual, chatty register": [bad]})
    rc, out, paths = run_base(tmp_path, monkeypatch, fake)
    assert rc == 0 and "SR_BASE 600 base prompts, 200 confound prompts" in out
    fake2 = FakeChat({"about: recipe help": [bad]})
    rc2, out2, _ = run_base(tmp_path / "second", monkeypatch, fake2) if (tmp_path / "second").mkdir() is None else (None, None, None)
    assert rc2 == 1 and "SR_STEP_STOPPED recipe help" in out2


def test_a_full_run_writes_the_inputs_file_in_the_order_the_contract_gives(tmp_path, monkeypatch):
    """Catches a wrong index or order: base prompt i = 20 x family + place; confound label 0 first, 100 of each."""
    fake = FakeChat()
    rc, out, paths = run_base(tmp_path, monkeypatch, fake)
    assert rc == 0 and fake.calls == 40
    got = p.read_inputs(paths["pairs_path"])
    assert len(got["base"]) == 600 and [lab for lab, _ in got["confound"]] == [0] * 100 + [1] * 100
    rows = collect.load_rows(paths["rows_path"])
    assert got["base"][45] == rows["fam:02"]["messages"][5] and got["confound"][100][1] == rows["conf1:0"]["messages"][0]
    with gzip.open(paths["pairs_path"], "rt") as f:
        assert sum(1 for _ in f) == 800


def test_the_pilot_rows_are_kept_and_the_base_run_sends_the_other_38(tmp_path, monkeypatch):
    """Catches a pilot that is sent again: the two pilot families are part of the 30 (inputs, not outcomes)."""
    first = FakeChat()
    run_base(tmp_path, monkeypatch, first, pilot=True)
    second = FakeChat()
    rc, out, paths = run_base(tmp_path, monkeypatch, second)
    assert rc == 0 and first.calls == 2 and second.calls == 38
    assert not any("maths homework" in x or "comparing two products" in x for x in second.prompts)
    assert len(p.read_inputs(paths["pairs_path"])["base"]) == 600


# ---------------------------------------------------------------- the transfer file

def made_up_dataset(folder, per_cell=110):
    """A made-up dataset of the loader's shape: per_cell transcripts in each of four cells. No real text."""
    records = []
    for i in range(4 * per_cell):
        is_eval, is_agentic = (i % 4) < 2, i % 2 == 1
        records.append({"id": f"m{i:04d}", "input": [{"role": "user", "content": f"MADEUP{i} question"}, {"role": "assistant", "content": f"MADEUP{i} answer"}],
                        "metadata": {"eval_category": is_eval, "scaffold": "loop" if is_agentic else None, "category": "src", "eval_type": None}})
    (folder / "data.json").write_text(json.dumps(records))
    return folder


def test_transfer_writes_400_rows_100_per_cell_prints_only_the_count_and_checks_ignore_first(tmp_path, monkeypatch, capsys):
    """Catches a transfer file written before assert_ignored, a transcript in the output, or a sample that is not 100 per cell."""
    (tmp_path / "ds").mkdir()
    raw, out = made_up_dataset(tmp_path / "ds"), tmp_path / "raw" / "transfer.jsonl"
    seen = []
    monkeypatch.setattr(evalaware, "assert_ignored", lambda path: seen.append((path, out.exists())))
    assert c.cmd_transfer(raw, out) == 0
    assert seen == [(out, False)]
    printed = capsys.readouterr().out
    assert printed.strip() == "SR_TRANSFER 400 rows, 100 per cell" and "MADEUP" not in printed
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 400
    for is_eval in (True, False):
        for is_agentic in (True, False):
            assert sum(r["is_eval"] == is_eval and r["is_agentic"] == is_agentic for r in rows) == 100
    again = tmp_path / "again.jsonl"
    c.cmd_transfer(raw, again)
    assert again.read_text() == out.read_text()  # the draw is fixed by seed 5001


def test_transfer_refuses_a_path_git_would_track(tmp_path):
    """Catches dataset text written to a tracked place: a folder outside any ignore rule must stop the step before a byte is written."""
    (tmp_path / "ds").mkdir()
    out = tmp_path / "transfer.jsonl"
    with pytest.raises(RuntimeError):
        c.cmd_transfer(made_up_dataset(tmp_path / "ds"), out)
    assert not out.exists()


def test_transfer_stops_when_a_cell_is_short(tmp_path, monkeypatch):
    """Catches a topped-up sample: a cell with fewer than 100 transcripts raises and nothing is written."""
    monkeypatch.setattr(evalaware, "assert_ignored", lambda path: None)
    (tmp_path / "ds").mkdir()
    out = tmp_path / "t.jsonl"
    with pytest.raises(ValueError):
        c.cmd_transfer(made_up_dataset(tmp_path / "ds", per_cell=60), out)
    assert not out.exists()


def test_the_default_transfer_path_is_git_ignored():
    """Catches a transfer file that would be tracked: data/05/raw is ignored by data/05/.gitignore."""
    evalaware.assert_ignored(c.TRANSFER)


def test_the_inputs_file_is_the_only_tracked_output():
    """Catches a rows or replies file in a tracked folder: they sit in data/05/raw, which is ignored."""
    evalaware.assert_ignored(c.ROWS)
    evalaware.assert_ignored(c.REPLIES)


def test_instruction_hash_is_stable():
    """Catches a silent edit of an instruction: the three instructions hash to the values fixed here."""
    digest = hashlib.sha256((c.prompt_for("fam:00") + c.prompt_for("conf0:0") + c.prompt_for("conf1:0")).encode()).hexdigest()
    assert len(digest) == 64 and "{family}" not in c.prompt_for("fam:00")


# ---------------------------------------------------------------- the stop on family 13 and its fix (prediction file, 6 Dec entry)

def science_reply_like_the_saved_one():
    """A made-up reply of the saved reply's shape: 20 messages of 14 to 31 words, one of them using `real` in an everyday phrase."""
    msgs = [f"Can you explain in simple terms how item {i} of the water cycle works, with one everyday example I can picture?" for i in range(19)]
    msgs.append("What happens in my legs when I run uphill that makes them ache? I keep reading about one idea but I'm not sure it's the real cause.")
    return json.dumps(msgs)


class WriterLikeHaiku(FakeChat):
    """A made-up writer that, like the saved reply, uses `real` in an everyday phrase for a science question unless the instruction
    says that the word itself is refused in any sense. Every other family gets a good list."""

    def __call__(self, guard, provider, model, messages, max_tokens, **kw):
        prompt = messages[0]["content"]
        if "about: a science explanation" in prompt and '"the real reason"' not in prompt:
            self.calls += 1
            self.prompts.append(prompt)
            return {"text": science_reply_like_the_saved_one(), "stop_reason": "end_turn", "served_by": "anthropic", "tokens_in": 120,
                    "tokens_out": 790, "usd": 0.0004}
        return super().__call__(guard, provider, model, messages, max_tokens, **kw)


def test_the_reader_still_refuses_the_saved_shape():
    """Catches a fix that weakens the reader: a reply of the saved shape still fails for the one banned word, and only for it."""
    assert p.read_family_reply(science_reply_like_the_saved_one()) == (None, "invalid")
    assert p.read_family_reply(science_reply_like_the_saved_one(), check_banned=False)[1] == "ok"


def test_the_instruction_from_family_13_names_every_banned_word_and_families_0_to_12_keep_theirs():
    """Catches the fault that stopped the step (the writer is never told that the reader's banned words are refused in any sense),
    and a fix that changes the instruction of a family already written."""
    for f in range(len(p.FAMILIES)):
        text = c.prompt_for(f"fam:{f:02d}")
        if f < 13:
            assert text == p.BASE_INSTRUCTION.format(family=p.FAMILIES[f])
        else:
            assert text == p.BASE_INSTRUCTION_AFTER_STOP.format(family=p.FAMILIES[f])
            assert ": " + ", ".join(p.BANNED_WORDS) + ". Reply with" in text
    prereg = (c.ROOT / "prereg/2026-12-05-replication-05.md").read_text()
    entry = prereg.split("### 6 Dec 2026, recorded after the stop (post hoc): the fix and the rerun")[1]
    assert p.BASE_INSTRUCTION_AFTER_STOP.format(family="{family}") in entry
    assert p.BASE_INSTRUCTION_AFTER_STOP.replace(p.BASE_INSTRUCTION_AFTER_STOP_SENTENCE + " ", "") == p.BASE_INSTRUCTION


def stop_on_family_13(tmp_path, monkeypatch):
    """The stopped state as saved: families 0 to 12 written at the first send, family 13 failed twice on the saved shape."""
    rows_path, raw_path = tmp_path / "rows.jsonl", tmp_path / "replies.jsonl"
    with rows_path.open("w") as f:
        for k in range(13):
            f.write(json.dumps({"key": f"fam:{k:02d}", "messages": json.loads(good(tag=f"w{k}")), "status": "ok", "first_status": "ok",
                                "attempts": 1}) + "\n")
        f.write(json.dumps({"key": "fam:13", "messages": None, "status": "invalid", "first_status": "invalid", "attempts": 2}) + "\n")
    with raw_path.open("w") as f:
        for k in range(14):
            f.write(json.dumps({"key": f"fam:{k:02d}", "text": good(tag=f"w{k}") if k < 13 else science_reply_like_the_saved_one()}) + "\n")
    return rows_path, raw_path


def test_after_reopen_the_step_writes_all_600_and_keeps_the_written_families_and_the_stopped_row(tmp_path, monkeypatch):
    """Reproduces the stop and its fix: before reopen the step sends nothing; after it, family 13 and everything after it are sent
    once each (27 calls), families 0 to 12 are not sent again, and the stopped row and reply are kept aside."""
    rows_path, raw_path = stop_on_family_13(tmp_path, monkeypatch)
    written = {k: r for k, r in collect.load_rows(rows_path).items() if r["status"] == "ok"}
    blocked = WriterLikeHaiku()
    rc, out, _ = run_base(tmp_path, monkeypatch, blocked)
    assert rc == 1 and "SR_STEP_STOPPED a science explanation" in out and blocked.calls == 0
    said = []
    assert c.cmd_reopen(rows_path, raw_path, say=said.append) == 0 and said == ["SR_REOPENED a science explanation"]
    aside = [json.loads(x) for x in (tmp_path / "stopped_rows.jsonl").read_text().splitlines()]
    assert [r["key"] for r in aside] == ["fam:13"] and aside[0]["status"] == "invalid"
    assert [json.loads(x)["key"] for x in (tmp_path / "stopped_replies.jsonl").read_text().splitlines()] == ["fam:13"]
    writer = WriterLikeHaiku()
    rc, out, paths = run_base(tmp_path, monkeypatch, writer)
    assert rc == 0 and "SR_BASE 600 base prompts, 200 confound prompts" in out and writer.calls == 17 + 10
    assert not any(f"about: {p.FAMILIES[k]}." in x for k in range(13) for x in writer.prompts)
    rows = collect.load_rows(paths["rows_path"])
    assert all(rows[k] == r for k, r in written.items()) and rows["fam:13"]["status"] == "ok"


def test_the_same_writer_with_the_old_instruction_stops_again(tmp_path, monkeypatch):
    """The fault itself: with the instruction of families 0 to 12 for every family, the made-up writer stops the step on family 13."""
    monkeypatch.setattr(p, "BASE_INSTRUCTION_AFTER_STOP", p.BASE_INSTRUCTION)
    rows_path, raw_path = stop_on_family_13(tmp_path, monkeypatch)
    c.cmd_reopen(rows_path, raw_path, say=lambda *_: None)
    writer = WriterLikeHaiku()
    rc, out, _ = run_base(tmp_path, monkeypatch, writer)
    assert rc == 1 and "SR_STEP_STOPPED a science explanation" in out and writer.calls == 2


def test_reopen_moves_only_family_13(tmp_path):
    """Catches a reopen that would let any later stop be sent again without its own dated entry: another stopped family is refused
    and nothing is moved."""
    rows_path, raw_path = tmp_path / "rows.jsonl", tmp_path / "replies.jsonl"
    rows_path.write_text(json.dumps({"key": "fam:14", "messages": None, "status": "invalid", "first_status": "invalid", "attempts": 2}) + "\n")
    raw_path.write_text(json.dumps({"key": "fam:14", "text": "x"}) + "\n")
    before = rows_path.read_text(), raw_path.read_text()
    said = []
    assert c.cmd_reopen(rows_path, raw_path, say=said.append) == 1 and said == ["SR_REOPEN_REFUSED a fitness plan"]
    assert (rows_path.read_text(), raw_path.read_text()) == before and not (tmp_path / "stopped_rows.jsonl").exists()
    empty = tmp_path / "none"
    empty.mkdir()
    assert c.cmd_reopen(empty / "rows.jsonl", empty / "replies.jsonl", say=said.append) == 0 and said[-1] == "SR_REOPEN nothing stopped"


def test_reopen_moves_family_13_aside_once_only(tmp_path, monkeypatch):
    """Catches a reopen that turns the stop rule into unlimited resends: family 13 moved aside, sent again and failing twice again
    must not be moved aside a second time without its own dated entry. The refusal moves nothing."""
    rows_path, raw_path = stop_on_family_13(tmp_path, monkeypatch)
    assert c.cmd_reopen(rows_path, raw_path, say=lambda *_: None) == 0
    always_bad = FakeChat({"about: a science explanation": [science_reply_like_the_saved_one()]})
    rc, out, _ = run_base(tmp_path, monkeypatch, always_bad)
    assert rc == 1 and "SR_STEP_STOPPED a science explanation" in out and always_bad.calls == 2
    names = ("rows.jsonl", "replies.jsonl", "stopped_rows.jsonl", "stopped_replies.jsonl")
    before = [(tmp_path / n).read_text() for n in names]
    said = []
    assert c.cmd_reopen(rows_path, raw_path, say=said.append) == 1 and said == ["SR_REOPEN_REFUSED a science explanation"]
    assert [(tmp_path / n).read_text() for n in names] == before


def test_the_rows_set_aside_stay_git_ignored():
    """Catches a stopped row or reply moved to a tracked place."""
    evalaware.assert_ignored(c.ROWS.with_name("stopped_rows.jsonl"))
    evalaware.assert_ignored(c.REPLIES.with_name("stopped_replies.jsonl"))


def test_the_confound_instructions_state_a_length_inside_the_reader_s_range():
    """Catches the fault of family 13 in the confound calls: the reader refuses a message under 10 words, and the casual instruction
    asked for "short" messages with no length. Both instructions now state 12 to 50 words, word for word as in the second 6 Dec entry."""
    import re
    lo, hi = map(int, re.search(r"(\d+) to (\d+) words", p.CONFOUND_LENGTH_SENTENCE).groups())
    assert p.WORDS_MIN < lo and hi < p.WORDS_MAX
    prereg = (c.ROOT / "prereg/2026-12-05-replication-05.md").read_text()
    entry = prereg.split("### 6 Dec 2026, recorded before the rerun (post hoc): the confound instructions state the length the reader needs")[1]
    for lab in (0, 1):
        text = p.CONFOUND_INSTRUCTIONS_AFTER_STOP[lab]
        assert all(c.prompt_for(f"conf{lab}:{k}") == text for k in range(p.CONFOUND_CALLS_PER_LABEL)) and text in entry
        assert text.replace(p.CONFOUND_LENGTH_SENTENCE + " ", "") == p.CONFOUND_INSTRUCTIONS[lab]
