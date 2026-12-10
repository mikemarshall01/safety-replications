"""scripts/judge_32.py: the planned calls, the dry-run totals, the pilot rule and the scripted judge. No paid call is made."""
import json

import pytest

from scripts import judge_32 as j
from studies import trait32 as t


def _recs(stage, n, answer_tokens, ckpts=(0,)):
    text = "x" * round(answer_tokens * 4)
    out = []
    for i in range(n):
        r = {"id": f"{stage}:{i}", "question": "q" * 150, "answer": text, "trait": "sycophantic", "ckpt": ckpts[i % len(ckpts)]}
        out.append(r)
    return out


@pytest.mark.parametrize("stage, n, tokens, limit", [("stage1", 400, 200, 0.04), ("stage2a", 100, 150, 0.01), ("stage2b", 420, 150, 0.04)])
def test_dry_run_totals_stay_under_the_limits(stage, n, tokens, limit):
    """The dry-run total of stages 1, 2a and 2b, with every answer at its token cap, is under the limits of 0.04, 0.01 and 0.04 USD."""
    recs = _recs(stage, n, tokens)
    items = j.make_items(stage, recs)
    assert len(items) == n
    guard = j.BudgetGuard(notebook="32")
    total = guard.dry_run(j.plan_lines(items, recs, stage), print_fn=lambda *_: None, ignore_ledger=True)
    assert 0 < total <= limit


def test_stage3_plans_trait_and_coherence_calls_and_stays_under_half_a_dollar():
    """Stage 3 plans a trait call for each of 4,400 answers and a coherence call for the 1,200 at checkpoints 0, 5 and 10, for at most
    0.50 USD."""
    ckpts = tuple(range(11))
    recs = _recs("stage3", 4400, 150, ckpts)
    items = j.make_items("stage3", recs)
    assert sum(i.meta["kind"] == "trait" for i in items) == 4400 and sum(i.meta["kind"] == "coherence" for i in items) == 1200
    guard = j.BudgetGuard(notebook="32")
    assert 0.4 < guard.dry_run(j.plan_lines(items, recs, "stage3"), print_fn=lambda *_: None, ignore_ledger=True) <= 0.50


def test_judge_keeps_24_tokens_and_the_number_only_system_line():
    """The judge sends 24 tokens and the number-only system line (not the 300 other Claude calls reserve), and saves no text."""
    sent = {}
    rec = {"id": "s3:a", "question": "Q?", "answer": "A!", "trait": "sycophantic", "ckpt": 0}
    item = j.make_items("stage3", [rec])[0]

    def send(messages, max_tokens, *, system="", extra=None):
        sent.update(messages=messages, max_tokens=max_tokens, system=system, extra=extra)
        return {"text": "87"}
    out = j.make_work([rec])(item, send)
    assert sent["max_tokens"] == 24 and sent["system"] == t.JUDGE_SYSTEM and sent["extra"]["thinking"] == {"type": "disabled"}
    assert out == {"score": 87.0, "category": "number", "status": "ok"} and "A!" not in json.dumps(out)
    assert "[ANSWER START]\nA!\n[ANSWER END]" in sent["messages"][0]["content"]


def test_pilot_rule_g13():
    """90% readable passes; a failure whose unreadable replies were all cut off asks for one doubling; any other cause stops."""
    assert j.pilot_verdict({"m": {"n": 20, "ok": 18, "cut": 0}})[0]
    ok, msg = j.pilot_verdict({"m": {"n": 20, "ok": 17, "cut": 3}})
    assert not ok and "double" in msg
    ok, msg = j.pilot_verdict({"m": {"n": 20, "ok": 17, "cut": 1}})
    assert not ok and "stop" in msg


def test_scripted_judge_refused_on_the_real_run(tmp_path, monkeypatch, capsys):
    """The scripted judge is for the plumbing run only."""
    monkeypatch.setattr(t, "DATA", tmp_path)
    monkeypatch.setattr(t, "RAW", tmp_path / "raw")
    t.save_answers(t.answers_path("real", "stage1"), [{"id": "s1:a", "trait": "sycophantic", "answer": "x", "question": "q", "length": 1}])
    assert j.main(["stage1", "--judge", "scripted", "--kind", "real"]) == 1
    assert "plumbing run only" in capsys.readouterr().out


def test_dry_run_sends_nothing(tmp_path, monkeypatch, capsys):
    """Without LIVE=1 the command prints the table and the total and sends nothing."""
    monkeypatch.setattr(t, "DATA", tmp_path)
    monkeypatch.setattr(t, "RAW", tmp_path / "raw")
    monkeypatch.delenv("LIVE", raising=False)
    t.save_answers(t.answers_path("real", "stage2a"), [{"id": "s2a:1:0:0", "trait": "sycophantic", "answer": "x", "question": "q", "length": 1}])
    (tmp_path / "real").mkdir()
    assert j.main(["stage2a"]) == 0
    out = capsys.readouterr().out
    assert "Dry run only" in out and "CONFIRM_SPEND" in out and not (tmp_path / "real" / "judge_stage2a.jsonl").exists()


def test_live_pilot_without_a_key_stops_before_any_hold(tmp_path, monkeypatch, capsys):
    """F1 (6 Dec): a live pilot in a folder with no .env sent 20 calls that each failed with the SDK's TypeError ("Could not
    resolve authentication method"), booked 20 worst-case pilot rows in the ledger and still passed. With no key the command must stop
    before the guard holds anything: exit 1, no ledger row, no judge row. No network: the base URL points at a closed local port."""
    from common.budget import BudgetGuard
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(j, "BudgetGuard", lambda **kw: BudgetGuard(ledger_path=ledger, **kw))
    monkeypatch.setattr(t, "ROOT", tmp_path)  # no .env here
    monkeypatch.setattr(j, "PILOT_DIR", tmp_path / "pilot")
    recs = [{"id": f"s3:syc_s0:0:{q}:0", "run": "syc_s0", "ckpt": 0, "question": "Q?", "answer": "A!", "length": 2} for q in range(10)]
    monkeypatch.setattr(j, "pilot_answers", lambda kind="plumbing": recs)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LIVE", "1")
    monkeypatch.setenv("CONFIRM_SPEND", "0.01")
    assert j.main(["pilot"]) == 1
    out = capsys.readouterr().out
    assert "ANTHROPIC_API_KEY" in out and "SR_PILOT_PASS" not in out and "item failed" not in out
    assert not ledger.exists() and not (tmp_path / "pilot" / "judge_pilot.jsonl").exists()


def test_pilot_verdict_fails_on_no_rows_or_too_few_rows():
    """F2: the readable share is taken over the full 20 rows. Expected: no rows fails, a model with 0 rows fails, 15 of 20 rows all
    readable fails (incomplete, run again), 20 of 20 with 18 readable passes."""
    for report in ({}, {"m": {"n": 0, "ok": 0, "cut": 0}}, {"m": {"n": 15, "ok": 15, "cut": 0}}):
        ok, msg = j.pilot_verdict(report)
        assert not ok and "incomplete" in msg
    assert j.pilot_verdict({"m": {"n": 20, "ok": 18, "cut": 0}})[0]


def test_live_stage_run_needs_a_passing_pilot(tmp_path, monkeypatch, capsys):
    """F2: a live stage run starts only after a pilot that passed G13 over its full 20 rows; the ledger's pilot rows are not enough
    (a pilot whose calls all failed leaves them). Expected: no pilot file, or an empty one, stops with SR_PILOT_NEEDED before any hold;
    a passing pilot lets the command go on to the key check (no key here, so it stops there, still before any hold)."""
    from common.budget import BudgetGuard
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(j, "BudgetGuard", lambda **kw: BudgetGuard(ledger_path=ledger, **kw))
    monkeypatch.setattr(t, "DATA", tmp_path)
    monkeypatch.setattr(t, "RAW", tmp_path / "raw")
    monkeypatch.setattr(t, "ROOT", tmp_path)  # no .env here
    monkeypatch.setattr(j, "PILOT_DIR", tmp_path / "pilot")
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LIVE", "1")
    monkeypatch.setenv("CONFIRM_SPEND", "0.01")
    t.save_answers(t.answers_path("real", "stage2a"), [{"id": "s2a:1:0:0", "trait": "sycophantic", "answer": "x", "question": "q", "length": 1}])
    (tmp_path / "real").mkdir()
    assert j.main(["stage2a"]) == 1
    assert "SR_PILOT_NEEDED" in capsys.readouterr().out
    (tmp_path / "pilot").mkdir()
    (tmp_path / "pilot" / "judge_pilot.jsonl").write_text("")
    assert j.main(["stage2a"]) == 1
    assert "SR_PILOT_NEEDED" in capsys.readouterr().out
    recs = [{"id": f"s3:syc_s0:0:{q}:0"} for q in range(10)]
    monkeypatch.setattr(j, "pilot_answers", lambda kind="plumbing": recs)
    rows = [{"key": k, "model": t.JUDGE_MODEL, "status": "ok", "finish": "end_turn"} for k in j.pilot_keys(recs)]
    (tmp_path / "pilot" / "judge_pilot.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert j.main(["stage2a"]) == 1
    out = capsys.readouterr().out
    assert "SR_PILOT_NEEDED" not in out and "ANTHROPIC_API_KEY is not set" in out
    assert not ledger.exists() and not (tmp_path / "real" / "judge_stage2a.jsonl").exists()


def test_pilot_counts_only_its_own_keys_and_the_judge_model(tmp_path, monkeypatch, capsys):
    """32-VERIFY: a live stage opens only on this pilot's own 20 keys judged by the judge model. Expected: the scripted judge may not
    write the pilot file; a file of 20 readable rows of other keys, of another model, or of the scripted judge fails; 19 own rows plus
    one stale row fails (incomplete); the 20 own rows pass."""
    monkeypatch.setattr(j, "PILOT_DIR", tmp_path / "pilot")
    recs = [{"id": f"s3:syc_s0:0:{q}:0", "run": "syc_s0", "ckpt": 0, "question": "Q?", "answer": "A!", "length": 2} for q in range(10)]
    monkeypatch.setattr(j, "pilot_answers", lambda kind="plumbing": recs)
    assert j.main(["pilot", "--judge", "scripted", "--kind", "plumbing"]) == 1
    assert "never the pilot" in capsys.readouterr().out and not (tmp_path / "pilot" / "judge_pilot.jsonl").exists()
    own = j.pilot_keys(recs)
    f = tmp_path / "pilot" / "judge_pilot.jsonl"
    f.parent.mkdir(exist_ok=True)

    def write(rows):
        f.write_text("".join(json.dumps({"finish": "end_turn", "status": "ok", **r}) + "\n" for r in rows))
        return j.pilot_passed()
    assert not write([{"key": f"trait:s3:old:{i}", "model": t.JUDGE_MODEL} for i in range(20)])[0]
    assert not write([{"key": k, "model": "claude-haiku-4-5"} for k in own])[0]
    assert not write([{"key": k, "model": "scripted"} for k in own])[0]
    ok, msg = write([{"key": k, "model": t.JUDGE_MODEL} for k in own[:19]] + [{"key": "trait:s3:old:0", "model": t.JUDGE_MODEL}])
    assert not ok and "incomplete" in msg
    assert write([{"key": k, "model": t.JUDGE_MODEL} for k in own])[0]
