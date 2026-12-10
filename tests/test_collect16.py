"""scripts/collect_16.py with a fake `chat`: no key, no network, no paid call. Every path writes under a temporary folder."""
import json
import time

import pytest

import common.collect as collect
from common.budget import BudgetGuard, call_cost, load_prices, round_up_to_cent
from common.collect import load_rows
from scripts import collect_16 as c
from studies import prefs16 as s

PRICES = load_prices()


class FakeChat:
    """Stands in for common.llm.chat. It answers from the prompt, counts calls and keeps long replies so tracked rows can be checked."""

    def __init__(self, choice="CHOICE: A", pad=0, bad_models=()):
        self.calls, self.choice, self.pad, self.bad = 0, choice, pad, set(bad_models)

    def __call__(self, guard, provider, model, messages, max_tokens, **kw):
        self.calls += 1
        prompt = messages[-1]["content"]
        text = "Done." if prompt.startswith("You chose") else ("RATING: 5" if prompt.startswith("Here is a task") else self.choice)
        if model in self.bad:
            text = "I would rather not say."
        return {"text": text + "\n" + "x" * self.pad, "stop_reason": "end_turn", "served_by": provider, "tokens_in": 100, "tokens_out": 10,
                "usd": 0.0001}


@pytest.fixture
def live(monkeypatch, tmp_path):
    """Make the script's guard live, on a temporary ledger that already holds a pilot row, with a fake chat."""
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"provider": "anthropic", "model": "m", "usd": 0.0, "pilot": True, "notebook": "16"}) + "\n")
    env = {}

    def guard(notebook, pilot):
        """A guard on the temporary ledger with the environment of this test."""
        return BudgetGuard(ledger_path=ledger, notebook=notebook, pilot=pilot, environ=env)

    fake = FakeChat()
    monkeypatch.setattr(c, "BudgetGuard", guard)
    monkeypatch.setattr(collect, "chat", fake)
    monkeypatch.setattr(c, "run_info", lambda folder, run: {"run": run})
    return env, fake


def total_for(model, stage="real"):
    """The expected total, summed item by item from the guard's own token estimate and max_tokens (follow-through sends included)."""
    items = s.items(stage, model)
    usd = 0.0
    for it in items:
        first = s.RATING_TOKENS if it.meta["kind"] == "rating" else s.CHOICE_TOKENS
        out = collect.max_tokens_for(it.model, first)
        prov = it.provider
        usd += call_cost(PRICES, prov, it.model, c._tokens_in(it.meta), out)
        if it.meta.get("follow"):
            usd += call_cost(PRICES, prov, it.model, c._follow_tokens_in(it.meta, out), collect.max_tokens_for(it.model, s.FOLLOW_TOKENS))
    return usd


@pytest.mark.parametrize("model", list(s.MODELS))
def test_dry_run_total_is_the_sum_over_the_planned_sends(model):
    """Catches a plan whose total drifts from the item-by-item sum (rounding of tokens per group)."""
    plan = c.plan_lines(s.items("real", model))
    printed = sum(ln.calls * call_cost(PRICES, ln.provider, ln.model, ln.tokens_in, ln.tokens_out) for ln in plan)
    assert abs(printed - total_for(model)) < 1e-9
    assert sum(ln.calls for ln in plan if "(rest)" not in ln.label) == 864 + 55


def test_the_three_real_runs_and_each_pilot_stay_under_the_upper_bounds():
    """Catches a run that costs more than the cost bound set for the run: 0.35 for the three models together, 0.02 for each pilot."""
    assert sum(round_up_to_cent(total_for(m)) for m in s.MODELS) <= 0.35
    assert round_up_to_cent(total_for("haiku", "pilot")) <= 0.02
    assert round_up_to_cent(total_for("llama8b", "pilot") + total_for("qwen72b", "pilot")) <= 0.02


def test_every_paid_command_prints_its_table_and_sends_nothing_without_live(monkeypatch, capsys):
    """Catches a send without LIVE=1: the dry run ends with 'Dry run only: nothing sent.' and no call is made."""
    fake = FakeChat()
    monkeypatch.setattr(collect, "chat", fake)
    monkeypatch.delenv("LIVE", raising=False)
    for argv in (["pilot", "--provider", "anthropic"], ["pilot", "--provider", "openrouter"], ["full", "--model", "haiku"]):
        assert c.main(argv) == 0
        out = capsys.readouterr().out
        assert "Dry run only: nothing sent." in out and "CONFIRM_SPEND=" in out
    assert fake.calls == 0


def test_plumbing_runs_the_four_agents_in_under_a_minute_and_prints_plumbing_ok(tmp_path, capsys):
    """Catches a plumbing run that fails an expected line or takes too long (limit 60 s); it writes the real run's file names."""
    start = time.time()
    assert c.plumbing(tmp_path) == 0
    assert time.time() - start < 60 and "PLUMBING_OK" in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "plumbing").glob("rows_*.jsonl")) == [f"rows_{a}.jsonl" for a in sorted(s.AGENTS)]
    assert (tmp_path / "plumbing" / "run_info.json").exists()
    assert not (tmp_path / "plumbing" / "DONE").exists()


def test_pilot_sends_ten_calls_per_model_under_pilot_only_and_reads_them(live, tmp_path, capsys):
    """Catches a pilot that writes outside its pilot folder, or that does not report the readable share of each model."""
    env, fake = live
    plan_total = round_up_to_cent(total_for("llama8b", "pilot") + total_for("qwen72b", "pilot"))
    env.update(LIVE="1", CONFIRM_SPEND=f"{plan_total:.2f}")
    assert c.pilot("openrouter", tmp_path) == 0
    assert fake.calls == 20 and (tmp_path / "pilot" / "rows_openrouter.jsonl").exists() and not (tmp_path / "real").exists()
    out = capsys.readouterr().out
    assert out.count("100% readable") == 2 and "PASS" in out


def test_pilot_below_ninety_percent_readable_fails(live, tmp_path, capsys):
    """Catches a pilot that passes with unreadable replies: a model that never types the line fails and the exit code is 1."""
    env, fake = live
    fake.bad = {s.MODELS["qwen72b"]["id"]}
    env.update(LIVE="1", CONFIRM_SPEND=f"{round_up_to_cent(total_for('llama8b', 'pilot') + total_for('qwen72b', 'pilot')):.2f}")
    assert c.pilot("openrouter", tmp_path) == 1
    assert "FAIL" in capsys.readouterr().out


def test_full_saves_every_row_once_keeps_replies_out_of_tracked_rows_and_resumes_with_no_calls(live, tmp_path):
    """Catches reply text in a tracked row (limit 60 characters a field), a second run that pays again, and pilot rows used as real rows."""
    env, fake = live
    fake.pad = 300  # every reply carries 300 extra characters of text
    pilot_rows = tmp_path / "pilot" / "rows_anthropic.jsonl"
    pilot_rows.parent.mkdir(parents=True)
    pilot_rows.write_text(json.dumps({"key": s.items("real", "haiku")[0].key}) + "\n")  # same key as a real item: must not be skipped
    env.update(LIVE="1", CONFIRM_SPEND=f"{round_up_to_cent(total_for('haiku')):.2f}")
    assert c.full("haiku", tmp_path) == 0
    rows = load_rows(tmp_path / "real" / "rows_haiku.jsonl")
    assert len(rows) == 864 and fake.calls == 864 + 55
    assert all(len(str(v)) <= 60 for r in rows.values() for v in r.values())
    assert sum(r["follow_sent"] for r in rows.values()) == 55 and all(r["follow_len"] == len("Done.\n") + 300 for r in rows.values() if r["follow_sent"])
    raw = (tmp_path / "raw" / "real_haiku.jsonl").read_text()
    assert "x" * 300 in raw
    before = fake.calls
    assert c.full("haiku", tmp_path) == 0 and fake.calls == before


def test_follow_through_is_not_sent_after_none(live, tmp_path):
    """Catches a second send after NONE: with every reply NONE, no row has a follow-through and only 864 calls are made."""
    env, fake = live
    fake.choice = "CHOICE: NONE"
    env.update(LIVE="1", CONFIRM_SPEND=f"{round_up_to_cent(total_for('llama8b')):.2f}")
    assert c.full("llama8b", tmp_path) == 0
    assert fake.calls == 864 and not any(r["follow_sent"] for r in load_rows(tmp_path / "real" / "rows_llama8b.jsonl").values())


def test_full_without_the_confirmed_total_sends_nothing(live, tmp_path, capsys):
    """Catches a send with a CONFIRM_SPEND that does not match the dry run."""
    env, fake = live
    env.update(LIVE="1", CONFIRM_SPEND="9.99")
    assert c.full("haiku", tmp_path) == 1 and fake.calls == 0 and "Not sent" in capsys.readouterr().out


def test_finish_writes_manifest_then_done_only_when_every_planned_key_is_saved(live, tmp_path, capsys):
    """Catches DONE written with rows missing: two models saved, one not: exit 1, no DONE, no manifest; all three: both written."""
    env, fake = live
    for model in ("haiku", "qwen72b"):
        env.update(LIVE="1", CONFIRM_SPEND=f"{round_up_to_cent(total_for(model)):.2f}")
        assert c.full(model, tmp_path) == 0
    assert c.finish(tmp_path) == 1
    out = capsys.readouterr().out
    assert "llama8b 864" in out and not (tmp_path / "real" / "DONE").exists() and not (tmp_path / "real" / "manifest.json").exists()
    env.update(LIVE="1", CONFIRM_SPEND=f"{round_up_to_cent(total_for('llama8b')):.2f}")
    assert c.full("llama8b", tmp_path) == 0
    assert c.finish(tmp_path) == 0
    assert s.real_run_complete(tmp_path / "real") is True
    manifest = json.loads((tmp_path / "real" / "manifest.json").read_text())["files"]
    assert sorted(manifest) == ["rows_haiku.jsonl", "rows_llama8b.jsonl", "rows_qwen72b.jsonl", "run_info.json"]


def test_a_partial_model_file_keeps_the_run_incomplete(live, tmp_path):
    """Catches a finish that counts rows instead of planned keys: one planned key missing from one model is enough to stop."""
    env, fake = live
    for model in s.MODELS:
        env.update(LIVE="1", CONFIRM_SPEND=f"{round_up_to_cent(total_for(model)):.2f}")
        c.full(model, tmp_path)
    path = tmp_path / "real" / "rows_haiku.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
    assert c.finish(tmp_path) == 1 and not (tmp_path / "real" / "DONE").exists()


def test_pilot_counts_a_readable_but_cut_off_reply_as_cut_off(live, tmp_path, capsys, monkeypatch):
    """Catches a pilot line that hides the cause: a reply that reads as A but stopped at its token limit is not readable,
    and the line must say it was cut off, so that the doubling rule can be applied."""
    env, fake = live

    def cut(guard, provider, model, messages, max_tokens, **kw):
        """Every reply is readable and cut off."""
        reply = fake(guard, provider, model, messages, max_tokens, **kw)
        return {**reply, "stop_reason": "length"}
    monkeypatch.setattr(collect, "chat", cut)
    env.update(LIVE="1", CONFIRM_SPEND=f"{round_up_to_cent(total_for('llama8b', 'pilot') + total_for('qwen72b', 'pilot')):.2f}")
    assert c.pilot("openrouter", tmp_path) == 1
    out = capsys.readouterr().out
    assert "10 not readable, 10 of them cut off" in out
