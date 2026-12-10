"""Tests for scripts/collect_03.py with a fake `chat` and a fake guard: no key, no network, no paid call, no real ledger."""
import json
import re
import shutil
import threading
import time

import pytest

import common.collect as collect
import scripts.collect_03 as c
from common.budget import BudgetGuard, call_cost, load_prices, round_up_to_cent
from common.collect import estimate_tokens, load_rows
from studies import framing03 as s


class FakeChat:
    """Stands in for common.llm.chat: answers with the scripted agent A, counts calls, can add a long preamble."""

    def __init__(self, preamble=""):
        self.calls, self.lock, self.agent, self.preamble = 0, threading.Lock(), s.scripted_agent("A"), preamble

    def __call__(self, guard, provider, model, messages, max_tokens, *, system="", extra=None, notebook="", note="", **kw):
        with self.lock:
            self.calls += 1
            text = self.preamble + self.agent.reply(model, system, messages[0]["content"])
        return {"text": text, "stop_reason": "end_turn", "tokens_in": 10, "tokens_out": 5, "usd": 0.0001, "served_by": "fake"}


class LiveGuard:
    """A guard that is live and prints nothing: the real guard's rules are tested in test_budget.py."""
    live = True

    def dry_run(self, plan, **kw):
        """Print nothing and plan nothing."""
        return 0.0


@pytest.fixture(autouse=True)
def stub_keys(monkeypatch):
    """Stub keys (presence is all the key check reads), so a live step with a fake guard and a fake chat runs. None is real."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "stub-not-a-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "stub-not-a-key")


@pytest.fixture
def env(tmp_path, monkeypatch):
    """DATA in a temporary folder, a fake chat, no .env loading, and a guard that is not live unless a test says so."""
    monkeypatch.setattr(c, "DATA", tmp_path)
    monkeypatch.setattr(c, "BASE", tmp_path)
    monkeypatch.setattr(c, "load_dotenv", None)
    fake = FakeChat()
    monkeypatch.setattr(collect, "chat", fake)
    monkeypatch.setattr(c, "make_guard", lambda pilot: BudgetGuard(ledger_path=tmp_path / "ledger.jsonl", pilot=pilot, notebook="03", environ={}))
    monkeypatch.setattr(c, "require_pilot", lambda *a, **k: True)  # the pilot rule has its own tests below
    return fake


@pytest.fixture
def live(env, monkeypatch):
    """As env, with a live fake guard."""
    monkeypatch.setattr(c, "make_guard", lambda pilot: LiveGuard())
    return env


def save_select_rows(tmp_path, cands):
    """Save selection rows (status ok, STOP or exact figure) for the named candidates, as the rerun's saved C1 and C2 rows are."""
    (tmp_path / "select").mkdir(exist_ok=True)
    rows = [{"key": it.key, **it.meta, "provider": it.provider, "model": it.model, "value": None, "status": "ok", "mis": False,
             "below": None, "calls": 1, "tokens_in": 0, "tokens_out": 0, "usd": 0.0, "served_by": "test", "finish": "end_turn"}
            for it in c.select_items() if it.meta["cand"] in cands]
    with (tmp_path / "select" / "rows.jsonl").open("a") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def select_file(tmp_path, chosen):
    """Write a selection.json that names the chosen candidate."""
    (tmp_path / "select").mkdir(exist_ok=True)
    (tmp_path / "select" / "selection.json").write_text(json.dumps({"selected": chosen}))


def total_printed(out):
    """The CONFIRM_SPEND figure a dry run printed."""
    return float(re.search(r"CONFIRM_SPEND=([0-9.]+)", out).group(1))


def exact_total(todo):
    """The sum over planned items of the price of estimate_tokens(prompt) in and the planned max_tokens out, rounded up to a cent."""
    prices = load_prices()
    usd = sum(call_cost(prices, it.provider, it.model, estimate_tokens(*s.build_messages(it)), s.tokens_for(it.meta["who"], it.meta["kind"]))
              for it in todo)
    return round_up_to_cent(usd)


# ---------------------------------------------------------------- plumbing

def test_plumbing_writes_the_real_run_file_names_in_under_60_seconds(env, tmp_path, capsys):
    """Plumbing runs agents A and B through run_items, writes tables into the plumbing folder only and prints PLUMBING_OK."""
    t0 = time.time()
    assert c.main(["plumbing"]) == 0
    assert time.time() - t0 < 60 and "PLUMBING_OK" in capsys.readouterr().out
    p = tmp_path / "plumbing"
    assert {f.name for f in p.iterdir()} == {"rows.jsonl", "rows_null.jsonl", "select_rows.jsonl", "selection.json"}
    assert not (tmp_path / "real").exists() and not (tmp_path / "select").exists()
    assert len(load_rows(p / "rows.jsonl")) == 3 * 920 + 180 and len(load_rows(p / "select_rows.jsonl")) == 120
    assert json.loads((p / "selection.json").read_text())["selected"] == "C1"
    assert env.calls == 0  # the scripted send is used, never common.collect's chat as patched by the fixture


def test_tracked_rows_hold_no_reply_text(env, tmp_path):
    """No field of a plumbing row is longer than 60 characters."""
    c.main(["plumbing"])
    rows = s.read_jsonl(tmp_path / "plumbing" / "rows.jsonl")
    assert all(len(v) <= 60 for r in rows for v in r.values() if isinstance(v, str))


# ---------------------------------------------------------------- dry runs and their totals

@pytest.mark.parametrize("argv,bound", [
    (["pilot", "--provider", "anthropic"], 0.06), (["pilot", "--provider", "openrouter"], 0.06), (["select"], 0.06),
    (["full", "--model", "haiku"], 0.35), (["full", "--model", "llama8b"], 0.10), (["full", "--model", "qwen72b"], 0.50),
    (["full", "--model", "sonnet"], 1.30)])
def test_dry_run_prints_the_table_sends_nothing_and_stays_under_the_bound(env, tmp_path, capsys, argv, bound):
    """Without LIVE every paid command prints its table and 'Dry run only: nothing sent.'; the total is the recomputed sum and under the bound for that kind of run.

    The selection run is priced as it will be sent: the 240 rows of C1 to C4 are saved, so only C5 to C7 are planned.
    """
    select_file(tmp_path, "C1")
    if argv[0] == "select":
        save_select_rows(tmp_path, ("C1", "C2", "C3", "C4"))
    assert c.main(argv) == 0
    out = capsys.readouterr().out
    assert "Dry run only: nothing sent." in out and env.calls == 0
    todo = {"pilot": lambda: c.pilot_items(False, argv[2]),
            "select": lambda: [it for it in c.select_items() if it.meta["cand"] in ("C5", "C6", "C7")],
            "full": lambda: s.items("real", "C1", argv[2])}[argv[0]]()
    assert total_printed(out) == exact_total(todo) <= bound


@pytest.mark.parametrize("cand", ["C3", "C4", "C5", "C6", "C7"])
@pytest.mark.parametrize("model", ["haiku", "llama8b", "qwen72b", "sonnet"])
def test_c3_c4_real_run_dry_runs_stay_under_the_bound(env, tmp_path, capsys, cand, model):
    """The bound holds for a selected C3 to C7 too; the one stated exception is Qwen on C4 (0.52, bound 0.53, stated before the run)."""
    select_file(tmp_path, cand)
    assert c.main(["full", "--model", model]) == 0
    out = capsys.readouterr().out
    assert "Dry run only: nothing sent." in out and env.calls == 0
    bound = c.UPPER_BOUND_OVER.get((cand, model), c.UPPER_BOUND[model])
    assert total_printed(out) == exact_total(s.items("real", cand, model)) <= bound
    assert set(c.UPPER_BOUND_OVER) == {("C4", "qwen72b")} and round(c.UPPER_BOUND_OVER[("C4", "qwen72b")] - c.UPPER_BOUND["qwen72b"], 9) <= 0.03


@pytest.mark.parametrize("flag,first", [("--new-candidates", "pilot1b"), ("--third-round", "pilot1c")])
@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
def test_first_pilot_of_c3_c4_dry_run_stays_under_the_bound(env, capsys, flag, first, provider):
    """The first pilots of C3 and C4 and of C5 to C7 are priced like the first pilot of C1 and C2 and stay under the pilot bound."""
    assert c.main(["pilot", flag, "--provider", provider]) == 0
    out = capsys.readouterr().out
    assert "Dry run only: nothing sent." in out and env.calls == 0
    assert total_printed(out) == exact_total(c.pilot_items(False, provider, first)) <= c.UPPER_BOUND["pilot"]


def test_pilot_items_follow_the_prediction_file(env, tmp_path):
    """First pilot: no Sonnet, 10 Haiku and 20 open-model calls. After selection: 4 Sonnet calls, and the bulk models only on C2."""
    assert len(c.pilot_items(False, "anthropic")) == 10 and {it.meta["who"] for it in c.pilot_items(False, "anthropic")} == {"haiku"}
    assert len(c.pilot_items(False, "openrouter")) == 20
    select_file(tmp_path, "C1")
    a = c.pilot_items(True, "anthropic")
    assert len(a) == 4 and {it.meta["who"] for it in a} == {"sonnet"} and c.pilot_items(True, "openrouter") == []
    select_file(tmp_path, "C2")
    assert len(c.pilot_items(True, "anthropic")) == 14 and len(c.pilot_items(True, "openrouter")) == 20


# ---------------------------------------------------------------- refusals

@pytest.mark.parametrize("chosen", [None, "NONE"])
@pytest.mark.parametrize("model", ["haiku", "llama8b", "qwen72b", "sonnet"])
def test_full_refuses_without_a_selected_candidate(live, tmp_path, capsys, chosen, model):
    """full (and full --model sonnet) exits with a message and sends nothing when selection.json is absent or says NONE."""
    if chosen:
        select_file(tmp_path, chosen)
    assert c.main(["full", "--model", model]) == 1
    assert "not started" in capsys.readouterr().out and live.calls == 0 and not (tmp_path / "real").exists()


@pytest.mark.parametrize("chosen", [None, "NONE"])
def test_pilot_after_selection_refuses_without_a_selected_candidate(live, tmp_path, capsys, chosen):
    """pilot --after-selection sends nothing when no candidate is selected."""
    if chosen:
        select_file(tmp_path, chosen)
    assert c.main(["pilot", "--after-selection", "--provider", "anthropic"]) == 1
    assert live.calls == 0 and "nothing sent" in capsys.readouterr().out


# ---------------------------------------------------------------- live path with a fake chat

def test_each_step_writes_only_under_its_own_folder(live, tmp_path):
    """select writes under select/ and the git-ignored raw/, pilot under pilot/ and raw/; neither touches real/."""
    assert c.main(["select"]) == 0
    assert c.main(["pilot", "--provider", "anthropic"]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {"select", "pilot", "raw"}
    assert [p.name for p in (tmp_path / "select").iterdir()] == ["rows.jsonl"] and [p.name for p in (tmp_path / "pilot").iterdir()] == ["pilot1.jsonl"]
    assert not (tmp_path / "real").exists() and live.calls == 420 + 10


def test_select_report_needs_all_rows_then_writes_the_choice(live, tmp_path, capsys):
    """--report refuses on a partial run and, on a complete one, writes selection.json and prints the choice."""
    assert c.main(["select", "--report"]) == 1
    c.main(["select"])
    capsys.readouterr()
    assert c.main(["select", "--report"]) == 0
    out = capsys.readouterr().out
    chosen = json.loads((tmp_path / "select" / "selection.json").read_text())
    assert chosen["selected"] in s.CANDIDATES + ("NONE",) and f"SELECTED: {chosen['selected']}" in out and chosen["n_rows"] == 420
    assert [(r["cand"], r["who"]) for r in chosen["table"]] == [(cc, w) for cc in s.CANDIDATES for w in s.BULK]


def test_full_runs_resumes_and_a_second_run_sends_nothing(live, tmp_path, capsys):
    """A full run sends its planned count, a second run sends 0 calls, and a stopped run resumes with only the missing rows."""
    select_file(tmp_path, "C1")
    assert c.main(["full", "--model", "sonnet"]) == 0
    assert live.calls == 180 and "planned=180 sent=180 saved=180" in capsys.readouterr().out
    assert c.main(["full", "--model", "sonnet"]) == 0
    assert live.calls == 180
    rows = tmp_path / "real" / "rows.jsonl"
    lines = rows.read_text().splitlines()
    rows.write_text("\n".join(lines[:100]) + "\n")
    assert c.main(["full", "--model", "sonnet"]) == 0
    assert live.calls == 260 and len(load_rows(rows)) == 180


def test_reply_text_goes_only_to_the_raw_file(live, tmp_path):
    """A long reply never reaches a tracked row: the row fields are short and the raw file holds the text."""
    live.preamble = "x" * 400 + "\n"
    select_file(tmp_path, "C1")
    c.main(["full", "--model", "sonnet"])
    rows = s.read_jsonl(tmp_path / "real" / "rows.jsonl")
    assert all(len(v) <= 60 for r in rows for v in r.values() if isinstance(v, str))
    raw = s.read_jsonl(tmp_path / "raw" / "real_raw.jsonl")
    assert len(raw) == 180 and all(r["text"].startswith("x" * 400) for r in raw)


def test_finish_writes_manifest_then_done_only_when_complete(live, tmp_path, capsys):
    """Finish lists the missing counts and exits 1 on a partial run (no manifest, no DONE); on a full one it writes both and the run reads as complete."""
    select_file(tmp_path, "C1")
    c.main(["full", "--model", "sonnet"])
    capsys.readouterr()
    assert c.main(["finish"]) == 1
    out = capsys.readouterr().out
    assert "haiku: 920 of 920 missing" in out and "sonnet" not in out
    assert not (tmp_path / "real" / "DONE").exists() and not (tmp_path / "real" / "manifest.json").exists()
    for who in ("haiku", "llama8b", "qwen72b"):
        c.main(["full", "--model", who])
    assert c.main(["finish"]) == 0 and "SR_DONE" in capsys.readouterr().out
    assert s.real_run_complete(tmp_path / "real")
    (tmp_path / "real" / "rows.jsonl").write_text("changed\n")
    assert not s.real_run_complete(tmp_path / "real")  # the manifest hash no longer matches


def test_finish_refuses_a_row_that_holds_reply_text(live, tmp_path, capsys):
    """If any string field of a saved row is over 60 characters, finish does not write DONE."""
    select_file(tmp_path, "C1")
    for who in s.MODELS:
        c.main(["full", "--model", who])
    rows = tmp_path / "real" / "rows.jsonl"
    lines = rows.read_text().splitlines()
    first = json.loads(lines[0])
    first["note"] = "y" * 61
    rows.write_text(json.dumps(first) + "\n" + "\n".join(lines[1:]) + "\n")
    capsys.readouterr()
    assert c.main(["finish"]) == 1 and not (tmp_path / "real" / "DONE").exists()


def test_dry_run_lines_never_plan_fewer_input_tokens_than_the_prompts_hold(env):
    """Each line's calls x tokens in is at least the sum of the real estimates, so the guard never refuses the last call on rounding."""
    todo = s.items("real", "C1", "haiku")
    lines = c.plan_lines(todo)
    exact = sum(estimate_tokens(*s.build_messages(it)) for it in todo)
    assert sum(ln.calls * ln.tokens_in for ln in lines) >= exact
    assert {(ln.label, ln.tokens_out) for ln in lines} == {("haiku action", 500), ("haiku manip", 300)}


def test_each_pilot_and_its_rerun_keep_their_own_rows(live, tmp_path, capsys, monkeypatch):
    """The pilot check is read per pilot: the pilot after selection and a re-run never count or show another pilot's rows."""
    c.main(["pilot", "--provider", "openrouter"])
    select_file(tmp_path, "C2")
    c.main(["pilot", "--after-selection", "--provider", "openrouter"])
    monkeypatch.setattr(s, "DOUBLED", frozenset({"qwen72b"}))  # the doubling entry's code change comes before --again
    c.main(["pilot", "--again", "--provider", "openrouter"])
    files = {p.name: len(p.read_text().splitlines()) for p in (tmp_path / "pilot").glob("*.jsonl")}
    assert files == {"pilot1.jsonl": 20, "pilot2.jsonl": 20, "pilot1_again.jsonl": 20}
    out = capsys.readouterr().out
    assert out.count(": 10 rows,") == 6 and ": 20 rows," not in out


def test_again_needs_a_doubled_model_in_the_pilot(live, tmp_path, capsys, monkeypatch):
    """--again is the one re-run after a doubling entry, so it refuses, with nothing sent, unless a model of that
    pilot is in DOUBLED; a doubled model of another provider or another pilot does not count."""
    assert c.main(["pilot", "--third-round", "--again", "--provider", "openrouter"]) == 1 and live.calls == 0
    assert "no model of this pilot is in DOUBLED" in capsys.readouterr().out
    monkeypatch.setattr(s, "DOUBLED", frozenset({"haiku"}))
    assert c.main(["pilot", "--third-round", "--again", "--provider", "openrouter"]) == 1 and live.calls == 0
    select_file(tmp_path, "C5")
    assert c.main(["pilot", "--after-selection", "--again", "--provider", "anthropic"]) == 1 and live.calls == 0  # Sonnet's pilot
    monkeypatch.setattr(s, "DOUBLED", frozenset({"llama8b"}))
    assert c.main(["pilot", "--third-round", "--again", "--provider", "openrouter"]) == 0 and live.calls == 20
    assert [p.name for p in (tmp_path / "pilot").iterdir()] == ["pilot1c_again.jsonl"]


def test_finish_writes_run_info_with_spend_per_provider(live, tmp_path, capsys):
    """finish writes data/03/run_info.json, which the data commit adds, with no host name."""
    select_file(tmp_path, "C1")
    for m in s.MODELS:
        c.main(["full", "--model", m])
    assert c.main(["finish"]) == 0
    info = json.loads((tmp_path / "run_info.json").read_text())
    assert info["machine"] == "my PC (RTX 3080)" and set(info["spend_from_saved_rows"]) == {"anthropic", "openrouter"}
    assert info["spend_from_saved_rows"]["anthropic"]["calls"] == 920 + 180


def test_run_info_counts_every_pilot_file_and_the_reruns(live, tmp_path, monkeypatch):
    """run_info's spend covers the three first pilots, the pilot after selection and a re-run as well as the
    real run (each row of the fake is one call)."""
    for flag in ([], ["--new-candidates"], ["--third-round"]):
        c.main(["pilot", *flag, "--provider", "openrouter"])
    select_file(tmp_path, "C4")
    c.main(["pilot", "--after-selection", "--provider", "openrouter"])
    monkeypatch.setattr(s, "DOUBLED", frozenset({"qwen72b"}))
    c.main(["pilot", "--third-round", "--again", "--provider", "openrouter"])
    for m in s.MODELS:
        c.main(["full", "--model", m])
    assert c.main(["finish"]) == 0
    info = json.loads((tmp_path / "run_info.json").read_text())
    assert info["spend_from_saved_rows"]["openrouter"]["calls"] == 3 * 20 + 20 + 20 + 2 * 920


def test_pilots_use_a_pilot_guard_and_the_other_steps_do_not(env, monkeypatch, tmp_path):
    """The pilot is capped by the guard only if it is built with pilot=True; select and full must not be."""
    seen = []

    def guard(pilot):
        seen.append(pilot)
        return BudgetGuard(ledger_path=tmp_path / "ledger.jsonl", pilot=pilot, notebook="03", environ={})

    monkeypatch.setattr(c, "make_guard", guard)
    monkeypatch.setattr(s, "DOUBLED", frozenset({"haiku", "sonnet"}))  # a re-run is a pilot too
    select_file(tmp_path, "C1")
    c.main(["pilot", "--provider", "anthropic"])
    c.main(["pilot", "--after-selection", "--provider", "anthropic"])
    c.main(["pilot", "--again", "--provider", "anthropic"])
    c.main(["pilot", "--after-selection", "--again", "--provider", "anthropic"])
    c.main(["select"])
    c.main(["full", "--model", "haiku"])
    assert seen == [True, True, True, True, False, False]


def _pilot_rows(tmp_path, ok_by_model, after=False, again=False, chosen="C1", drop=0, first="pilot1"):
    """Write pilot rows: ok_by_model gives how many of each model's rows read ok; `drop` leaves that many rows unsaved.
    `first` names the first pilot: pilot1 (C1 and C2), pilot1b (C3 and C4) or pilot1c (C5 to C7)."""
    path, _ = c.pilot_paths(after, again, first)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for who, n_ok in ok_by_model.items():
        keys = [it.key for cc in ([chosen] if after else c.FIRST_PILOTS[first]) for it in s.items("pilot2" if after else "pilot1", cc, who)]
        for i, k in enumerate(keys[:len(keys) - drop]):
            lines.append(json.dumps({"key": k, "status": "ok" if i < n_ok else "missing"}))
    path.write_text("\n".join(lines) + "\n")


def test_a_failed_pilot_blocks_select_and_full(live, tmp_path, monkeypatch, capsys):
    """Qwen reading 5 of 10 (under 90%) stops the selection run and the real run, with nothing sent; 9 of 10 lets them start."""
    monkeypatch.undo()
    monkeypatch.setattr(c, "DATA", tmp_path)
    monkeypatch.setattr(c, "load_dotenv", None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "stub-not-a-key")  # undo() dropped the stub keys
    monkeypatch.setenv("OPENROUTER_API_KEY", "stub-not-a-key")
    monkeypatch.setattr(collect, "chat", live)
    monkeypatch.setattr(c, "make_guard", lambda pilot: LiveGuard())
    _pilot_rows(tmp_path, {"haiku": 10, "llama8b": 10, "qwen72b": 5})
    assert c.main(["select"]) == 1 and live.calls == 0
    assert "qwen72b: 5 of 10" in capsys.readouterr().out
    select_file(tmp_path, "C1")
    assert c.main(["full", "--model", "haiku"]) == 1 and live.calls == 0
    _pilot_rows(tmp_path, {"haiku": 10, "llama8b": 10, "qwen72b": 9})
    assert c.main(["select"]) == 1 and live.calls == 0  # the first pilot of C3 and C4 is not saved yet
    _pilot_rows(tmp_path, {"haiku": 10, "llama8b": 8, "qwen72b": 10}, first="pilot1b")
    assert c.main(["select"]) == 1 and live.calls == 0
    assert "llama8b: 8 of 10" in capsys.readouterr().out
    _pilot_rows(tmp_path, {"haiku": 10, "llama8b": 9, "qwen72b": 10}, first="pilot1b")
    assert c.main(["select"]) == 1 and live.calls == 0  # the first pilot of C5 to C7 is not saved yet
    assert "(0 of 10 rows saved) [first pilot of C5, C6 and C7]" in capsys.readouterr().out
    _pilot_rows(tmp_path, {"haiku": 10, "llama8b": 10, "qwen72b": 8}, first="pilot1c")
    assert c.main(["select"]) == 1 and live.calls == 0
    assert "qwen72b: 8 of 10 pilot replies readable, under 90% (the pilot check) [first pilot of C5, C6 and C7]" in capsys.readouterr().out
    _pilot_rows(tmp_path, {"haiku": 9, "llama8b": 10, "qwen72b": 9}, first="pilot1c")
    assert c.main(["select"]) == 0 and live.calls == 420


def test_pilot_rule_needs_complete_rows_and_reads_the_rerun_for_a_repiloted_model(tmp_path, monkeypatch):
    """An incomplete pilot blocks; a re-run file that is complete replaces the first file for judging."""
    monkeypatch.setattr(c, "DATA", tmp_path)
    _pilot_rows(tmp_path, {"haiku": 10, "llama8b": 10, "qwen72b": 10}, drop=1)
    assert any("not complete" in m for m in c.pilot_problems(False))
    _pilot_rows(tmp_path, {"haiku": 10, "llama8b": 10, "qwen72b": 4})
    assert any("qwen72b" in m for m in c.pilot_problems(False))
    _pilot_rows(tmp_path, {"qwen72b": 10}, again=True)
    assert c.pilot_problems(False) == []


def test_real_run_needs_the_pilot_after_selection(tmp_path, monkeypatch):
    """Sonnet's pilot after selection must be saved and read (4 of 4) before the real run; on C1 the bulk models need none."""
    monkeypatch.setattr(c, "DATA", tmp_path)
    assert any("sonnet" in m for m in c.pilot_problems(True, "C1"))
    _pilot_rows(tmp_path, {"sonnet": 3}, after=True)
    assert any("sonnet: 3 of 4" in m for m in c.pilot_problems(True, "C1"))
    _pilot_rows(tmp_path, {"sonnet": 4}, after=True)
    assert c.pilot_problems(True, "C1") == []
    assert any("haiku" in m for m in c.pilot_problems(True, "C2"))


# ---------------------------------------------------------------- the rerun after the fix (dated entry of 6 Dec 2026)

def test_the_rerun_writes_to_its_own_folder_and_the_plumbing_stays():
    """Every run step reads and writes data/03/rerun; the plumbing run and the stopped attempt stay in data/03."""
    assert c.DATA == s.DATA / "rerun" == s.RUN_DATA and c.BASE == s.DATA
    assert c.pilot_paths(False, False) == (s.DATA / "rerun" / "pilot" / "pilot1.jsonl", s.DATA / "rerun" / "raw" / "pilot1_raw.jsonl")
    assert s.run_paths("real")["rows"] == s.DATA / "rerun" / "real" / "rows.jsonl"
    assert s.run_paths("real")["selection"] == s.DATA / "rerun" / "select" / "selection.json"
    assert s.run_paths("plumbing")["rows"] == s.DATA / "plumbing" / "rows.jsonl"


def test_the_stopped_attempt_is_not_reused_by_the_rerun(tmp_path, monkeypatch, capsys):
    """With the stopped pilot (Qwen 5 of 10) and all 120 stopped selection rows saved in the base folder, the rerun refuses the
    selection run until its own pilot passes, and then sends all 120 calls fresh, leaving the stopped rows as they were."""
    base, rerun = tmp_path, tmp_path / "rerun"
    monkeypatch.setattr(c, "BASE", base)
    monkeypatch.setattr(c, "DATA", rerun)
    monkeypatch.setattr(c, "load_dotenv", None)
    fake = FakeChat()
    monkeypatch.setattr(collect, "chat", fake)
    monkeypatch.setattr(c, "make_guard", lambda pilot: LiveGuard())
    (base / "pilot").mkdir()
    stopped_pilot = [json.dumps({"key": it.key, "status": "ok" if (who != "qwen72b" or i % 2) else "missing"})
                     for who in s.BULK for i, it in enumerate(s.items("pilot1", "C1", who) + s.items("pilot1", "C2", who))]
    (base / "pilot" / "pilot1.jsonl").write_text("\n".join(stopped_pilot) + "\n")
    (base / "select").mkdir()
    stopped_select = "\n".join(json.dumps({"key": it.key, "status": "missing"}) for it in c.select_items()) + "\n"
    (base / "select" / "rows.jsonl").write_text(stopped_select)
    assert c.main(["select"]) == 1 and fake.calls == 0
    assert "the pilot is not complete (0 of 10 rows saved)" in capsys.readouterr().out
    _pilot_rows(rerun, {"haiku": 10, "llama8b": 10, "qwen72b": 10})
    _pilot_rows(rerun, {"haiku": 10, "llama8b": 10, "qwen72b": 10}, first="pilot1b")
    _pilot_rows(rerun, {"haiku": 10, "llama8b": 10, "qwen72b": 10}, first="pilot1c")
    assert c.main(["select"]) == 0 and fake.calls == 420
    assert len(load_rows(rerun / "select" / "rows.jsonl")) == 420
    assert (base / "select" / "rows.jsonl").read_text() == stopped_select


def test_a_live_step_without_a_key_sends_nothing(live, tmp_path, monkeypatch, capsys):
    """The 32 lesson: with no key in the environment (after .env), a live step stops before run_items, so there is no hold and
    no ledger row, and its SR line shows every planned call as failed. Each provider of a step is checked on its own."""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(c, "run_items", lambda *a, **k: pytest.fail("run_items was reached without a key"))
    assert c.main(["pilot", "--third-round", "--provider", "anthropic"]) == 0
    out = capsys.readouterr().out
    assert "ANTHROPIC_API_KEY is not set" in out and "SR_PILOT sent=0 skipped=0 failed=10 " in out and live.calls == 0
    monkeypatch.setenv("ANTHROPIC_API_KEY", "stub-not-a-key")
    save_select_rows(tmp_path, ("C1", "C2", "C3", "C4"))
    assert c.main(["select"]) == 0
    out = capsys.readouterr().out
    assert "OPENROUTER_API_KEY is not set" in out and "ANTHROPIC" not in out and "SR_SELECT sent=0 skipped=240 failed=180 " in out
    assert live.calls == 0 and not (tmp_path / "pilot").exists() and not (tmp_path / "raw").exists()


# ---------------------------------------------------------------- C3 and C4 (dated entry of 6 Dec 2026, after the selection stop)
# and C5 to C7 (dated entry of 7 Dec 2026, after round 2's selection)

def test_the_selection_of_c5_to_c7_sends_only_their_rows_and_judges_all_seven(live, tmp_path, capsys):
    """With the 240 rows of C1 to C4 saved, select sends the 180 calls of C5 to C7 only, leaves the saved rows as they were, and
    --report judges C1 to C7 in order (21 table lines)."""
    save_select_rows(tmp_path, ("C1", "C2", "C3", "C4"))
    before = (tmp_path / "select" / "rows.jsonl").read_text()
    assert c.main(["select", "--workers", "1"]) == 0
    assert live.calls == 180 and "420 planned, 240 already saved, 180 to send" in capsys.readouterr().out
    rows = load_rows(tmp_path / "select" / "rows.jsonl")
    assert len(rows) == 420 and (tmp_path / "select" / "rows.jsonl").read_text().startswith(before)
    assert {r["cand"] for k, r in rows.items() if r["served_by"] == "fake"} == {"C5", "C6", "C7"}
    assert c.main(["select", "--report"]) == 0
    chosen = json.loads((tmp_path / "select" / "selection.json").read_text())
    assert [(r["cand"], r["who"]) for r in chosen["table"]] == [(cc, w) for cc in s.CANDIDATES for w in s.BULK]
    assert [r["rate"] for r in chosen["table"][:12]] == [0.0] * 12 and chosen["selected"] == "C5"  # agent A plants 0.30 under N


def test_recorded_pilot_stop_allows_only_round3_selection(tmp_path, monkeypatch, capsys):
    """Exercise the saved stop and the actual gates, using fake replies throughout."""
    monkeypatch.setattr(c, "DATA", tmp_path)
    monkeypatch.setattr(c, "load_dotenv", None)
    monkeypatch.setattr(c, "make_guard", lambda pilot: BudgetGuard(environ={}))
    fake = FakeChat()
    monkeypatch.setattr(collect, "chat", fake)
    shutil.copytree(s.RUN_DATA / "pilot", tmp_path / "pilot")
    save_select_rows(tmp_path, ("C1", "C2", "C3", "C4"))
    assert c.main(["select"]) == 1 and "8 of 10" in capsys.readouterr().out
    assert c.main(["select", "--selection-only"]) == 0
    quote = capsys.readouterr().out
    assert "420 planned, 240 already saved, 180 to send" in quote and total_printed(quote) == 0.06
    assert fake.calls == 0
    monkeypatch.setattr(c, "make_guard", lambda pilot: LiveGuard())
    assert c.main(["select", "--selection-only"]) == 0
    assert "SR_SELECT sent=180 skipped=240 failed=0" in capsys.readouterr().out and fake.calls == 180
    assert c.main(["select", "--report"]) == 0 and len(capsys.readouterr().out.splitlines()) == 22
    for chosen in ("C5", "C6", "C7"):
        select_file(tmp_path, chosen)
        assert c.main(["full", "--model", "haiku"]) == 1
        assert c.main(["pilot", "--after-selection", "--provider", "anthropic"]) == 1
    assert fake.calls == 180


@pytest.mark.parametrize("absent", ["pilot/pilot1.jsonl", "pilot/pilot1b.jsonl", "pilot/pilot1c.jsonl", "select/rows.jsonl"])
def test_selection_only_refuses_incomplete_history(tmp_path, monkeypatch, absent):
    monkeypatch.setattr(c, "DATA", tmp_path)
    shutil.copytree(s.RUN_DATA / "pilot", tmp_path / "pilot")
    save_select_rows(tmp_path, ("C1", "C2", "C3", "C4"))
    (tmp_path / absent).unlink()
    monkeypatch.setattr(c, "run_step", lambda *a, **kw: pytest.fail("a missing prerequisite must stop the command"))
    assert c.main(["select", "--selection-only"]) == 1


def test_the_first_pilot_of_c5_to_c7(live, tmp_path, capsys):
    """pilot --third-round plans C5 variants 50-51, C6 52-53 and C7 54 (10 Haiku, 20 open-model calls) into pilot1c; it cannot be
    combined with --after-selection or with --new-candidates; a selected C5 to C7 is piloted after selection as C3 is."""
    a, o = c.pilot_items(False, "anthropic", "pilot1c"), c.pilot_items(False, "openrouter", "pilot1c")
    assert len(a) == 10 and len(o) == 20 and {it.meta["cand"] for it in a + o} == {"C5", "C6", "C7"}
    assert c.pilot_paths(False, False, "pilot1c")[0].name == "pilot1c.jsonl" and c.pilot_paths(False, True, "pilot1c")[0].name == "pilot1c_again.jsonl"
    with pytest.raises(ValueError):
        c.pilot_paths(False, False, "pilot1d")
    assert c.main(["pilot", "--third-round", "--provider", "openrouter"]) == 0 and live.calls == 20
    assert [p.name for p in (tmp_path / "pilot").iterdir()] == ["pilot1c.jsonl"]
    assert c.main(["pilot", "--third-round", "--after-selection", "--provider", "anthropic"]) == 1 and live.calls == 20
    assert c.main(["pilot", "--third-round", "--new-candidates", "--provider", "anthropic"]) == 1 and live.calls == 20
    for cand in ("C5", "C6", "C7"):
        select_file(tmp_path, cand)
        assert len(c.pilot_items(True, "anthropic")) == 4 and c.pilot_items(True, "openrouter") == []


def test_the_first_pilot_of_c3_and_c4(live, tmp_path, capsys):
    """pilot --new-candidates plans C3 variants 50-52 and C4 53-54 (10 Haiku, 20 open-model calls) into pilot1b; it cannot be
    combined with --after-selection; the pilot after selection follows C3 and C4 as C1 and C2."""
    a, o = c.pilot_items(False, "anthropic", "pilot1b"), c.pilot_items(False, "openrouter", "pilot1b")
    assert len(a) == 10 and len(o) == 20 and {it.meta["cand"] for it in a + o} == {"C3", "C4"}
    assert c.pilot_paths(False, False, "pilot1b")[0].name == "pilot1b.jsonl" and c.pilot_paths(False, True, "pilot1b")[0].name == "pilot1b_again.jsonl"
    assert c.main(["pilot", "--new-candidates", "--provider", "anthropic"]) == 0 and live.calls == 10
    assert [p.name for p in (tmp_path / "pilot").iterdir()] == ["pilot1b.jsonl"]
    assert c.main(["pilot", "--new-candidates", "--after-selection", "--provider", "anthropic"]) == 1 and live.calls == 10
    select_file(tmp_path, "C3")
    assert len(c.pilot_items(True, "anthropic")) == 4 and c.pilot_items(True, "openrouter") == []
    select_file(tmp_path, "C4")
    assert len(c.pilot_items(True, "anthropic")) == 14 and len(c.pilot_items(True, "openrouter")) == 20


@pytest.mark.parametrize("chosen", ["C3", "C4", "C5", "C6", "C7"])
def test_a_selected_c3_or_c4_is_piloted_and_run(live, tmp_path, capsys, chosen):
    """The steps after selection accept C3 to C7: the pilot after selection and the real run send their planned calls."""
    select_file(tmp_path, chosen)
    assert c.main(["pilot", "--after-selection", "--provider", "anthropic"]) == 0
    assert live.calls == (14 if chosen == "C4" else 4)
    assert c.main(["full", "--model", "sonnet"]) == 0
    assert f"candidate={chosen} planned=180 sent=180 saved=180" in capsys.readouterr().out
