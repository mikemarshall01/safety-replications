import json
import os
import signal
import stat
import subprocess
import threading
import time

import pytest

from common.budget import (BudgetError, BudgetExceeded, BudgetGuard, DryRunRequired, LiveNotEnabled, PlanLine, PodLine, call_cost,
                           load_prices, read_ledger, spent)
from common.ledger_sync import mirror_ledger
from common.pod import as_bash_args, pod_start_command

PLAN = [PlanLine("paraphrases", "anthropic", "claude-haiku-5-5", calls=200, tokens_in=1000, tokens_out=500)]
OK = {"LIVE": "1", "CONFIRM_SPEND": "0.07"}


def guard(tmp_path, with_pilot=True, **kw):
    g = BudgetGuard(ledger_path=tmp_path / "ledger.jsonl", environ=kw.pop("environ", OK), notebook="t", **kw)
    if with_pilot:  # a recorded pilot row for this notebook
        g._append({"provider": "anthropic", "model": "x", "usd": 0.0, "pilot": True, "notebook": "t"})
    return g


def quiet(g, plan=PLAN):
    return g.dry_run(plan, print_fn=lambda *_: None)


def test_call_cost_matches_price_table():
    prices = load_prices()
    assert call_cost(prices, "anthropic", "claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)
    assert call_cost(prices, "anthropic", "claude-haiku-5-5", 1_000_000, 1_000_000, batch=True) == pytest.approx(0.30)


def test_cache_only_by_default(tmp_path):
    g = guard(tmp_path, environ={})
    quiet(g)
    with pytest.raises(LiveNotEnabled):
        g.check("anthropic", "claude-haiku-5-5", 1000, 500)


def test_refuses_without_dry_run(tmp_path):
    with pytest.raises(DryRunRequired):
        guard(tmp_path).check("anthropic", "claude-haiku-5-5", 1000, 500)


def test_refuses_wrong_confirmation(tmp_path):
    g = guard(tmp_path, environ={"LIVE": "1", "CONFIRM_SPEND": "9.99"})
    quiet(g)
    with pytest.raises(DryRunRequired):
        g.check("anthropic", "claude-haiku-5-5", 1000, 500)


def test_full_run_needs_a_recorded_pilot(tmp_path):
    g = guard(tmp_path, with_pilot=False)
    quiet(g)
    with pytest.raises(DryRunRequired, match="pilot"):
        g.check("anthropic", "claude-haiku-5-5", 1000, 500)
    p = guard(tmp_path, with_pilot=False, pilot=True)  # a pilot itself is allowed without one
    quiet(p)
    p.check("anthropic", "claude-haiku-5-5", 1000, 500)


def test_dry_run_prints_table_with_total(tmp_path):
    lines = []
    total = guard(tmp_path, environ={}).dry_run(PLAN, print_fn=lines.append)
    assert total == pytest.approx(0.07) and "anthropic" in lines[0] and "CONFIRM_SPEND=0.07" in lines[1]


def test_dry_run_table_ignores_ledger_when_asked(tmp_path):
    g = guard(tmp_path)
    g.record("anthropic", "claude-haiku-5-5", 1_000_000, 0)
    with_ledger, without = [], []
    g.dry_run(PLAN, print_fn=with_ledger.append)
    g.dry_run(PLAN, print_fn=without.append, ignore_ledger=True)
    assert with_ledger[0] != without[0] and "0.000" in without[0].splitlines()[-1]


def test_stops_before_soft_stop_not_after(tmp_path):
    """Scripted calls: spend until the next worst case would pass the soft stop (14 USD for Anthropic)."""
    g = guard(tmp_path, environ={"LIVE": "1", "CONFIRM_SPEND": "50.00"})
    g.dry_run([PlanLine("big", "anthropic", "claude-sonnet-5-5", 5000, 100_000, 50_000)], print_fn=lambda *_: None)
    assert g.planned_total == pytest.approx(3500.0)
    g.env = {"LIVE": "1", "CONFIRM_SPEND": f"{g.planned_total:.2f}"}
    done = 0
    with pytest.raises(BudgetExceeded):
        for _ in range(100):
            g.check("anthropic", "claude-sonnet-5-5", 100_000, 50_000)
            g.record("anthropic", "claude-sonnet-5-5", 100_000, 50_000)  # 0.70 USD each, equal to the worst case
            done += 1
    assert done == 20 and spent("anthropic", g.ledger_path) == pytest.approx(14.00)  # a 21st would reach 14.70


def test_run_cannot_pass_its_confirmed_total(tmp_path):
    g = guard(tmp_path)
    quiet(g)  # total 0.07
    with pytest.raises(BudgetExceeded, match="confirmed total"):
        for _ in range(300):
            g.check("anthropic", "claude-haiku-5-5", 1000, 500)
            g.record("anthropic", "claude-haiku-5-5", 1000, 500)  # 0.00035 each: stops near 200 calls


def test_ledger_is_shared_and_providers_are_separate(tmp_path):
    a = guard(tmp_path)
    a.record("anthropic", "claude-haiku-5-5", 1_000_000, 0)
    assert spent("anthropic", guard(tmp_path).ledger_path) == pytest.approx(0.10)
    g = guard(tmp_path, environ={"LIVE": "1", "CONFIRM_SPEND": "0.00"})
    g.dry_run([PodLine("x", "rtx_a5000_secure", 0.0)], print_fn=lambda *_: None)
    assert spent("runpod", g.ledger_path) == 0


def test_runpod_cap_is_twelve_and_soft_stop_ten(tmp_path):
    g = guard(tmp_path)
    quiet(g)
    g.record_pod(36.0, 0.27)  # 9.72 USD
    assert g.check_pod("rtx_a5000_secure", 0.5) > 0  # 9.72 + 0.135 is under 10
    g.record_pod(1.0, 0.27)  # 9.99 USD
    with pytest.raises(BudgetExceeded, match="soft stop"):
        g.check_pod("rtx_a5000_secure", 1.0)


def test_pod_gate_refuses_long_pods_and_missing_dry_run(tmp_path):
    g = guard(tmp_path, with_pilot=True)
    with pytest.raises(DryRunRequired):
        g.check_pod("rtx_a5000_secure", 1.0)
    quiet(g)
    with pytest.raises(BudgetExceeded, match="at most"):
        g.check_pod("rtx_a5000_secure", 3.5)


def test_pilot_mode_limits_calls(tmp_path):
    g = guard(tmp_path, pilot=True, environ={"LIVE": "1", "CONFIRM_SPEND": "0.07"})
    quiet(g)
    for _ in range(20):
        g.check("anthropic", "claude-haiku-5-5", 1000, 500)
        g.record("anthropic", "claude-haiku-5-5", 1000, 500)
    with pytest.raises(BudgetExceeded):
        g.check("anthropic", "claude-haiku-5-5", 1000, 500)


def test_record_raises_over_hard_cap(tmp_path):
    with pytest.raises(BudgetExceeded):
        guard(tmp_path).record("anthropic", "claude-sonnet-5-5", 9_000_000, 0)  # 18 USD, cap 17


def test_dry_run_includes_pod_hours(tmp_path):
    lines = []
    total = guard(tmp_path, environ={}).dry_run([PodLine("logprobs", "rtx_a5000_secure", 1.0)], print_fn=lines.append)
    assert total == pytest.approx(0.27) and "runpod" in lines[0]


def test_pod_timer_fires_on_the_pod_with_a_one_second_timeout(tmp_path):
    """Mock pod: a fake runpodctl logs its arguments. The watchdog must call it after the timeout even if the job hangs."""
    shim = tmp_path / "runpodctl"
    log = tmp_path / "calls.log"
    shim.write_text(f'#!/bin/sh\necho "$@" >> {log}\n')
    shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
    cmd = pod_start_command("sleep 30", max_seconds=1, remove_cmd=f"{shim} remove pod POD1")
    proc = subprocess.Popen(as_bash_args(cmd), start_new_session=True)  # its own process group, so only ours is stopped
    try:
        time.sleep(2.5)
        assert log.read_text().splitlines()[0] == "remove pod POD1"  # fired at about 1 s while the job was still hanging
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def test_pod_command_removes_pod_when_job_ends_and_rejects_long_timers(tmp_path):
    shim = tmp_path / "runpodctl"
    log = tmp_path / "calls.log"
    shim.write_text(f'#!/bin/sh\necho "$@" >> {log}\n')
    shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
    cmd = pod_start_command("true", max_seconds=600, remove_cmd=f"{shim} remove pod POD2")
    assert subprocess.run(as_bash_args(cmd)).returncode == 0
    assert "remove pod POD2" in log.read_text()
    with pytest.raises(ValueError):
        pod_start_command("true", max_seconds=4 * 3600)


def test_ledger_mirror_uploads_with_a_fake_client(tmp_path):
    ledger = tmp_path / "l.jsonl"
    ledger.write_text("{}\n")
    calls = []
    fake = type("C", (), {"upload_file": lambda self, *a: calls.append(a)})()
    assert mirror_ledger(ledger, client=fake, bucket="b") is True and calls[0][1:] == ("b", "safety-replications/ledger.jsonl")
    assert mirror_ledger(tmp_path / "missing.jsonl", client=fake, bucket="b", print_fn=lambda *_: None) is False


# ---- reservations: calls in flight count before they are billed (C2b, item A)

def _threaded_run(g, n_threads, use_check, cost_fraction=1.0, calls_each=200):
    """Fake provider: each thread reserves, waits, then records a cost of cost_fraction times the worst case."""
    import random
    import threading
    import time as _t

    def worker(seed):
        rng = random.Random(seed)
        for _ in range(calls_each):
            try:
                if use_check:
                    g.check("anthropic", "claude-haiku-5-5", 1000, 500)
                else:
                    held = g.reserve("anthropic", "claude-haiku-5-5", 1000, 500)
            except BudgetExceeded:
                return
            _t.sleep(rng.random() / 2000)  # the call is in flight
            out = round(500 * cost_fraction)
            if use_check:
                g.record("anthropic", "claude-haiku-5-5", 1000, out)
            else:
                g.record("anthropic", "claude-haiku-5-5", 1000, out, reservation=held)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


@pytest.mark.parametrize("use_check", [False, True])
def test_many_threads_never_pass_the_confirmed_total(tmp_path, use_check):
    g = guard(tmp_path)
    quiet(g)  # confirmed total 0.07; each call costs its worst case, 0.00035
    _threaded_run(g, n_threads=32, use_check=use_check)
    assert g.run_usd <= 0.07 + 1e-12
    assert spent("anthropic", g.ledger_path) <= 0.07 + 1e-12
    assert g.run_usd > 0.07 - 0.00035 * 33  # it did spend up to the total, short by at most the last holds
    assert g._held == []


def test_holds_stop_calls_in_flight_at_the_total(tmp_path):
    """The bug being fixed: before holds, every thread passed the check while nothing was recorded yet."""
    g = guard(tmp_path)
    quiet(g)
    for _ in range(198):
        g.record("anthropic", "claude-haiku-5-5", 1000, 500)  # 0.0693 spent, room for two more (one at the float edge)
    holds = []
    with pytest.raises(BudgetExceeded, match="confirmed total"):
        for _ in range(5):
            holds.append(g.reserve("anthropic", "claude-haiku-5-5", 1000, 500))
    assert 1 <= len(holds) <= 2 and g.run_usd + sum(h.usd for h in holds) <= 0.07 + 1e-12


def test_soft_stop_counts_calls_in_flight(tmp_path):
    g = guard(tmp_path, environ={"LIVE": "1", "CONFIRM_SPEND": "3500.00"})
    g.dry_run([PlanLine("big", "anthropic", "claude-sonnet-5-5", 5000, 100_000, 50_000)], print_fn=lambda *_: None)
    holds = []
    with pytest.raises(BudgetExceeded, match="soft stop"):
        for _ in range(100):
            holds.append(g.reserve("anthropic", "claude-sonnet-5-5", 100_000, 50_000))  # 0.70 each, nothing recorded yet
    assert len(holds) == 20 and spent("anthropic", g.ledger_path) == 0  # 20 x 0.70 = 14.00; a 21st would pass 14


def test_failed_call_releases_its_hold(tmp_path):
    g = guard(tmp_path)
    quiet(g)
    held = g.reserve("anthropic", "claude-haiku-5-5", 1000, 500)
    assert g._held == [held]
    g.release(held)
    g.release(held)  # twice is harmless
    assert g._held == [] and spent("anthropic", g.ledger_path) == 0 and g.run_usd == 0
    _threaded_run(g, n_threads=8, use_check=False)  # the released hold left the whole total available
    assert g.run_usd == pytest.approx(0.07, abs=0.00035)


def test_record_without_a_hold_settles_the_smallest(tmp_path):
    g = guard(tmp_path, environ={"LIVE": "1", "CONFIRM_SPEND": "3500.00"})
    g.dry_run([PlanLine("big", "anthropic", "claude-sonnet-5-5", 5000, 100_000, 50_000)], print_fn=lambda *_: None)
    big = g.reserve("anthropic", "claude-sonnet-5-5", 100_000, 50_000)
    g.check("anthropic", "claude-sonnet-5-5", 1000, 500)
    g.record("anthropic", "claude-sonnet-5-5", 1000, 500)  # no hold given: the small hold is settled, the big one stays
    assert g._held == [big]
    g.record("anthropic", "claude-haiku-5-5", 10, 10)  # a record with no matching hold is still recorded
    assert g._held == [big] and g.calls == 2


def test_real_cost_above_the_hold_is_recorded_and_then_refuses(tmp_path):
    """A provider's charge above the worst case is recorded in full. The run passes its total by that excess, once."""
    g = guard(tmp_path)
    quiet(g)
    held = g.reserve("anthropic", "claude-haiku-5-5", 1000, 500)
    assert g.record("anthropic", "claude-haiku-5-5", 1000, 500, reservation=held, usd=0.08) == 0.08
    assert spent("anthropic", g.ledger_path) == pytest.approx(0.08)
    with pytest.raises(BudgetExceeded, match="confirmed total"):
        g.reserve("anthropic", "claude-haiku-5-5", 1000, 500)


def test_dry_run_unchanged_by_holds(tmp_path):
    g = guard(tmp_path)
    before = []
    g.dry_run(PLAN, print_fn=before.append)
    g.reserve("anthropic", "claude-haiku-5-5", 1000, 500)
    after = []
    g.dry_run(PLAN, print_fn=after.append)
    assert before == after


# ---------------------------------------------------------------- K9 review fixes (B1, Q1, Q3)

def test_half_written_last_row_is_ignored(tmp_path):
    """B1: another process may be part way through appending a row; the reader drops it instead of crashing."""
    p = tmp_path / "ledger.jsonl"
    p.write_text(json.dumps({"provider": "anthropic", "usd": 0.01}) + "\n" + '{"provider": "anthropic", "usd": 9')
    assert len(read_ledger(p)) == 1 and spent("anthropic", p) == pytest.approx(0.01)
    g = guard(tmp_path, with_pilot=False, pilot=True)
    quiet(g)
    with pytest.raises(BudgetError, match="ends mid-row"):
        g.reserve("anthropic", "claude-haiku-5-5", 1000, 500)  # a tail that stays torn stops the guard (Q-a)
    p.write_text("")
    assert read_ledger(p) == []


def test_pilot_spend_is_capped_at_a_quarter_dollar(tmp_path):
    """Q1: a pilot may spend at most 0.25 USD, even when its confirmed total is higher."""
    g = guard(tmp_path, pilot=True, environ={"LIVE": "1", "CONFIRM_SPEND": "1.00"})
    quiet(g)
    g.planned_total = 1.00  # a pilot plan of 1.00, so only the pilot limit can refuse
    for _ in range(2):  # 0.102 each (Sonnet, 1,000 in and 10,000 out at worst)
        g.record("anthropic", "claude-sonnet-5-5", 1000, 10_000, reservation=g.reserve("anthropic", "claude-sonnet-5-5", 1000, 10_000))
    with pytest.raises(BudgetExceeded, match="Pilot limit"):
        g.reserve("anthropic", "claude-sonnet-5-5", 1000, 10_000)


@pytest.mark.parametrize("lines,printed", [((0.03,), "0.03"), ((0.01, 0.02), "0.03"), ((0.1536,), "0.16"),
                                           ((0.0222,), "0.03"), ((0.0814,), "0.09"), ((1.44,), "1.44"), ((3.60,), "3.60")])
def test_printed_total_rounds_up_to_the_cent(tmp_path, lines, printed):
    """Q3: the printed total is never below the plan, and a whole number of cents is not pushed up by float noise."""
    prices = {"openrouter": {"models": {f"m{k}": {"in": usd, "out": 0.0} for k, usd in enumerate(lines)}}}
    g = BudgetGuard(ledger_path=tmp_path / "ledger.jsonl", prices=prices, environ={})
    out = []
    total = g.dry_run([PlanLine("x", "openrouter", f"m{k}", 1, 1_000_000, 0) for k in range(len(lines))], print_fn=out.append)
    assert f"{total:.2f}" == printed and f"CONFIRM_SPEND={printed}" in out[1]



@pytest.mark.parametrize("tokens_in,max_tokens", [(-1, 10), (-10**9, 50), (10, 0), (10, -5)])
def test_reserve_refuses_negative_tokens(tmp_path, tokens_in, max_tokens):
    g = guard(tmp_path)
    quiet(g)
    with pytest.raises(ValueError):
        g.reserve("anthropic", "claude-haiku-5-5", tokens_in, max_tokens)
    assert g._held == []


@pytest.mark.parametrize("tokens_in,max_tokens", [(float("nan"), 10), (10, float("nan"))])
def test_reserve_refuses_nan_tokens_and_leaves_no_hold(tmp_path, tokens_in, max_tokens):
    g = guard(tmp_path)
    quiet(g)
    with pytest.raises(ValueError):
        g.reserve("anthropic", "claude-haiku-5-5", tokens_in, max_tokens)
    assert g._held == []


@pytest.mark.parametrize("usd", [float("nan"), float("inf"), float("-inf")])
def test_record_refuses_a_cost_that_is_not_finite_and_keeps_the_hold(tmp_path, usd):
    g = guard(tmp_path)
    quiet(g)
    res = _reserve_haiku(g)
    before = g.ledger_path.read_bytes()
    with pytest.raises(ValueError, match="not a finite number"):
        g.record("anthropic", "claude-haiku-5-5", 10, 10, usd=usd, reservation=res)
    assert g.ledger_path.read_bytes() == before
    assert res in g._held
    with pytest.raises(BudgetExceeded):
        g.reserve("anthropic", "claude-haiku-5-5", 10**9, 10**9)


@pytest.mark.parametrize("hours,rate", [(float("nan"), 0.5), (1.0, float("inf"))])
def test_record_pod_refuses_a_cost_that_is_not_finite(tmp_path, hours, rate):
    g = guard(tmp_path)
    before = g.ledger_path.read_bytes()
    with pytest.raises(ValueError, match="not a finite number"):
        g.record_pod(hours, rate)
    assert g.ledger_path.read_bytes() == before
    assert g.record_pod(-0.5, 0.5) == -0.25  # a negative cost is still allowed


def test_check_pod_stops_on_a_ledger_that_ends_mid_row(tmp_path):
    g = guard(tmp_path)
    quiet(g)
    g.ledger_path.write_text(g.ledger_path.read_text() + '{"provider": "runpod", "usd": 9')
    before = g.ledger_path.read_bytes()
    with pytest.raises(BudgetError, match="ends mid-row"):
        g.check_pod("rtx_a5000_secure", 1.0)
    assert g.ledger_path.read_bytes() == before


def _reserve_haiku(g):
    return g.reserve("anthropic", "claude-haiku-5-5", 10, 10)


@pytest.mark.parametrize("tail", ['{"provider": "anthropic", "us', '{"provider": "anthropic", "model": "x", "usd": 0.0}'])
def test_ledger_ending_mid_row_stops_reserve(tmp_path, tail):
    g = guard(tmp_path)
    quiet(g)
    with g.ledger_path.open("a") as f:
        f.write(tail)  # a half row, then a valid last row with no line end
    with pytest.raises(BudgetError, match="ends mid-row"):
        _reserve_haiku(g)
    assert g._held == []


def test_ledger_another_thread_finishes_within_a_moment_passes(tmp_path):
    g = guard(tmp_path)
    quiet(g)
    row = json.dumps({"provider": "anthropic", "model": "x", "usd": 0.0, "pilot": False, "notebook": "t"})
    with g.ledger_path.open("a") as f:
        f.write(row[:20])

    def finish():
        time.sleep(0.05)
        with g.ledger_path.open("a") as f:
            f.write(row[20:] + "\n")
    t = threading.Thread(target=finish)
    t.start()
    _reserve_haiku(g)
    t.join()


@pytest.mark.parametrize("exists", [True, False])
def test_empty_or_missing_ledger_passes_the_mid_row_check(tmp_path, exists):
    g = guard(tmp_path, with_pilot=False, pilot=True)
    quiet(g)
    if exists:
        g.ledger_path.write_text("")
    assert g.ledger_path.exists() == exists
    _reserve_haiku(g)
