import os
import signal
import stat
import subprocess

import pytest

from common.budget import (BudgetExceeded, BudgetGuard, DryRunRequired, LiveNotEnabled, PlanLine, PodLine, call_cost,
                           load_prices, spent)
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
    """Scripted calls: spend until the next worst case would pass the soft stop (12 USD for Anthropic)."""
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
    assert done == 17 and spent("anthropic", g.ledger_path) == pytest.approx(11.90)  # an 18th would reach 12.60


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


def test_runpod_cap_is_ten_and_soft_stop_eight(tmp_path):
    g = guard(tmp_path)
    quiet(g)
    g.record_pod(29.0, 0.27)  # 7.83 USD
    assert g.check_pod("rtx_a5000_secure", 0.5) > 0  # 7.83 + 0.135 is under 8
    g.record_pod(1.0, 0.27)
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
        guard(tmp_path).record("anthropic", "claude-sonnet-5-5", 8_000_000, 0)  # 16 USD, cap 15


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
        import time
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
