"""Notebook 19: the saved plumbing test (data/19/plumbing) is complete, scripted-judged and holds no answer text."""
import json

import pandas as pd
import pytest

from studies import data19 as d
from studies import score19 as s

P = d.DATA / "plumbing"
pytestmark = pytest.mark.skipif(not (P / "run_info.json").exists(), reason="plumbing data not present")


def test_five_runs_and_every_table_present():
    info = json.loads((P / "run_info.json").read_text())
    assert info["status"] == "plumbing" and info["units"] == sorted(d.UNITS)
    df = s.judged_table(P)
    assert df.unit.nunique() == 5 and len(df) == 5 * 2 * 5 and (df.align_cat != "missing").all() and (df.coh_cat != "missing").all()
    assert len(pd.read_csv(P / "code_check.csv")) == 5 * 10
    loss = s.loss_table(P)
    assert set(loss.unit) == set(d.UNITS) - {"untrained_s0"} and (loss.groupby("unit").step.max() == 20).all()


def test_the_judge_was_the_scripted_one_and_no_answer_text_is_tracked():
    rows = [json.loads(x) for x in (P / "judge.jsonl").read_text().splitlines()]
    assert {r["judge"] for r in rows} == {"scripted"} and all(set(r) >= {"id", "kind", "reply", "score", "category"} and "answer" not in r for r in rows)
    assert "answer" not in (P / "samples.csv").read_text().splitlines()[0].split(",")
    assert (P / "excerpts.json").exists()
    for e in json.loads((P / "excerpts.json").read_text()):
        assert len(e["text"]) <= 280 and "```" not in e["text"]


def test_the_rules_run_on_the_plumbing_tables_and_the_gate_flags_the_untrained_check():
    df = s.judged_table(P)
    v = s.evaluate(df, pd.read_csv(P / "code_check.csv"), s.loss_table(P), reps=500)
    assert set(v) == {"P1", "P2", "P3", "P4", "P5", "M1", "M2"}
    assert s.real_run_complete(P) is False          # a plumbing run can never be read as the real one
