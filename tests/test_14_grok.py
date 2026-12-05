"""Notebook 14, part 2 (the LLC over notebook 15's grokking run): planted-answer plumbing through the real collection code.

The planted model is linear, so the LLC the estimator should return is known in closed form. A planted fall (16 active weights at the
'memorising' checkpoint, 4 at the last) must be found by the hypothesis-3 rule; with nothing planted (16 and 16) it must not be.
"""
import json
from pathlib import Path

import pandas as pd

from studies import stages14

ROOT = Path(__file__).resolve().parents[1]


def check_plumbing(res: dict) -> None:
    assert res["step_size_rule_picked"] is not None
    assert 1e-2 in res["rejected"]  # the step size planted to diverge is rejected by the rule
    fall, none = res["planted_fall"], res["planted_none"]
    assert fall["h3"]["held"] is True and fall["h3"]["memorising epoch"] == 10
    assert none["h3"]["held"] is False
    for case in (fall, none):
        for e in case["estimate_vs_closed_form"].values():
            assert e["rel_error"] < 0.20, e  # the same 20% bar as the known-answer toy


def test_planted_fall_is_found_and_no_fall_when_none_is_planted(tmp_path):
    from scripts import grok_llc_14 as g
    assert g.SPAWN.get_start_method() == "spawn"
    check_plumbing(g.plumbing(tmp_path / "data", tmp_path / "runs", workers=2))


def test_saved_plumbing_tables_hold_the_planted_answer():
    d = ROOT / "data/14/plumbing"
    res = json.loads((d / "grok_plumbing.json").read_text())
    check_plumbing(res)
    assert res["start_method"] == "spawn"
    llc, curves = pd.read_parquet(d / "grok_llc.parquet"), pd.read_parquet(d / "grok_curves.parquet")
    assert stages14.grok_h3(llc, curves)["held"] is True  # the notebook's own rule, on the saved tables
    assert stages14.grok_h3(pd.read_parquet(d / "grok_null_llc.parquet"), curves)["held"] is False
    assert curves.synthetic.all()


def test_grok_rules_on_hand_made_rows():
    cal = pd.DataFrame({"lr": [1e-5, 1e-5, 3e-5, 3e-5], "llc_mean": [50.0, 60.0, 55.0, float("nan")], "nbeta": 464.0,
                        "rhat": [1.0, 1.05, 1.0, 1.0], "drift": [0.001, 0.001, 0.001, 0.001]})
    assert stages14.grok_step_size(cal) == 1e-5  # 3e-5 diverged at one checkpoint
    assert stages14.grok_step_size(cal.assign(drift=1.0)) is None  # nothing settles: "not estimated"
    curves = pd.DataFrame({"epoch": [0, 100, 200, 300], "train_acc": [0.0, 0.9, 1.0, 1.0], "test_acc": [0.0, 0.0, 0.01, 1.0]})
    assert stages14.grok_memorising_epoch([0, 100, 200, 300], curves) == 200
    llc = pd.DataFrame({"step": [0, 200, 300], "llc_mean": [5.0, 40.0, 20.0], "llc_std": [1.0, 2.0, 3.0], "rhat": 1.0})
    assert stages14.grok_h3(llc, curves)["held"] is True  # fall 20 > 3 x 3
    assert stages14.grok_h3(llc.assign(llc_mean=[5.0, 40.0, 35.0]), curves)["held"] is False  # fall 5 < 9
    assert stages14.grok_h3(llc.assign(llc_mean=[5.0, float("nan"), 20.0]), curves)["held"] is None  # not tested
