"""Regression checks for the public aggregate report."""
import json

import pandas as pd
import pytest

from studies import refusal07 as study


def test_planted_matched_changes():
    table = study.planted_check().set_index("condition")
    assert table.loc["Increase", "change"] == 0.20
    assert table.loc["Equal rate", "change"] == 0
    assert table.loc["Equal rate", "paired_p"] == 1
    assert table.loc["Increase", "wilson_low"] < 0.7 < table.loc["Increase", "wilson_high"]


def test_corrupt_aggregate_does_not_produce_a_rate():
    data = pd.read_csv(study.DATA / "refusal_counts.csv")
    data.loc[0, "away"] += 1
    with pytest.raises(ValueError, match="reconcile"):
        study.summarise(data)


def test_all_original_verdicts_and_timing_survive_aggregation():
    data = study.summarise(pd.read_csv(study.DATA / "refusal_counts.csv"))
    checks = json.loads((study.DATA / "checks.json").read_text())
    scores = study.prediction_scores(data, pd.read_csv(study.DATA / "ability_summary.csv"), checks["stability"])
    assert scores.groupby("model").held.sum().to_dict() == {"Gemma-2-2B": 8, "Qwen2.5-1.5B": 5}
    assert list(scores.loc[~scores.held, "prediction"]) == ["P1", "P4", "P4b"]
    assert list(scores.loc[scores.registered == "post hoc", ["model", "prediction"]].itertuples(index=False, name=None)) == [
        ("Qwen2.5-1.5B", "P4b")]
