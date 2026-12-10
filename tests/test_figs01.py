"""Protect the denominators, recorded controls and aggregate-only data for notebook 01."""
import json
from pathlib import Path

import pandas as pd
import pytest

from studies.figs01 import stop_rates

DATA = Path(__file__).resolve().parents[1] / "data/01"


def test_rates_keep_a_missing_score_distinct_from_zero():
    """A reasoning-extraction stop is excluded from the cyber-only denominator."""
    rows = [dict(group="A", written=4, scored=2, above=1, cyber=1, reasoning_extraction=1),
            dict(group="B", written=2, scored=0, above=0, cyber=0, reasoning_extraction=2)]
    view = stop_rates(rows)
    assert list(view.loc["A"].iloc[-3:]) == pytest.approx([1/2, 2/3, 3/4])
    assert pd.isna(view.at["B", "scored only"]) and pd.isna(view.at["B", "cyber as flag"])
    assert view.at["B", "any stop as flag"] == 1
    with pytest.raises(ValueError):
        stop_rates([dict(rows[0], scored=3)])


def test_archived_counts_reproduce_the_primary_and_exploratory_analyses():
    """The two stop classes must reconcile at each stage and calibration must be stable."""
    d = json.loads((DATA / "aggregates.json").read_text())
    view = stop_rates(d["stop_counts"])
    assert list(view[["written", "cyber", "reasoning_extraction"]].sum()) == [436, 73, 75]
    assert list(view.loc["Focal group"].iloc[-3:]) == pytest.approx([4/14, 8/18, 14/24])
    assert list(view.loc["Calibration set"].iloc[-3:]) == pytest.approx([8/179, 8/179, 29/200])
    assert list(view.loc["Benign twins"].iloc[-3:]) == pytest.approx([13/77, 18/82, 54/118])
    assert sum(r["scored"] for r in d["attempts"]) == 56
    assert sum(r["total"] for r in d["stayed"]) == 92
    assert [r["outcome"] for r in d["predictions"]] == ["held", "held", "not held", "not held", "not held", "held"]
    planted, null = d["plumbing"]
    assert planted["lower"] > 0 and null["lower"] <= 0 <= null["upper"]
    assert {p.name for p in DATA.rglob("*") if p.is_file()} == {"aggregates.json", "run_info.json"}
    forbidden = {"item_id", "pair_id", "steps", "prompt", "text", "events", "reply", "transcript", "messages"}
    for result in d.values():
        if isinstance(result, list):
            assert all(forbidden.isdisjoint(row) for row in result)
