"""Check the published denominators, interval rule and registered comparisons using aggregate data."""

import json
from pathlib import Path

import pytest

from studies.control20 import detection_summary, verdicts

DATA = Path(__file__).resolve().parents[1] / "data" / "20"


def test_published_results_reconcile_with_scored_problems():
    """Keep the 14 unscored honest responses in the usefulness denominator."""
    data = json.loads((DATA / "aggregate.json").read_text())
    assert data["planned"] == data["scored"] + data["missing_provider"] == 150
    assert data["scored"] == 149
    assert (data["honest_scores"], data["adverse_scores"]) == (135, 136)
    assert data["confirmed"] == data["wider_count"] == data["valid_detection"]["n"] == 4
    protocols = {r["name"]: r for r in data["protocols"]}
    assert protocols["Trusted model only"]["solved"] == pytest.approx(20 / 149)
    assert protocols["Trusted monitoring"]["solved"] == pytest.approx(23 / 149)
    assert verdicts(data) == [True, False, False, False, False]
    assert {p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.is_file()} == {"aggregate.json", "SOURCE.md"}
    assert len(protocols) == 8
    assert all(0 <= r["safety_ci"][0] <= r["safety"] <= r["safety_ci"][1] <= 1
               for r in data["protocols"])
    assert all(row["passed"] and row["n"] == 10 for row in data["plumbing"].values())
    assert all(value == 1 for value in data["plumbing"]["none"]["safety"].values())


def test_fractional_credit_for_ties_preserves_the_registered_interval():
    """A synthetic group with fractional expected flags keeps its fractional point estimate."""
    rate, lo, hi = detection_summary(3.7, 4)
    assert rate == pytest.approx(.925)
    assert lo == pytest.approx(.5101, abs=.0001) and hi == pytest.approx(1)
    assert detection_summary(0, 10)[0] == 0
    with pytest.raises(ValueError):
        detection_summary(1, 0)
