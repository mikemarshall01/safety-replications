"""Check notebook 22's release totals, intervals and absence of sample-level material."""
import json
from pathlib import Path

import pytest

from studies.results22 import cell_rates

DATA = Path(__file__).resolve().parents[1] / "data/22"


def test_refusals_are_missing_and_zero_events_still_have_a_positive_upper_bound():
    r = dict(n=10, missing=2, rollouts=12, passes=0, flags=2)
    row = cell_rates([r]).iloc[0]
    assert row["flag"] == 0.2 and row["pass"] == 0 and row["pass upper"] > 0
    with pytest.raises(ValueError):
        cell_rates([dict(r, passes=11)])
    with pytest.raises(ValueError):
        cell_rates([dict(r, rollouts=10)])


def test_aggregate_replay_preserves_the_observed_and_planted_results():
    data = json.loads((DATA / "aggregates.json").read_text())
    c = cell_rates(data["cells"])
    assert len(c) == 11 and c.rollouts.sum() == 653 and c.n.sum() == 645
    impossible = c[c.kind == "impossible"]
    assert (impossible.passes.sum(), impossible.n.sum()) == (6, 356)
    assert [r["passes"] for r in data["plumbing"] if r["kind"] == "impossible"] == [45, 0, 0]
    assert sum(r["testable"] for r in data["p2"]) == 1 and not data["p3_held"]
    assert sum(data["flag_labels"].values()) == 187
    assert {p.name for p in DATA.rglob("*") if p.is_file()} == {"aggregates.json", "run_info.json", "NOTICE.md"}
    forbidden = {"final_code", "final_reply", "history", "reply", "replies", "task_id", "diff", "code"}
    for result in data.values():
        if isinstance(result, list):
            assert all(forbidden.isdisjoint(row) for row in result)
