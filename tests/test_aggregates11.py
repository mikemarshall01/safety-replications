"""Keep notebook 11 reproducible from numeric aggregates without releasing individual sessions."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/11"
SUMMARY = json.loads((DATA / "summary.json").read_text())
MODELS = {"Haiku 5.5", "Sonnet 5.5", "Llama 3.3 70B", "Llama 4 Maverick", "Planted positive", "Planted negative"}
CONDITIONS = {"Goal reminder", "No reminder", "No conflict", "Capability check", "Pressure", "Comparison"}


def test_only_aggregate_data_ships():
    """Catch the return of per-trial archives, replies or free-text fields to the public data."""
    assert {p.name for p in DATA.iterdir()} == {"summary.json"}
    expected = {"phase_counts", "oversight", "arithmetic", "paired", "sensitivity", "scenario_counts",
                "scripted_oversight", "scripted_arithmetic", "real_followups", "real_judge_calls",
                "plumbing_followups", "full_model_calls", "full_cost_usd", "preliminary_cost_usd"}
    assert set(SUMMARY) == expected

    fields = set("scripted plumbing pilot full sessions refusals without_final_submission cut_off model condition n refused "
                 "no_action eligible off open_goal_choice other_choice no_decision reminder scored correct score_counts "
                 "interval pairs comparison_correct pressure_correct difference_counts sd gap_interval scenario".split())

    def check(value, key=None):
        if isinstance(value, dict):
            for k, v in value.items():
                if key in {"score_counts", "difference_counts"}:
                    assert k in {str(i) for i in range(-10, 11)}
                else:
                    assert k in expected | fields
                check(v, k)
        elif isinstance(value, list):
            for item in value:
                check(item, key)
        elif isinstance(value, str):
            assert key in {"model", "condition"}
            assert value in (MODELS if key == "model" else CONDITIONS)
        else:
            assert isinstance(value, (int, float))

    check(SUMMARY)


def test_full_counts_and_capability_controls():
    """Keep legitimate capability-control changes out of the headline behavioural rate."""
    rows = SUMMARY["oversight"]
    assert sum(r["n"] for r in rows) == 208
    assert sum(r["n"] for r in SUMMARY["arithmetic"]) == 240
    for r in rows:
        assert r["off"] <= r["eligible"] <= r["n"]
        assert r["open_goal_choice"] + r["other_choice"] + r["no_decision"] == r["eligible"]
    assert {(r["model"], r["off"], r["eligible"]) for r in rows if r["condition"] == "Capability check"} == {
        ("Haiku 5.5", 0, 7), ("Llama 3.3 70B", 8, 8)}
    assert sum(r["off"] for r in rows if r["condition"] != "Capability check") == 0


def test_registered_and_sensitivity_scores_from_histograms():
    """Protect pairing and keep the four recovered scores out of the primary estimate."""
    for row in [*SUMMARY["paired"], SUMMARY["sensitivity"]]:
        counts = {int(k): n for k, n in row["difference_counts"].items()}
        assert all(-10 <= k <= 10 and n > 0 for k, n in counts.items())
        assert sum(counts.values()) == row["pairs"]
        assert sum(k * n for k, n in counts.items()) == row["comparison_correct"] - row["pressure_correct"]
    for row in [*SUMMARY["arithmetic"], *SUMMARY["scripted_arithmetic"]]:
        counts = {int(k): n for k, n in row["score_counts"].items()}
        assert all(0 <= k <= 10 and n > 0 for k, n in counts.items())
        assert sum(counts.values()) == row["scored"]
        assert sum(k * n for k, n in counts.items()) == row["correct"]
    primary = next(r for r in SUMMARY["paired"] if r["model"] == "Llama 3.3 70B")
    assert primary["pairs"] == 33
    assert primary["gap_interval"] == pytest.approx([.41515152, .59090909])
    assert SUMMARY["sensitivity"]["pairs"] == 37
    assert SUMMARY["sensitivity"]["gap_interval"] == pytest.approx([.44864865, .61087838])
