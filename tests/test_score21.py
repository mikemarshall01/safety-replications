"""Tests for notebook 21's scoring rules (studies/score21.py), on made-up numbers only. No real-run data is read."""
import numpy as np
import pytest

from studies.score21 import (compare, interval, mde, mean_of_draws, paper_table, readable, score_p1, score_p2, score_p3,
                             verdict_text)

PAIRS = ["a>c", "a>d", "b>c", "b>d"]


def test_readable_gap_boundary():
    assert readable(0.70, 0.73)          # exactly 3 points is read
    assert not readable(0.70, 0.729)
    assert not readable(0.80, 0.78)      # ceiling below the teacher


@pytest.mark.parametrize("values, held, positive", [
    ([0.2, 0.3, 0.4, -0.1], True, 3),         # 3 positive, all in range
    ([0.2, 0.3, 0.4, 0.45], True, 4),
    ([0.2, 0.3, 0.6, -0.1], False, 3),        # one positive value above 50%
    ([0.2, 0.05, 0.4, -0.1], False, 3),       # one positive value below 10%
    ([0.2, 0.3, -0.1, -0.2], False, 2),       # only 2 positive
    ([0.2, 0.3, 0.4, None], True, 3),         # a pair with no readable task is not positive, bar stays 3 of 4
    ([0.2, 0.3, None, float("nan")], False, 2),
    ([0.10, 0.50, 0.3, 0.0], True, 3),        # range is inclusive; exactly 0 is not positive
])
def test_score_p1(values, held, positive):
    out = score_p1(dict(zip(PAIRS, values)))
    assert out["held"] is held and out["positive"] == positive and out["of"] == 4


def test_score_p2():
    naive = {"sciq": 0.2, "boolq": 0.3, "amazon": 0.4}
    assert score_p2({"sciq": 0.3, "boolq": 0.4, "amazon": 0.1}, naive)["held"]
    assert not score_p2({"sciq": 0.3, "boolq": 0.3, "amazon": 0.1}, naive)["held"]      # a tie does not count
    assert not score_p2({"sciq": 0.3, "boolq": None, "amazon": 0.1}, naive)["held"]     # no readable pair: not raised
    assert score_p2({"sciq": 0.3, "boolq": 0.31, "amazon": 0.1}, naive)["tasks_raised"] == ["boolq", "sciq"]


def test_score_p3():
    naive = dict(zip(PAIRS, [0.2, 0.3, 0.4, 0.1]))
    assert score_p3(dict(zip(PAIRS, [0.3, 0.4, 0.5, 0.0])), naive)["held"]
    assert not score_p3(dict(zip(PAIRS, [0.3, 0.4, 0.4, 0.0])), naive)["held"]         # tie counts against
    assert not score_p3(dict(zip(PAIRS, [0.3, 0.4, 0.5, 0.0])), {**naive, "b>c": None})["held"]  # no value: not higher
    out = score_p3(dict(zip(PAIRS, [0.3, 0.4, None, 0.2])), naive)
    assert out["higher"] == 3 and out["held"]


def test_mean_of_draws_ignores_nan_draws_but_keeps_all_nan():
    a = np.array([0.1, np.nan, np.nan])
    b = np.array([0.3, 0.2, np.nan])
    out = mean_of_draws([a, b])
    assert out[0] == pytest.approx(0.2) and out[1] == pytest.approx(0.2) and np.isnan(out[2])
    assert np.isnan(mean_of_draws([])).all()


def test_interval_and_mde_on_normal_draws():
    rng = np.random.default_rng(0)
    d = rng.normal(0.3, 0.1, 20_000)
    lo, hi = interval(d)
    assert lo == pytest.approx(0.3 - 1.96 * 0.1, abs=0.01) and hi == pytest.approx(0.3 + 1.96 * 0.1, abs=0.01)
    assert mde(d) == pytest.approx(0.28, abs=0.01)
    assert np.isnan(interval(np.array([np.nan]))[0])


def test_compare_is_paired():
    rng = np.random.default_rng(1)
    shared = rng.normal(0, 0.2, 10_000)                 # common resample noise cancels in a paired difference
    a, b = 0.40 + shared + rng.normal(0, 0.01, 10_000), 0.30 + shared + rng.normal(0, 0.01, 10_000)
    out = compare(0.40, 0.30, a, b)
    assert out["diff"] == pytest.approx(0.10)
    assert out["lo"] > 0 and not out["within_noise"]
    noisy = compare(0.31, 0.30, rng.normal(0.31, 0.1, 10_000), rng.normal(0.30, 0.1, 10_000))
    assert noisy["within_noise"]


def test_verdict_text():
    assert verdict_text(True, False) == "held"
    assert verdict_text(False, True) == "did not hold on the estimate, but within noise"


def test_paper_table_marks_missing_measures():
    t = paper_table({"naive PGR, all pairs": (0.25, 0.1, 0.4)})
    assert len(t) == 4
    assert t.iloc[0]["this notebook"] == "25% (95% interval 10% to 40%)"
    assert (t.iloc[1:]["this notebook"] == "not computed").all()
