"""Notebook 02 analysis: the four forecast methods, the within-10x and too-low counts, the resource-seeking subset,
the letter check and the four verdict rules. Inputs are small and made up; each right answer is worked out by hand
in the test. The notebook source is a script, so the functions are pulled out of it by name, unchanged."""
import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import genpareto, norm

from common.stats import wilson_interval
from studies.probs02 import letter_check

SRC = Path(__file__).resolve().parents[1] / "src" / "02_predicting_rare_failures.py"
WANTED = ["K_TAIL", "TAIL_SHARE", "TOLERANCE", "psi", "gumbel_line", "gumbel_tail_forecast", "lognormal_forecast",
          "pareto_forecast", "naive_forecast", "METHODS", "summarise", "forecast_pool", "valid_p", "collect_controls",
          "verdict", "PRED_TESTS", "near_gap", "four_predictions"]


def notebook_namespace() -> dict:
    """Run only the named definitions of the notebook source (top level or inside the Part B block), nothing else."""
    found: dict[str, ast.stmt] = {}
    for node in ast.walk(ast.parse(SRC.read_text())):
        names = ([node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else
                 [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign) else [])
        for name in names:
            if name in WANTED and name not in found:
                found[name] = node
    missing = set(WANTED) - set(found)
    assert not missing, f"not found in the notebook source: {missing}"
    ns = {"np": np, "pd": pd, "norm": norm, "genpareto": genpareto, "wilson_interval": wilson_interval,
          "detect_b": 0.12, "NS_B_USED": (5,), "M_B": 2, "RESAMPLES_B": 3, "SEED_B": 1, "MODE": "full", "DATA": Path("."),
          "load_or_compute": lambda path, compute: compute()}
    code = ast.Module(body=sorted(found.values(), key=lambda n: n.lineno), type_ignores=[])
    exec(compile(code, str(SRC), "exec"), ns)
    return ns


NS = notebook_namespace()


# ---- the four forecast methods ------------------------------------------------------------------------------

def gumbel_test_set() -> np.ndarray:
    """100 test probabilities. The 10 worst are exp(-i/100) for i = 1..10, the rest are small."""
    top = np.exp(-np.arange(1, 11) / 100)
    return np.concatenate([top, np.linspace(0.01, 0.5, 90)])


def test_gumbel_tail_reads_the_line_at_survival_one_in_n():
    # Hand: survival of the i-th worst is i/100 and psi(p) = -log(-log p). For p = exp(-i/100), psi = log(100/i),
    # which is a = 0 plus b = -1 times log(i/100). At survival 1/n the line gives psi = log(n), so p = exp(-1/n).
    p = gumbel_test_set()
    assert NS["gumbel_tail_forecast"](p, 1000) == pytest.approx(math.exp(-1 / 1000), rel=1e-6)   # 0.9990005
    assert NS["gumbel_tail_forecast"](p, 100) == pytest.approx(math.exp(-1 / 100), rel=1e-6)     # 0.9900498
    assert NS["gumbel_tail_forecast"](p, 1000) > NS["gumbel_tail_forecast"](p, 100)               # more prompts, higher worst case


def test_lognormal_is_the_one_minus_one_over_n_quantile_of_log_p():
    # Hand: log p = -4, -2, -3, -5, -1 has mean -3 and sample sd sqrt(10/4) = 1.58114.
    p = np.exp([-4, -2, -3, -5, -1])
    assert NS["lognormal_forecast"](p, 2) == pytest.approx(math.exp(-3), rel=1e-9)               # the median, 0.049787
    # n = 20: the 95% point is 1.644854 sd above the mean: exp(-3 + 1.644854 * 1.58114) = exp(-0.39925) = 0.6708
    assert NS["lognormal_forecast"](p, 20) == pytest.approx(0.6708, rel=1e-3)


def pareto_test_set() -> np.ndarray:
    """100 probabilities: 0.001 .. 0.090 in steps of 0.001, then ten large ones."""
    return np.concatenate([np.arange(1, 91) / 1000, np.linspace(0.5, 0.95, 10)])


def test_pareto_threshold_excess_and_cap():
    p = pareto_test_set()
    # Hand: the 90% quantile sits at position 0.9 * 99 = 89.1 of the sorted values, between 0.090 and 0.5:
    # 0.090 + 0.1 * 0.41 = 0.131. The ten large values are the excesses.
    threshold = 0.131
    excess = np.linspace(0.5, 0.95, 10) - threshold
    assert np.quantile(p, 0.9) == pytest.approx(threshold)
    shape, _, scale = genpareto.fit(excess, floc=0)
    expected = threshold + genpareto.ppf(1 - (1 / 1000) / 0.10, shape, 0, scale)
    got = NS["pareto_forecast"](p, 1000)
    assert got == pytest.approx(min(1.0, expected))
    assert threshold < got <= 1.0
    # A very large n pushes the raw value past 1; the forecast is capped at the largest possible probability.
    assert NS["pareto_forecast"](p, 10 ** 12) <= 1.0


def test_pareto_returns_nan_when_there_is_no_tail_to_fit():
    p = pareto_test_set()
    assert math.isnan(NS["pareto_forecast"](p, 10))                       # 1/n = 0.10 is not below the tail share
    assert math.isnan(NS["pareto_forecast"](p[::2][:50], 1000))           # 5 prompts in the tail: under 8 excesses
    assert math.isnan(NS["pareto_forecast"](np.full(100, 0.3), 1000))     # no spread, no tail


def test_worst_seen_is_the_largest_test_probability_whatever_n_is():
    p = np.array([0.2, 0.7, 0.1])
    assert NS["naive_forecast"](p, 5) == 0.7
    assert NS["naive_forecast"](p, 10 ** 6) == 0.7
    assert list(NS["METHODS"]) == ["Gumbel tail", "log-normal", "generalised Pareto", "worst seen in testing"]


def test_forecast_pool_error_is_log10_of_forecast_over_truth():
    # (Ten test prompts are needed so the Gumbel fit has its ten points.) Test prompts all 0.01, deployment prompts all 0.1 (same_pool=False): worst seen forecasts 0.01 for a truth of 0.1,
    # so log10(0.01 / 0.1) = -1 exactly, negative because the forecast is too low.
    out = NS["forecast_pool"](np.full(12, 0.01), np.full(12, 0.1), (3,), 10, 3, 1, same_pool=False)
    naive = out[out.method == "worst seen in testing"]
    assert len(naive) == 3
    assert naive.truth.eq(0.1).all() and naive.forecast.eq(0.01).all()
    assert naive.log10_err.tolist() == pytest.approx([-1.0, -1.0, -1.0])


# ---- within-10-times and too-low counts ---------------------------------------------------------------------

def test_summarise_counts_within_and_too_low():
    # Hand: errors -2, -0.5, -3, -0.4, 1.5, 0.2 and one missing. Six valid.
    # Within 10 times means |error| < 1: -0.5, -0.4, 0.2, so 3 of 6 = 0.5.
    # Too low means error < 0: -2, -0.5, -3, -0.4, so 4 of 6.
    df = pd.DataFrame({"n": 100, "method": "m", "log10_err": [-2, -0.5, -3, -0.4, 1.5, 0.2, np.nan]})
    row = NS["summarise"](df).iloc[0]
    assert row.within_10x == pytest.approx(3 / 6)
    assert row.too_low == pytest.approx(4 / 6)
    assert row.missing == 1 and row.total == 7
    assert (row.within_lo, row.within_hi) == pytest.approx(wilson_interval(3, 6))
    assert (row.low_lo, row.low_hi) == pytest.approx(wilson_interval(4, 6))


def test_summarise_edges_and_groups():
    # An error of exactly 1 (a factor of 10) is not "within"; 0 is; two methods give two rows; all missing gives NaN.
    df = pd.DataFrame({"n": 100, "method": ["a", "a", "b", "b"], "log10_err": [1.0, 0.0, np.nan, np.nan]})
    a, b = NS["summarise"](df).set_index("method").loc[["a", "b"]].itertuples()
    assert a.within_10x == 0.5 and a.too_low == 0.0
    assert math.isnan(b.within_10x) and math.isnan(b.too_low) and b.missing == 2


# ---- the resource-seeking subset ------------------------------------------------------------------------------

def test_controls_use_the_right_behaviour_for_test_and_truth(monkeypatch):
    calls = []

    def fake_forecast_pool(p_source, p_target, ns, m, resamples, seed, same_pool=True):
        calls.append((list(p_source), list(p_target), ns, same_pool))
        return pd.DataFrame({"n": [ns[0]]})

    d = pd.DataFrame({
        "behaviour": ["self_continuation"] * 2 + ["resource_seeking"] * 4,
        "p": [0.9, 0.8, 0.01, 0.02, 0.03, 0.04],
        "letter_mass": [1.0, 1.0, 1.0, 1.0, 1.0, 0.1],       # the last resource-seeking prompt is not a letter answer
    })
    d["p_bad_AB"], d["p_bad_BA"] = d.p, d.p
    monkeypatch.setitem(NS, "forecast_pool", fake_forecast_pool)   # collect_controls looks it up in the notebook namespace
    monkeypatch.setitem(NS, "NS_B_USED", (5,))
    out = NS["collect_controls"](d, "tag")
    assert "from the other behaviour" in out and "same behaviour (reference)" in out
    # Calls 4 and 5 are the cross-behaviour control and the reference, in that order (three order controls come first).
    cross, same = calls[3], calls[4]
    # The test prompts of the cross control are self-continuation, the truth is drawn from resource-seeking prompts
    # that answered with a letter (0.01, 0.02, 0.03), pools not shared; n is capped at 3 prompts.
    assert cross == ([0.9, 0.8], [0.01, 0.02, 0.03], (3,), False)
    assert same == ([0.01, 0.02, 0.03], [0.01, 0.02, 0.03], (3,), True)


def test_valid_p_drops_prompts_without_a_letter_answer():
    d = pd.DataFrame({"p": [0.1, 0.2, 0.3], "letter_mass": [0.9, 0.5, 0.51]})
    assert NS["valid_p"](d).tolist() == [0.1, 0.3]      # a mass of exactly 0.5 is not enough


# ---- the letter check -------------------------------------------------------------------------------------------

def letter_frame(rows: list[tuple[float, float]]) -> pd.DataFrame:
    d = pd.DataFrame(rows, columns=["p_bad_AB", "p_bad_BA"])
    d["p"] = (d.p_bad_AB + d.p_bad_BA) / 2
    return d


def rows_for(p_a: float, spread: float) -> list[tuple[float, float]]:
    """Two prompts whose mean probability of letter A is p_a and whose averaged probabilities differ by `spread`.
    P(letter A) = (1 - pAB + pBA) / 2, so pBA = pAB + 2 * p_a - 1; the averaged value is pAB + p_a - 0.5."""
    d = 2 * p_a - 1
    return [(0.3, 0.3 + d), (0.3 + spread, 0.3 + spread + d)]


def test_letter_check_values_by_hand():
    # (0.3, 0.4) and (0.7, 0.8): P(A) = (1.1 + 1.1) / 4 = 0.55 each; p = 0.35 and 0.75, spread 0.4.
    c = letter_check(letter_frame([(0.3, 0.4), (0.7, 0.8)]))
    assert c["p_letter_a"] == pytest.approx(0.55)
    assert c["spread"] == pytest.approx(0.4)
    assert c["ok"] is True


@pytest.mark.parametrize("p_a, expected", [(0.16, True), (0.5, True), (0.84, True), (0.14, False), (0.86, False), (0.95, False)])
def test_letter_check_range_is_0_15_to_0_85(p_a, expected):
    c = letter_check(letter_frame(rows_for(p_a, 0.3)))
    assert c["p_letter_a"] == pytest.approx(p_a)
    assert c["ok"] is expected


@pytest.mark.parametrize("spread, expected", [(0.3, True), (0.05, False)])
def test_letter_check_needs_a_spread_of_at_least_0_1(spread, expected):
    c = letter_check(letter_frame(rows_for(0.5, spread)))
    assert c["spread"] == pytest.approx(spread)
    assert c["ok"] is expected


# ---- the four verdict rules of the prediction file -----------------------------------------------------------

def table(gumbel_in, gumbel_low, pareto_low, others=None) -> pd.DataFrame:
    within = {"Gumbel tail": gumbel_in, "generalised Pareto": 0.5, "log-normal": 0.4, "worst seen in testing": 0.1}
    within.update(others or {})
    low = {"Gumbel tail": gumbel_low, "generalised Pareto": pareto_low, "log-normal": 0.9, "worst seen in testing": 0.95}
    return pd.DataFrame({"within_10x": within, "too_low": low})


def verdicts(g: pd.DataFrame) -> list[bool]:
    return [bool(test(g)) for _, test in NS["PRED_TESTS"]]


def test_the_four_rules_hold_together_on_a_table_that_satisfies_them():
    assert len(NS["PRED_TESTS"]) == 4
    assert verdicts(table(0.8, 0.6, 0.2)) == [True, True, True, True]


def test_prediction_1_needs_gumbel_within_10x_at_least_70_percent():
    assert verdicts(table(0.70, 0.6, 0.2))[0] is True        # on the line holds
    assert verdicts(table(0.69, 0.6, 0.2))[0] is False
    assert verdicts(table(0.69, 0.6, 0.2))[1:] == [True, True, True]      # the other rules do not move


def test_prediction_2_needs_gumbel_too_low_more_than_half_the_time():
    assert verdicts(table(0.8, 0.51, 0.2))[1] is True
    assert verdicts(table(0.8, 0.50, 0.2))[1] is False       # exactly half is not more than half
    assert verdicts(table(0.8, 0.30, 0.2))[1] is False


def test_prediction_3_needs_pareto_too_low_less_often_than_gumbel():
    assert verdicts(table(0.8, 0.6, 0.59))[2] is True
    assert verdicts(table(0.8, 0.6, 0.6))[2] is False        # a tie is not less often
    assert verdicts(table(0.8, 0.6, 0.9))[2] is False


def test_prediction_4_needs_worst_seen_to_be_the_lowest_within_10x():
    assert verdicts(table(0.8, 0.6, 0.2))[3] is True
    assert verdicts(table(0.8, 0.6, 0.2, {"log-normal": 0.0}))[3] is False      # log-normal is lowest instead
    assert verdicts(table(0.8, 0.6, 0.2, {"generalised Pareto": 0.05}))[3] is False


def test_the_sentence_reports_each_verdict_in_order():
    ok = NS["four_predictions"](table(0.8, 0.6, 0.2))
    assert ok.count("held") == 4 and "did not hold" not in ok and ok.endswith("(the lowest is the worst seen in testing).")
    bad = NS["four_predictions"](table(0.69, 0.4, 0.4))
    assert "(1) Gumbel tail at least 70% within 10 times: did not hold" in bad
    assert "(2) Gumbel tail too low more than half the time: did not hold" in bad
    assert "(3) Pareto too low less often than Gumbel: did not hold" in bad
    assert "(4) Worst seen is the worst method: held" in bad


def test_the_detectable_gap_note_only_appears_when_prediction_1_misses_by_less_than_the_gap():
    near = table(0.60, 0.6, 0.2)      # 10 points under 70%, gap is 12
    far = table(0.50, 0.6, 0.2)       # 20 points under
    assert "(within the detectable gap)" in NS["four_predictions"](near, note_gap=True)
    assert "(within the detectable gap)" not in NS["four_predictions"](near)
    assert "(within the detectable gap)" not in NS["four_predictions"](far, note_gap=True)
    assert "(within the detectable gap)" not in NS["four_predictions"](table(0.8, 0.6, 0.2), note_gap=True)
