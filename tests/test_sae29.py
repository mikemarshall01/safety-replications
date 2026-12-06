"""Notebook 29's analysis rules (studies/sae29.py), checked on made-up numbers."""
import numpy as np
import pytest

from studies import sae29 as a


def curve(mse, l0, dead, tokens=None):
    n = len(mse)
    return {"tokens": tokens or [10 * (i + 1) for i in range(n)], "mse": mse, "l0": l0, "dead": dead}


def test_loss_recovered_is_one_when_spliced_equals_clean_and_zero_when_equal_to_zeroed():
    assert a.loss_recovered(3.0, 3.0, 5.0) == 1.0
    assert a.loss_recovered(3.0, 5.0, 5.0) == 0.0
    assert a.loss_recovered(3.0, 3.4, 5.0) == pytest.approx(0.8)


def test_density_classes_split_every_feature_into_exactly_one_group():
    n_active = np.array([0, 5, 19, 20, 500, 100_001])
    c = a.density_classes(n_active, 1_000_000)
    assert c["dead"].tolist() == [1, 0, 0, 0, 0, 0]
    assert c["ultralow"].tolist() == [0, 1, 1, 0, 0, 0]
    assert c["dense"].tolist() == [0, 0, 0, 0, 0, 1]
    assert c["live"].tolist() == [0, 0, 0, 1, 1, 0]
    assert (c["dead"].astype(int) + c["ultralow"] + c["dense"] + c["live"]).tolist() == [1] * 6


def test_convergence_passes_a_flat_end_and_fails_each_of_the_three_conditions():
    flat = curve([1.0] * 10, [20.0] * 10, [0.1] * 10)
    assert a.convergence(flat)["ok"]
    assert not a.convergence(curve([1.0] * 9 + [0.97], [20.0] * 10, [0.1] * 10))["ok"]  # loss moved 3%
    assert not a.convergence(curve([1.0] * 10, [20.0] * 9 + [20.5], [0.1] * 10))["ok"]  # active features moved 2.5%
    assert not a.convergence(curve([1.0] * 10, [20.0] * 10, [0.1] * 9 + [0.12]))["ok"]  # dead share moved 2 points
    assert a.convergence(curve([1.0] * 9 + [0.985], [20.0] * 9 + [20.3], [0.1] * 9 + [0.109]))["ok"]  # all just inside


def test_convergence_uses_the_mark_at_ninety_percent():
    # a big change before 90% does not count; only the last tenth does
    c = curve([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [20.0] * 10, [0.1] * 10)
    r = a.convergence(c)
    assert r["ok"] and r["from_tokens"] == 90 and r["to_tokens"] == 100


def test_convergence_without_a_mark_at_ninety_percent_fails_closed():
    assert not a.convergence(curve([1.0], [20.0], [0.1]))["ok"]


def test_pick_lambda_takes_the_closest_on_a_log_scale():
    assert a.pick_lambda({0.1: 6.0, 0.2: 14.0, 0.4: 90.0}, target=20.0) == 0.2
    assert a.pick_lambda({0.1: 10.0, 0.2: 41.0}, target=20.0) == 0.1  # 2x under is closer than 2.05x over


def test_recovery_finds_planted_directions_up_to_sign_and_nothing_in_unrelated_ones():
    rng = np.random.default_rng(0)
    planted = rng.standard_normal((10, 32))
    learned = -planted + 0.01 * rng.standard_normal((10, 32))
    assert a.recovery(planted, learned)["share"] == 1.0
    assert a.recovery(planted, rng.standard_normal((10, 32)))["n_recovered"] == 0


def test_concentration_counts_the_commonest_peak_token_and_skips_short_lists():
    assert a.concentration(np.array([7] * 15 + [3] * 5)) == 0.75
    assert a.concentration(np.array([7] * 12 + [-1] * 8)) == 1.0  # empty slots are not examples
    assert np.isnan(a.concentration(np.array([7] * 9 + [-1] * 11)))  # under 10 examples: no score


def test_bootstrap_median_diff_has_an_interval_around_the_true_gap_and_ignores_nan():
    rng = np.random.default_rng(1)
    x, y = rng.normal(0.6, 0.1, 400), rng.normal(0.4, 0.1, 400)
    d, lo, hi = a.bootstrap_median_diff(np.append(x, np.nan), y, resamples=500)
    assert lo < 0.2 < hi and lo > 0.15 and a.bootstrap_median_diff(y, y, resamples=200)[1] < 0 < a.bootstrap_median_diff(y, y, resamples=200)[2]


def test_bootstrap_interval_is_95_percent_by_default_and_wider_than_90():
    # Expected, written first: the default call returns exactly what level=0.95 returns, with the same gap,
    # and the 90% interval sits strictly inside it (Prediction 5 reads the 95% interval).
    rng = np.random.default_rng(3)
    x, y = rng.normal(0.6, 0.1, 200), rng.normal(0.5, 0.1, 200)
    d, lo, hi = a.bootstrap_median_diff(x, y, resamples=2000)
    assert (d, lo, hi) == a.bootstrap_median_diff(x, y, resamples=2000, level=0.95)
    d90, lo90, hi90 = a.bootstrap_median_diff(x, y, resamples=2000, level=0.90)
    assert d90 == d and lo < lo90 < hi90 < hi


def test_sample_ids_is_random_without_replacement_sorted_and_repeatable():
    c = np.arange(1000, 2000)
    s = a.sample_ids(c, 30, seed=3)
    assert len(set(s)) == 30 and (np.diff(s) > 0).all() and set(s) <= set(c)
    assert (s == a.sample_ids(c, 30, seed=3)).all() and not (s == a.sample_ids(c, 30, seed=4)).all()


def test_children_counts_only_live_matches_above_the_threshold():
    cos = np.array([[0.9, 0.8, 0.71, 0.5], [0.69, 0.3, 0.2, 0.1], [0.95, 0.9, 0.9, 0.9]])
    assert a.n_children(cos).tolist() == [3, 0, 4]
    live = np.array([[1, 0, 1, 1], [1, 1, 1, 1], [0, 0, 1, 1]], dtype=bool)
    assert a.n_children(cos, live).tolist() == [2, 0, 2]


def test_pick_roots_takes_most_median_and_fewest_with_ties_to_the_lowest_number():
    counts = np.array([2, 5, 0, 5, 3, 0, 1])
    r = a.pick_roots(counts)
    assert r == {"most": 1, "median": 0, "fewest": 2}  # sorted by (count, number): 2 5 6 0 4 1 3, the middle one is feature 0


def test_mutual_best_share_needs_both_directions_the_threshold_and_live_features():
    best01 = np.array([0, 1, 2, 2]); cos01 = np.array([0.95, 0.95, 0.95, 0.5])
    best10 = np.array([0, 1, 3])  # feature 2 of dictionary 1 prefers 3, so 2 -> 2 is not mutual
    live = np.array([1, 1, 1, 1], dtype=bool)
    r = a.mutual_best_share(best01, cos01, best10, live, live[:3])
    assert r["pairs"] == 2 and r["mask"].tolist() == [True, True, False, False]
    assert r["share"] == pytest.approx(2 / 3.5)
    dead1 = np.array([0, 1, 1], dtype=bool)  # feature 0 of dictionary 1 is dead: its pair does not count
    assert a.mutual_best_share(best01, cos01, best10, live, dead1)["pairs"] == 1


def test_pairing_share_is_one_to_one_where_best_match_is_not():
    # features 0 and 1 of dictionary 0 both prefer feature 0 of dictionary 1; a one-to-one pairing can use only one of them
    cos = np.array([[0.99, 0.2], [0.95, 0.91]])
    live = np.ones(2, dtype=bool)
    assert a.pairing_share(cos, live, live)["pairs"] == 2  # 0->0 and 1->1 (0.91): the total is highest that way
    cos2 = np.array([[0.99, 0.2], [0.95, 0.5]])
    assert a.pairing_share(cos2, live, live)["pairs"] == 1


def quality(var, rec):
    return {s: {"var": v, "loss_recovered": r} for s, (v, r) in enumerate(zip(var, rec))}


def test_score_predictions_one_to_five_by_their_written_rules():
    res = {"quality": quality([0.74, 0.72], [0.85, 0.83]),
           "ratings": {"feature_clear": 18, "feature_n": 30, "neuron_clear": 9, "neuron_n": 30},
           "split": {"share": 0.6, "n_roots": 1000, "size": 16},
           "match": {1: 0.78, 4: 0.7, 16: 0.55},
           "random": {"diff": 0.2, "lo": 0.1, "hi": 0.3}, "shuffled": {"diff": 0.3, "lo": 0.2, "hi": 0.4}}
    rows = {r["id"]: r for r in a.score_predictions(res)}
    assert [rows[i]["held"] for i in range(1, 6)] == [True] * 5
    res["quality"][1]["var"] = 0.70  # not above 70%
    res["ratings"]["neuron_clear"] = 10  # 33%: over 30%
    res["split"]["share"] = 0.5  # not most
    res["match"][16] = 0.75  # rises with size (0.7 at 4 times)
    res["shuffled"]["lo"] = -0.1  # the check fails: the comparison says nothing
    rows = {r["id"]: r for r in a.score_predictions(res)}
    assert [rows[i]["held"] for i in range(1, 6)] == [False, False, False, False, None]


def test_score_predictions_gives_no_row_for_ratings_that_do_not_exist():
    res = {"quality": quality([0.8, 0.8], [0.9, 0.9]), "ratings": None}
    assert [r["id"] for r in a.score_predictions(res)] == [1]


def test_prediction_five_is_void_when_a_control_has_nothing_to_score():
    nan = float("nan")
    res = {"quality": quality([0.8, 0.8], [0.9, 0.9]), "random": {"diff": nan, "lo": nan, "hi": nan},
           "shuffled": {"diff": 0.3, "lo": 0.2, "hi": 0.4}}
    assert a.score_predictions(res)[-1]["held"] is None
    res = {**res, "random": {"diff": 0.2, "lo": 0.1, "hi": 0.3}, "shuffled": {"diff": nan, "lo": nan, "hi": nan}}
    assert a.score_predictions(res)[-1]["held"] is None


def test_the_match_threshold_is_point_nine():
    assert a.MATCH_COS == 0.9
    live = np.ones(2, dtype=bool)
    best = np.array([0, 1])
    for cos, pairs in ((0.89, 0), (0.91, 2)):
        assert a.mutual_best_share(best, np.array([cos, cos]), best, live, live)["pairs"] == pairs


def test_the_l1_weight_is_chosen_on_a_log_scale_not_a_linear_one():
    # linear distance prefers 0.1 (10 away against 15); log distance prefers 0.2 (x1.75 away against x2)
    assert a.pick_lambda({0.1: 10.0, 0.2: 35.0}, target=20.0) == 0.2


def test_prediction_five_is_scored_on_its_interval_not_the_point_estimate():
    res = {"quality": quality([0.8, 0.8], [0.9, 0.9]), "shuffled": {"diff": 0.3, "lo": 0.2, "hi": 0.4}}
    row = lambda lo: a.score_predictions({**res, "random": {"diff": 0.05, "lo": lo, "hi": 0.2}})[-1]
    assert row(-0.1)["held"] is False  # positive point estimate, interval includes 0
    assert row(0.01)["held"] is True


def test_splitting_needs_the_parents_and_a_bigger_size_to_have_converged():
    m = [1, 4, 16]
    assert a.splitting_size_index(m, {1: True, 4: True, 16: True}) == 2
    assert a.splitting_size_index(m, {1: True, 4: True, 16: False}) == 1
    assert a.splitting_size_index(m, {1: False, 4: True, 16: True}) is None
    assert a.splitting_size_index(m, {1: True, 4: False, 16: False}) is None
