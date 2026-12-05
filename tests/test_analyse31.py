"""Notebook 31: the measures and verdicts, on made-up numbers (nothing here is a result)."""
import numpy as np
import pytest

from studies import analyse31 as A

L = 6        # readings below the last; arrays have L + 1 columns


def unit(kl, loss=None, bias=None, n=20):
    kl = np.tile(np.array(kl + [0.0], float), (n, 1))
    loss = np.tile(np.array(loss if loss is not None else [5, 4, 3.5, 3, 2.8, 2.7, 2.6], float), (n, 1))
    bias = np.array(bias if bias is not None else [1.0] * L + [0.0], float)
    return {"kl": kl, "loss": loss, "bias": bias, "depth": np.zeros((n, 5), int)}


LOGIT = [6, 5, 4, 3, 2, 1]
GOOD = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]            # below the logit lens everywhere, biggest drop at reading 0


def test_combine():
    assert A.combine([True, True]) == "held"
    assert A.combine([True, False]) == "split"
    assert A.combine([False, False]) == "did not hold"


def test_p1_held_and_each_way_to_fail():
    r = A.p1_model(unit(LOGIT), [unit(GOOD)] * 3)
    assert r["held"] and r["largest_drop_reading"] == 0 and r["early_third"] and r["first_third_readings"] == 2
    worse = GOOD[:4] + [2.5] + GOOD[5:]                                  # one reading where the tuned lens is worse, in one seed
    r = A.p1_model(unit(LOGIT), [unit(GOOD), unit(GOOD), unit(worse)])
    assert not r["every_layer_all_seeds"] and not r["held"] and r["smallest_drop_per_seed"][2] < 0
    late = [6, 5, 4, 3, 2, 1.0]
    r = A.p1_model(unit(LOGIT), [unit([5.9, 4.9, 3.9, 2.9, 1.9, 0.0])] * 3)     # every reading lower, but the biggest drop is at the last of six
    assert r["every_layer_all_seeds"] and r["largest_drop_reading"] == 5 and not r["early_third"] and not r["held"]
    assert not A.p1_model(unit(LOGIT), [])["held"]


def test_p2():
    lg = unit(LOGIT, bias=[3, 3, 3, 3, 3, 3, 0])
    assert A.p2_model(lg, [unit(GOOD, bias=[1, 1, 1, 1, 1, 1, 0])] * 3)["held"]
    r = A.p2_model(lg, [unit(GOOD, bias=[4, 4, 4, 4, 4, 4, 0])] * 3)
    assert not r["held"] and not r["logit_above_tuned_at_every_reading"]
    one_seed_fails = [unit(GOOD, bias=[1] * 6 + [0])] * 2 + [unit(GOOD, bias=[3.5] * 6 + [0])]
    assert not A.p2_model(lg, one_seed_fails)["held"]


def test_p3_rise_limit_and_ending():
    ok = unit(GOOD, loss=[5, 4, 4.09, 3, 2.8, 2.7, 2.6])
    assert A.p3_model([ok])["held"]
    big = unit(GOOD, loss=[5, 4, 4.2, 3, 2.8, 2.7, 2.6])
    r = A.p3_model([ok, big])
    assert not r["held"] and r["largest_rise_per_seed"][1] == pytest.approx(0.2)
    assert not A.p3_model([unit(GOOD, loss=[2.0, 2.05, 2.1, 2.1, 2.05, 2.0, 2.0])])["held"]       # ends no lower than it began


def test_p4_ten_percent_and_not_tested():
    mine = [unit([1.0, 1, 1, 1, 1, 1])] * 3
    assert A.p4(mine, unit([0.95, 0.95, 0.95, 0.95, 0.95, 0.95]))["verdict"] == "held"        # gap 5.3%
    assert A.p4(mine, unit([0.8] * 6))["verdict"] == "did not hold"                            # gap 25%
    assert A.p4(mine, unit([0.91] * 6))["verdict"] == "held"                                   # gap 9.9%
    assert A.p4(mine, None)["verdict"] == "not tested"


def ext(depths):
    return {s: {"depth": np.full((4, 5), d)} for s, d in depths.items()}


def test_p5_planted_trend_and_flat_and_missing():
    falling = dict(zip(A.P5_STEPS, [10, 9, 8, 7, 6, 5, 4.0]))
    assert A.p5(ext(falling))["verdict"] == "held"
    r = A.p5(ext(dict(zip(A.P5_STEPS, [5, 5, 5, 5, 5, 5, 5.0]))))
    assert r["verdict"] == "did not hold"                              # rho is not below 0 for a flat series
    rising = dict(zip(A.P5_STEPS, [4, 5, 6, 7, 8, 9, 10.0]))
    assert A.p5(ext(rising))["verdict"] == "did not hold"
    mixed = dict(zip(A.P5_STEPS, [10, 3, 9, 7, 6, 5, 8.0]))         # rho < 0 but 143,000 is above 1,000
    r = A.p5(ext(mixed))
    assert r["rho"] < 0 and not r["depth_143000_below_1000"] and r["verdict"] == "did not hold"
    assert A.p5(ext({0: 12, 1000: 5, 143000: 3}))["verdict"] == "cannot be judged"
    assert A.p5(ext({0: 12, **falling}))["verdict"] == "held"           # step 0 is shown and not scored


def test_scorecard_and_lines_in_both_modes():
    m = {"logit": unit(LOGIT), "tuned": [unit(GOOD)] * 3, "shuffled": unit([7] * 6), "library": unit([0.78] * 6)}
    rows = A.scorecard({"a": m, "b": m}, ext(dict(zip(A.P5_STEPS, [10, 9, 8, 7, 6, 5, 4.0]))), "a")
    assert [r["n"] for r in rows] == [1, 2, 3, 4, 5]
    assert rows[0]["verdict"] == "held" and rows[3]["verdict"] == "held" and rows[4]["verdict"] == "held"
    assert all(A.score_line(r, False).startswith(f"Prediction {r['n']}") for r in rows)
    assert all("PILOT, no verdict" in A.score_line(r, True) for r in rows)
    m2 = dict(m, tuned=[unit(GOOD)] * 3)
    m2["logit"] = unit([0.5] * 6)                                       # the logit lens already better: prediction 1 fails in b only
    rows = A.scorecard({"a": m, "b": m2}, {}, "a")
    assert rows[0]["verdict"] == "split" and rows[4]["verdict"] == "cannot be judged"


def test_controls():
    m = {"logit": unit(LOGIT), "tuned": [unit(GOOD)], "shuffled": unit([7] * 6)}
    c = A.controls(m)
    assert c["shuffled_above_trained_everywhere"] and c["largest_kl_at_last_reading"] == 0
    m["shuffled"] = unit([0.4] * 6)
    assert not A.controls(m)["shuffled_above_trained_everywhere"]


def test_small_helpers():
    assert A.first_settled([["a", "b"], ["c", "b"], ["c", "b"]]) == [1, 0]
    x = np.random.default_rng(0).normal(3, 1, 400)
    lo, hi = A.boot_ci(x)
    assert lo < x.mean() < hi and hi - lo < 0.4
    assert A.depth_counts(np.array([[0, 2, 2]]), 4).tolist() == [1, 0, 2, 0]


def test_plumbing_tables_load_and_score():
    if not (A.PLUMB_LENS / "run_info.json").exists():
        pytest.skip("plumbing lens tables not present")
    models = {k: A.load_model(A.PLUMB_LENS, tag) for tag, k in A.PLUMB_MODELS}
    assert all(m["logit"] is not None and len(m["tuned"]) == 3 and m["shuffled"] is not None for m in models.values())
    assert models["tiny GPT-2 style"]["library"] is not None
    rows = A.scorecard(models, A.load_ext(A.EXT_PLUMB), "tiny GPT-2 style")
    assert [r["n"] for r in rows] == [1, 2, 3, 4, 5] and rows[4]["verdict"] == "cannot be judged"


def test_p2_and_p3_split_when_held_in_one_model_only():
    lg = unit(LOGIT, bias=[3] * 6 + [0])
    good2 = A.p2_model(lg, [unit(GOOD, bias=[1] * 6 + [0])] * 3)["held"]
    bad2 = A.p2_model(lg, [unit(GOOD, bias=[4] * 6 + [0])] * 3)["held"]
    good3 = A.p3_model([unit(GOOD)])["held"]
    bad3 = A.p3_model([unit(GOOD, loss=[5, 4, 4.5, 3, 2.8, 2.7, 2.6])])["held"]
    assert A.combine([good2, bad2]) == "split" and A.combine([good3, bad3]) == "split"


def test_lens_is_full_accepts_a_library_that_was_not_tested(tmp_path):
    import json as _j
    units = [("gpt2", u) for u in ("logit", "tuned_seed0", "tuned_seed1", "tuned_seed2", "shuffled_seed0")]
    units += [("pythia160m_s143000", u) for u in ("logit", "tuned_seed0", "tuned_seed1", "tuned_seed2", "shuffled_seed0")]
    units += [(f"pythia160m_s{s}", u) for s in (0, 1000, 20000) for u in ("logit", "tuned_seed0")]
    for t, u in units:
        (tmp_path / t / u).mkdir(parents=True); (tmp_path / t / u / "_done.json").write_text("{}")
    assert not A.lens_is_full(tmp_path)
    (tmp_path / "gpt2" / "library").mkdir()
    (tmp_path / "gpt2" / "library" / "_not_tested.json").write_text(_j.dumps({"reason": "shape"}))
    assert A.lens_is_full(tmp_path)


def test_p1_boundary_of_the_first_third_with_twelve_readings():
    lg = unit([5.0] * 12)
    at3, at4 = [4.0] * 12, [4.0] * 12
    at3[3] = at4[4] = 1.0
    assert A.p1_model(lg, [unit(at3)] * 3)["held"]                  # reading 3 is in the first third (0 to 3)
    r = A.p1_model(lg, [unit(at4)] * 3)
    assert r["first_third_readings"] == 4 and r["largest_drop_reading"] == 4 and not r["held"]


def test_p4_not_tested_when_the_identity_control_fails_and_signed_difference_shown():
    m = {"logit": dict(unit(LOGIT), meta={"identity_max_abs_diff_loss": 0.0, "identity_max_abs_diff_kl": 0.0}),
         "tuned": [unit(GOOD)] * 3, "shuffled": unit([7] * 6), "library": unit([0.78] * 6)}
    rows = A.scorecard({"a": m, "b": m}, {}, "a")
    assert rows[3]["verdict"] == "held" and "mine minus library" in A.score_line(rows[3], False)
    bad = dict(m, logit=dict(m["logit"], meta={"identity_max_abs_diff_loss": 2e-4, "identity_max_abs_diff_kl": 0.0}))
    rows = A.scorecard({"a": bad, "b": m}, {}, "a")
    assert rows[3]["verdict"] == "not tested" and "zero weights" in A.score_line(rows[3], False)


def test_a_model_with_no_tuned_lens_scores_and_prints():
    m = {"logit": unit(LOGIT), "tuned": [unit(GOOD)] * 3, "shuffled": None, "library": None}
    none = {"logit": unit(LOGIT), "tuned": [], "shuffled": None, "library": None}
    rows = A.scorecard({"a": m, "b": none}, {}, "a")
    assert [r["verdict"] for r in rows[:3]] == ["split", "did not hold", "split"]
    assert all(A.score_line(r, False) for r in rows)
