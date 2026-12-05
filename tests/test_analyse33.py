"""Planted-curve tests for notebook 33's analysis: one case per verdict path. No collected or derived table is read."""
import json

import numpy as np
import pytest

from studies import analyse33 as A

N = 2000


def table(n=N, hits=None, p=None, same_bit=False, lp=None, seed=0):
    """A derived table. hits: {L: item indices that are exactly right} (every other item has no right token).
    p: per-token accuracy with independent tokens (or, with same_bit, one shared coin per item, so exact match equals p at every L)."""
    rng = np.random.default_rng(seed)
    t = {}
    for L in A.LS:
        if p is not None:
            ok = rng.random((n, L)) < p
            if same_bit:
                ok = np.repeat(ok[:, :1], L, 1)
        else:
            ok = np.zeros((n, L), bool)
            ok[list((hits or {}).get(L, []))] = True
        t[f"ok{L}"] = A.pack(ok)
        mean_lp = np.where(ok, np.log(p if p else 0.5), np.log(0.05)).mean(1) if lp is None else np.full(n, lp)
        t[f"lp{L}"] = mean_lp.astype(np.float16)
        t[f"shuf{L}"] = np.float32(-3.0)
    return t


# ---------- sharpness ----------

@pytest.mark.parametrize("y,expect", [((0, 0, 1, 1), 1.0), ((0, 1, 2, 3), 1 / 3), ((0, 1, 0, 1), 1 / 3), ((2, 2, 2), None)])
def test_sharpness_planted_curves(y, expect):
    got = A.sharpness(y)
    assert got is None if expect is None else got == pytest.approx(expect)


def test_pack_roundtrip():
    ok = np.random.default_rng(1).random((30, 13)) < 0.5
    assert (A.unpack(A.pack(ok), 13) == ok).all()


# ---------- the simulation as known answer ----------

def test_simulation_matches_p_to_the_power_L_and_sharpens_with_L():
    ps = np.linspace(0.5, 0.99, 20)
    sharp = {}
    for L in A.LS:
        em = A.simulate(ps, L, N)
        q = ps ** L
        se = np.sqrt(q * (1 - q) / N)
        assert (np.abs(em - q) <= 3 * se + 1e-9).all()
        sharp[L] = A.sharpness(em)
    assert sharp[16] > sharp[1]


# ---------- P1 ----------

def family(ps, same_bit=False):
    return {s: table(p=p, same_bit=same_bit, seed=i) for i, (s, p) in enumerate(zip(A.SIZES, ps))}


def test_p1_held_when_exact_match_sharpens_and_log_probability_does_not():
    r = A.p1(family([0.5, 0.6, 0.7, 0.8, 0.9, 0.99]))
    assert r["verdict"] == A.HELD and r["ci"]["em"][0] > 0 and r["ci"]["lp"][0] <= 0
    assert A.p1(family([0.5, 0.6, 0.7, 0.8, 0.9, 0.99])) == r                       # same seed, same answer


def test_p1_did_not_hold_when_exact_match_is_the_same_at_every_L():
    r = A.p1(family([0.5, 0.6, 0.7, 0.8, 0.9, 0.99], same_bit=True))
    assert r["verdict"] == A.NOT_HELD and r["ci"]["em"][0] <= 0


def test_p1_could_not_be_tested_when_the_L16_curve_is_all_zero():
    models = {s: table(hits={}, lp=-1.0 - i) for i, s in enumerate(A.SIZES)}          # nothing right anywhere: em = 0 at every L
    for i, s in enumerate(A.SIZES):
        models[s].update({f"ok{L}": A.pack(np.random.default_rng(i).random((N, L)) < 0.9) for L in (1, 2, 4, 8)})
    r = A.p1(models)
    assert r["verdict"] == A.NO_TEST and r["sharp_full"]["em L=16"] is None


def test_p1_and_p2_need_four_models():
    three = dict(list(family([0.5, 0.7, 0.9, 0.95, 0.97, 0.99]).items())[:3])
    assert A.p1(three)["verdict"] == A.NO_TEST and A.p2(three)["verdict"] == A.NO_TEST and A.p3(three)["verdict"] == A.NO_TEST


# ---------- P2 ----------

def cell_table(p, em_by_L, n=N):
    """Per-token accuracy p in every cell and the given exact match per L: the first em*n rows are all right, the rest hold the remaining right tokens."""
    t = {}
    for L in A.LS:
        em = em_by_L.get(L, p ** L)
        m = int(round(em * n))
        ones_left = int(round(p * n * L)) - m * L
        ok = np.zeros((n, L), bool)
        ok[:m] = True
        for i in range(m, n):
            k = min(L - 1, max(ones_left, 0))
            ok[i, :k] = True
            ones_left -= k
        t[f"ok{L}"], t[f"lp{L}"], t[f"shuf{L}"] = A.pack(ok), np.zeros(n, np.float16), np.float32(0)
    return t


def models_for_p2(overrides=None, l1=None):
    out = {}
    for i, s in enumerate(A.SIZES):
        p = 0.9 - 0.02 * i
        em = dict((overrides or {}).get(s, {}))
        out[s] = cell_table(p, em)
    return out


def test_p2_held_not_held_and_ignores_L1():
    base = models_for_p2()
    r = A.p2(base)
    assert r["verdict"] == A.HELD and r["inside"] == r["n_cells"] == 24 and abs(r["largest_miss"]) < 0.01
    bad = A.p2({**base, "410m": cell_table(0.86, {8: 0.86 ** 8 - 0.06})})
    assert bad["verdict"] == A.NOT_HELD and bad["inside"] == 23 and bad["largest_miss"] == pytest.approx(0.06, abs=0.002)
    assert bad["largest_cell"] == ("410m", 8)
    l1 = A.p2({**base, "70m": cell_table(0.9, {1: 0.9})})                              # L = 1 is p by definition and is not a P2 cell
    assert l1["verdict"] == A.HELD and l1["n_cells"] == 24


# ---------- P3 ----------

def small_models(spec):
    """spec: {(model, L): hit item indices}. Four models; every other cell has no exact match."""
    names = A.SIZES[:4]
    return {s: table(hits={L: h for (m, L), h in spec.items() if m == s}) for s in names}


LATE = list(range(100, 105))      # five hits, all after item 49: the first 50 items read 0 (em = 0.0025)


def test_p3_paths():
    two_of_three = small_models({("70m", 2): LATE, ("70m", 4): LATE, ("160m", 8): [3, 100, 101]})
    assert A.p3(two_of_three)["verdict"] == A.HELD
    r = A.p3(two_of_three)
    assert r["zero"] == 2 and r["n_cells"] == 3
    one_of_three = small_models({("70m", 2): LATE, ("70m", 4): [3, 100], ("160m", 8): [10, 11]})
    assert A.p3(one_of_three)["verdict"] == A.NOT_HELD
    none = small_models({})
    assert A.p3(none)["verdict"] == A.NO_TEST
    exactly_001 = small_models({("70m", 2): list(range(100, 120))})                   # 20 of 2000 = 0.01 exactly: not a small cell
    assert A.p3(exactly_001)["verdict"] == A.NO_TEST
    just_under = small_models({("70m", 2): list(range(100, 119))})
    assert A.p3(just_under)["n_cells"] == 1


def test_p3_random_subset_share_is_arithmetic():
    e = np.zeros(N, bool)
    e[:5] = True                                       # em = 0.0025; chance that 50 random items miss all 5 is about 0.88
    share = A.subset_zero_share(e)
    assert 0.84 < share < 0.92


# ---------- P4 ----------

def test_p4_share_planted():
    r = A.p4_share((1, 2, 4, 8, 16), (5, 5, 1, 1, 1))
    assert r["pair"] == (1, 4) and r["share"] == pytest.approx(1.0)


def test_p4_threshold_planted():
    assert list(A.has_induction((5, 4, 1, 1))) == [0, 0, 1, 1] and A.sharpness(A.has_induction((5, 4, 1, 1))) == 1.0
    assert list(A.has_induction((5, 1, 4, 1))) == [0, 1, 0, 1] and A.sharpness(A.has_induction((5, 1, 4, 1))) == pytest.approx(1 / 3)


STEPS = (0, 1, 2, 4, 8, 16)
SHARP = (5, 5, 5, 1, 1, 1)
SLOW = (10, 9, 8, 7, 6, 5)


def test_p4_verdict_paths():
    assert A.p4({"70m": (STEPS, SHARP), "160m": (STEPS, SHARP)})["verdict"] == A.HELD
    assert A.p4({"70m": (STEPS, SHARP), "160m": (STEPS, SLOW)})["verdict"] == A.SPLIT
    assert A.p4({"70m": (STEPS, SLOW), "160m": (STEPS, SLOW)})["verdict"] == A.NOT_HELD
    assert A.p4({"70m": (STEPS, SHARP)})["verdict"] == A.NO_TEST                      # a size with no table
    assert A.p4({"70m": (STEPS, SHARP), "160m": (STEPS, (3,) * 6)})["verdict"] == A.NO_TEST   # a curve that never falls
    slow = A.p4_size(STEPS, SLOW)
    assert slow["share"] == pytest.approx(0.4) and not slow["stays_sharp"]             # steps 1 to 4 span 2 of 5 equal drops
    assert A.p4_size(STEPS, SHARP)["sharper"]


# ---------- T2 padding, T3, pilot flag ----------

def test_t2_padding_is_left_out_for_the_target_that_was_scored(tmp_path):
    n, amax = 4, 5
    ans_len, shuf_len = np.array([2, 2, 2, 2]), np.array([5, 5, 5, 5])                 # the shuffled target is longer than the true one
    logp = np.full((n, amax), np.nan, np.float32); logp[:, :2] = -1.0
    shuf = np.full((n, amax), np.nan, np.float32); shuf[:, :5] = -2.0
    top1 = np.full((n, amax), -1, np.int32); top1[:, :2] = 7
    np.savez(tmp_path / "t2.npz", logp=logp, top1=top1, answer_len=ans_len, logp_shuf=shuf, shuffle=np.arange(n), shuf_answer_len=shuf_len)
    np.savez(tmp_path / "t3.npz", letter_logp=np.zeros((n, 4), np.float32), top1=np.zeros(n, np.int32), correct=np.zeros(n, np.int64))
    t1 = {}
    items = {"t2_answer_ids": np.full((n, amax), 7)}
    for L in A.LS:
        t1[f"top1_{L}"], t1[f"logp_{L}"], t1[f"logp_shuf_{L}"] = np.zeros((n, L), np.int32), np.zeros((n, L), np.float32), np.zeros((n, L), np.float32)
        items[f"t1_answer_{L}"] = np.zeros((n, L), np.int32)
    np.savez(tmp_path / "t1.npz", **t1)
    d = A.derive_step(tmp_path, items)
    assert np.isfinite(d["t2_lp"].astype(float)).all() and d["t2_lp"][0] == -1.0 and d["t2_shuf"] == -2.0
    s = A.t2_summary(d)
    assert s["em"] == 1.0 and s["p"] == 1.0 and s["logp"] == -1.0
    shorter = np.full((n, amax), np.nan, np.float32); shorter[:, :1] = -4.0                # the shuffled target is shorter than the true one
    np.savez(tmp_path / "t2.npz", logp=logp, top1=top1, answer_len=ans_len, logp_shuf=shorter, shuffle=np.arange(n), shuf_answer_len=np.ones(n, int))
    assert A.derive_step(tmp_path, items)["t2_shuf"] == -4.0


def test_t3_summary_planted():
    probs = np.full((4, 4), 0.1)
    probs[np.arange(4), np.arange(4)] = 0.7
    t = {"t3_logp": np.log(probs).astype(np.float32), "t3_correct": np.arange(4, dtype=np.int8)}
    r = A.t3_summary(t, np.array([1, 0, 3, 2]))
    assert r["acc"] == 1.0 and r["p_right"] == pytest.approx(0.7) and r["acc_shuffled"] == 0.0
    assert r["brier"] == pytest.approx(0.3 ** 2 + 3 * 0.1 ** 2)


def test_pilot_flag_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "RUN_INFO", tmp_path / "run_info.json")
    assert A.run_info()["pilot"] is True                                               # no file
    (tmp_path / "run_info.json").write_text("{not json")
    assert A.run_info()["pilot"] is True
    (tmp_path / "run_info.json").write_text(json.dumps({"pilot": "no"}))
    assert A.run_info()["pilot"] is True
    (tmp_path / "run_info.json").write_text(json.dumps({"pilot": False}))
    assert A.run_info()["pilot"] is False


def test_size_axis_never_uses_the_float16_folders():
    t = {"143000": 0}
    tables = {s: {A.FINAL: {}} for s in ("70m", "160m", "410m", "1b", "1.4b", "2.8b", "1b-bf16", "1.4b-bf16", "2.8b-bf16", "1.4b-f32")}
    assert A.size_axis(tables) == {"70m": "70m", "160m": "160m", "410m": "410m", "1b": "1b-bf16", "1.4b": "1.4b-f32", "2.8b": "2.8b-bf16"}
    assert "1b" not in A.size_axis({"1b": {A.FINAL: {}}})


# ---------- misses found at the gate ----------

def test_p1_uses_one_draw_for_both_measures_and_all_models(monkeypatch):
    calls = []
    models = family([0.5, 0.6, 0.7, 0.8, 0.9, 0.99])
    real = np.random.default_rng

    class Spy:
        def __init__(self, seed):
            self.g = real(seed)

        def integers(self, lo, hi, size=None):
            calls.append((lo, hi, size))
            return self.g.integers(lo, hi, size)

    monkeypatch.setattr(A.np.random, "default_rng", lambda seed: Spy(seed))
    A.p1(models, resamples=7)
    assert len(calls) == 7 * len(A.LS) and all(c == (0, N, N) for c in calls)


def test_p1_could_not_be_tested_when_more_than_50_resamples_lose_a_curve():
    models = family([0.5, 0.6, 0.7, 0.8, 0.9, 0.99])
    ok = np.zeros((N, 16), bool)
    ok[0] = True                                  # one exact hit in one model: about 37% of resamples miss it
    models["2.8b"]["ok16"] = A.pack(ok)
    for s in A.SIZES[:5]:
        models[s]["ok16"] = A.pack(np.zeros((N, 16), bool))
    r = A.p1(models)
    assert r["verdict"] == A.NO_TEST and r["sharp_full"]["em L=16"] is not None and r["undefined_resamples"]["em L=16"] > 50


def test_p2_miss_of_exactly_0_05_is_inside():
    base = models_for_p2()
    edge = A.p2({**base, "410m": cell_table(0.7, {2: 0.49 - 0.05})})
    assert edge["verdict"] == A.HELD and edge["inside"] == 24


def test_loss_exactly_at_the_midpoint_does_not_have_induction():
    assert list(A.has_induction((4, 2, 0))) == [0, 0, 1]
