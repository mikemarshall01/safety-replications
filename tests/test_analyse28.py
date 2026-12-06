"""Tests for notebook 28's analysis and derive script on made-up tables (planted curves with known answers). No model is loaded."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts import derive_28
from studies import analyse28 as A

STEPS = [0, 1, 256, 512, 1000, 2000, 3000, 4000, 10000, 143000]
NL, NH, N = 2, 4, 20          # 8 heads: flat index = layer * 4 + head
IND, PREV = 5, 1              # the planted induction head (layer 1, head 1) and previous-token head (layer 0, head 1)


def step_fn(on, lo, hi):
    return lambda s: hi if s >= on else lo


def make_raw(root, size="70m", loss_drop=(1000, 4000), icl_drop=(1000, 4000), ind_on=2000, prev_on=1000, cut_prev=0.8, cut_rand=0.02,
             ctrl_move=0.0, final_prefix=0.8, early_head=None, steps=STEPS):
    """Write a raw table tree. Loss falls from 6 to 1 between loss_drop; the in-context learning score falls the same way."""
    rng = np.random.default_rng(1)
    for s in steps:
        d = root / size / f"step{s}"
        d.mkdir(parents=True)
        a, b = loss_drop
        loss_rep = 6.0 if s <= a else (1.0 if s >= b else 6.0 - 5.0 * (s - a) / (b - a))
        a2, b2 = icl_drop
        icl = 0.0 if s <= a2 else (-2.0 if s >= b2 else -2.0 * (s - a2) / (b2 - a2))
        pre = np.zeros(NL * NH)
        pre[IND] = final_prefix if s >= ind_on else 0.0
        pre[0], pre[2] = 0.05, 0.04
        if early_head is not None and 1000 <= s <= 4000:
            pre[early_head] = 0.9
        prv = np.zeros(NL * NH)
        prv[PREV] = 0.9 if s >= prev_on else 0.0
        prv[3], prv[4] = 0.1, 0.1
        noise = np.zeros((N, NL * NH)); noise[:, [IND, 6]] = rng.normal(0, 0.001, (N, 2))   # only the planted heads vary between sequences
        ps = (pre + noise).astype(np.float16)
        pr = (prv + np.where(np.arange(NL * NH) == PREV, 1, 0) * rng.normal(0, 0.001, (N, 1))).astype(np.float16)
        z = {"loss_first": np.full(N, 6.0, np.float32), "loss_rep": np.full(N, loss_rep, np.float32),
             "loss_ctrl_second": np.full(N, 6.0 + ctrl_move * (6.0 - loss_rep) / 5.0, np.float32), "prefix_seq": ps, "prev_rand_seq": pr}
        if s >= 512:
            z["prefix_seq_prev_abl"] = (ps.astype(float) * (1 - cut_prev)).astype(np.float16)
            z["prefix_seq_random_abl"] = (ps.astype(float) * (1 - cut_rand)).astype(np.float16)
            z["loss_rep_prev_abl"] = np.full(N, loss_rep + 1, np.float32)
            z["loss_rep_random_abl"] = np.full(N, loss_rep, np.float32)
        np.savez_compressed(d / "seq_scores.npz", **z)
        pd.DataFrame({"layer": np.repeat(np.arange(NL), NH), "head": np.tile(np.arange(NH), NL), "prefix_match": ps.astype(float).mean(0),
                      "prev_tok_text": prv, "prev_tok_rand": pr.astype(float).mean(0), "copy_score": 0.0, "copy_score_sample": 0.0,
                      "ablate_dloss": 0.0}).to_csv(d / "heads.csv", index=False)
        (d / "summary.json").write_text(json.dumps({"icl_olsson": icl, "icl_window": icl * 0.9, "text_loss": 3.0}))
        np.save(d / "offset_profile.npy", np.zeros((NL * NH, 4), np.float32))
        (d / "_done.json").write_text(json.dumps({"files": {}, "device": "cpu", "torch": "x", "seconds": 1}))
        np.savez_compressed(d / "attn_example.npz", attn=np.ones((NL, NH, 5, 8), np.float16), tokens=np.arange(8), dest_start=4)
    return A.load_size(root, size)


# ---------- window and per-prediction paths ----------

def test_window_finds_the_planted_fall(tmp_path):
    w = A.window(make_raw(tmp_path))
    assert (w["a"], w["b"]) == (1000, 4000) and w["share"] == pytest.approx(1.0)


def test_best_pair_needs_a_fall_and_respects_the_factor():
    assert A.best_pair([0, 1, 2], np.array([1.0, 1.0, 1.0])) is None
    p = A.best_pair([0, 1, 10, 30, 100], np.array([5.0, 5.0, 4.0, 1.0, 0.0]))      # 10 to 30 is inside a factor of 4; 10 to 100 is not
    assert (p["a"], p["b"]) == (10, 30) and p["share"] == pytest.approx(0.6)


def test_p1_held_and_not_held(tmp_path):
    assert A.score_p1(make_raw(tmp_path / "a"))["verdict"] == "held"
    early = make_raw(tmp_path / "c", loss_drop=(256, 512), icl_drop=(256, 512))
    assert A.score_p1(early)["verdict"] == "did not hold"            # falls, but before step 1,000
    slow = make_raw(tmp_path / "d", loss_drop=(1000, 143000), steps=STEPS)
    assert A.score_p1(slow)["verdict"] == "did not hold"            # no factor-of-4 pair holds half the fall


def test_p2_prefix_matching_after_the_window(tmp_path):
    assert A.score_p2(make_raw(tmp_path / "a", ind_on=2000))["verdict"] == "held"
    r = A.score_p2(make_raw(tmp_path / "b", final_prefix=0.2))
    assert r["verdict"] == "did not hold" and r["final"] == pytest.approx(0.2, abs=0.01)
    late = A.score_p2(make_raw(tmp_path / "c", ind_on=10000))          # strong at 143,000 but not at the window's end
    assert late["verdict"] == "did not hold" and late["final"] > 0.3


def test_p3_earlier_later_tie_and_missing_order(tmp_path):
    assert A.score_p3(make_raw(tmp_path / "a", prev_on=1000, ind_on=2000))["verdict"] == "held"
    assert A.score_p3(make_raw(tmp_path / "b", prev_on=3000, ind_on=2000))["verdict"] == "did not hold"
    assert A.score_p3(make_raw(tmp_path / "c", prev_on=2000, ind_on=2000))["verdict"] == "inconclusive"     # a tie is not a pass
    assert A.order_of(None, 2000) == "inconclusive" and A.order_of(1000, None) == "inconclusive"          # no onset can be dated


def test_p4_cuts_at_the_last_checkpoint(tmp_path):
    assert A.score_p4(make_raw(tmp_path / "a", cut_prev=0.8, cut_rand=0.02))["verdict"] == "held"
    assert A.score_p4(make_raw(tmp_path / "b", cut_prev=0.4, cut_rand=0.02))["verdict"] == "did not hold"      # cut too small
    assert A.score_p4(make_raw(tmp_path / "c", cut_prev=0.8, cut_rand=0.2))["verdict"] == "did not hold"       # the random group cuts too
    r = A.score_p4(make_raw(tmp_path / "d"))
    assert list(r["table"].step)[0] == 512 and "cut_prev" in r["table"]         # shown at every checkpoint from 512 on


def test_p5_overlap_with_the_window(tmp_path):
    assert A.score_p5(make_raw(tmp_path / "a"))["verdict"] == "held"
    assert A.score_p5(make_raw(tmp_path / "b", icl_drop=(256, 512)))["verdict"] == "did not hold"        # moves earlier, no overlap
    assert A.score_p5(make_raw(tmp_path / "c", icl_drop=(2000, 4000)))["verdict"] == "held"              # inside the window: overlaps


def test_p6_control_second_half(tmp_path):
    assert A.score_p6(make_raw(tmp_path / "a", ctrl_move=0.05))["verdict"] == "held"
    r = A.score_p6(make_raw(tmp_path / "b", ctrl_move=-0.5))
    assert r["verdict"] == "did not hold" and r["change"] == pytest.approx(-0.5)


def test_combine_both_one_neither_inconclusive_and_missing():
    assert A.combine({"70m": "held", "160m": "held"}) == "held"
    assert A.combine({"70m": "held", "160m": "did not hold"}) == "split"
    assert A.combine({"70m": "did not hold", "160m": "did not hold"}) == "did not hold"
    assert A.combine({"70m": "held"}) == "not scored"


def test_scorecard_has_six_lines_one_per_prediction(tmp_path):
    tabs = {"70m": make_raw(tmp_path / "a"), "160m": make_raw(tmp_path / "b", prev_on=2000, ind_on=2000)}
    rows = A.score_predictions(tabs)
    lines = A.scorecard_lines(rows)
    assert [r["code"] for r in rows] == ["P1", "P2", "P3", "P4", "P5", "P6"] and len(lines) == 6
    verdicts = {r["code"]: r["verdict"] for r in rows}
    assert verdicts["P3"] == "inconclusive" and verdicts["P1"] == "held" and verdicts["P4"] == "held"
    assert all(line.startswith(f"P{i + 1}: ") for i, line in enumerate(lines))
    split = A.score_predictions({"70m": make_raw(tmp_path / "c"), "160m": make_raw(tmp_path / "d", loss_drop=(256, 512), icl_drop=(256, 512))})
    assert {r["code"]: r["verdict"] for r in split}["P1"] == "split"


def test_controls_are_rows_not_asserts(tmp_path):
    ok = A.control_rows({"70m": make_raw(tmp_path / "a")})
    assert all(r["ok"] for r in ok)
    bad = A.control_rows({"70m": make_raw(tmp_path / "b", ctrl_move=3.0)})          # a failed control is reported, not raised
    assert [r["ok"] for r in bad] == [True, False]


# ---------- rule (f) and the derive script ----------

def test_induction_heads_are_defined_afresh_at_each_checkpoint(tmp_path):
    tab = make_raw(tmp_path, early_head=6)
    by = A.induction_heads_by_step(tab)
    assert 6 in by[2000] and 6 not in by[143000] and IND in by[143000] and IND not in by[1000]
    ga = A.group_ablation(tab).set_index("step")
    assert "1.2" in ga.loc[2000, "heads"]                       # the early head (layer 1, head 2), not the final top 3
    assert ga.loc[2000, "base"] > 0.3                           # the early head's own score, not the near-zero score of the final heads
    assert ga.loc[143000, "heads"].split(", ")[0] == "1.1"


def test_derive_keeps_what_rule_f_needs(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    tab = make_raw(raw, early_head=6)
    sel = derive_28.derive(raw, out, sizes=("70m",))["70m"]
    assert 6 in sel["per_step_union"] and set(sel["final"]) == {"prefix", "prev_text", "prev_rand"}
    # the analysis on the derived copy gives the same group-ablation table as on the raw tables
    pd.testing.assert_frame_equal(A.group_ablation(tab), A.group_ablation(A.load_size(out, "70m")))
    d = A.load_size(out, "70m")
    q = d[2000]["seq"]
    assert (q["prefix_seq"][:, 6] > 0.5).all() and (q["prefix_seq_prev_abl"][:, 6] > 0).all()   # early head kept at the step it leads
    assert (q["prefix_seq"][:, 7] == 0).all()                                                       # a head nothing reads is zeroed
    h = d[143000]["heads"]
    assert h.prefix_prev_abl.iloc[IND] == pytest.approx(h.prefix_match.iloc[IND] * 0.2, abs=0.01)
    assert h.prefix_random_abl.iloc[IND] == pytest.approx(h.prefix_match.iloc[IND] * 0.98, abs=0.01)
    assert d[256]["heads"].prefix_prev_abl.isna().all()                                            # no group test before step 512
    # the verdicts match on raw and derived
    for fn in (A.score_p1, A.score_p3, A.score_p4):
        assert fn(tab)["verdict"] == fn(d)["verdict"]


# ---------- entry 2 cases ----------

def test_best_pair_entry2_cases():
    w = A.best_pair([0, 1, 2, 4, 8, 16], np.array([5, 5, 5, 1, 1, 1.0]))
    assert (w["a"], w["b"], w["share"]) == (1, 4, pytest.approx(1.0))          # tie with (2, 4) goes to the smaller a
    w = A.best_pair([0, 1, 2, 4, 8], np.array([4, 6, 6, 2, 2.0]))
    assert (w["a"], w["b"], w["share"], w["share_entry1"]) == (1, 4, pytest.approx(1.0), pytest.approx(2.0))
    w = A.best_pair([0, 1, 2, 4, 8], np.array([4, 6, 6, 5, 5.0]))
    assert (w["a"], w["b"], w["share"]) == (1, 4, pytest.approx(1.0)) and w["share_entry1"] is None
    assert A.best_pair([0, 1, 2, 4, 8], np.array([1, 2, 3, 4, 5.0])) is None


def test_no_window_means_p1_p2_p5_p6_did_not_hold(tmp_path):
    tab = make_raw(tmp_path, loss_drop=(143000, 143001), icl_drop=(143000, 143001), steps=STEPS[:-1] + [143000])
    for c in tab.values():
        pass
    rising = {s: dict(t) for s, t in tab.items()}
    for s, t in rising.items():
        t["seq"] = dict(t["seq"]); t["seq"]["loss_rep"] = np.full(N, 1.0 + 0.001 * STEPS.index(s), np.float32)
        t["summary"] = dict(t["summary"]); t["summary"]["icl_olsson"] = 0.001 * STEPS.index(s)
    assert A.window(rising) is None
    assert [f(rising)["verdict"] for f in (A.score_p1, A.score_p2, A.score_p5, A.score_p6)] == ["did not hold"] * 4


def test_overlaps_excludes_a_shared_end_point():
    assert not A.overlaps((1000, 4000), (4000, 16000))
    assert A.overlaps((1000, 4000), (2000, 8000))


def test_p3_two_model_table():
    H, N_, I = "held", "did not hold", "inconclusive"
    cases = [((H, H), "held"), ((H, N_), "split"), ((N_, N_), "did not hold"), ((I, H), "inconclusive"), ((I, I), "inconclusive"), ((I, N_), "did not hold")]
    for (a, b), want in cases:
        assert A.combine_p3({"70m": a, "160m": b}) == want, (a, b)


def test_p3_class_never_above_zero_did_not_hold(tmp_path):
    tab = make_raw(tmp_path)
    for t in tab.values():
        t["seq"]["prev_rand_seq"] = np.zeros_like(t["seq"]["prev_rand_seq"])                      # the class's score is never above zero
    assert A.p3_onsets(tab)["previous-token"] is None and A.score_p3(tab)["verdict"] == "did not hold"


def test_total_fall_survives_a_rise_before_the_fall(tmp_path):
    steps = [0, 1, 2, 4, 8, 16]
    y = np.array([4, 6, 6, 2, 2, 2.0])
    assert A.inside_range_share([0, 1000, 2000, 4000, 8000, 143000], np.array([4, 6, 6, 2, 2, 2.0])) == pytest.approx(1.0)
    assert A.inside_range_share([0, 1, 2], np.array([3, 2, 1.0])) is None
    assert A.best_pair(steps, y)["share"] == pytest.approx(1.0)


def test_p4_with_no_checkpoint_from_512_raises_its_own_error(tmp_path):
    """No group-ablation table at all (no checkpoint from step 512 on): score_p4 raises its ValueError, not an AttributeError."""
    with pytest.raises(ValueError, match="no group-ablation table"):
        A.score_p4(make_raw(tmp_path, steps=[0, 1, 256]))


def test_p4_nonpositive_base_did_not_hold(tmp_path):
    tab = make_raw(tmp_path)
    for t in tab.values():
        t["seq"]["prefix_seq"] = np.zeros_like(t["seq"]["prefix_seq"])
    assert A.score_p4(tab)["verdict"] == "did not hold"


# ---------- further cases ----------

def test_p5_needs_a_pair_across_which_the_score_falls(tmp_path):
    tab = make_raw(tmp_path, steps=[0, 1000, 2000, 4000, 143000])
    for s, t in tab.items():                       # the score only falls from step 0 (no pair with a >= 1 falls), then rises
        t["summary"]["icl_olsson"] = {0: 0.0, 1000: -3.0, 2000: -2.9, 4000: -2.8, 143000: -2.7}[s]
    assert A.best_pair(sorted(tab), np.array([t["summary"]["icl_olsson"] for _, t in sorted(tab.items())]))["share"] <= 0
    assert A.score_p5(tab)["verdict"] == "did not hold"


def test_scoring_refuses_tables_that_are_not_finite(tmp_path):
    tab = make_raw(tmp_path)
    tab[2000]["seq"]["prev_rand_seq"] = np.full_like(tab[2000]["seq"]["prev_rand_seq"], np.nan)
    with pytest.raises(ValueError):
        A.score_predictions({"70m": tab, "160m": tab})


def test_p4_is_judged_at_143000_not_at_the_window(tmp_path):
    tab = make_raw(tmp_path)
    q = tab[143000]["seq"]
    q["prefix_seq_prev_abl"] = (q["prefix_seq"].astype(float) * 0.9).astype(np.float16)    # cut 10% at 143,000, 80% at the window's end
    assert A.score_p4(tab)["verdict"] == "did not hold"


def test_p3_previous_token_heads_are_picked_by_the_text_score(tmp_path):
    tab = make_raw(tmp_path, prev_on=1000, ind_on=2000)
    for s, t in tab.items():
        t["seq"]["prev_rand_seq"][:, 3] = 0.9 if s >= 3000 else 0.0          # head 0.3 switches on late on random tokens
    h = tab[143000]["heads"]
    h.loc[3, "prev_tok_text"], h.loc[PREV, "prev_tok_text"] = 0.95, 0.0      # but is the top head by the text score
    assert A.score_p3(tab)["verdict"] == "did not hold"


# ---------- boundaries and definitions ----------

def test_p1_share_of_exactly_one_half_does_not_hold(tmp_path):
    tab = make_raw(tmp_path, steps=[0, 1000, 4000, 143000])
    for s, t in tab.items():
        t["seq"]["loss_rep"] = np.full(N, {0: 4.0, 1000: 4.0, 4000: 2.0, 143000: 0.0}[s], np.float32)
    w = A.window(tab)
    assert (w["a"], w["b"], w["share"]) == (1000, 4000, pytest.approx(0.5))
    assert A.score_p1(tab)["verdict"] == "did not hold"


def test_onset_is_the_first_checkpoint_at_or_above_half_the_maximum():
    assert A.onset_from_curve([0, 1, 2], np.array([0.0, 0.5, 1.0])) == 1            # exactly half counts
    assert A.onset_from_curve([0, 1, 2], np.array([0.0, 0.49, 1.0])) == 2


def test_p4_is_a_ratio_of_means_not_a_mean_of_ratios(tmp_path):
    tab = make_raw(tmp_path)
    t = tab[143000]
    cols = [IND, 6, 7]
    t["heads"]["prefix_match"] = 0.0
    q = t["seq"]
    for c, v in zip(cols, (0.9, 0.1, 0.1)):
        t["heads"].loc[c, "prefix_match"] = v
    for k in ("prefix_seq", "prefix_seq_prev_abl", "prefix_seq_random_abl"):
        q[k] = np.zeros_like(q[k])
    for c, b, a in zip(cols, (0.9, 0.1, 0.1), (0.0, 0.1, 0.1)):
        q["prefix_seq"][:, c] = b; q["prefix_seq_random_abl"][:, c] = b; q["prefix_seq_prev_abl"][:, c] = a
    r = A.score_p4(tab)                                    # means 0.367 -> 0.067: cut 0.82; the mean of the three cuts would be 0.33
    assert r["verdict"] == "held" and r["table"].set_index("step").cut_prev[143000] == pytest.approx(1 - 0.2 / 1.1, abs=1e-3)


def test_control_limit_is_one_nat(tmp_path):
    assert all(r["ok"] for r in A.control_rows({"70m": make_raw(tmp_path / "a", ctrl_move=0.9)}))
    assert [r["ok"] for r in A.control_rows({"70m": make_raw(tmp_path / "b", ctrl_move=1.5)})] == [True, False]


def test_derive_keeps_the_heads_picked_by_each_score_at_the_last_checkpoint(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    make_raw(raw)
    h = pd.read_csv(raw / "70m" / "step143000" / "heads.csv")
    h.loc[7, "prev_tok_rand"] = 0.99                         # head 1.3 is top by the random-sequence score only
    h.to_csv(raw / "70m" / "step143000" / "heads.csv", index=False)
    z = dict(np.load(raw / "70m" / "step143000" / "seq_scores.npz")); z["prev_rand_seq"][:, 7] = 0.99
    np.savez_compressed(raw / "70m" / "step143000" / "seq_scores.npz", **z)
    sel = derive_28.derive(raw, out, sizes=("70m",))["70m"]
    assert 7 in sel["final"]["prev_rand"] and 7 in sel["kept"] and 7 not in sel["per_step_union"] and PREV in sel["final"]["prev_text"] and IND in sel["final"]["prefix"]
    d = A.load_size(out, "70m")
    assert (d[143000]["seq"]["prev_rand_seq"][:, 7] > 0.9).all()
