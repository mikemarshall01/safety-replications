"""Notebook 30: the estimator against scikit-learn, the scoring rules on made-up numbers, and the planted-tree plumbing test."""
import numpy as np
import pytest

from studies import analyse30 as A


# ---------------------------------------------------------------- the estimator
@pytest.mark.parametrize("n,d", [(3, 20), (12, 20), (50, 20), (2, 30)])
def test_lw_shrinkage_and_vector_match_scikit_learn(n, d):
    """Checked against scikit-learn's ledoit_wolf and a true pseudo-inverse. scikit-learn is not a dependency of this repository, so the
    test is skipped where it is not installed (run it with `uv run --with scikit-learn pytest tests/test_analyse30.py`)."""
    ledoit_wolf = pytest.importorskip("sklearn.covariance").ledoit_wolf
    rng = np.random.default_rng(n * 100 + d)
    X = rng.normal(size=(n, d)) @ rng.normal(size=(d, d)) + rng.normal(size=d)
    cov, shrink = ledoit_wolf(X)
    Xc = X - X.mean(0)
    s, mu = A.lw_shrinkage(Xc)
    assert s == pytest.approx(shrink, rel=1e-8, abs=1e-12)
    m = X.mean(0)
    v = np.linalg.pinv(cov) @ m                     # the paper's direction, with the library's covariance and a true pseudo-inverse
    g = v / np.linalg.norm(v)
    expected = (g @ m) * g
    assert np.allclose(A.lda_vector(X), expected, rtol=1e-6, atol=1e-8)


def test_whitened_rows_have_unit_covariance_when_the_ridge_is_tiny():
    rng = np.random.default_rng(0)
    gamma = rng.normal(size=(4000, 8)) @ rng.normal(size=(8, 8))
    W = A.whitener(np.cov(gamma, rowvar=False), 1e-9)
    g = A.rows(gamma, gamma.mean(0), W, np.arange(4000))
    assert np.allclose(np.cov(g, rowvar=False), np.eye(8), atol=1e-4)
    assert A.whitener(np.eye(3), None) is None


def test_shuffled_parents_are_never_the_child_or_the_true_parent():
    pairs = np.array([(1, 0), (2, 0), (3, 1)] * 20)
    sp = A.shuffled_parents(10, pairs)
    assert (sp != pairs[:, 0]).all() and (sp != pairs[:, 1]).all()


# ---------------------------------------------------------------- planted tree (plumbing test)
PLANTED_ANISO = 40000.0    # a stretch strong enough that the plain inner product hides the planted tree (at 400 it leaks through)


def planted_numbers(tree: bool, lam, rows_shuffled: bool = False, seed: int = 1, aniso: float = PLANTED_ANISO, **kw):
    gamma, sets, pairs, depth, other, names = A.planted_unembedding(seed=seed, tree=tree, aniso=aniso)
    if rows_shuffled:
        gamma = gamma[np.random.default_rng(5).permutation(len(gamma))]
    return A.recover_planted(gamma, sets, pairs, names, lam=lam, **kw)


def test_planted_tree_is_recovered_by_the_whitened_statistic_and_not_by_the_plain_one(capsys):
    white, plain = planted_numbers(True, A.LAMBDA), planted_numbers(True, None)
    print(f"PLANTED tree, whitened: excess gap {white['excess']:.3f} [{white['excess_lo']:.3f}, {white['excess_hi']:.3f}]; "
          f"plain: {plain['excess']:.3f} [{plain['excess_lo']:.3f}, {plain['excess_hi']:.3f}]")
    assert A.above0(white) and not A.above0(plain)
    assert A.p1_gemma(white, plain) == "held"


def test_shuffled_and_gaussian_versions_are_not_recovered(capsys):
    shuf = planted_numbers(True, A.LAMBDA, rows_shuffled=True)      # the same planted matrix with its rows permuted
    gauss = planted_numbers(False, A.LAMBDA)                         # the same sets on pure Gaussian rows
    print(f"SHUFFLED planted tree, whitened: excess gap {shuf['excess']:.3f} [{shuf['excess_lo']:.3f}, {shuf['excess_hi']:.3f}]; "
          f"Gaussian: {gauss['excess']:.3f} [{gauss['excess_lo']:.3f}, {gauss['excess_hi']:.3f}]")
    assert A.includes0(shuf)      # Gaussian rows are judged over many matrices in the coverage test below, not on one draw
    # the raw gap alone is large even on these null matrices: a parent's words contain the child's, which is why the notebook scores the excess
    assert gauss["raw"] > 0.3 and A.p1_gemma(gauss, gauss) == "did not hold"


def test_planted_concepts_are_separable_and_gaussian_ones_are_not():
    out = {}
    for tree in (True, False):
        gamma, sets, pairs, depth, other, names = A.planted_unembedding(seed=2, tree=tree)
        mean, cov = gamma.mean(0), np.cov(gamma, rowvar=False)
        W = A.whitener(cov)
        ids = np.unique(np.concatenate(sets))
        local = [np.searchsorted(ids, s) for s in sets]
        G, Go = A.rows(gamma, mean, W, ids), A.rows(gamma, mean, W, other)
        r = A.separability(G, Go, local, 3001)
        out[tree] = np.nanmean(r["auroc"])
    print(f"planted AUROC {out[True]:.3f}, Gaussian {out[False]:.3f}")
    assert out[True] > 0.9 and abs(out[False] - 0.5) < 0.05


def test_checkpoint_tables_run_end_to_end_on_the_planted_matrix():
    gamma, sets, pairs, depth, other, names = A.planted_unembedding(seed=3)
    spec = A.Spec(names, sets, pairs, other, {"a": sets[1], "b": sets[2], "c": sets[3], "d": sets[4]}, [0, 1, 2, 3, 4, 5])
    r = A.checkpoint_tables(gamma, gamma.mean(0), np.cov(gamma, rowvar=False), spec, variants=A.VARIANTS_ALL, detail=True, interval_perms=5)
    assert [g["variant"] for g in r["gap"]] == ["white", "plain", "white_1e-4", "white_1e-2"]
    assert r["gap"][0]["n_pairs"] == len(pairs) and A.above0(r["gap"][0]) and r["gap"][0]["excess"] > r["gap"][1]["excess"]
    assert r["sep"]["auroc_all"].shape == (len(names),) and r["detail"]["white_subtree_cos"].shape == (6, 6)
    assert r["sep"]["auroc_all"].dtype == np.float32 and r["sep"]["auroc_equal"].dtype == np.float32   # onsets are dated from these
    assert r["detail"]["white_animal_xyz_a"].shape[1] == 3


# ---------------------------------------------------------------- scoring rules on made-up numbers
def iv(lo, hi, key="excess"):
    return {f"{key}_lo": lo, f"{key}_hi": hi, key: (lo + hi) / 2}


def test_auroc_endpoints():
    other = np.sort(np.arange(100.0))
    assert A.auroc(np.array([200.0, 300.0]), other) == 1.0
    assert A.auroc(np.array([-5.0]), other) == 0.0
    assert A.auroc(np.array([50.0]), np.full(10, 50.0)) == 0.5


def test_onset_uses_half_of_the_maximum_and_not_the_final_value():
    steps = [0, 1, 10, 100, 1000]
    sep = np.array([[.5, .5, .5], [.5, .5, .5], [.71, .5, .55], [.9, .5, .9], [.9, .5, .6]])   # columns: a normal rise, never, a late peak
    on = A.onset_steps(sep, steps)
    assert on[0] == 10 and np.isnan(on[1]) and on[2] == 100       # column 3 peaks at step 100 (0.9), so half of 0.4 = 0.2 is reached then
    assert np.isnan(A.onset_steps(np.full((5, 1), 0.55), steps)[0])   # best AUROC below 0.6: no onset


def test_sharpness():
    assert A.sharpness([0, 0, 1, 1, 1]) == 1.0
    assert A.sharpness([0, 1, 2, 3, 4]) == pytest.approx(0.25)
    assert np.isnan(A.sharpness([1, 1, 1]))


def test_every_verdict_path():
    held, no = iv(0.05, 0.1), iv(-0.02, 0.02)
    assert A.p1_gemma(held, no) == "held" and A.p1_gemma(held, held) == "did not hold" and A.p1_gemma(no, no) == "did not hold"
    assert A.p2_pythia({"a": (held, no), "b": (held, no)})[0] == "held"
    assert A.p2_pythia({"a": (held, no), "b": (no, no)})[0] == "split"
    assert A.p2_pythia({"a": (no, no), "b": (no, no)})[0] == "did not hold"
    assert A.p3_step0({"a": no, "b": no})[0] == "held" and A.p3_step0({"a": no, "b": held})[0] == "split"
    assert A.p3_step0({"a": held, "b": held})[0] == "did not hold"
    gradual, abrupt = [0, .01, .02, .03, .04, .05], [0, 0, 0, .1, .1, .1]
    assert A.p4_gradual({"a": (gradual, held)})[0] == "held" and A.p4_gradual({"a": (abrupt, held)})[0] == "did not hold"
    assert A.p4_gradual({"a": (gradual, no)})[0] == "inconclusive"
    assert A.p4_gradual({"a": (gradual, held), "b": (abrupt, held)})[0] == "split"
    pos, zero = {"lo": 0.1}, {"lo": -0.1}
    assert A.p5_order({"a": (pos, pos)})[0] == "held" and A.p5_order({"a": (pos, zero)})[0] == "counting effect"
    assert A.p5_order({"a": (zero, zero)})[0] == "did not hold" and A.p5_order({"a": (pos, pos), "b": (zero, zero)})[0] == "split"


def test_spearman_interval_finds_a_planted_order_and_nothing_in_noise():
    rng = np.random.default_rng(0)
    depth = rng.integers(1, 10, 400)
    onset = depth * 100 + rng.normal(0, 300, 400)
    r = A.spearman_interval(depth, onset, boot=200)
    z = A.spearman_interval(depth, np.random.default_rng(7).normal(size=400), boot=200)
    assert r["lo"] > 0.5 and z["lo"] < 0 < z["hi"]
    # a frequency effect that explains the whole order disappears when frequency is partialled out
    freq = rng.normal(size=400)
    d2, o2 = freq + rng.normal(0, .3, 400), freq + rng.normal(0, .3, 400)
    assert abs(A.partial_spearman(d2, o2, freq)) < 0.15 < A.spearman_interval(d2, o2, boot=50)["rho"]


# ---------------------------------------------------------------- entry 2: size-combination rules, unrelated pairs, extra outputs
def test_p4_over_sizes_follows_entry_2():
    held, no = iv(0.05, 0.1), iv(-0.02, 0.02)
    gradual, abrupt = [0, .01, .02, .03, .04, .05], [0, 0, 0, .1, .1, .1]
    assert A.p4_gradual({"a": (gradual, held), "b": (gradual, held), "c": (gradual, no)})[0] == "split"
    assert A.p4_gradual({"a": (abrupt, held), "b": (abrupt, held), "c": (gradual, no)})[0] == "did not hold"
    v, d = A.p4_gradual({"a": (gradual, no), "b": (gradual, no), "c": (gradual, no)})
    assert v == "inconclusive" and d["n_inconclusive"] == 3


def test_p5_over_sizes_follows_entry_2():
    pos, zero = {"lo": 0.1}, {"lo": -0.1}
    assert A.p5_order({s: (zero, pos) for s in "abc"})[0] == "split"                 # equal words only, three times
    assert A.p5_order({s: (zero, pos) for s in "abc"})[1]["a"] == "equal words only"
    assert A.p5_order({s: (zero, zero) for s in "abc"})[0] == "did not hold"
    assert A.p5_order({s: (pos, zero) for s in "abc"})[0] == "counting effect"
    assert A.p5_order({s: (pos, pos) for s in "abc"})[0] == "held"


def test_unrelated_pairs_share_no_token_and_repeat():
    gamma, sets, pairs, depth, other, names = A.planted_unembedding(seed=1)
    u1, u2 = A.unrelated_pairs(sets, len(pairs)), A.unrelated_pairs(sets, len(pairs))
    assert (u1 == u2).all() and u1.shape == (len(pairs), 2)
    assert all(not np.intersect1d(sets[a], sets[b]).size for a, b in u1)


def test_same_set_pairs_and_the_whitened_minus_plain_interval():
    sets = [np.array([1, 2, 3]), np.array([3, 2, 1]), np.array([1, 2])]
    assert A.same_set_pairs(sets, np.array([[1, 0], [2, 0]])) == 1
    a = np.random.default_rng(0).normal(0.1, 0.05, 500)
    r = A.diff_interval(a + 0.05, a)
    assert r["diff"] == pytest.approx(0.05) and r["diff_lo"] <= 0.05 <= r["diff_hi"]


def test_a_pair_whose_halves_are_the_same_words_has_no_angle_and_is_dropped():
    """Entry 2, point 2. Concepts 0 and 1 have the same two words, so their halves always coincide; pair 1 (child 2) is ordinary."""
    G = np.random.default_rng(0).normal(size=(10, 6))
    sets = [np.array([0, 1]), np.array([1, 0]), np.arange(2, 10)]
    C = A.Concepts(["a", "b", "c"], sets, np.array([[1, 0], [2, 0]]), np.array([2, 1]))
    runs = [A.pair_cosines_all(G, C, s) for s in A.SPLIT_SEEDS]
    assert all(np.isnan(r["true"][0]) and np.isfinite(r["true"][1]) for r in runs)
    with np.errstate(all="ignore"):
        t, s = (np.nanmean([r[k] for r in runs], 0) for k in ("true", "shuf"))
    g = A.excess_gap(t, s, t, s, boot=10)
    assert g["n_pairs_dropped"] == 1 and g["n_pairs"] == 1


def test_a_split_with_coincident_halves_is_left_out_of_the_mean_only():
    """Two 6-word concepts with the same words: their halves of 3 are the same words in some splits only (about 1 in 20). Exactly
    those splits give NaN; the others give a value."""
    G = np.random.default_rng(1).normal(size=(12, 64))
    sets = [np.arange(6), np.arange(6)[::-1].copy(), np.arange(6, 12)]
    C = A.Concepts(["a", "b", "c"], sets, np.array([[1, 0]]), np.array([2]))
    same, val = [], []
    for s in range(3001, 3201):
        rng = np.random.default_rng(s)
        ha = [set(A.half(rng, x).tolist()) for x in sets]
        hb = [set(A.half(rng, x).tolist()) for x in sets]
        same.append(ha[0] == hb[1])
        val.append(A.pair_cosines_all(G, C, s)["true"][0])
    same, val = np.array(same), np.array(val)
    assert same.sum() >= 3
    assert np.isnan(val[same]).all() and np.isfinite(val[~same]).all()


def test_checkpoint_tables_extra_outputs_and_tier_split():
    gamma, sets, pairs, depth, other, names = A.planted_unembedding(seed=3)
    spec = A.Spec(names, sets, pairs, other, {"a": sets[1], "b": sets[2], "c": sets[3], "d": sets[4]}, [0, 1, 2, 3, 4, 5])
    r = A.checkpoint_tables(gamma, gamma.mean(0), np.cov(gamma, rowvar=False), spec, variants=A.VARIANTS_MAIN, detail=True)
    g = r["gap"][0]
    for k in ("mean_abs_true", "mean_abs_shuf", "mean_abs_null_true", "mean_abs_null_shuf", "mean_abs_unrelated", "n_same_set_pairs", "diff", "diff_lo", "diff_hi"):
        assert k in g
    assert "white_hist_true" in r["detail"] and "white_half_true" not in r["detail"] and "white_half_true" in r["pairs"]


def test_sizes_are_in_order_of_size_whatever_the_file_order():
    assert A.size_order(["160m", "410m", "70m", "partA"]) == ["70m", "160m", "410m"]
    assert A.size_order({"70m": 0}) == ["70m"]


# ---------------------------------------------------------------- tests that each fail on a deliberate break
def test_null_term_is_resampled_with_the_same_pairs():
    """If the real and permuted gaps are the same per pair, the excess is 0 for every pair and its interval is exactly [0, 0]. A null term
    resampled with its own pairs would give a wide interval."""
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0, 0.5, 300), rng.uniform(0.5, 1, 300)
    r = A.excess_gap(a, b, a, b, boot=200)
    assert r["excess_lo"] == 0 == r["excess_hi"] and r["raw_hi"] > r["raw_lo"]


def test_parent_and_child_vectors_come_from_different_halves():
    """One concept used as both parent and child: with independent halves child minus parent is not 0 and the cosine exists in some
    splits. With the same half it would be exactly 0 in every split."""
    G = np.random.default_rng(2).normal(size=(8, 20))
    C = A.Concepts(["p"], [np.arange(8)], np.array([[0, 0]]), np.array([0]))
    vals = [A.pair_cosines_all(G, C, s)["true"][0] for s in range(3001, 3021)]
    assert np.isfinite(vals).sum() >= 10


def test_absolute_value_is_taken_after_the_mean_over_seeds():
    gamma, sets, pairs, depth, other, names = A.planted_unembedding(seed=4)
    mean, cov = gamma.mean(0), np.cov(gamma, rowvar=False)
    spec = A.Spec(names, sets, pairs, other, {}, [])
    got = A.checkpoint_tables(gamma, mean, cov, spec, variants=(("white", A.LAMBDA),), sep=False)["gap"][0]["mean_abs_true"]
    ids = np.unique(np.concatenate(sets))
    local = [np.searchsorted(ids, s) for s in sets]
    G = A.rows(gamma, mean, A.whitener(cov, A.LAMBDA), ids)
    C = A.Concepts(names, local, pairs, A.shuffled_parents(len(names), pairs))
    signed = np.nanmean([A.pair_cosines(G, C, s)[0] for s in A.SPLIT_SEEDS], 0)
    assert got == pytest.approx(np.nanmean(np.abs(signed)), rel=1e-9)
    assert got < np.nanmean([np.nanmean(np.abs(A.pair_cosines(G, C, s)[0])) for s in A.SPLIT_SEEDS])   # abs-first would be larger


def test_includes_zero_and_above_zero_boundaries():
    assert A.includes0({"excess_lo": 0.0, "excess_hi": 0.1}) and A.includes0({"excess_lo": -0.1, "excess_hi": 0.0})
    assert not A.includes0({"excess_lo": 0.001, "excess_hi": 0.1}) and not A.above0({"excess_lo": 0.0, "excess_hi": 0.1})


def test_the_ridge_is_present_and_scaled_by_the_mean_eigenvalue():
    cov = np.diag([2.0, 0.0])                       # singular: a whitener with no ridge would divide by zero
    W = A.whitener(cov, 1e-3)
    lam = 1e-3 * 1.0
    assert np.isfinite(W).all() and W[0, 0] == pytest.approx(1 / np.sqrt(2 + lam)) and W[1, 1] == pytest.approx(1 / np.sqrt(lam))
    assert A.LAMBDA == 1e-3


def test_partly_written_model_is_not_skipped(tmp_path):
    from scripts import derive_30 as D
    files = D.outputs("70m", tmp_path)
    files[0].write_bytes(b"x")                      # only one of the four files exists
    with pytest.raises(Exception):
        D.derive_model("70m", {0: tmp_path / "nowhere"}, None, tmp_path)


def test_equal_words_is_ten_with_five_to_fit_and_five_to_test():
    assert A.EQUAL_WORDS == 10
    G = np.random.default_rng(3).normal(size=(30, 6))
    sets = [np.arange(9), np.arange(10, 20)]        # 9 words: left out; 10 words: dated
    r = A.separability(G, G[20:], sets, 3001, equal=A.EQUAL_WORDS)["auroc"]
    assert np.isnan(r[0]) and np.isfinite(r[1])


def test_the_shown_pair_bootstrap_is_still_the_2_5_to_97_5_percentile():
    """Entry 4: this interval is shown beside the scored range, not scored. The scored range is the null range (null_interval)."""
    ex = np.random.default_rng(5).normal(0.05, 0.1, 200)
    zeros = np.zeros(200)
    r = A.excess_gap(zeros, ex, zeros, zeros, boot=50)
    idx = np.random.default_rng(A.BOOT_SEED_GAP).integers(0, 200, (50, 200))
    lo, hi = np.percentile(np.abs(ex)[idx].mean(1), [2.5, 97.5])
    assert (r["raw_lo"], r["raw_hi"]) == pytest.approx((lo, hi))
    assert A.NULL_PERMS == 20 and abs(A.student_t.ppf(0.975, 19) - 2.093) < 1e-3     # the scored range's constants


# ---------------------------------------------------------------- the scored interval (entry 4): the null range from row permutations
def test_null_interval_arithmetic():
    r = A.null_interval(0.5, [0.1] * 10 + [0.3] * 10)
    assert r["n_perms"] == 20 and abs(r["excess"] - 0.3) < 1e-12 and abs(r["null_gap_sd"] - 0.1025978) < 1e-6
    assert abs(r["excess_lo"] - 0.079956) < 1e-5 and abs(r["excess_hi"] - 0.520044) < 1e-5 and A.above0(r)
    assert A.includes0(A.null_interval(0.4, [0.1] * 10 + [0.3] * 10))
    with pytest.raises(ValueError):
        A.null_interval(0.5, [0.1])


def test_interval_covers_zero_on_rows_with_no_tree():
    """24 Gaussian matrices, scored as a checkpoint is (3 word splits, 20 permutations). About 1 in 20 intervals should miss 0.
    Measured on 2,000 such matrices: 4.5%. More than 4 of 24 has a chance of about 1 in 170 if the interval is right."""
    miss = sum(not A.includes0(planted_numbers(False, A.LAMBDA, seed=s, aniso=400.0, seeds=A.SPLIT_SEEDS)) for s in range(200, 224))
    assert miss <= 4, miss


def test_planted_tree_over_eight_matrices():
    white = sum(A.above0(planted_numbers(True, A.LAMBDA, seed=s, seeds=A.SPLIT_SEEDS)) for s in range(100, 108))
    plain = sum(A.above0(planted_numbers(True, None, seed=s, seeds=A.SPLIT_SEEDS)) for s in range(100, 108))
    assert white == 8 and plain <= 2, (white, plain)


def test_only_scored_checkpoints_carry_an_interval():
    gamma, sets, pairs, depth, other, names = A.planted_unembedding(seed=3)
    spec = A.Spec(names, sets, pairs, other, {"a": sets[1], "b": sets[2], "c": sets[3], "d": sets[4]}, [0, 1, 2, 3, 4, 5])
    args = (gamma, gamma.mean(0), np.cov(gamma, rowvar=False), spec)
    one = A.checkpoint_tables(*args, sep=False)["gap"]
    many = A.checkpoint_tables(*args, sep=False, interval_perms=5)["gap"]
    for a, b in zip(one, many):
        assert a["n_perms"] == 1 and np.isnan(a["excess_lo"]) and np.isnan(a["excess_hi"]) and a["excess"] == a["excess_curve"]
        assert not A.above0(a) and not A.includes0(a)                      # no interval, no verdict
        assert b["n_perms"] == 5 and b["excess_lo"] < b["excess"] < b["excess_hi"]
        assert b["excess_curve"] == a["excess_curve"] and b["pairboot_lo"] == a["pairboot_lo"]   # the curve value does not depend on the extra permutations
    with pytest.raises(ValueError):
        A.require_interval(one)
    A.require_interval(many)


def test_scored_range_uses_permutation_seeds_3009_to_3028_and_the_same_word_splits():
    """Entry 4: permutation k is np.random.default_rng(3009 + k), k = 0 to 19, and every permutation uses the word splits 3001 to 3003.
    The expected range is rebuilt here from those seeds, written out, and must equal what checkpoint_tables scores."""
    gamma, sets, pairs, depth, other, names = A.planted_unembedding(seed=3)
    mean, cov = gamma.mean(0), np.cov(gamma, rowvar=False)
    row = A.checkpoint_tables(gamma, mean, cov, A.Spec(names, sets, pairs, other, {}, []), sep=False, interval_perms=20)["gap"][0]
    ids = np.unique(np.concatenate(sets))
    local = [np.searchsorted(ids, t) for t in sets]
    C = A.Concepts(names, local, pairs, A.shuffled_parents(len(names), pairs), A.unrelated_pairs(local, len(pairs)))
    W, splits = A.whitener(cov, A.LAMBDA), (3001, 3002, 3003)
    real = A.split_mean_cosines(A.rows(gamma, mean, W, ids), C, splits)
    nulls = [A.split_mean_cosines(A.rows(gamma, mean, W, np.random.default_rng(3009 + k).permutation(len(gamma))[ids]), C, splits)
             for k in range(20)]
    want = A.permutation_interval(real, nulls)[0]
    assert row["variant"] == "white" and row["n_perms"] == 20
    assert (row["excess"], row["excess_lo"], row["excess_hi"]) == pytest.approx((want["excess"], want["excess_lo"], want["excess_hi"]), abs=1e-9)


def test_prediction_4_reads_the_one_permutation_curve_not_the_scored_excess(monkeypatch):
    """Entry 1: prediction 4's curve is excess_curve (one permutation at every step). Planted: excess 0.5 everywhere, curve 0.1, 0.2, 0.3."""
    def tab(steps, curve):
        rows = [{"step": st, "variant": v, "excess": 0.5, "excess_lo": 0.1, "excess_hi": 0.9, "n_perms": 20, "excess_curve": c}
                for st, c in zip(steps, curve) for v in ("white", "plain")]
        return {"gap": A.pd.DataFrame(rows)}
    seen = {}

    def stop(curves):
        seen.update(curves)
        raise RuntimeError("stop after the curves")
    monkeypatch.setattr(A, "p4_gradual", stop)
    with pytest.raises(RuntimeError, match="stop after the curves"):
        A.score_all({"partA": tab([-1], [0.0]), "70m": tab([0, 1000, 143000], [0.1, 0.2, 0.3])}, None, pilot=False)
    assert seen["70m"][0] == [0.1, 0.2, 0.3]


def test_ledoit_wolf_shrinkage_is_the_same_through_the_small_or_the_large_matrix():
    """n > d uses the d by d matrix (a 100,000-word concept would need an 80 GB n by n one and crashed the derive step); n <= d the n by n."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 20)) @ rng.normal(size=(20, 20))
    Xc = X - X.mean(0)
    gram = Xc @ Xc.T
    n, d = Xc.shape
    delta_ = (gram ** 2).sum() / n ** 2
    sq = (Xc ** 2).sum(1)
    mu = sq.sum() / n / d
    delta = (delta_ - 2 * mu * sq.sum() / n + d * mu ** 2) / d
    beta = min(((sq ** 2).sum() / n - delta_) / (d * n), delta)
    assert A.lw_shrinkage(Xc)[0] == pytest.approx(beta / delta, rel=1e-10)


def test_a_concept_with_many_words_needs_no_n_by_n_matrix():
    """40,000 words in 4 dimensions: an n by n matrix would be 12.8 GB. Under a 3 GB address-space cap the old code fails here (run in a child)."""
    import subprocess, sys, textwrap
    code = textwrap.dedent("""
        import resource, numpy as np
        resource.setrlimit(resource.RLIMIT_AS, (3 * 2**30, 3 * 2**30))
        from studies import analyse30 as A
        X = np.random.default_rng(0).normal(size=(40000, 4)); X -= X.mean(0)
        s, mu = A.lw_shrinkage(X)
        assert 0 <= s <= 1 and mu > 0
        print("ok")
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=A.ROOT, env={"PYTHONPATH": str(A.ROOT), "OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"})
    assert r.stdout.strip() == "ok", r.stderr[-300:]
