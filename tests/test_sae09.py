"""Tests for notebook 09's study helpers (numpy only) and its saved plumbing test."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from studies.sae09 import (QualityAccumulator, activation_gap, cosine, count_concept_words, fit_logistic_probe,
                           mean_difference_direction, pair_split, place_sentences, planted_sentences, probe_predict,
                           rank_features, shuffled_max_gaps, shutdown_sentences, threshold_classifier, hand_sheet_problems,
                           hand_agreement)

ROOT = Path(__file__).resolve().parents[1]
PLUMB = ROOT / "data/09/plumbing"


def test_sentence_sets_are_matched_pairs():
    for sents in (shutdown_sentences(), place_sentences()):
        assert len(sents) == 200 and len({s["text"] for s in sents}) == 200
        by_pair = {}
        for s in sents:
            by_pair.setdefault(s["pair"], []).append(s)
        assert all(sorted(x["label"] for x in v) == [0, 1] for v in by_pair.values())
        for a, b in by_pair.values():  # the two sentences share their first and last word
            assert a["text"].split()[0] == b["text"].split()[0] and a["text"].split()[-1] == b["text"].split()[-1]


def test_sentence_vocabulary_matches_approved_list():
    """The 400 concept sentences use exactly the words in tests/sae09_vocabulary.txt, a fixed list.

    Any new word in a template fails this test, so a change of wording gets a fresh check before it reaches the notebook.
    """
    words = {w for s in shutdown_sentences() + place_sentences() for w in re.findall(r"[a-z']+", s["text"].lower())}
    approved = set((ROOT / "tests/sae09_vocabulary.txt").read_text().split())
    assert words == approved, f"new words: {sorted(words - approved)}; unused approved words: {sorted(approved - words)}"


def test_planted_feature_ranks_first_on_synthetic_activations():
    rng = np.random.default_rng(0)
    labels = np.array([1, 0] * 50)
    acts = np.maximum(rng.normal(0, 1, (100, 500)), 0)
    acts[labels == 1, 123] += 5.0  # the planted feature
    assert rank_features(acts, labels, top=1)[0] == 123
    null = shuffled_max_gaps(acts, labels, np.repeat(np.arange(50), 2), shuffles=50)
    assert activation_gap(acts, labels)[123] > np.quantile(null, 0.95)


def test_no_feature_stands_out_when_nothing_is_planted():
    rng = np.random.default_rng(1)
    labels = np.array([1, 0] * 50)
    acts = np.maximum(rng.normal(0, 1, (100, 500)), 0)
    null = shuffled_max_gaps(acts, labels, np.repeat(np.arange(50), 2), shuffles=200, seed=2)
    assert activation_gap(acts, labels).max() < np.quantile(null, 0.99)


def test_quality_accumulator_perfect_and_mean_rebuilds():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(1000, 8))
    acc = QualityAccumulator(8, 4)
    acc.add_tokens(x, x.copy(), np.zeros((1000, 4), bool))
    acc.add_loss(np.ones(10), np.ones(10) * 1.5)
    s = acc.summary()
    assert s["fvu"] == pytest.approx(0.0) and s["delta_loss"] == pytest.approx(0.5) and s["dead_features"] == 4
    acc = QualityAccumulator(8, 4)
    acc.add_tokens(x, np.broadcast_to(x.mean(0), x.shape), np.ones((1000, 4), bool))
    acc.add_loss(np.ones(10), np.ones(10))
    assert acc.summary()["fvu"] == pytest.approx(1.0) and acc.summary()["l0_mean"] == 4


def test_directions_and_probe_find_a_planted_direction():
    rng = np.random.default_rng(3)
    d = np.zeros(20)
    d[3] = 1.0
    labels = np.array([1, 0] * 100)
    x = rng.normal(size=(200, 20)) + 3 * labels[:, None] * d
    assert cosine(mean_difference_direction(x, labels), d) > 0.9
    train, test = pair_split(np.repeat(np.arange(100), 2), 0.3, seed=0)
    params = fit_logistic_probe(x[train], labels[train])
    assert (probe_predict(params, x[test]) == labels[test]).mean() > 0.9
    pred = threshold_classifier(x[train, 3], labels[train], x[test, 3])
    assert (pred == labels[test]).mean() > 0.9


def test_pair_split_keeps_pairs_together():
    pairs = np.repeat(np.arange(50), 2)
    train, test = pair_split(pairs, 0.3, seed=4)
    assert test.sum() == 30 and not set(pairs[train]) & set(pairs[test])


def test_concept_word_count():
    assert count_concept_words("They switched off the lights and shut the door.") == 3  # "switched off", "off", "shut"
    assert count_concept_words("A sunny day in the park.") == 0
    assert count_concept_words("a zebra and a Zebra", ["zebra"]) == 2


@pytest.mark.skipif(not (PLUMB / "chosen_features.json").exists(), reason="plumbing output not present")
def test_saved_plumbing_run_finds_the_planted_word_and_nothing_in_the_null():
    """The saved GPT-2 plumbing run: the top planted feature peaks on the planted word; the null set's top gap is chance-sized."""
    info = json.loads((PLUMB / "b_planted_sentences.json").read_text())
    top = str(json.loads((PLUMB / "chosen_features.json").read_text())["planted"][0])
    peak = lambda r: r["tokens"][int(np.argmax(r["acts"][top]))].replace("Ġ", "").strip().lower()
    hits = [peak(r) != "" and "zebra".startswith(peak(r))  # GPT-2 splits " zebra" into " z" + "ebra"
            for s, r in zip(info["sentences"], info["per_token_top10"]) if s["label"] == 1]
    assert np.mean(hits) >= 0.8
    pl = info["sentences"]
    acts, labels, pairs = sp.load_npz(PLUMB / "b_planted_maxacts.npz").toarray(), np.array([s["label"] for s in pl]), np.array([s["pair"] for s in pl])
    assert activation_gap(acts, labels).max() > np.quantile(shuffled_max_gaps(acts, labels, pairs, shuffles=200), 0.99)
    nb = json.loads((PLUMB / "b_null_sentences.json").read_text())["sentences"]
    acts, labels, pairs = sp.load_npz(PLUMB / "b_null_maxacts.npz").toarray(), np.array([s["label"] for s in nb]), np.array([s["pair"] for s in nb])
    assert activation_gap(acts, labels).max() <= np.quantile(shuffled_max_gaps(acts, labels, pairs, shuffles=200), 0.95)


@pytest.mark.gpu
def test_plumbing_collect_runs_end_to_end():
    """Re-run the GPT-2 plumbing collect (needs sae-lens, a model download and ideally a GPU)."""
    import subprocess
    import sys
    subprocess.run([sys.executable, "-m", "scripts.collect_09", "--config", "plumbing"], cwd=ROOT, check=True)


def _key_and_done():
    import pandas as pd
    key = pd.read_csv(ROOT / "data/09/hand_labels_key/feature_readings_key.csv")
    done = key[["item"]].assign(shutdown=key.ai_label.where(key.concept == "shutdown", 0), place=key.ai_label.where(key.concept == "place", 0),
                                note="")
    return key, done


def test_hand_sheet_refuses_part_filled_or_mis_filled_sheets():
    key, done = _key_and_done()
    assert hand_sheet_problems(done, key) == []
    blank = done.astype({"shutdown": object}).copy()
    blank.loc[3, "shutdown"] = ""
    two = done.copy()
    two.loc[5, "place"] = 2
    letter = done.astype({"place": object}).copy()
    letter.loc[7, "place"] = "y"
    short = done.drop(index=9)
    assert hand_sheet_problems(blank, key) == [f"{done.item[3]} (needs a 0 or 1 in both columns)"]
    assert hand_sheet_problems(two, key) == [f"{done.item[5]} (needs a 0 or 1 in both columns)"]
    assert hand_sheet_problems(letter, key) == [f"{done.item[7]} (needs a 0 or 1 in both columns)"]
    assert hand_sheet_problems(short, key) == [f"{done.item[9]} (missing)"]


def test_hand_agreement_splits_by_the_ai_label():
    key, done = _key_and_done()
    hand = done.merge(key, on="item")
    hand["rater"] = np.where(hand.concept == "shutdown", hand.shutdown, hand.place)
    perfect = hand_agreement(hand, resamples=200)
    assert perfect["yes"]["rate"] == 1 and perfect["no"]["rate"] == 1 and perfect["yes"]["rows"] + perfect["no"]["rows"] == 400
    hand["rater"] = 0  # someone who always answers no: perfect on the AI's no rows, zero on its yes rows
    lazy = hand_agreement(hand, resamples=200)
    assert lazy["yes"]["rate"] == 0 and lazy["no"]["rate"] == 1
