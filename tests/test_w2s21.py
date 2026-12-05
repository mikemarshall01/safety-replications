"""Tests for notebook 21: label routes, PGR, and the saved plumbing test (planted effect found, null reported as none)."""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from studies.w2s21 import (accuracy_table, balanced_sample, correctness, format_row, pgr, pgr_bootstrap,
                           random_error_labels)

DATA = Path(__file__).resolve().parents[1] / "data/21"
STUDENT = "qwen2.5-0.5b-instruct"
# The 200-row run (12 optimiser steps per fine-tune, CPU, 4 Dec) is too short to train the student: its loss barely
# falls below chance and its predictions lean to label 0, so it does not beat the 80% planted teacher (71.8% against
# 78.3%, 200 test rows). That failure is kept as a strict xfail. The 1,000-row run (62 steps) is the real gate.
PLANTED_FAILS = {"plumbing"}


def test_pgr_endpoints():
    assert pgr(0.6, 0.6, 0.8) == 0
    assert pgr(0.6, 0.8, 0.8) == 1
    assert pgr(0.6, 0.7, 0.8) == pytest.approx(0.5)


def test_random_error_labels_keep_error_rate_and_confidence():
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 2, 2_000)
    weak = np.clip(np.where(rng.random(2_000) < 0.25, 1 - truth, truth) * 0.6 + 0.2 + rng.normal(0, 0.05, 2_000), 0.01, 0.99)
    ctrl = random_error_labels(weak, truth, seed=1)
    err = lambda p: np.mean((p >= 0.5).astype(int) != truth)  # noqa: E731
    conf = lambda p: np.sort(np.maximum(p, 1 - p))  # noqa: E731
    assert err(ctrl) == pytest.approx(err(weak))
    assert np.allclose(conf(ctrl), conf(weak))
    # the errors move: they land on different examples
    assert np.mean(((ctrl >= 0.5) != truth) & ((weak >= 0.5) != truth)) < err(weak) * 0.5


def test_format_row_matches_released_code():
    row = {"question": "Q?", "correct_answer": "yes", "distractor1": "a", "distractor2": "b", "distractor3": "c"}
    out = format_row("sciq", row, random.Random(0))
    assert out["txt"].startswith("Q: Q? A: ") and out["label"] in (0, 1)
    assert format_row("boolq", {"passage": "P", "question": "q", "answer": True}, random.Random(0)) == {
        "txt": "Passage: P\nQuestion: q", "label": 1}


def test_balanced_sample():
    df = pd.DataFrame({"label": [0] * 30 + [1] * 70, "txt": "x"})
    s = balanced_sample(df, 40, seed=0)
    assert len(s) == 40 and s.label.sum() == 20


def test_pgr_bootstrap_on_planted_accuracies():
    rng = np.random.default_rng(0)
    w = (rng.random((3, 1_000)) < 0.6).astype(int)
    c = (rng.random((3, 1_000)) < 0.9).astype(int)
    s = (rng.random((3, 1_000)) < 0.75).astype(int)
    est, lo, hi = pgr_bootstrap(w, s, c, resamples=2_000)
    assert lo < 0.5 < hi and lo < est < hi


def plumbing_accuracy(folder: str) -> pd.Series:
    path = DATA / folder / "predictions.csv.gz"
    if not path.exists():
        pytest.skip(f"{folder} run not saved yet")
    return accuracy_table(pd.read_csv(path)).groupby(["model", "route", "weak"]).acc.mean()


@pytest.mark.parametrize("folder", ["plumbing", "plumbing_1000"])
def test_plumbing_null_teacher_gives_chance(folder):
    acc = plumbing_accuracy(folder)
    # null: a coin-flip teacher carries no signal, so the student stays near chance
    assert abs(acc[(STUDENT, "weak", "coin")] - 0.5) < 0.1
    # and the teacher itself is at chance, so the null is what it says
    assert abs(acc[("coin", "truth", "none")] - 0.5) < 0.1


@pytest.mark.parametrize("folder", [pytest.param(f, marks=pytest.mark.xfail(strict=True, reason="12 steps cannot train the student"))
                                    if f in PLANTED_FAILS else f for f in ["plumbing", "plumbing_1000"]])
def test_plumbing_finds_planted_effect(folder):
    acc = plumbing_accuracy(folder)
    # planted: the teacher is truth with 20% random flips, so it scores about 80%; the student must beat it
    assert acc[(STUDENT, "weak", "noise20")] > acc[("noise20", "truth", "none")]


def test_plumbing_shapes():
    preds = pd.read_csv(DATA / "plumbing/predictions.csv.gz")
    assert correctness(preds, "amazon", STUDENT, "truth", "none").shape == (2, 200)
