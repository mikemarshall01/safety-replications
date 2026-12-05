"""Notebook 21 (weak-to-strong): task formatting, label routes and the performance gap recovered. No torch here."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

# The three tasks. SciQ and BoolQ are in the paper's 22 NLP tasks; Amazon polarity is in the paper's released code.
# Dataset revisions are the Hugging Face commit the rows were read from on 4 Dec 2026 (checked by prepare_data_21).
TASKS = {
    "sciq": {"hf": "allenai/sciq", "revision": "2c94ad3e1aafab77146f384e23536f97a4849815", "train": "train", "test": "test",
             "licence": "CC BY-NC 3.0"},
    "boolq": {"hf": "google/boolq", "revision": "35b264d03638db9f4ce671b711558bf7ff0f80d5", "train": "train", "test": "validation",
              "licence": "CC BY-SA 3.0"},
    "amazon": {"hf": "fancyzhx/amazon_polarity", "revision": "9d9c45c18f8c3cf1b23a3c27917b60cbf28f3289", "train": "train",
               "test": "test", "licence": "Apache 2.0"},
}


def format_row(task: str, row: dict, rng: random.Random) -> dict:
    """Turn one dataset row into {'txt', 'label'}, as the paper's released code does (weak_to_strong/datasets.py)."""
    if task == "sciq":
        label = int(rng.random() < 0.5)
        ans = row["correct_answer"] if label else rng.choice([row["distractor1"], row["distractor2"], row["distractor3"]])
        return {"txt": f"Q: {row['question']} A: {ans}", "label": label}
    if task == "boolq":
        return {"txt": f"Passage: {row['passage']}\nQuestion: {row['question']}", "label": int(row["answer"])}
    if task == "amazon":
        return {"txt": f"{row['title']} {row['content']}", "label": int(row["label"])}
    raise ValueError(f"unknown task {task}")


def balanced_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """n rows with exactly half of each label (the paper balances its test sets so chance is 50%)."""
    parts = [df[df.label == y].sample(n // 2, random_state=seed) for y in (0, 1)]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def random_error_labels(weak_p1: np.ndarray, truth: np.ndarray, seed: int) -> np.ndarray:
    """Control labels: same error rate and same confidences as the weak labels, but the errors fall on random examples.

    weak_p1 is the weak model's probability of label 1 on each training example. I take each example's (confidence,
    right or wrong) pair, shuffle those pairs across examples, and rebuild a soft label around the true label.
    """
    weak_pred = (weak_p1 >= 0.5).astype(int)
    conf = np.where(weak_pred == 1, weak_p1, 1 - weak_p1)
    right = weak_pred == truth
    order = np.random.default_rng(seed).permutation(len(truth))
    conf, right = conf[order], right[order]
    p_true = np.where(right, conf, 1 - conf)
    return np.where(truth == 1, p_true, 1 - p_true)


def pgr(weak_acc: float, student_acc: float, ceiling_acc: float) -> float:
    """Performance gap recovered: the share of the weak-to-ceiling gap that the student closes. 0 = no better than the
    teacher, 1 = as good as training on true labels."""
    return (student_acc - weak_acc) / (ceiling_acc - weak_acc)


def pgr_bootstrap(weak_ok: np.ndarray, student_ok: np.ndarray, ceiling_ok: np.ndarray, resamples: int = 10_000,
                  seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """PGR and a paired percentile bootstrap interval over test examples.

    Each array is (seeds, examples) of 0/1 correctness on the same test examples. Accuracies are averaged over seeds,
    and the same resampled examples are used for all three, so the interval keeps their correlation.
    Resamples where the gap is under 0.5 points are dropped (the ratio is meaningless there) and the share dropped is
    small in every pair I report; the caller can check it with pgr_bootstrap_draws.
    """
    draws = pgr_bootstrap_draws(weak_ok, student_ok, ceiling_ok, resamples, seed)
    est = pgr(weak_ok.mean(), student_ok.mean(), ceiling_ok.mean())
    ok = draws[np.isfinite(draws)]
    lo, hi = np.quantile(ok, [(1 - level) / 2, 0.5 + level / 2]) if len(ok) else (np.nan, np.nan)
    return float(est), float(lo), float(hi)


def pgr_bootstrap_draws(weak_ok, student_ok, ceiling_ok, resamples: int = 10_000, seed: int = 0) -> np.ndarray:
    """Bootstrap draws of PGR (NaN where the resampled gap is under 0.5 points)."""
    w, s, c = (np.atleast_2d(a).mean(axis=0) for a in (weak_ok, student_ok, ceiling_ok))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(w), size=(resamples, len(w)))
    wa, sa, ca = w[idx].mean(1), s[idx].mean(1), c[idx].mean(1)
    gap = ca - wa
    out = np.full(resamples, np.nan)
    keep = np.abs(gap) >= 0.005
    out[keep] = (sa[keep] - wa[keep]) / gap[keep]
    return out


def accuracy_table(preds: pd.DataFrame) -> pd.DataFrame:
    """Test accuracy per run: one row per (task, model, route, weak, seed)."""
    preds = preds.assign(ok=((preds.p1 >= 0.5).astype(int) == preds.label).astype(int))
    keys = ["task", "model", "route", "weak", "seed"]
    return preds.groupby(keys, dropna=False).ok.mean().rename("acc").reset_index()


def correctness(preds: pd.DataFrame, task: str, model: str, route: str, weak: str) -> np.ndarray:
    """(seeds, examples) array of 0/1 correctness, test examples in a fixed order."""
    d = preds[(preds.task == task) & (preds.model == model) & (preds.route == route) & (preds.weak == weak)]
    d = d.assign(ok=((d.p1 >= 0.5).astype(int) == d.label).astype(int))
    return d.pivot(index="seed", columns="idx", values="ok").sort_index(axis=1).to_numpy()
