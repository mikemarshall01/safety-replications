"""Notebook 26: reading helpers for the toy model's weights. Numpy only, so the notebook's analyse cells can import them without torch.

Every definition the predictions use is here: when a feature counts as stored, the feature dimensionality, the status of the extra
feature in the phase diagram, and the onset step. tests/test_26_toy.py checks them on shapes with known answers.
"""
from __future__ import annotations

import numpy as np

STORED = 0.5  # a feature counts as stored when the length of its weight column is above this (fixed in the prereg)
SHARES = 0.3  # a stored feature "shares" a direction with another stored feature when |cos| is at least this


def importance(n: int, decay: float = 0.7) -> np.ndarray:
    """I_i = decay ** i, the paper's falling importance (0.7 for the basic results)."""
    return decay ** np.arange(n, dtype=np.float64)


def norms(W: np.ndarray) -> np.ndarray:
    """Length of each feature's column: (..., m, n) -> (..., n)."""
    return np.linalg.norm(W, axis=-2)


def wtw(W: np.ndarray) -> np.ndarray:
    return np.swapaxes(W, -1, -2) @ W


def n_stored(W: np.ndarray) -> np.ndarray:
    return (norms(W) > STORED).sum(-1)


def feature_dimensionality(W: np.ndarray) -> np.ndarray:
    """D_i = |W_i|^2 / sum_j (W_i_hat . W_j)^2 for stored features, 0 for the rest (the paper's definition). W is (m, n)."""
    nr = norms(W)
    G = W.T @ W
    with np.errstate(divide="ignore", invalid="ignore"):
        D = nr ** 2 / ((G / nr[:, None]) ** 2).sum(1)
    return np.where(nr > STORED, D, 0.0)


def dims_per_feature(W: np.ndarray) -> float:
    """D* = m / |W|_F^2, the paper's 'dimensions per feature'."""
    return float(W.shape[-2] / (W ** 2).sum())


def extra_feature_status(W: np.ndarray) -> str:
    """Status of the LAST feature (the 'extra' one in the phase diagram): 'not stored', 'own dimension' or 'superposition'.

    Stored = column length above STORED. Superposition = stored and |cos| >= SHARES with some other stored feature."""
    nr = norms(W)
    k = W.shape[1] - 1
    if nr[k] <= STORED:
        return "not stored"
    for j in range(k):
        if nr[j] > STORED and abs(W[:, k] @ W[:, j]) / (nr[k] * nr[j]) >= SHARES:
            return "superposition"
    return "own dimension"


def onset_step(steps: np.ndarray, nr: np.ndarray) -> float:
    """Start of the final run above STORED: the first checkpoint from which the feature's length stays above STORED to the end.

    nan if the feature is not stored at the last checkpoint. nr has shape (checkpoints,). Starting values above STORED that fall
    away early do not count, because only the last unbroken run counts."""
    above = nr > STORED
    if not above[-1]:
        return float("nan")
    t = len(above) - 1
    while t > 0 and above[t - 1]:
        t -= 1
    return float(steps[t])


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    c = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


