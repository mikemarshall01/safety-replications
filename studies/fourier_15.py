"""Notebook 15: the Fourier tools. NumPy only, so the notebook's analyse cells need no PyTorch."""
from __future__ import annotations

import numpy as np


def fourier_basis(p: int) -> np.ndarray:
    """Rows: constant, then sin and cos for frequencies 1..(p-1)/2, each of unit length. Shape (p, p) for odd p."""
    x = np.arange(p)
    rows = [np.ones(p)]
    for k in range(1, p // 2 + 1):
        rows += [np.sin(2 * np.pi * k * x / p), np.cos(2 * np.pi * k * x / p)]
    basis = np.stack(rows)
    return basis / np.linalg.norm(basis, axis=1, keepdims=True)


def fourier_weights(w_e: np.ndarray) -> np.ndarray:
    """Weight of each frequency 1..(p-1)/2 in an embedding (p, d): the length of its sin and cos parts together."""
    p = w_e.shape[0]
    norms = np.linalg.norm(fourier_basis(p) @ w_e, axis=1)
    return np.sqrt(norms[1::2] ** 2 + norms[2::2] ** 2)


def key_frequencies(fw: np.ndarray) -> list[int]:
    """Frequencies (1-based) standing well above the rest: more than a quarter of the largest weight (the public
    notebook's rule) and more than three times the median (so a noise embedding gives an empty list)."""
    keep = (fw > fw.max() / 4) & (fw > 3 * np.median(fw))
    return [int(k) + 1 for k in np.flatnonzero(keep)]


def gini(values: np.ndarray) -> float:
    """Gini coefficient: 0 when all values are equal, near 1 when one value holds everything."""
    v = np.sort(np.abs(values))
    n = len(v)
    return float(1 - 2 * np.sum(v / v.sum() * (n - np.arange(n) - 0.5) / n))


def key_terms(p: int, freqs: list[int]) -> np.ndarray:
    """Unit-length vectors over all (a, b) pairs: the constant, then cos and sin of w_k (a+b) for each key frequency."""
    a, b = np.repeat(np.arange(p), p), np.tile(np.arange(p), p)
    cols = [np.ones(p * p)]
    for k in freqs:
        cols += [np.cos(2 * np.pi * k * (a + b) / p), np.sin(2 * np.pi * k * (a + b) / p)]
    m = np.stack(cols, axis=1)
    return m / np.linalg.norm(m, axis=0, keepdims=True)


def split_key_terms(neurons: np.ndarray, p: int, freqs: list[int]):
    """Split MLP activations (p*p, d_mlp) into the part along the key-frequency terms (without the constant) and the rest."""
    terms = key_terms(p, freqs)
    proj = terms @ (terms.T @ neurons)               # constant plus key terms
    const = np.outer(terms[:, 0], terms[:, 0] @ neurons)
    return proj - const, neurons - (proj - const)    # key part, everything else (the average stays in "the rest")
