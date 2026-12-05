"""Notebook 15 plumbing test: the Fourier code finds planted frequencies, the model and measures behave, the saved plumbing run is intact."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from studies.fourier_15 import fourier_basis, fourier_weights, gini, key_frequencies, key_terms, split_key_terms
from studies.grokking_15 import GrokTransformer, RunConfig, _StableCrossEntropy, loss_fn, make_data, measure

ROOT = Path(__file__).resolve().parents[1]


def hand_built_embedding(p: int, freqs: list[int], d: int = 32, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """An embedding that is exactly a sum of waves at the given frequencies (planted answer), plus optional noise."""
    rng = np.random.default_rng(seed)
    x = np.arange(p)
    w = np.zeros((p, d))
    for k in freqs:
        w += np.outer(np.cos(2 * np.pi * k * x / p), rng.normal(size=d)) + np.outer(np.sin(2 * np.pi * k * x / p), rng.normal(size=d))
    return w + noise * rng.normal(size=(p, d))


@pytest.mark.parametrize("p,freqs", [(113, [14, 35]), (17, [3, 5])])
def test_planted_frequencies_are_found(p, freqs):
    w = hand_built_embedding(p, freqs, noise=0.02)
    assert key_frequencies(fourier_weights(w)) == freqs


def test_pure_noise_has_no_key_frequencies():
    """The 'no planted effect' case: a random embedding must report nothing."""
    w = np.random.default_rng(1).normal(size=(113, 128))
    fw = fourier_weights(w)
    assert key_frequencies(fw) == []
    assert gini(fw) < 0.2


def test_gini_extremes():
    assert gini(np.ones(50)) == pytest.approx(0.0, abs=1e-9)
    assert gini(np.r_[1.0, np.zeros(49)]) > 0.97


def test_fourier_basis_is_orthonormal():
    b = fourier_basis(113)
    assert np.allclose(b @ b.T, np.eye(113), atol=1e-9)


def test_key_terms_split_is_exact():
    """Activations built from a constant and two key-frequency waves of a+b are fully recovered by the key part."""
    p, freqs = 17, [3, 5]
    a, b = np.repeat(np.arange(p), p), np.tile(np.arange(p), p)
    wave = sum(np.cos(2 * np.pi * k * (a + b) / p + k) for k in freqs)
    acts = np.stack([wave + 2.0, 0.5 * wave], axis=1)
    key, rest = split_key_terms(acts, p, freqs)
    assert np.allclose(key + rest, acts)
    assert np.allclose(key[:, 1], 0.5 * wave, atol=1e-9) and np.allclose(rest[:, 1], 0, atol=1e-9)
    assert np.allclose(rest[:, 0], 2.0, atol=1e-9)  # the constant stays in "the rest"
    assert np.allclose(key_terms(p, freqs).T @ key_terms(p, freqs), np.eye(5), atol=1e-9)


def test_fast_forward_matches_plain_attention():
    p = 113
    m = GrokTransformer(p, init_seed=5)
    for q in m.parameters():
        q.data += 0.05 * torch.randn_like(q)
    x = make_data(RunConfig("t"))[0][:500]
    e = m.W_E[x] + m.W_pos
    k, v = (torch.einsum("nsd,hde->nhse", e, w) for w in (m.W_K, m.W_V))
    q = torch.einsum("nd,hde->nhe", e[:, -1], m.W_Q)
    attn = (torch.einsum("nhe,nhse->nhs", q, k) / math.sqrt(32)).softmax(-1)
    rm = e[:, -1] + torch.einsum("nhe,hed->nd", torch.einsum("nhs,nhse->nhe", attn, v), m.W_O)
    ref = (rm + torch.relu(rm @ m.W_in + m.b_in) @ m.W_out + m.b_out) @ m.W_U
    assert torch.allclose(m(x), ref, atol=1e-5)


def test_data_split_and_shuffled_control():
    cfg = RunConfig("t", p=17, frac_train=0.3)
    x, y, y_train, tr, te = make_data(cfg)
    assert len(tr) == int(289 * 0.3) and len(te) == 289 - len(tr) and not set(tr.tolist()) & set(te.tolist())
    assert torch.equal(y_train, y)
    _, y2, y2_train, tr2, te2 = make_data(RunConfig("t", p=17, shuffle_labels=True))
    assert torch.equal(y2_train[te2], y2[te2])                       # test answers stay true
    assert not torch.equal(y2_train[tr2], y2[tr2])                   # training answers are shuffled
    assert sorted(y2_train[tr2].tolist()) == sorted(y2[tr2].tolist())  # same answers, new pairing


def test_measure_returns_all_columns_for_an_untrained_model():
    cfg = RunConfig("t", p=17)
    m = GrokTransformer(17, init_seed=1)
    row = measure(m, cfg, make_data(cfg), [3, 5])
    for col in ("train_loss", "test_loss", "restricted_loss", "excluded_loss", "sq_weights", "gini_embed", "key_share", "fw_8"):
        assert np.isfinite(row[col])
    assert row["train_loss"] == pytest.approx(math.log(17), abs=0.5)  # untrained: near a uniform guess


PLUMB = ROOT / "data/15/plumbing"


@pytest.mark.skipif(not PLUMB.exists(), reason="plumbing run not saved yet")
def test_saved_plumbing_run_is_intact():
    meta = json.loads((PLUMB / "plumbing_meta.json").read_text())
    prog = pd.read_csv(PLUMB / "plumbing_progress.csv.gz")
    curves = pd.read_csv(PLUMB / "plumbing_curves.csv.gz")
    assert meta["config"]["p"] == 17 and meta["config"]["epochs"] == 300
    assert len(curves) == 300 and prog.epoch.iloc[-1] == 300 and prog.epoch.iloc[0] == 0
    assert {"restricted_loss", "excluded_loss", "gini_embed", "key_share"} <= set(prog.columns)
    assert sum(c.startswith("fw_") for c in prog.columns) == 8
    assert curves.train_loss.iloc[-1] < curves.train_loss.iloc[0] / 10  # it learns to fit the training pairs
    emb = np.load(PLUMB / "plumbing_embeddings.npz")
    assert emb["W_E_before"].shape == (17, 128) and emb["W_E_after"].shape == (17, 128)


def test_stable_cross_entropy_gradient_is_exact_when_the_loss_is_tiny():
    """In float32 the usual gradient of cross-entropy is rounding noise when the loss is below about 1e-6. The stable one is not."""
    torch.manual_seed(0)
    y = torch.randint(0, 113, (200,))
    logits = torch.randn(200, 113) * 2
    logits[torch.arange(200), y] += 25.0  # confident and right: loss around 1e-9
    ref = logits.double().requires_grad_()
    loss_fn(ref, y).backward()
    stable = logits.clone().requires_grad_()
    _StableCrossEntropy.apply(stable, y).backward()
    plain = logits.clone().requires_grad_()
    torch.nn.functional.cross_entropy(plain, y).backward()
    err = lambda g: ((g.double() - ref.grad).norm() / ref.grad.norm()).item()
    assert err(stable.grad) < 1e-4
    assert err(plain.grad) > 10 * err(stable.grad)  # the plain float32 gradient is much worse
