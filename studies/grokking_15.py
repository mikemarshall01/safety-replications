"""Notebook 15 (Grokking): data, model, Fourier tools, progress measures and the training loop.

Replicates the setup of Nanda et al. 2023 (https://arxiv.org/abs/2301.05217): a 1-layer transformer trained on
addition modulo p with AdamW, full batch. Settings follow the paper and the public TransformerLens demo notebook.

Plain PyTorch, no TransformerLens: the model is eleven weight tensors, and the checkpoints are then ordinary
state dicts that notebook 14 can load directly. Only the last token's output is computed, which is exactly what a
causal 1-layer transformer does at that position (the answer is read at the "=" token).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from studies.fourier_15 import (fourier_basis, fourier_weights, gini, key_frequencies, key_terms,  # noqa: F401
                                split_key_terms)


@dataclass(frozen=True)
class RunConfig:
    name: str
    p: int = 113                  # the modulus
    frac_train: float = 0.3       # share of all p*p pairs used for training (paper: 0.3)
    weight_decay: float = 1.0     # AdamW weight decay (paper: 1.0)
    lr: float = 1e-3              # paper: 0.001
    betas: tuple = (0.9, 0.98)    # public demo notebook
    epochs: int = 25_000          # public demo notebook (the paper trains 40,000)
    checkpoint_every: int = 100   # public demo notebook
    curve_every: int = 10         # how often the loss curve is saved
    data_seed: int = 598          # train/test split (public demo notebook)
    init_seed: int = 999          # weight initialisation (public demo notebook)
    shuffle_labels: bool = False  # control: train on shuffled answers
    d_model: int = 128
    n_heads: int = 4
    d_head: int = 32
    d_mlp: int = 512


class GrokTransformer(nn.Module):
    """One layer, no LayerNorm, no biases except in the MLP, learned positions, untied embed/unembed."""

    def __init__(self, p: int, d_model=128, n_heads=4, d_head=32, d_mlp=512, init_seed: int = 0):
        super().__init__()
        self.p, self.d_head = p, d_head
        g = torch.Generator().manual_seed(init_seed)
        std = 0.8 / math.sqrt(d_model)  # the TransformerLens default

        def w(*shape):
            return nn.Parameter(torch.randn(*shape, generator=g) * std)

        self.W_E, self.W_pos = w(p + 1, d_model), w(3, d_model)  # token p is "="
        self.W_Q, self.W_K, self.W_V = (w(n_heads, d_model, d_head) for _ in range(3))
        self.W_O = w(n_heads, d_head, d_model)
        self.W_in, self.b_in = w(d_model, d_mlp), nn.Parameter(torch.zeros(d_mlp))
        self.W_out, self.b_out = w(d_mlp, d_model), nn.Parameter(torch.zeros(d_model))
        self.W_U = w(d_model, p)

    def forward(self, x: torch.Tensor, cache: bool = False):
        """x: (N, 3) token ids [a, b, p]. Returns logits (N, p), and a dict of internals if cache.

        Every input is [a, b, '='], so keys and values depend only on one token per position and the '=' query is the
        same for all inputs. I compute them once per token and look them up, which is exact and about 4 times faster
        than running the attention on every row (tests/test_grokking_15.py checks it against the plain version).
        """
        p, (h, dh) = self.p, self.W_Q.shape[::2]
        flat = lambda w: w.permute(1, 0, 2).reshape(w.shape[1], -1)  # (heads, d, dh) -> (d, heads*dh)
        e0, e1, e2 = self.W_E[:p] + self.W_pos[0], self.W_E[:p] + self.W_pos[1], self.W_E[p] + self.W_pos[2]
        wk, wv = flat(self.W_K), flat(self.W_V)
        q = (e2 @ flat(self.W_Q)).view(h, dh)
        ka, va = (e0 @ wk).view(p, h, dh)[x[:, 0]], (e0 @ wv).view(p, h, dh)[x[:, 0]]
        kb, vb = (e1 @ wk).view(p, h, dh)[x[:, 1]], (e1 @ wv).view(p, h, dh)[x[:, 1]]
        k2, v2 = (e2 @ wk).view(h, dh), (e2 @ wv).view(h, dh)
        scores = torch.stack([(ka * q).sum(-1), (kb * q).sum(-1), (k2 * q).sum(-1).expand(len(x), h)], -1)
        attn = (scores / math.sqrt(dh)).softmax(-1)  # (N, heads, 3): from '=' to a, b and '='
        z = attn[..., 0, None] * va + attn[..., 1, None] * vb + attn[..., 2, None] * v2
        resid_mid = e2 + z.reshape(len(x), h * dh) @ self.W_O.reshape(h * dh, -1)
        post = torch.relu(resid_mid @ self.W_in + self.b_in)
        logits = (resid_mid + post @ self.W_out + self.b_out) @ self.W_U
        return (logits, {"attn": attn, "resid_mid": resid_mid, "neurons": post}) if cache else logits


def loss_fn(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy in float64, as in the public notebook (the loss gets tiny, so float32 would round it).

    The Apple GPU has no float64, so there the training step uses float32. Logged values are always float64 on the CPU.
    """
    logp = logits.to(torch.float32 if logits.device.type == "mps" else torch.float64).log_softmax(-1)
    return -logp.gather(-1, labels[:, None])[:, 0].mean()


class _StableCrossEntropy(torch.autograd.Function):
    """Cross-entropy whose gradient stays exact in float32 when the loss is tiny.

    The usual gradient is softmax minus one-hot, so for the right answer it is (p - 1) with p near 1, and float32 rounds that to
    noise once the loss is below about 1e-6. Here the right answer's entry is minus the sum of the other probabilities instead,
    which is the same number without the cancellation. This stands in for the float64 loss of the public notebook, which the GPU lacks.
    """

    @staticmethod
    def forward(ctx, logits, labels):
        logp = logits.log_softmax(-1)
        ctx.save_for_backward(logp, labels)
        return -logp.gather(-1, labels[:, None]).mean()

    @staticmethod
    def backward(ctx, grad_out):
        logp, labels = ctx.saved_tensors
        g = logp.exp()
        g.scatter_(-1, labels[:, None], 0.0)
        g.scatter_(-1, labels[:, None], -g.sum(-1, keepdim=True))
        return g * (grad_out / len(labels)), None


def training_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """The loss the optimiser uses: float64 on the CPU, the stable float32 version on the GPU."""
    return _StableCrossEntropy.apply(logits, labels) if logits.device.type == "mps" else loss_fn(logits, labels)


def make_data(cfg: RunConfig):
    """All p*p pairs as tokens [a, b, '='], answers (a+b) mod p, and the train and test index sets."""
    p = cfg.p
    a, b = torch.arange(p).repeat_interleave(p), torch.arange(p).repeat(p)
    x = torch.stack([a, b, torch.full_like(a, p)], dim=1)
    y = (a + b) % p
    idx = torch.randperm(p * p, generator=torch.Generator().manual_seed(cfg.data_seed))
    n_train = int(p * p * cfg.frac_train)
    train_idx, test_idx = idx[:n_train], idx[n_train:]
    y_train = y.clone()
    if cfg.shuffle_labels:  # control: shuffle the answers among the training pairs; test answers stay true
        perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(cfg.data_seed + 1))
        y_train[train_idx] = y[train_idx][perm]
    return x, y, y_train, train_idx, test_idx


# Fourier tools (fourier_basis, fourier_weights, key_frequencies, gini, key_terms, split_key_terms) are in studies/fourier_15.py.

# ---- progress measures ---------------------------------------------------------------------------------------

@torch.no_grad()
def measure(model: GrokTransformer, cfg: RunConfig, data, key_freqs: list[int]) -> dict:
    """Losses, accuracies, the paper's restricted and excluded loss, weight size and Fourier weights at one checkpoint."""
    x, y, y_train, train_idx, test_idx = data
    p = cfg.p
    logits, c = model(x, cache=True)
    tr, te = train_idx, test_idx
    out = {"train_loss": loss_fn(logits[tr], y_train[tr]).item(), "test_loss": loss_fn(logits[te], y[te]).item(),
           "train_acc": (logits[tr].argmax(-1) == y_train[tr]).double().mean().item(),
           "test_acc": (logits[te].argmax(-1) == y[te]).double().mean().item()}
    # Restricted loss: keep only the constant and the key-frequency terms of the MLP output, then score the test pairs.
    terms = torch.tensor(key_terms(p, key_freqs), dtype=torch.float32)
    neurons = c["neurons"]
    key_part = terms[:, 1:] @ (terms[:, 1:].T @ neurons)
    restricted_acts = neurons.mean(0, keepdim=True) + key_part
    restricted = restricted_acts @ model.W_out @ model.W_U
    restricted = restricted + (logits.mean(0, keepdim=True) - restricted.mean(0, keepdim=True))
    out["restricted_loss"] = loss_fn(restricted[te], y[te]).item()
    # Excluded loss: remove only the key-frequency terms, keep everything else, score the training pairs.
    excluded = (c["resid_mid"] + (neurons - key_part) @ model.W_out + model.b_out) @ model.W_U
    out["excluded_loss"] = loss_fn(excluded[tr], y_train[tr]).item()
    out["sq_weights"] = sum((q ** 2).sum().item() for q in model.parameters())
    fw = fourier_weights(model.W_E[:p].detach().numpy())
    out["gini_embed"] = gini(fw)
    out["key_share"] = float(np.sum(fw[np.array(key_freqs) - 1] ** 2) / np.sum(fw ** 2))
    out |= {f"fw_{k + 1}": float(v) for k, v in enumerate(fw)}
    return out


@torch.no_grad()
def attention_summary(model: GrokTransformer, data) -> np.ndarray:
    """Mean attention from the '=' token to the tokens a, b and '=', per head. Shape (heads, 3)."""
    return model(data[0], cache=True)[1]["attn"].mean(0).numpy()


def load_state(model: GrokTransformer, stacked: dict[str, torch.Tensor], i: int) -> GrokTransformer:
    """Put checkpoint i of a stacked checkpoint file into the model."""
    model.load_state_dict({k: v[i] for k, v in stacked.items()})
    return model


# ---- training ------------------------------------------------------------------------------------------------

def train_run(cfg: RunConfig, log=print, device: str | None = None):
    """Train one run. Returns (curve rows, stacked checkpoints on the CPU, epochs of the checkpoints, the model at the end).

    device: "mps" (Apple GPU) when available, else "cpu". The recorded losses are recomputed in float64 on the CPU.
    """
    device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    data = make_data(cfg)
    x, y, y_train, train_idx, test_idx = data
    model = GrokTransformer(cfg.p, cfg.d_model, cfg.n_heads, cfg.d_head, cfg.d_mlp, cfg.init_seed).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas)
    x_tr, y_tr, x_te, y_te = (t.to(device) for t in (x[train_idx], y_train[train_idx], x[test_idx], y[test_idx]))
    y_tr_cpu, y_te_cpu = y_train[train_idx], y[test_idx]
    curve, ckpt, ckpt_epochs = [], [], []

    def save_checkpoint(epoch: int):
        ckpt.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        ckpt_epochs.append(epoch)

    save_checkpoint(0)
    for epoch in range(cfg.epochs):
        logits = model(x_tr)
        loss = training_loss(logits, y_tr)
        loss.backward()
        if epoch % cfg.curve_every == 0:
            with torch.no_grad():
                lt = model(x_te).cpu()
                lg = logits.detach().cpu()
                curve.append({"epoch": epoch, "train_loss": loss_fn(lg, y_tr_cpu).item(), "test_loss": loss_fn(lt, y_te_cpu).item(),
                              "train_acc": (lg.argmax(-1) == y_tr_cpu).double().mean().item(),
                              "test_acc": (lt.argmax(-1) == y_te_cpu).double().mean().item()})
        opt.step()
        opt.zero_grad()
        if (epoch + 1) % cfg.checkpoint_every == 0:
            save_checkpoint(epoch + 1)
        if (epoch + 1) % 1000 == 0:
            log(f"[{cfg.name}] epoch {epoch + 1}: train {curve[-1]['train_loss']:.2e}, test {curve[-1]['test_loss']:.2e}, "
                f"test acc {curve[-1]['test_acc']:.3f}")
    stacked = {k: torch.stack([c[k] for c in ckpt]) for k in ckpt[0]}
    return curve, stacked, ckpt_epochs, model.cpu()


def progress_table(cfg: RunConfig, stacked: dict, ckpt_epochs: list[int]):
    """Per-checkpoint table. Key frequencies come from the final embedding (as in the paper). Returns (rows, key_freqs, fallback)."""
    data = make_data(cfg)
    model = GrokTransformer(cfg.p, cfg.d_model, cfg.n_heads, cfg.d_head, cfg.d_mlp)
    fw_final = fourier_weights(stacked["W_E"][-1][:cfg.p].numpy())
    keys = key_frequencies(fw_final)
    fallback = len(keys) == 0
    if fallback:  # no sparse set of frequencies (a control run): use the five largest, flagged
        keys = sorted(int(k) + 1 for k in np.argsort(fw_final)[-5:])
    rows = []
    for i, epoch in enumerate(ckpt_epochs):
        load_state(model, stacked, i)
        rows.append({"epoch": epoch} | measure(model, cfg, data, keys))
    return rows, keys, fallback


def config_dict(cfg: RunConfig) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()}
