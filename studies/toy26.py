"""Notebook 26: the toy model of superposition, trained as batches of independent models, plus the LLC sampler.

Model (Elhage et al. 2022, arXiv 2209.10652): n sparse features x are squeezed through m hidden numbers h = W x and rebuilt as
x' = ReLU(W^T W x + b). Each feature is 0 with probability S (the sparsity) and uniform on 0 to 1 otherwise. The loss is
sum_i I_i (x_i - x'_i)^2 averaged over samples, with an importance I_i per feature.

Many models are trained as ONE tensor of shape (B, m, n). The models never touch each other: the loss is a sum over models,
so each model's gradient depends only on its own weights, and AdamW works element by element. tests/test_26_toy.py checks this.

The LLC sampler (run_chain, sampler_diagnostics, known_answer_14) copies the pattern of notebook 14's studies/icl14.py
(devinterp's SGMCMC.sgld).
"""
from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from studies.read26 import (SHARES, STORED, angle_deg, dims_per_feature, extra_feature_status, feature_dimensionality, importance,  # noqa: F401
                            n_stored, norms, onset_step, wtw)  # re-exported: the reading helpers are numpy only so the notebook can import them

ROOT = Path(__file__).resolve().parents[1]
EVAL_SEED = 26_001  # fixed evaluation samples
LLC_DATA_SEED = 26_002  # fixed dataset the LLC sampler draws minibatches from


# ---------------------------------------------------------------- the batched model
def init_params(B: int, m: int, n: int, gen: torch.Generator, scale: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Normal weights with standard deviation `scale` (default: Xavier, sqrt(2 / (m + n))) and a zero bias for B models."""
    W = torch.randn(B, m, n, generator=gen) * (scale if scale is not None else math.sqrt(2.0 / (m + n)))
    return W.requires_grad_(True), torch.zeros(B, n, requires_grad=True)


def forward(W: torch.Tensor, b: torch.Tensor, x: torch.Tensor, relu: bool = True) -> torch.Tensor:
    """x has shape (B, samples, n). Returns the rebuilt x'."""
    h = torch.einsum("bkn,bsn->bsk", W, x)
    out = torch.einsum("bkn,bsk->bsn", W, h) + b[:, None, :]
    return torch.relu(out) if relu else out


def sample_features(S: torch.Tensor, samples: int, n: int, gen: torch.Generator) -> torch.Tensor:
    """x of shape (B, samples, n): zero with probability S[b], otherwise uniform on 0 to 1."""
    B = S.shape[0]
    u = torch.rand(B, samples, n, generator=gen)
    keep = torch.rand(B, samples, n, generator=gen) >= S[:, None, None]
    return u * keep


def per_model_loss(W, b, x, imp, relu: bool = True) -> torch.Tensor:
    """Importance-weighted squared error, averaged over samples, one value per model."""
    return (((x - forward(W, b, x, relu)) ** 2) * imp[:, None, :]).sum(-1).mean(1)


class Trainer:
    """B toy models, one optimiser, one random-number generator. Can save and restore everything needed to continue a run exactly."""

    def __init__(self, n: int, m: int, S, imp, *, relu: bool = True, seed: int = 0, lr: float = 1e-3,
                 weight_decay: float = 1e-2, batch: int = 1024, fixed_x: torch.Tensor | None = None, eval_samples: int = 0,
                 init_scale: float | None = None):
        S = np.atleast_1d(np.asarray(S, dtype=np.float32))
        imp = np.asarray(imp, dtype=np.float32)
        self.B, self.n, self.m, self.relu, self.batch = len(S), n, m, relu, batch
        self.S = torch.tensor(S)
        self.imp = torch.tensor(np.broadcast_to(imp, (self.B, n)).copy())  # one importance vector for all models, or one per model
        self.gen = torch.Generator().manual_seed(seed)
        self.W, self.b = init_params(self.B, m, n, self.gen, init_scale)
        self.opt = torch.optim.AdamW([self.W, self.b], lr=lr, weight_decay=weight_decay)
        self.fixed_x = fixed_x
        self.step = 0
        self.eval_x = None
        if eval_samples:
            g = torch.Generator().manual_seed(EVAL_SEED)
            self.eval_x = sample_features(self.S, eval_samples, n, g)

    def one_step(self) -> None:
        x = self.fixed_x if self.fixed_x is not None else sample_features(self.S, self.batch, self.n, self.gen)
        loss = per_model_loss(self.W, self.b, x, self.imp, self.relu).sum()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.step += 1

    @torch.no_grad()
    def eval_loss(self) -> np.ndarray:
        return per_model_loss(self.W, self.b, self.eval_x, self.imp, self.relu).numpy().copy()

    def snapshot(self) -> dict:
        return {"step": self.step, "W": self.W.detach().numpy().copy(), "b": self.b.detach().numpy().copy(),
                "loss": self.eval_loss() if self.eval_x is not None else None}

    def run_to(self, end: int, ckpt_steps) -> list[dict]:
        """Train until step `end`, returning a snapshot at every step in ckpt_steps (including the current step if listed)."""
        want = sorted(set(int(s) for s in ckpt_steps))
        snaps = []
        while True:
            if self.step in want:
                snaps.append(self.snapshot())
                want.remove(self.step)
            if self.step >= end:
                break
            self.one_step()
        return snaps

    def save_state(self, path: Path) -> None:
        """Weights, bias, AdamW moments and step counts, the importance and the random-number state: enough to continue exactly."""
        torch.save({"step": self.step, "W": self.W.detach(), "b": self.b.detach(), "opt": self.opt.state_dict(),
                    "gen": self.gen.get_state(), "imp": self.imp, "S": self.S}, path)

    def load_state(self, path: Path) -> None:
        st = torch.load(path, weights_only=False)
        with torch.no_grad():
            self.W.copy_(st["W"])
            self.b.copy_(st["b"])
        self.opt.load_state_dict(st["opt"])
        self.gen.set_state(st["gen"])
        self.imp, self.S, self.step = st["imp"].clone(), st["S"].clone(), st["step"]


def train_until_converged(tr: Trainer, check_every: int = 500, tol: float = 1e-6, cap: int = 20_000) -> dict:
    """Fixed learning rate on a fixed dataset (tr.fixed_x) until the loss changes by under `tol` (relative) over `check_every` steps.

    A run that reaches the cap is reported as not converged, not as a failed answer."""
    def total():
        with torch.no_grad():
            return per_model_loss(tr.W, tr.b, tr.fixed_x, tr.imp, tr.relu).numpy().copy()
    prev = total()
    while tr.step < cap:
        for _ in range(check_every):
            tr.one_step()
        cur = total()
        if np.all(np.abs(cur - prev) <= tol * np.maximum(np.abs(prev), 1e-12)):
            return {"converged": True, "steps": tr.step, "loss": cur}
        prev = cur
    return {"converged": False, "steps": tr.step, "loss": prev}


def log_steps(steps: int, n: int, first: int = 1) -> list[int]:
    """Step 0 and about n log-spaced integer steps from `first` to `steps`."""
    g = np.unique(np.round(np.geomspace(first, steps, n)).astype(int))
    return [0, *g.tolist()]


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:10]


# ---------------------------------------------------------------- the LLC sampler (pattern from notebook 14)
class ToyOne(nn.Module):
    """One toy model as an ordinary module, so devinterp can sample around it."""

    def __init__(self, W: np.ndarray, b: np.ndarray, relu: bool = True):
        super().__init__()
        self.W = nn.Parameter(torch.tensor(W, dtype=torch.float32))
        self.b = nn.Parameter(torch.tensor(b, dtype=torch.float32))
        self.relu = relu

    def loss(self, x: torch.Tensor, imp: torch.Tensor) -> torch.Tensor:
        return per_model_loss(self.W[None], self.b[None], x[None], imp[None], self.relu)[0]


def llc_dataset(n: int, S: float, N: int) -> torch.Tensor:
    """The fixed set of N samples the sampler draws minibatches from (the same for every checkpoint)."""
    g = torch.Generator().manual_seed(LLC_DATA_SEED)
    return sample_features(torch.tensor([S], dtype=torch.float32), N, n, g)[0]


def toy_loss_fn(x: torch.Tensor, imp: torch.Tensor, batch: int):
    """Closure: importance-weighted loss on a random minibatch of the fixed dataset."""
    N = x.shape[0]

    def fn(m: ToyOne):
        return m.loss(x[torch.randint(0, N, (batch,))], imp)
    return fn


@torch.no_grad()
def full_loss(model: ToyOne, x: torch.Tensor, imp: torch.Tensor) -> float:
    return float(model.loss(x, imp))


def run_chain(model: nn.Module, loss_fn, *, lr: float, gamma: float, nbeta: float, steps: int, seed: int) -> np.ndarray:
    """One SGLD chain started at `model`, pulled back to it with strength gamma. Returns the loss seen at every step."""
    from devinterp.optim import SGMCMC
    m = copy.deepcopy(model)
    torch.manual_seed(seed)
    opt = SGMCMC.sgld(m.parameters(), lr=lr, localization=gamma, nbeta=nbeta)
    trace = np.zeros(steps)
    for t in range(steps):
        loss = loss_fn(m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        trace[t] = loss.item()
    return trace


def sampler_diagnostics(traces: np.ndarray, burn_in: int) -> dict:
    """Gelman-Rubin R-hat on the post-burn-in loss (1.0 is perfect, over 1.1 is a warning), and drift: the mean over chains of
    (second half minus first half) of the loss, in loss units."""
    x = traces[:, burn_in:]
    c, n = x.shape
    chain_means, chain_vars = x.mean(1), x.var(1, ddof=1)
    within, between = chain_vars.mean(), n * chain_means.var(ddof=1) if c > 1 else 0.0
    var_hat = (n - 1) / n * within + between / n
    rhat = float(np.sqrt(var_hat / within)) if within > 0 else float("nan")
    half = n // 2
    drift = float((x[:, half:].mean(1) - x[:, :half].mean(1)).mean())
    return {"rhat": rhat, "drift": drift}


@dataclass(frozen=True)
class LLCSettings:
    """Sampler settings, fixed in prereg/2026-12-04-replication-26.md before the real run."""

    lr: float = 1e-4
    gamma: float = 98.0  # localisation, 0.2 x nbeta as in notebook 14
    nbeta: float = 492.0  # n / ln n for the n = 4096 fixed samples. devinterp 2.0.1's default_nbeta uses the batch size instead (512 / ln 512 = 82)
    chains: int = 4
    steps: int = 1200
    burn_in: int = 450
    batch: int = 512
    n_data: int = 4096


def llc_at(W: np.ndarray, b: np.ndarray, imp: np.ndarray, S: float, s: LLCSettings, seed: int, relu: bool = True) -> dict:
    """LLC estimate at one checkpoint: nbeta x (mean sampled loss after burn-in minus the loss at the checkpoint), per chain."""
    x = llc_dataset(W.shape[1], S, s.n_data)
    impt = torch.tensor(imp, dtype=torch.float32)
    model = ToyOne(W, b, relu)
    init = full_loss(model, x, impt)
    traces = np.stack([run_chain(model, toy_loss_fn(x, impt, s.batch), lr=s.lr, gamma=s.gamma, nbeta=s.nbeta, steps=s.steps,
                                 seed=seed * 1000 + ch) for ch in range(s.chains)])
    per_chain = s.nbeta * (traces[:, s.burn_in:].mean(1) - init)
    return {"init_loss": init, "llc_chain": per_chain, "traces": traces, **sampler_diagnostics(traces, s.burn_in)}


class _Power(nn.Module):
    """K(w) = sum_i w_i ** p_i, which has a known local learning coefficient at w = 0."""

    def __init__(self, power: np.ndarray):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(len(power)))
        self.power = torch.tensor(power, dtype=torch.float32)

    def forward(self):
        return (self.w ** self.power).sum()


def _toy_llc(power: np.ndarray, lr, gamma, nbeta, chains, steps, burn_in, seed) -> tuple[float, dict]:
    toy = _Power(power)
    traces = np.stack([run_chain(toy, lambda m: m(), lr=lr, gamma=gamma, nbeta=nbeta, steps=steps, seed=seed * 1000 + c)
                       for c in range(chains)])
    return float((nbeta * traces[:, burn_in:].mean(1)).mean()), sampler_diagnostics(traces, burn_in)


def known_answer_14(lr: float = 0.002, gamma: float = 0.01, nbeta: float = 100.0, chains: int = 4, steps: int = 6000,
                    burn_in: int = 1500, seed: int = 0) -> dict:
    """Notebook 14's check: K(w) = w1^2 + w2^2 + w3^4 + w4^4 has true LLC 1/2 + 1/2 + 1/4 + 1/4 = 1.5 at w = 0."""
    est, diag = _toy_llc(np.array([2.0, 2.0, 4.0, 4.0]), lr, gamma, nbeta, chains, steps, burn_in, seed)
    return {"estimate": est, "true": 1.5, "rel_error": abs(est - 1.5) / 1.5, **diag}


def known_answer_quadratic(d: int, s: LLCSettings, seed: int = 0) -> dict:
    """K(w) = |w|^2 in d dimensions has true LLC d/2. Localisation pulls the sampler's answer down to d/2 / (1 + gamma / (2 nbeta)).

    Run with the same lr, gamma, nbeta, chain length and burn-in as the real LLC estimates."""
    est, diag = _toy_llc(np.full(d, 2.0), s.lr, s.gamma, s.nbeta, s.chains, s.steps, s.burn_in, seed)
    return {"estimate": est, "true": d / 2, "expected_with_localisation": d / 2 / (1 + s.gamma / (2 * s.nbeta)),
            "rel_error": abs(est - d / 2) / (d / 2), **diag}
