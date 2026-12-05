"""Notebook 14: an in-context linear regression transformer, its behaviour measures, and a local learning coefficient (LLC) estimator.

Training, behaviour measures and LLC sampling live here so the scripts and the tests share one copy. The notebook's analyse cells
never import this file: they read the saved tables.

Model and data follow Hoogland et al. 2024 (arXiv 2402.02364), appendix F.2: a pre-layer-norm decoder-only transformer with a learnable
positional embedding, task size D = 4, K = 8 in-context examples, noise variance 0.125, Adam with a one-cycle linear schedule.
The LLC sampler is devinterp's SGMCMC.sgld (the replacement for the deprecated SGLD class).
"""
from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from devinterp.optim import SGMCMC

ROOT = Path(__file__).resolve().parents[1]
EVAL_SEED = 14_001  # fixed evaluation contexts, the same for every checkpoint and both seeds
LLC_DATA_SEED = 14_002  # fixed dataset the LLC sampler draws minibatches from
OOD_SCALE = 4.0  # inputs drawn from N(0, 4 I) instead of N(0, I): the paper's "g > 3" check
N_DEMO = 3  # fixed contexts kept for the before and after picture


@dataclass(frozen=True)
class Cfg:
    """Model and data sizes. The defaults are the scaled-down real run (the paper's 2-layer, 4-head, 64-wide model)."""

    layers: int = 2
    heads: int = 4
    d_embed: int = 64
    d_mlp: int = 64
    D: int = 4  # task size: the number of numbers in each input x
    K: int = 8  # examples (x, y pairs) per context
    sigma2: float = 0.125  # noise variance on y
    steps: int = 100_000
    batch: int = 256
    lr: float = 3e-3
    n_ckpt: int = 60


PLUMBING = Cfg(layers=1, heads=2, d_embed=16, d_mlp=16, steps=500, n_ckpt=5)  # the plumbing test: 1 layer, 16 wide, 500 steps, 5 checkpoints


# ---------------------------------------------------------------- model
class Block(nn.Module):
    """Pre-layer-norm transformer block: attention then a one-hidden-layer MLP, each added back to the stream."""

    def __init__(self, c: Cfg):
        super().__init__()
        self.heads = c.heads
        self.ln1 = nn.LayerNorm(c.d_embed)
        self.qkv = nn.Linear(c.d_embed, 3 * c.d_embed, bias=False)
        self.proj = nn.Linear(c.d_embed, c.d_embed, bias=False)
        self.ln2 = nn.LayerNorm(c.d_embed)
        self.fc = nn.Linear(c.d_embed, c.d_mlp)
        self.out = nn.Linear(c.d_mlp, c.d_embed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d)
        x = x + self.proj(a)
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class ICLTransformer(nn.Module):
    """Reads (x1, y1, ..., xK, yK) as 2K tokens of size D + 1 and predicts each y_k from the tokens before it."""

    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.embed = nn.Linear(c.D + 1, c.d_embed, bias=False)
        self.pos = nn.Parameter(0.02 * torch.randn(2 * c.K, c.d_embed))
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.ln_f = nn.LayerNorm(c.d_embed)
        self.unembed = nn.Linear(c.d_embed, c.D + 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens (batch, 2K, D+1) -> predictions of y_1..y_K, shape (batch, K), read from the x-token positions."""
        h = self.embed(tokens) + self.pos
        for blk in self.blocks:
            h = blk(h)
        return self.unembed(self.ln_f(h))[:, 0::2, 0]


# ---------------------------------------------------------------- data
def make_contexts(c: Cfg, n: int, gen: torch.Generator, x_scale: float = 1.0):
    """n fresh contexts. Returns tokens (n, 2K, D+1), x (n, K, D), y (n, K). Each context has its own task t ~ N(0, I)."""
    t = torch.randn(n, c.D, generator=gen)
    x = torch.randn(n, c.K, c.D, generator=gen) * math.sqrt(x_scale)
    y = torch.einsum("nkd,nd->nk", x, t) + math.sqrt(c.sigma2) * torch.randn(n, c.K, generator=gen)
    tokens = torch.zeros(n, 2 * c.K, c.D + 1)
    tokens[:, 0::2, 1:] = x  # x token: (0, x)
    tokens[:, 1::2, 0] = y  # y token: (y, 0, ..., 0)
    return tokens, x, y


def ridge_predictions(x: torch.Tensor, y: torch.Tensor, lam: float) -> torch.Tensor:
    """Ridge regression on the first k examples, predicting y_k for every k (zero for k = 1). With lam = the noise variance this is the
    Bayes-best predictor when the task is drawn from N(0, I)."""
    n, K, D = x.shape
    out = torch.zeros(n, K)
    eye = lam * torch.eye(D)
    for k in range(1, K):
        xs, ys = x[:, :k], y[:, :k]
        a = xs.transpose(1, 2) @ xs + eye
        w = torch.linalg.solve(a, (xs.transpose(1, 2) @ ys.unsqueeze(-1))).squeeze(-1)
        out[:, k] = (x[:, k] * w).sum(-1)
    return out


def ols_predictions(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Least squares on the first k examples (needs k >= D to be well posed; a tiny ridge keeps k < D finite)."""
    return ridge_predictions(x, y, lam=1e-6)


# ---------------------------------------------------------------- training
def log_steps(steps: int, n: int, first: int = 10) -> list[int]:
    """n checkpoint steps spaced evenly in log steps from `first` to the last step (duplicates after rounding are dropped)."""
    return sorted({int(round(s)) for s in np.geomspace(first, steps, n)})


def train(c: Cfg, seed: int, ckpt_dir: Path, log_every: int = 1, progress=None) -> pd.DataFrame:
    """Train one model. Saves checkpoints at step 0 and every log-spaced step to ckpt_dir (not for git). Returns the running training loss."""
    torch.manual_seed(seed)
    model = ICLTransformer(c)
    opt = torch.optim.Adam(model.parameters(), lr=c.lr, betas=(0.9, 0.999), weight_decay=0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c.lr, total_steps=c.steps, pct_start=0.5, anneal_strategy="linear")
    gen = torch.Generator().manual_seed(seed)
    keep = {0, *log_steps(c.steps, c.n_ckpt)}
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / "step000000.pt")
    losses = np.zeros(c.steps)
    for step in range(1, c.steps + 1):
        tokens, _, y = make_contexts(c, c.batch, gen)
        loss = F.mse_loss(model(tokens), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses[step - 1] = loss.item()
        if step in keep:
            torch.save(model.state_dict(), ckpt_dir / f"step{step:06d}.pt")
        if progress and step % 5000 == 0:
            progress(step, float(losses[step - 5000:step].mean()))
    # running mean over the window since the previous logged point, at ~400 log-spaced points
    pts = sorted({int(round(s)) for s in np.geomspace(1, c.steps, 400)})
    rows, prev = [], 0
    for s in pts:
        rows.append({"seed": seed, "step": s, "train_loss": float(losses[prev:s].mean())})
        prev = s
    return pd.DataFrame(rows)


def load_model(c: Cfg, path: Path) -> ICLTransformer:
    model = ICLTransformer(c)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


# ---------------------------------------------------------------- behaviour
def eval_data(c: Cfg, n: int = 2048):
    """The fixed evaluation set (in distribution and out of distribution) and the baselines that do not depend on the model."""
    gen = torch.Generator().manual_seed(EVAL_SEED)
    tokens, x, y = make_contexts(c, n, gen)
    tok_ood, x_ood, y_ood = make_contexts(c, n, gen, x_scale=OOD_SCALE)
    base = {"zero": torch.zeros(n, c.K), "ridge": ridge_predictions(x, y, c.sigma2), "ols": ols_predictions(x, y)}
    base_ood = {"zero": torch.zeros(n, c.K), "ridge": ridge_predictions(x_ood, y_ood, c.sigma2)}
    return {"in": (tokens, x, y), "ood": (tok_ood, x_ood, y_ood), "base": base, "base_ood": base_ood}


def baseline_table(c: Cfg, ev: dict) -> pd.DataFrame:
    """Loss by context length k for each model-free predictor, in and out of distribution."""
    rows = []
    for dist, key, bkey in (("in", "in", "base"), ("ood", "ood", "base_ood")):
        y = ev[key][2]
        for name, pred in ev[bkey].items():
            for k in range(c.K):
                rows.append({"dist": dist, "predictor": name, "k": k + 1, "loss": float(((pred[:, k] - y[:, k]) ** 2).mean())})
    return pd.DataFrame(rows)


@torch.no_grad()
def behaviour(c: Cfg, model: ICLTransformer, ev: dict, seed: int, step: int):
    """One row of behaviour measures, the loss by context length, and the model's answers on three fixed demo contexts."""
    tok, _, y = ev["in"]
    p = model(tok)
    ridge = ev["base"]["ridge"]
    by_k = ((p - y) ** 2).mean(0)
    p_ood = model(ev["ood"][0])
    y_ood = ev["ood"][2]
    ood = ((p_ood - y_ood) ** 2).mean()
    ridge_ood = ((ev["base_ood"]["ridge"] - y_ood) ** 2).mean()
    # skip k = 1 for the ratio: with no example yet no predictor can beat the zero guess
    late = slice(c.K // 2, c.K)
    row = {
        "seed": seed, "step": step,
        "loss": float(by_k.mean()),
        "loss_zero": float((y ** 2).mean()),
        "loss_ridge": float(((ridge - y) ** 2).mean()),
        "icl_score": float(by_k[-1] / by_k[0]),  # loss at the last example over loss at the first: below 1 means it uses the context
        "mean_sq_prediction": float((p ** 2).mean()),  # near 0 means "predict zero, ignore the context"
        "dist_to_ridge": float(((p - ridge) ** 2)[:, late].mean()),  # how far from the best context-using predictor, later examples only
        "loss_ood": float(ood),
        "loss_ridge_ood": float(ridge_ood),
        "ood_excess": float(ood / ridge_ood),  # model loss over ridge loss on wider inputs
        "weight_norm": float(torch.sqrt(sum((q ** 2).sum() for q in model.parameters()))),
    }
    kt = pd.DataFrame({"seed": seed, "step": step, "k": np.arange(1, c.K + 1), "loss": by_k.numpy()})
    demo = pd.DataFrame([
        {"seed": seed, "step": step, "context": i, "k": k + 1, "y": float(y[i, k]), "pred": float(p[i, k]), "ridge": float(ridge[i, k])}
        for i in range(N_DEMO) for k in range(c.K)])
    return row, kt, demo


# ---------------------------------------------------------------- LLC
def llc_dataset(c: Cfg, n: int):
    """The fixed set of contexts the sampler draws from (the same for every checkpoint)."""
    gen = torch.Generator().manual_seed(LLC_DATA_SEED)
    tokens, _, y = make_contexts(c, n, gen)
    return tokens, y


def run_chain(model: nn.Module, loss_fn, *, lr: float, gamma: float, nbeta: float, steps: int, seed: int) -> np.ndarray:
    """One SGLD chain started at `model`, pulled back to it with strength gamma. Returns the loss seen at every step.

    loss_fn(model) returns the loss on a fresh random minibatch; the same minibatch gives the gradient and the recorded loss
    (the paper recycles the sampling loss in the same way)."""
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


def sample_llc(model: nn.Module, loss_fn, init_loss: float, *, lr: float, gamma: float, nbeta: float, chains: int, steps: int,
               burn_in: int, seed: int) -> dict:
    """LLC estimate = nbeta * (mean sampled loss after burn-in - loss at the checkpoint), per chain, from `chains` SGLD chains."""
    traces = np.stack([run_chain(model, loss_fn, lr=lr, gamma=gamma, nbeta=nbeta, steps=steps, seed=seed * 1000 + ch)
                       for ch in range(chains)])
    return {"llc_chain": nbeta * (traces[:, burn_in:].mean(1) - init_loss), "traces": traces}


def sampler_diagnostics(traces: np.ndarray, burn_in: int) -> dict:
    """Did the chains settle? Gelman-Rubin R-hat on the post-burn-in loss (1.0 is perfect, over 1.1 is a warning), and drift: the mean
    over chains of (second half minus first half) of the loss, in loss units."""
    x = traces[:, burn_in:]
    c, n = x.shape
    chain_means, chain_vars = x.mean(1), x.var(1, ddof=1)
    within, between = chain_vars.mean(), n * chain_means.var(ddof=1) if c > 1 else 0.0
    var_hat = (n - 1) / n * within + between / n
    rhat = float(np.sqrt(var_hat / within)) if within > 0 else float("nan")
    half = n // 2
    drift = float((x[:, half:].mean(1) - x[:, :half].mean(1)).mean())
    return {"rhat": rhat, "drift": drift}


def icl_loss_fn(tokens: torch.Tensor, y: torch.Tensor, batch: int):
    """Closure that returns the mean squared error on a random minibatch of the fixed dataset."""
    n = tokens.shape[0]

    def fn(m):
        idx = torch.randint(0, n, (batch,))
        return F.mse_loss(m(tokens[idx]), y[idx])
    return fn


@torch.no_grad()
def full_loss(model: nn.Module, tokens: torch.Tensor, y: torch.Tensor, chunk: int = 4096) -> float:
    tot = 0.0
    for i in range(0, tokens.shape[0], chunk):
        tot += F.mse_loss(model(tokens[i:i + chunk]), y[i:i + chunk], reduction="sum").item()
    return tot / y.numel()


def chain_task(args: tuple) -> tuple:
    """Worker for one chain at one checkpoint, so chains can run in separate processes (one thread each)."""
    cfg, ckpt, s, chain, seed_key, lr = args
    torch.set_num_threads(1)
    model = load_model(cfg, Path(ckpt))
    tokens, y = llc_dataset(cfg, s.n_data)
    init = full_loss(model, tokens, y)
    trace = run_chain(model, icl_loss_fn(tokens, y, s.batch), lr=lr, gamma=s.gamma, nbeta=s.nbeta, steps=s.steps, seed=seed_key * 1000 + chain)
    return chain, init, trace


def llc_from_chains(s: "LLCSettings", seed: int, step: int, tag: str, lr: float, init: float, traces: np.ndarray):
    """One summary row and the chain traces (long table, every trace_every-th step) from the finished chains."""
    per_chain = s.nbeta * (traces[:, s.burn_in:].mean(1) - init)
    row = {"seed": seed, "step": step, "tag": tag, "lr": lr, "gamma": s.gamma, "nbeta": s.nbeta, "init_loss": init,
           "llc_mean": float(per_chain.mean()), "llc_std": float(per_chain.std(ddof=1)) if len(per_chain) > 1 else float("nan"),
           **{f"llc_chain{i}": float(v) for i, v in enumerate(per_chain)}, **sampler_diagnostics(traces, s.burn_in)}
    keep = np.arange(0, s.steps, s.trace_every)
    tr = pd.DataFrame({"seed": seed, "step": step, "tag": tag, "chain": np.repeat(np.arange(len(traces)), len(keep)),
                       "t": np.tile(keep, len(traces)), "loss": traces[:, keep].ravel().astype("float32")})
    return row, tr


@dataclass(frozen=True)
class LLCSettings:
    """Sampler settings. Fixed in prereg/2026-12-0?-replication-14.md before the real run."""

    lr: float = 1e-3  # step size (epsilon): the paper's 3e-4 failed the pre-registered settling check at the early calibration checkpoint, see the deviations
    gamma: float = 13.3  # localisation: pull back towards the checkpoint
    nbeta: float = 66.7  # inverse temperature
    chains: int = 4
    steps: int = 1200
    burn_in: int = 450
    batch: int = 256
    n_data: int = 8192
    trace_every: int = 5


# ---------------------------------------------------------------- known-answer toy
def toy_known_answer(lr: float = 0.002, gamma: float = 0.01, nbeta: float = 100.0, chains: int = 4, steps: int = 6000, burn_in: int = 1500,
                     seed: int = 0) -> dict:
    """K(w) = w1^2 + w2^2 + w3^4 + w4^4 has true local learning coefficient 1/2 + 1/2 + 1/4 + 1/4 = 1.5 at w = 0.

    Same sampler and same estimator as the real run. Returns the estimate, the true value and the relative error."""
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4))

        def forward(self):
            return self.w[0] ** 2 + self.w[1] ** 2 + self.w[2] ** 4 + self.w[3] ** 4

    toy = Toy()
    res = sample_llc(toy, lambda m: m(), 0.0, lr=lr, gamma=gamma, nbeta=nbeta, chains=chains, steps=steps, burn_in=burn_in, seed=seed)
    est = float(res["llc_chain"].mean())
    true = 1.5
    return {"estimate": est, "true": true, "rel_error": abs(est - true) / true, "per_chain": res["llc_chain"].tolist(),
            **sampler_diagnostics(res["traces"], burn_in)}


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:10]
