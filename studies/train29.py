"""Notebook 29: the sparse autoencoder, its activation streams, the training loop and the pool measurements (needs torch).

Design follows Bricken et al. 2023 (transformer-circuits.pub/2023/monosemantic-features), appendix "Advice for Training
Sparse Autoencoders": a pre-encoder bias, ReLU encoder, decoder columns of unit length, mean squared error plus an L1 penalty,
Adam with the gradient component along each decoder column removed, and dead features resampled at set steps. Every
difference from the paper is listed in the notebook's section on the paper.

Everything is a pure function of (settings, step), so a run that stops can resume exactly and two groups of autoencoders see
the same activations in the same order. The same code runs the planted test, the plumbing run and the real run.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.sae29 import D_MLP, TOP_N

MODEL_REPO = "NeelNanda/GELU_1L512W_C4_Code"  # TransformerLens knows it as "gelu-1l"
DATASET_REPO = "NeelNanda/c4-code-tokenized-2b"
HOOK = "blocks.0.mlp.hook_post"  # the MLP's activations after the GELU, 2,048 numbers per token
BOS = 1
RESAMPLE_AT = (0.025, 0.05, 0.075, 0.10)  # as shares of an autoencoder's own budget (the paper: steps 25k to 100k of 1M)
RESAMPLE_WINDOW = 0.0125  # a feature is dead when it has not been active for this share of the budget (paper: 12,500 of 1M)
RESAMPLE_INPUTS = 65_536  # inputs scored when choosing where new features start (the paper used 819,200)
WARMUP_STEPS = 2000  # the learning rate and the L1 weight both rise linearly over this many steps (my addition; Settings.warmup)


# ---------------------------------------------------------------- the autoencoder

class SAE(nn.Module):
    """x -> f = ReLU(W_enc (x - b_dec) + b_enc) -> x_hat = W_dec f + b_dec, with each column of W_dec of length 1."""

    def __init__(self, d: int, n_features: int, seed: int, b_dec: torch.Tensor | None = None):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        bound = 1 / math.sqrt(d)  # PyTorch's default linear start (Kaiming uniform with a = sqrt(5)), as in the paper
        self.W_enc = nn.Parameter((torch.rand(n_features, d, generator=g) * 2 - 1) * bound)
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        dec = torch.randn(d, n_features, generator=g)
        self.W_dec = nn.Parameter(dec / dec.norm(dim=0, keepdim=True))
        self.b_dec = nn.Parameter(torch.zeros(d) if b_dec is None else b_dec.detach().clone().float().cpu())

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu((x - self.b_dec) @ self.W_enc.T + self.b_enc)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec.T + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        return self.decode(f), f


@torch.no_grad()
def unit_columns(ae: SAE) -> None:
    ae.W_dec.div_(ae.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))


@torch.no_grad()
def drop_parallel_grad(ae: SAE) -> None:
    """Remove from the decoder's gradient the part along each column (paper: "Interaction Between Adam and Decoder Normalization")."""
    g, w = ae.W_dec.grad, ae.W_dec.data
    g.sub_((g * w).sum(0, keepdim=True) * w)


def loss_terms(ae: SAE, x: torch.Tensor, lam: float, autocast: bool = False):
    """Per batch: mean squared error over elements, L1 of the features (summed over features), and the features."""
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=autocast):
        xh, f = ae(x)
    mse = (x - xh.float()).pow(2).mean()
    l1 = f.float().sum(-1).mean()
    return mse + lam * l1, mse, l1, f


@torch.no_grad()
def resample_dead(ae: SAE, opt: torch.optim.Optimizer, dead: torch.Tensor, x_pool: torch.Tensor, lam: float, seed: int) -> int:
    """Start each dead feature on an input the autoencoder reconstructs badly (the paper's procedure).

    Inputs are drawn with probability proportional to their squared loss. The new decoder column is the input (less the
    bias) at unit length; the encoder row is that direction scaled to 0.2 times the mean encoder length of the live features;
    the encoder bias is zero; Adam's memory for the changed numbers is cleared.
    """
    k = int(dead.sum())
    if k == 0:
        return 0
    per_input = []
    for chunk in x_pool.split(4096):
        xh, f = ae(chunk)
        per_input.append((chunk - xh).pow(2).mean(-1) + lam * f.sum(-1))
    p = torch.cat(per_input).pow(2)
    g = torch.Generator(device=p.device).manual_seed(seed)
    idx = torch.multinomial(p / p.sum(), k, replacement=k > int((p > 0).sum()), generator=g)
    v = x_pool[idx] - ae.b_dec
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    alive = ~dead
    live_norm = ae.W_enc[alive].norm(dim=1).mean() if alive.any() else ae.W_enc.norm(dim=1).mean()
    ae.W_dec[:, dead] = v.T
    ae.W_enc[dead] = v * live_norm * 0.2
    ae.b_enc[dead] = 0
    for p_, sel in ((ae.W_enc, (dead, slice(None))), (ae.b_enc, (dead,)), (ae.W_dec, (slice(None), dead))):
        st = opt.state.get(p_, {})
        for key in ("exp_avg", "exp_avg_sq"):
            if key in st:
                st[key][sel] = 0
    return k


@torch.no_grad()
def evaluate(ae: SAE, x: torch.Tensor, chunk: int = 4096) -> dict:
    """Mean squared error per element, variance explained and active features per token on a fixed evaluation set."""
    n, d = x.shape
    sse, l0 = 0.0, 0.0
    for c in x.split(chunk):
        xh, f = ae(c)
        sse += float((c - xh).pow(2).sum())
        l0 += float((f > 0).sum())
    var = float((x - x.mean(0)).pow(2).sum())
    return {"mse": sse / (n * d), "var": 1 - sse / var, "l0": l0 / n}


# ---------------------------------------------------------------- activation sources

def shuffle_dims(x: torch.Tensor, offsets: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Entry (i, j) is taken from row (rows[i] + offsets[j]) of x, column j.

    On a chunk whose rows are already in random order this gives every column its own independent shuffle: each column keeps
    its values, and the link between columns is gone.
    """
    n, d = x.shape
    src = (rows[:, None] + offsets[None, :]) % n
    return x[src, torch.arange(d, device=x.device)[None, :]]


class Source:
    """Interface: batch(step), resample_pool(step), eval_set(), mean (the first-guess bias), bpc (batches per chunk)."""

    def __init__(self, batch: int, device: str):
        self.batch_size, self.device = batch, device


class PlantedSource(Source):
    """Made-up data for the planted test: activations built from known sparse directions (or Gaussian noise)."""

    def __init__(self, directions: np.ndarray | None, d: int, p: float, batch: int, seed: int, device: str = "cpu"):
        super().__init__(batch, device)
        self.dirs = None if directions is None else torch.tensor(directions, dtype=torch.float32)
        self.d, self.p, self.seed = d, p, seed
        self.eval = self._draw(8192, 10**6)
        self.mean = torch.zeros(d)
        self.scale = float(self._draw(8192, 10**6 + 1).pow(2).mean().sqrt())
        self.eval = self.eval / self.scale

    def _draw(self, n: int, key: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + key)
        if self.dirs is None:
            return torch.randn(n, self.d, generator=g)
        active = torch.rand(n, len(self.dirs), generator=g) < self.p
        amp = 0.5 + torch.rand(n, len(self.dirs), generator=g)
        return (active * amp) @ self.dirs

    def batch(self, step: int) -> torch.Tensor:
        return (self._draw(self.batch_size, step) / self.scale).to(self.device)

    def resample_pool(self, step: int) -> torch.Tensor:
        return torch.cat([self.batch(step + 10**7 + i) for i in range(4)])

    def eval_set(self) -> torch.Tensor:
        return self.eval.to(self.device)


class ArrayTokens:
    """Token ids held in memory, one text per row. Used by the tests and the plumbing run."""

    def __init__(self, tokens: np.ndarray):
        self.tokens, self.n = tokens, len(tokens)

    def get(self, idx: np.ndarray) -> np.ndarray:
        return self.tokens[idx]


class ShardTokens:
    """The training shards of the tokenised dataset, in a fixed random order (shard order, then rows inside each shard)."""

    def __init__(self, paths: list[Path], order_seed: int = 29):
        import pyarrow.parquet as pq
        self.paths = list(paths)
        self.lengths = np.array([pq.ParquetFile(p).metadata.num_rows for p in self.paths])
        self.order = np.random.default_rng(order_seed).permutation(len(self.paths))
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths[self.order])])
        self.n = int(self.offsets[-1])
        self.seed = order_seed
        self._cache: dict[int, np.ndarray] = {}

    def _shard(self, s: int) -> np.ndarray:
        if s not in self._cache:
            if len(self._cache) >= 2:
                self._cache.pop(next(iter(self._cache)))
            self._cache[s] = read_shard(self.paths[s])
        return self._cache[s]

    def get(self, idx: np.ndarray) -> np.ndarray:
        out = np.empty((len(idx), 1024), dtype=np.uint16)
        slot = np.searchsorted(self.offsets, idx, side="right") - 1
        for k in np.unique(slot):
            s = int(self.order[k])
            sel = np.flatnonzero(slot == k)
            perm = np.random.default_rng(self.seed * 1000 + s).permutation(self.lengths[s])
            out[sel] = self._shard(s)[perm[idx[sel] - self.offsets[k]]]
        return out


def read_shard(path: Path, n: int | None = None) -> np.ndarray:
    """One parquet shard as an (texts, 1024) uint16 array (the vocabulary has 48,262 tokens)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
    if n is not None:
        col = col.slice(0, n)
    return pc.list_flatten(col).to_numpy().reshape(len(col), -1).astype(np.uint16)


@torch.no_grad()
def redraw_weights(model: nn.Module, seed: int) -> None:
    """Every weight matrix (two or more dimensions) becomes Gaussian noise with the trained matrix's own spread."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    for name, p in model.named_parameters():
        if p.ndim >= 2:
            p.copy_((torch.randn(p.shape, generator=g) * p.float().std().cpu()).to(p.device, p.dtype))


class ModelRunner:
    """The one-layer model, run on batches of texts to read the MLP activations or the next-token loss."""

    def __init__(self, device: str, random_weights: int | None = None):
        from transformer_lens.model_bridge.bridge import TransformerBridge
        self.model = TransformerBridge.boot_tl_legacy(MODEL_REPO, device=device)
        self.model.eval()
        self.device = device
        if random_weights is not None:  # every weight matrix redrawn as Gaussian noise with the trained matrix's own spread
            redraw_weights(self.model, random_weights)

    @torch.no_grad()
    def acts(self, tokens: np.ndarray) -> torch.Tensor:
        """MLP activations after the GELU for every position after the first: (texts, T - 1, 2048), float32."""
        got = []

        class Stop(Exception):
            pass

        def grab(x, hook):
            got.append(x)
            raise Stop

        t = torch.as_tensor(tokens.astype(np.int64), device=self.device)
        try:
            self.model.run_with_hooks(t, fwd_hooks=[(HOOK, grab)])
        except Stop:
            pass
        return got[0][:, 1:].float()

    @torch.no_grad()
    def losses(self, tokens: np.ndarray, replace: str = "none", ae: SAE | None = None, scale: float = 1.0) -> torch.Tensor:
        """Next-token loss at positions 1 to T-2 (the position-0 activation is left alone), per text.

        replace: "none" (clean), "zero" (MLP activations set to 0) or "ae" (replaced by the autoencoder's output).
        """
        def edit(x, hook):
            new = x.clone()
            if replace == "zero":
                new[:, 1:] = 0
            elif replace == "ae":
                flat = x[:, 1:].reshape(-1, x.shape[-1]).float() / scale
                new[:, 1:] = (ae.decode(ae.encode(flat)) * scale).reshape(x[:, 1:].shape).to(x.dtype)
            return new

        t = torch.as_tensor(tokens.astype(np.int64), device=self.device)
        logits = self.model.run_with_hooks(t, fwd_hooks=[(HOOK, edit)] if replace != "none" else [])
        lp = F.cross_entropy(logits[:, 1:-1].reshape(-1, logits.shape[-1]).float(), t[:, 2:].reshape(-1), reduction="none")
        return lp.reshape(len(t), -1).mean(1)


class ActSource(Source):
    """Activations from the model on a stream of texts, in chunks of texts, shuffled inside each chunk. Nothing is stored.

    kind: "real" (the trained model), "random" (the random-weights model) or "shuffled" (real activations with every column
    shuffled on its own). The batch at step s is a function of (stream seed, s) alone.
    """

    def __init__(self, runner: ModelRunner, train_tokens, eval_tokens: np.ndarray, batch: int, chunk_texts: int, device: str,
                 kind: str = "real", scale: float | None = None, seed: int = 29, scale_texts: int = 100, text_batch: int = 25):
        super().__init__(batch, device)
        self.runner, self.train, self.kind, self.seed = runner, train_tokens, kind, seed
        self.chunk_texts, self.text_batch = chunk_texts, text_batch
        self.rows_per_chunk = chunk_texts * (eval_tokens.shape[1] - 1)
        self.bpc = self.rows_per_chunk // batch
        self.n_chunks = train_tokens.n // chunk_texts
        first = self._raw(np.arange(min(scale_texts, train_tokens.n)))
        self.scale = float(first.pow(2).mean().sqrt()) if scale is None else scale
        self.mean = (first / self.scale).mean(0)
        self._chunk: tuple[int, torch.Tensor] | None = None
        self._eval_tokens = eval_tokens
        self._eval = None

    def _raw(self, text_idx: np.ndarray, dtype=torch.float32, divide: float = 1.0) -> torch.Tensor:
        """Activations of the given texts as one (rows, 2048) tensor on the CPU, built a few texts at a time."""
        toks = self.train.get(text_idx)
        out = [(self.runner.acts(toks[i:i + self.text_batch]).reshape(-1, D_MLP) / divide).to("cpu", dtype)
               for i in range(0, len(toks), self.text_batch)]
        return torch.cat(out)

    def chunk(self, c: int) -> torch.Tensor:
        """Chunk c as (rows, 2048) float16 on the CPU (about 2 GB), scaled and in a fixed random order."""
        if self._chunk is None or self._chunk[0] != c:
            self._chunk = None  # free the old chunk before building the next
            idx = np.arange(self.chunk_texts) + (c % self.n_chunks) * self.chunk_texts
            x = self._raw(idx, torch.float16, self.scale)
            g = torch.Generator().manual_seed(self.seed * 7919 + c)
            self._chunk = (c, x[torch.randperm(len(x), generator=g)])
        return self._chunk[1]

    def batch(self, step: int) -> torch.Tensor:
        c, j = divmod(step, self.bpc)
        x = self.chunk(c)
        if self.kind == "shuffled":
            g = torch.Generator().manual_seed(self.seed * 104729 + step)
            off = torch.randint(0, len(x), (x.shape[1],), generator=g)
            rows = torch.arange(j * self.batch_size, (j + 1) * self.batch_size)
            return shuffle_dims(x, off, rows).float().to(self.device)
        return x[j * self.batch_size:(j + 1) * self.batch_size].float().to(self.device)

    def resample_pool(self, step: int) -> torch.Tensor:
        c, j = divmod(step, self.bpc)
        x = self.chunk(c)
        return x[: min(RESAMPLE_INPUTS, len(x))].float().to(self.device)

    def eval_set(self) -> torch.Tensor:
        if self._eval is None:
            x = torch.cat([self.runner.acts(self._eval_tokens[i:i + self.text_batch]).reshape(-1, D_MLP).cpu()
                           for i in range(0, len(self._eval_tokens), self.text_batch)]) / self.scale
            if self.kind == "shuffled":
                g = torch.Generator().manual_seed(self.seed * 15485863)
                off = torch.randint(0, len(x), (x.shape[1],), generator=g)
                x = shuffle_dims(x, off, torch.arange(len(x)))
            self._eval = x.to(self.device)
        return self._eval


# ---------------------------------------------------------------- training a group of autoencoders on one stream

@dataclass
class Spec:
    name: str
    n_features: int
    seed: int
    lam: float
    steps: int  # this autoencoder stops after this many steps (it can be raised later to extend the run)
    base_steps: int  # the budget the resampling schedule is measured in (not raised by an extension)
    source: str = "real"
    keep_state: bool = False  # keep the optimiser state on disk when finished, so the run can be extended


@dataclass
class Settings:
    d: int = D_MLP
    batch: int = 4000
    lr: float = 1e-4
    mark_every: int = 2500  # held-out evaluation every this many steps (10 million tokens at batch 4,000)
    ckpt_every: int = 12_500  # a resumable save every 50 million tokens
    warmup: int = WARMUP_STEPS
    autocast: bool = False  # bf16 matmuls (only if the pilot shows the run would take too long in fp32/TF32)
    device: str = "cpu"


@dataclass
class State:
    spec: Spec
    ae: SAE
    opt: torch.optim.Optimizer
    last_fire: torch.Tensor
    step: int = 0
    curve: list = field(default_factory=list)
    acc: dict = field(default_factory=lambda: {"loss": 0.0, "mse": 0.0, "l0": 0.0, "n": 0})
    done: bool = False


def _new_state(spec: Spec, S: Settings, source: Source) -> State:
    ae = SAE(S.d, spec.n_features, spec.seed, source.mean).to(S.device)
    opt = torch.optim.Adam(ae.parameters(), lr=S.lr)
    return State(spec, ae, opt, torch.zeros(spec.n_features, dtype=torch.long, device=S.device))


def _save_state(st: State, path: Path, with_opt: bool = True) -> None:
    blob = {"spec": st.spec.__dict__, "ae": st.ae.state_dict(), "last_fire": st.last_fire.cpu(), "step": st.step, "curve": st.curve}
    if with_opt:
        blob["opt"] = st.opt.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, path)


def _load_state(path: Path, S: Settings, source: Source, spec: Spec) -> State:
    blob = torch.load(path, map_location=S.device, weights_only=False)
    for k in ("n_features", "seed", "lam", "base_steps", "source"):  # never resume a save made with other settings
        if blob["spec"][k] != getattr(spec, k):
            raise RuntimeError(f"{path} was saved with {k} = {blob['spec'][k]}, not {getattr(spec, k)}: move it away first")
    st = _new_state(spec, S, source)
    st.ae.load_state_dict(blob["ae"])
    if "opt" in blob:
        st.opt.load_state_dict(blob["opt"])
    st.last_fire, st.step, st.curve = blob["last_fire"].to(S.device), blob["step"], blob["curve"]
    return st


def weights_path(out: Path, name: str) -> Path:
    return out / f"ae_{name}.pt"


def train_group(specs: list[Spec], sources: dict[str, Source], S: Settings, out: Path, log=print, max_steps: int | None = None,
                stop=lambda: False) -> dict[str, State]:
    """Train every spec on its source, step by step, until each reaches its own budget. Resumes from saved states.

    Each autoencoder keeps a resumable save (ckpt_<name>.pt); a finished one writes ae_<name>.pt (weights only).
    max_steps stops the loop early (the pilot and the tests). stop() is polled each step (a signal handler sets it).
    """
    out.mkdir(parents=True, exist_ok=True)
    states: dict[str, State] = {}
    for sp in specs:
        ck = out / f"ckpt_{sp.name}.pt"
        wp = weights_path(out, sp.name)
        if wp.exists() and torch.load(wp, map_location="cpu", weights_only=False)["spec"]["steps"] >= sp.steps:
            blob = torch.load(wp, map_location="cpu", weights_only=False)  # finished elsewhere (a pod): its weights win over an older local save
            for k in ("n_features", "seed", "lam", "base_steps", "source"):
                if blob["spec"][k] != getattr(sp, k):
                    raise RuntimeError(f"{wp} was made with {k} = {blob['spec'][k]}, not {getattr(sp, k)}: move it away first")
            st = _new_state(sp, S, sources[sp.source])
            st.ae.load_state_dict({k: blob[k] for k in ("W_enc", "b_enc", "W_dec", "b_dec")})
            st.step, st.curve, st.done = sp.steps, blob["curve"], True
            log(f"{sp.name}: finished weights found, not trained again")
        elif ck.exists():
            st = _load_state(ck, S, sources[sp.source], sp)
            st.done = st.step >= sp.steps
            log(f"{sp.name}: resumed at step {st.step} of {sp.steps}")
        else:
            st = _new_state(sp, S, sources[sp.source])
        states[sp.name] = st
    active = [s for s in states.values() if not s.done]
    if not active:
        return states
    start = min(s.step for s in active)
    last = max(s.spec.steps for s in active)
    t0, t_mark, step_at_mark = time.time(), time.time(), start
    for step in range(start, last if max_steps is None else min(last, start + max_steps)):
        if stop():
            log(f"stop requested at step {step}")
            break
        batches: dict[str, torch.Tensor] = {}
        for st in states.values():
            sp = st.spec
            if st.done or st.step != step:
                continue
            if sp.source not in batches:
                batches[sp.source] = sources[sp.source].batch(step)
            x = batches[sp.source]
            warm = min(1.0, (step + 1) / S.warmup)
            for gp in st.opt.param_groups:
                gp["lr"] = S.lr * warm
            loss, mse, l1, f = loss_terms(st.ae, x, sp.lam * warm, S.autocast)
            st.opt.zero_grad(set_to_none=True)
            loss.backward()
            drop_parallel_grad(st.ae)
            st.opt.step()
            unit_columns(st.ae)
            with torch.no_grad():
                fired = (f > 0)
                st.last_fire = torch.where(fired.any(0), torch.full_like(st.last_fire, step), st.last_fire)
                st.acc["loss"] += loss.detach()
                st.acc["mse"] += mse.detach()
                st.acc["l0"] += fired.sum(-1).float().mean()
                st.acc["n"] += 1
            st.step = step + 1
            window = max(1, round(RESAMPLE_WINDOW * sp.base_steps))
            if st.step in {round(r * sp.base_steps) for r in RESAMPLE_AT}:
                dead = (st.step - st.last_fire) >= window
                k = resample_dead(st.ae, st.opt, dead, sources[sp.source].resample_pool(step), sp.lam, sp.seed * 10_007 + st.step)
                log(f"{sp.name}: step {st.step}: resampled {k} dead features")
            if st.step % S.mark_every == 0 or st.step == sp.steps:
                ev = evaluate(st.ae, sources[sp.source].eval_set())
                window_dead = ((st.step - st.last_fire) >= window).float().mean().item()
                n = max(st.acc["n"], 1)
                entry = {"tokens": st.step * S.batch, "mse": ev["mse"], "var": ev["var"], "l0": ev["l0"], "dead": window_dead,
                         "train_loss": float(st.acc["loss"]) / n, "train_mse": float(st.acc["mse"]) / n, "train_l0": float(st.acc["l0"]) / n}
                st.curve.append(entry)
                st.acc = {"loss": 0.0, "mse": 0.0, "l0": 0.0, "n": 0}
                log(f"{sp.name}: step {st.step}/{sp.steps}  held-out mse {ev['mse']:.4f}  var explained {ev['var']:.3f}  "
                    f"active per token {ev['l0']:.1f}  dead {window_dead:.3f}")
            if st.step == sp.steps:
                torch.save({"W_enc": st.ae.W_enc.detach().cpu(), "b_enc": st.ae.b_enc.detach().cpu(),
                            "W_dec": st.ae.W_dec.detach().cpu(), "b_dec": st.ae.b_dec.detach().cpu(),
                            "scale": sources[sp.source].scale, "spec": sp.__dict__, "curve": st.curve}, weights_path(out, sp.name))
                _save_state(st, out / f"ckpt_{sp.name}.pt", with_opt=sp.keep_state)
                st.done = True
                log(f"{sp.name}: finished at step {st.step}, weights saved")
        if (step + 1) % S.ckpt_every == 0:
            for st in states.values():
                if not st.done and st.step == step + 1:
                    _save_state(st, out / f"ckpt_{st.spec.name}.pt")
        if (step + 1 - start) % S.mark_every == 0:
            now = time.time()
            n_ae = sum(not s.done for s in states.values())
            log(f"group: step {step + 1}, {(step + 1 - step_at_mark) * S.batch / (now - t_mark):,.0f} tokens per second "
                f"({n_ae} autoencoders), elapsed {(now - t0) / 3600:.2f} h")
            t_mark, step_at_mark = now, step + 1
    if max_steps is not None or stop():  # an early stop or a stop request leaves a resumable save
        for st in states.values():
            if not st.done:
                _save_state(st, out / f"ckpt_{st.spec.name}.pt")
    return states


def load_ae(path: Path, device: str = "cpu") -> tuple[SAE, dict]:
    """A finished autoencoder from its weights file."""
    blob = torch.load(path, map_location=device, weights_only=False)
    ae = SAE(blob["W_dec"].shape[0], blob["W_dec"].shape[1], 0).to(device)
    ae.load_state_dict({k: blob[k] for k in ("W_enc", "b_enc", "W_dec", "b_dec")})
    return ae.eval(), blob


# ---------------------------------------------------------------- measurements on the evaluation pool

@torch.no_grad()
def pool_stats(encode, runner: ModelRunner, pool_tokens: np.ndarray, scale: float, n_features: int, device: str,
               budget: float = 2.5e8) -> dict:
    """Over the pool of texts: on how many tokens each feature is active, and each feature's top examples (one per text).

    encode maps (tokens, 2048) activations (already divided by scale) to features. Returns arrays: n_active (F,), val, text,
    pos, tok (F, TOP_N) with tok = -1 for an empty slot, and n_tokens.
    """
    T1 = pool_tokens.shape[1] - 1
    nb = int(max(1, min(64, budget // (T1 * n_features))))
    n_active = torch.zeros(n_features, dtype=torch.long, device=device)
    top_v = torch.full((n_features, TOP_N), -1.0, device=device)
    top_s = torch.zeros((n_features, TOP_N), dtype=torch.long, device=device)
    top_p = torch.zeros((n_features, TOP_N), dtype=torch.long, device=device)
    for i in range(0, len(pool_tokens), nb):
        x = runner.acts(pool_tokens[i:i + nb]) / scale
        B = x.shape[0]
        f = encode(x.reshape(-1, x.shape[-1])).reshape(B, T1, n_features)
        n_active += (f > 0).sum((0, 1))
        v, p = f.max(1)  # best value and its position in each text, per feature: (B, F)
        cand_s = (torch.arange(B, device=device) + i)[None, :].expand(n_features, B)
        all_v, all_s, all_p = torch.cat([top_v, v.T], 1), torch.cat([top_s, cand_s], 1), torch.cat([top_p, p.T], 1)
        top_v, ix = all_v.topk(TOP_N, dim=1)
        top_s, top_p = all_s.gather(1, ix), all_p.gather(1, ix)
    top_pos = (top_p + 1).cpu().numpy()  # +1: the first position (the start token) is not in the activations
    top_text = top_s.cpu().numpy()
    empty = (top_v <= 0).cpu().numpy()
    tok = np.where(empty, -1, pool_tokens[top_text, top_pos].astype(np.int64))
    return {"n_active": n_active.cpu().numpy(), "n_tokens": len(pool_tokens) * T1, "val": top_v.cpu().numpy(),
            "text": top_text, "pos": top_pos, "tok": tok}


@torch.no_grad()
def top_matches(a: torch.Tensor, b: torch.Tensor, k: int = 5, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """For each row of a, the k rows of b with the largest cosine (indices and cosines), in chunks."""
    a = a / a.norm(dim=1, keepdim=True).clamp_min(1e-8)
    b = b / b.norm(dim=1, keepdim=True).clamp_min(1e-8)
    idx, val = [], []
    for c in a.split(chunk):
        v, i = (c @ b.T).topk(k, dim=1)
        idx.append(i.cpu()), val.append(v.cpu())
    return torch.cat(idx).numpy(), torch.cat(val).numpy()


@torch.no_grad()
def cosine_table(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Full cosine table between the rows of a and b (only for the one-to-one pairing at 1 and 4 times)."""
    a = a / a.norm(dim=1, keepdim=True).clamp_min(1e-8)
    b = b / b.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return (a @ b.T).cpu().numpy().astype(np.float64)


def planted_directions(n_dirs: int, d: int, seed: int) -> np.ndarray:
    """n_dirs random unit directions in d dimensions (more directions than dimensions: superposition)."""
    v = np.random.default_rng(seed).standard_normal((n_dirs, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---------------------------------------------------------------- the planted test (plumbing step 1)

PLANTED = dict(n_dirs=64, d=32, p=0.04, batch=1024, steps=4000, lr=1e-3, lam=0.04, seed=29, data_seed=5)


def run_planted(steps: int | None = None, out: Path | None = None) -> dict:
    """64 known sparse directions in 32 dimensions, a 64-feature autoencoder, and the same autoencoder on Gaussian noise.

    Each sample switches each direction on with probability 0.04 at a strength between 0.5 and 1.5, so about 2.6 are on at
    once. A direction counts as recovered when some decoder column has cosine above 0.9 with it. The L1 weight (0.04) was
    chosen on this planted data only, before any real activation was used.
    """
    from studies.sae29 import recovery
    import tempfile
    P = {**PLANTED, **({"steps": steps} if steps else {})}
    dirs = planted_directions(P["n_dirs"], P["d"], P["seed"])
    res = {"settings": P}
    for label, d in (("planted", dirs), ("noise", None)):
        src = PlantedSource(d, P["d"], P["p"], P["batch"], seed=P["data_seed"])
        S = Settings(d=P["d"], batch=P["batch"], lr=P["lr"], mark_every=P["steps"], ckpt_every=10**9, device="cpu")
        sp = Spec("p", P["n_dirs"], 0, P["lam"], P["steps"], P["steps"])
        with tempfile.TemporaryDirectory() as tmp:
            st = train_group([sp], {"real": src}, S, Path(tmp), log=lambda m: None)["p"]
        W = st.ae.W_dec.detach().T.numpy()
        r = recovery(dirs, W)
        p_n = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        res[label] = {"share": r["share"], "n_recovered": r["n_recovered"], "n_planted": r["n_planted"],
                      "var": st.curve[-1]["var"], "l0": st.curve[-1]["l0"], "best_cosine": r["best_cosine"].round(4).tolist(),
                      "cos": np.abs(p_n @ W.T / np.linalg.norm(W, axis=1)).round(3).tolist()}
    rng = np.random.default_rng(P["seed"] + 1)  # chance: random directions in 32 dimensions, 64 against 64
    v = rng.standard_normal((P["n_dirs"], P["d"]))
    res["chance_share"] = recovery(dirs, v)["share"]
    return res
