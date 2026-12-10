"""Affine ("tuned") lens for notebook 31, written from the paper's description (Belrose et al. 2023), with no extra package.

A reading l = 0..L is the residual stream after the embedding (l = 0) or after block l, read through the final layer norm and the
unembedding. The logit lens reads it as it is. The affine lens first maps it: h -> h + W_l h + b_l, with W_l and b_l starting at
zero (the identity), one pair per reading below the last. The model is frozen. Training minimises KL(final || lens), summed over
the readings, with SGD (Nesterov momentum), a linearly falling learning rate, weight decay and gradient clipping, as the paper's code does.

Everything here works on a `batch_fn(ids) -> (hidden, final_logits)` so that the same code runs on a real model and on the toy
model of the tests, whose layers are known rotations of the final one.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

# The training recipe, fixed in the prediction file (prereg 2026-12-04-replication-31.md, entry 1).
RECIPE = dict(steps=128, tokens_per_step=16384, seq_len=256, lr=1.0, momentum=0.9, nesterov=True, weight_decay=1e-3, clip=1.0,
              micro_seqs=8)
LIBRARY_REPO, LIBRARY_REVISION = "AlignmentResearch/tuned-lens", "1ac7285852a22309f571c2555efc37375d0c4cda"
LIBRARY_GPT2 = "lens/gpt2/params.pt"
LIBRARY_GPT2_SHA256 = "1e0494dcf4a56a77"           # first 16 hex digits, as in the pass's done markers


class AffineLens(nn.Module):
    """One affine map per reading below the last. forward(h, i) = h + W_i h + b_i, which is the identity at the start."""

    def __init__(self, d: int, n_maps: int):
        super().__init__()
        self.maps = nn.ModuleList(nn.Linear(d, d) for _ in range(n_maps))
        for m in self.maps:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, h: torch.Tensor, i: int) -> torch.Tensor:
        return h + self.maps[i](h)


@dataclass
class Parts:
    """What a lens needs from a model: the blocks (for hooks), the final layer norm and the unembedding."""
    blocks: list
    norm: Callable
    unembed: Callable


def parts(model) -> Parts:
    if hasattr(model, "gpt_neox"):
        body = model.gpt_neox
        return Parts(list(body.layers), body.final_layer_norm, model.get_output_embeddings())
    if hasattr(model, "transformer"):
        body = model.transformer
        return Parts(list(body.h), body.ln_f, model.get_output_embeddings())
    raise ValueError("lens31 knows GPT-2 and GPT-NeoX models only")


def model_batch_fn(model) -> Callable:
    """batch_fn for a real model: hidden = the L readings below the last (l = 0..L-1), final_logits = the model's output."""
    blocks = parts(model).blocks
    L = len(blocks)

    @torch.no_grad()
    def fn(ids: torch.Tensor):
        store: dict[int, torch.Tensor] = {}
        hooks = [b.register_forward_hook(lambda m, a, o, i=i: store.__setitem__(i + 1, o[0] if isinstance(o, tuple) else o))
                 for i, b in enumerate(blocks)]
        try:
            out = model(ids.to(model.device), output_hidden_states=True)
        finally:
            for h in hooks:
                h.remove()
        hidden = [out.hidden_states[0]] + [store[i + 1] for i in range(L - 1)]       # l = 0 .. L-1
        return hidden, out.logits.float(), store[L]                                  # and the last block's output (l = L)
    return fn


def read(pp: Parts, h: torch.Tensor, lens: AffineLens | None = None, i: int | None = None) -> torch.Tensor:
    """Logits of one reading. lens=None is the logit lens."""
    if lens is not None:
        h = lens(h, i)
    return pp.unembed(pp.norm(h))


# ---------------------------------------------------------------- training

def kl_final_to_lens(lp_final: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """KL(final || lens) at every position, from the final log-probabilities and the lens logits."""
    lp = torch.log_softmax(logits.float(), -1)
    return (lp_final.exp() * (lp_final - lp)).sum(-1)


def train_lens(batch_fn: Callable, pp: Parts, d: int, n_maps: int, seqs: np.ndarray, *, seed: int, device, steps: int = RECIPE["steps"],
               lr: float = RECIPE["lr"], momentum: float = RECIPE["momentum"], weight_decay: float = RECIPE["weight_decay"],
               clip: float = RECIPE["clip"], micro_seqs: int = RECIPE["micro_seqs"], shuffle_targets: bool = False, log=None):
    """Train one affine lens. seqs (N, T) integer rows; each step uses N // steps of them in an order set by the seed.

    shuffle_targets=True is the control: each position's target is the final distribution of another position of the same
    micro-batch (a fixed permutation drawn from the seed). Returns the lens (on `device`) and the loss, shape (steps, n_maps).
    """
    N = len(seqs)
    per_step = N // steps
    assert per_step >= 1, "fewer training sequences than steps"
    order = np.random.default_rng(seed).permutation(N)
    gen = torch.Generator().manual_seed(seed)
    lens = AffineLens(d, n_maps).to(device)
    opt = torch.optim.SGD(lens.parameters(), lr=lr, momentum=momentum, nesterov=True, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: max(0.0, 1.0 - t / steps))
    losses = np.zeros((steps, n_maps))
    for s in range(steps):
        rows = order[s * per_step:(s + 1) * per_step]
        micro = [rows[i:i + micro_seqs] for i in range(0, len(rows), micro_seqs)]
        opt.zero_grad(set_to_none=True)
        for r in micro:
            ids = torch.as_tensor(seqs[r])
            hidden, final, _ = batch_fn(ids)
            lp_f = torch.log_softmax(final.float(), -1)
            if shuffle_targets:
                flat = lp_f.reshape(-1, lp_f.shape[-1])
                lp_f = flat[torch.randperm(len(flat), generator=gen).to(flat.device)].reshape(lp_f.shape)
            for i in range(n_maps):
                loss = kl_final_to_lens(lp_f, read(pp, hidden[i], lens, i)).mean()
                (loss / len(micro)).backward()
                losses[s, i] += loss.item() / len(micro)
        torch.nn.utils.clip_grad_norm_(lens.parameters(), clip)
        opt.step()
        sched.step()
        if log and (s % 16 == 0 or s == steps - 1):
            log(f"    step {s + 1}/{steps}: mean KL over maps {losses[s].mean():.4f}")
    if not np.isfinite(losses).all():
        raise FloatingPointError("the training loss became non-finite; lower the learning rate (see the prediction file) and record a deviation")
    return lens.eval(), losses


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate(batch_fn: Callable, pp: Parts, ids: np.ndarray, lens: AffineLens | None = None, batch: int = 10) -> dict[str, np.ndarray]:
    """Per-passage loss, KL to the final output and top-1 accuracy at every reading l = 0..L, prediction depth, and bias.

    The same measures as studies.collect31.lens_stats. The reading l = L is the model's own output for every lens.
    The bias of a reading is KL(mean final distribution || mean lens distribution), the paper's definition.
    """
    n, T = ids.shape
    first = True
    for i0 in range(0, n, batch):
        b = torch.as_tensor(ids[i0:i0 + batch])
        hidden, final, last = batch_fn(b)
        L = len(hidden)
        if first:
            loss = np.zeros((n, L + 1)); kl = np.zeros((n, L + 1)); acc = np.zeros((n, L + 1))
            depth = np.zeros((n, T - 1), dtype=np.uint8)
            mean_p = torch.zeros(L + 1, final.shape[-1], dtype=torch.float64, device=final.device)
            first = False
        lp_f = torch.log_softmax(final[:, :-1], -1)
        top_f = lp_f.argmax(-1)
        tgt = torch.as_tensor(ids[i0:i0 + len(b), 1:]).to(final.device)
        same = []
        for l in range(L + 1):
            lg = final if l == L else read(pp, hidden[l], lens, l)
            lp = torch.log_softmax(lg[:, :-1].float(), -1)
            sl = slice(i0, i0 + len(b))
            loss[sl, l] = (-lp.gather(-1, tgt[..., None])[..., 0].mean(1)).cpu().numpy()
            kl[sl, l] = (lp_f.exp() * (lp_f - lp)).sum(-1).mean(1).cpu().numpy()
            top = lp.argmax(-1)
            acc[sl, l] = (top == tgt).float().mean(1).cpu().numpy()
            same.append(top == top_f)
            mean_p[l] += lp.exp().sum((0, 1)).double()
        same = torch.stack(same)
        stay = torch.flip(torch.cummin(torch.flip(same, [0]).int(), 0).values, [0]).bool()
        depth[i0:i0 + len(b)] = (~stay).sum(0).cpu().numpy().astype(np.uint8)
    mean_p = (mean_p / (n * (T - 1))).cpu().numpy()
    ref = mean_p[-1]
    bias = np.array([float((ref * (np.log(ref + 1e-30) - np.log(mean_p[l] + 1e-30))).sum()) for l in range(len(mean_p))])
    return {"loss": loss, "kl_to_final": kl, "top1_acc": acc, "depth": depth, "bias": bias}


@torch.no_grad()
def example_grids(batch_fn: Callable, pp: Parts, examples: list[list[int]], decode: Callable[[int], str],
                  lens: AffineLens | None = None) -> list[dict]:
    """For each example: token strings, and the top guess (string) and its probability at every reading l = 0..L and position."""
    out = []
    for e in examples:
        hidden, final, _ = batch_fn(torch.as_tensor([e]))
        L = len(hidden)
        top, prob = [], []
        for l in range(L + 1):
            lg = final if l == L else read(pp, hidden[l], lens, l)
            p = torch.softmax(lg[0].float(), -1)
            v, a = p.max(-1)
            top.append([decode(int(x)) for x in a.cpu()])
            prob.append([round(float(x), 4) for x in v.cpu()])
        out.append({"tokens": [decode(int(t)) for t in e], "top1": top, "p": prob})
    return out


# ---------------------------------------------------------------- the library's published lens

def load_library_lens(path: str | Path, config_path: str | Path, d_model: int, n_maps: int, base_model: str) -> AffineLens:
    """Read the library's `params.pt` into an AffineLens, or raise ValueError if anything differs from what is expected.

    The file is the state dict of a list of linear maps, keys "<i>.weight" and "<i>.bias". The library applies reading i as
    h + W_i h + b_i before the final norm, the same form as AffineLens.forward. Loaded with weights_only=True.
    """
    cfg = json.loads(Path(config_path).read_text())
    if cfg.get("base_model_name_or_path") != base_model or cfg.get("lens_type") != "linear_tuned_lens" or not cfg.get("bias"):
        raise ValueError(f"the library's config does not describe a {base_model} affine lens with bias: {cfg}")
    if cfg.get("d_model") != d_model or cfg.get("num_hidden_layers") != n_maps:
        raise ValueError(f"the library's lens has d_model {cfg.get('d_model')} and {cfg.get('num_hidden_layers')} maps; expected {d_model} and {n_maps}")
    sd = torch.load(path, weights_only=True, map_location="cpu")
    expect = {f"{i}.{k}": ((d_model, d_model) if k == "weight" else (d_model,)) for i in range(n_maps) for k in ("weight", "bias")}
    if set(sd) != set(expect) or any(tuple(sd[k].shape) != s for k, s in expect.items()):
        raise ValueError("the library's file does not hold one weight and one bias of the expected shape per map")
    lens = AffineLens(d_model, n_maps)
    lens.load_state_dict({f"maps.{k}": v.float() for k, v in sd.items()})
    return lens.eval()


def save_library_format(lens: AffineLens, path: str | Path) -> None:
    """Write a lens in the library's file format (used only by the plumbing run, to test the loader on a stand-in file)."""
    torch.save({k.removeprefix("maps."): v.cpu() for k, v in lens.state_dict().items()}, path)


# ---------------------------------------------------------------- the planted cases (also run live in the notebook)

def toy_model(rotated: bool, d: int = 16, vocab: int = 40, n_maps: int = 4, seed: int = 0):
    """A model whose final stream is z = E[token] and whose reading l is R_l z, a fixed random rotation (or z itself if not rotated).

    A lens that undoes the rotation reads it exactly: (I + W) = R^T makes the final layer norm see z again. Returns (batch_fn, parts).
    """
    g = torch.Generator().manual_seed(seed)
    E = torch.randn(vocab, d, generator=g)
    Rs = [torch.linalg.qr(torch.randn(d, d, generator=g))[0] if rotated else torch.eye(d) for _ in range(n_maps)]
    pp = Parts([None] * n_maps, nn.LayerNorm(d), nn.Linear(d, vocab, bias=False))
    pp.unembed.weight.data = torch.randn(vocab, d, generator=g) * 0.4

    @torch.no_grad()
    def fn(ids):
        z = E[ids]
        return [z @ R.T for R in Rs], pp.unembed(pp.norm(z)), z
    return fn, pp


def planted_checks(steps: int = 300) -> dict:
    """Run the planted checks with a fixed CPU reduction order so the saved figure is reproducible."""
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        return _planted_checks(steps)
    finally:
        torch.set_num_threads(threads)


def _planted_checks(steps: int) -> dict:
    """Measure rotation, identity and zero-map controls on the seeded toy data."""
    d, vocab, n_maps = 16, 40, 4
    ids = np.random.default_rng(0).integers(0, vocab, size=(1200, 8))
    kl = lambda fn, pp, lens: float(evaluate(fn, pp, ids, lens)["kl_to_final"][:, :-1].mean())
    fn, pp = toy_model(True)
    lens, _ = train_lens(fn, pp, d, n_maps, ids, seed=0, device="cpu", steps=steps, lr=0.2, micro_seqs=64)
    by_reading = lambda lens_: evaluate(fn, pp, ids, lens_)["kl_to_final"][:, :-1].mean(0).tolist()
    out = {"rotation_logit_kl": kl(fn, pp, None), "rotation_tuned_kl": kl(fn, pp, lens),
           "rotation_logit_by_reading": by_reading(None), "rotation_tuned_by_reading": by_reading(lens)}
    fn, pp = toy_model(False)
    lens, _ = train_lens(fn, pp, d, n_maps, ids, seed=0, device="cpu", steps=60, lr=0.1, micro_seqs=64)
    out["identity_largest_weight"] = max(float(m.weight.detach().abs().max()) for m in lens.maps)
    out["identity_kl"] = kl(fn, pp, lens)
    a, b = evaluate(fn, pp, ids[:40], None), evaluate(fn, pp, ids[:40], AffineLens(d, n_maps))
    out["zero_map_equals_logit_lens"] = all(np.array_equal(a[k], b[k]) for k in a)
    return out
