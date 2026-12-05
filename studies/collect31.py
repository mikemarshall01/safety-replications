"""Collector for notebook 31 (Reading each layer's guess): the logit lens at one checkpoint of pythia-160m.

Readings: l = 0 is the embedding output (input to block 1) and l = 1..L is the output of block l, each passed through the
final layer norm and the unembedding. At l = L the reading equals the model's own output (checked in the tests). The tuned lens
needs training and is not part of the pass: 31 fetches the three TUNED_STEPS checkpoints itself.
Per checkpoint, in data/pythia/31/160m/step<N>/:
  per_passage.npz  loss (500, L+1), kl_to_final (500, L+1), top1_acc (500, L+1): per-passage means over the 127 predictions
  depth.npy        uint8 (500, 127): prediction depth per token (first layer whose top guess equals the final one and stays)
  bias.json        per reading: KL(mean final distribution || mean lens distribution)
  bias.npz         mean_p (L+1, vocab) float32: the mean predicted distribution of each reading, for any other bias definition
  examples.npz     the six example sentences: token ids, and the top guess id and its probability at every reading and position
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from common.pythia import Collector
from studies.collect28 import BOS

ROOT = Path(__file__).resolve().parents[1]
P31_LEN, N_PASSAGES = 128, 500
LENS_STEPS = (0, 256, 1000, 2000, 5000, 20000, 60000, 143000)   # the 8 checkpoints of 160m
TUNED_STEPS = (0, 1000, 20000, 143000)                         # where 31 trains tuned lenses (it downloads them itself); 0 is the step0 control
EXAMPLES = (
    "The capital of France is Paris, and the capital of Italy is Rome.",
    "When Mary and John went to the shop, John gave a drink to Mary.",
    "The cat sat on the mat because it was warm.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "She opened the door, walked into the room and turned on the light.",
    "The quick brown fox jumps over the lazy dog.",
)


def wants(size: str, step: int) -> bool:
    return size == "160m" and step in LENS_STEPS


@torch.no_grad()
def lens_readings(model, ids: torch.Tensor):
    """Generator of (B, T, V) float32 logits on the CPU: the readings l = 0..L in order, then the model's own output."""
    layers = model.gpt_neox.layers
    store: dict[int, torch.Tensor] = {}
    hs = [model.gpt_neox.embed_in.register_forward_hook(lambda m, a, o: store.__setitem__(0, o))]
    for i, layer in enumerate(layers):
        hs.append(layer.register_forward_hook(
            lambda m, a, o, i=i: store.__setitem__(i + 1, o[0] if isinstance(o, tuple) else o)))
    try:
        final = model(ids.to(model.device)).logits.float().cpu()
    finally:
        for h in hs:
            h.remove()
    for l in range(len(layers) + 1):
        yield model.lm_head(model.gpt_neox.final_layer_norm(store[l])).float().cpu()
    yield final


def example_ids(tok) -> list[list[int]]:
    return [[BOS] + tok(s)["input_ids"] for s in EXAMPLES]


def passage_ids(tok, passages: list[str], n: int = N_PASSAGES, length: int = P31_LEN) -> np.ndarray:
    rows = []
    for p in passages[:n]:
        t = tok(p)["input_ids"][: length - 1]
        assert len(t) == length - 1, "passage too short"
        rows.append([BOS] + t)
    return np.array(rows)


def lens_stats(model, ids: np.ndarray, batch: int = 10) -> dict[str, np.ndarray]:
    """Per-passage loss, KL to the final output and top-1 accuracy at every reading, prediction depth, and bias."""
    n, T = ids.shape
    L = len(model.gpt_neox.layers)
    loss = np.zeros((n, L + 1)); kl = np.zeros((n, L + 1)); acc = np.zeros((n, L + 1))
    depth = np.zeros((n, T - 1), dtype=np.uint8)
    mean_p = np.zeros((L + 1, model.config.vocab_size))
    tgt_all = torch.as_tensor(ids[:, 1:])
    for i in range(0, n, batch):
        b = torch.as_tensor(ids[i:i + batch])
        readings = list(lens_readings(model, b))
        final = readings[-1]
        lp_f = torch.log_softmax(final[:, :-1], -1)
        p_f = lp_f.exp()
        top_f = lp_f.argmax(-1)
        tgt = tgt_all[i:i + batch]
        same = []
        for l in range(L + 1):
            lp = torch.log_softmax(readings[l][:, :-1], -1)
            loss[i:i + len(b), l] = -lp.gather(-1, tgt[..., None])[..., 0].mean(1).numpy()
            kl[i:i + len(b), l] = (p_f * (lp_f - lp)).sum(-1).mean(1).numpy()
            top = lp.argmax(-1)
            acc[i:i + len(b), l] = (top == tgt).float().mean(1).numpy()
            same.append(top == top_f)
            mean_p[l] += lp.exp().sum((0, 1)).double().numpy()
        same = torch.stack(same)                          # (L+1, B, T-1)
        stay = torch.flip(torch.cummin(torch.flip(same, [0]).int(), 0).values, [0]).bool()  # equal from l onwards
        depth[i:i + len(b)] = (~stay).sum(0).numpy().astype(np.uint8)  # number of readings before it settles = first settled layer
    mean_p /= n * (T - 1)
    ref = mean_p[-1]
    bias = [float((ref * (np.log(ref + 1e-30) - np.log(mean_p[l] + 1e-30))).sum()) for l in range(L + 1)]
    return {"loss": loss, "kl_to_final": kl, "top1_acc": acc, "depth": depth, "bias": np.array(bias), "mean_p": mean_p}


def collect(model, tok, size: str, step: int, out: Path, passages: list[str] | None = None, n: int = N_PASSAGES) -> None:
    from studies.passages_pythia import P31, load_passages

    ids = passage_ids(tok, passages if passages is not None else load_passages(P31), n)
    st = lens_stats(model, ids)
    np.savez_compressed(out / "per_passage.npz", loss=st["loss"], kl_to_final=st["kl_to_final"], top1_acc=st["top1_acc"])
    np.save(out / "depth.npy", st["depth"])
    (out / "bias.json").write_text(json.dumps({"kl_mean_final_to_mean_lens": st["bias"].tolist()}) + "\n")
    # the mean distribution per reading, so any definition of bias can be computed later (the paper's is a Check)
    np.savez_compressed(out / "bias.npz", mean_p=st["mean_p"].astype(np.float32))
    L = len(model.gpt_neox.layers)
    ex_tok, ex_top, ex_p = [], [], []
    for e in example_ids(tok):
        r = list(lens_readings(model, torch.as_tensor([e])))[:L + 1]
        pr = [torch.softmax(x[0], -1) for x in r]
        ex_tok.append(np.array(e))
        ex_top.append(np.stack([p.argmax(-1).numpy() for p in pr]))
        ex_p.append(np.stack([p.max(-1).values.numpy() for p in pr]))
    np.savez_compressed(out / "examples.npz", **{f"tokens_{i}": t for i, t in enumerate(ex_tok)},
                        **{f"top1_{i}": t for i, t in enumerate(ex_top)}, **{f"p_{i}": t for i, t in enumerate(ex_p)})


def collector() -> Collector:
    return Collector("31", wants, collect)
