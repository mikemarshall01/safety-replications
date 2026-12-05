"""Collector for notebook 28 (Watching a skill switch on): per-head scores, ablations and losses at one checkpoint.

Everything here is fixed before the shared pass runs (prereg/2026-12-04-replication-28.md). Works on Pythia (GPT-NeoX)
and GPT-2 small (for the known-answer check). Output per checkpoint, in data/pythia/28/<size>/step<N>/:
  heads.csv      one row per head: layer, head, prefix_match, prev_tok_text, prev_tok_rand, copy_score, ablate_dloss
  seq_scores.npz per-sequence arrays for bootstrap (losses, per-head prefix-matching scores, ablation losses)
  summary.json   scalars (losses, in-context learning score, which heads were ablated, group-ablation results)
  offset_profile.npy, attn_example.npz (the second is saved only at ATTN_SAVE_STEPS)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.pythia import Collector

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data" / "pythia" / "28" / "inputs"
BOS = 0                      # <|endoftext|>
N_SEQ, HALF = 200, 50        # 200 sequences of 50 random tokens, repeated once: [BOS] R R, length 101
N_ABL = 64                   # sequences used for the one-head-at-a-time ablations (cost, see the prereg)
N_TEXT, TEXT_LEN = 200, 512  # ordinary text passages
TOKEN_LO, TOKEN_HI = 2, 50254  # random-token range: ordinary tokens, leaving out special ids 0 and 1 and the whitespace-run ids 50254 to 50276
VOCAB_REAL = 50277            # the tokenizer has ids 0 to 50276; the matrix has 50304 rows
SEQ_SEED, ABL_SEED, COPY_SEED = 2801, 2802, 2803
GROUP_K = 3                  # heads ablated as a group in part (f)
GROUP_FROM = 512             # part (f) runs from this checkpoint on
ATTN_SAVE_STEPS = (0,) + tuple(range(1000, 10001, 1000)) + (143000,)   # every grid step from 1,000 to 10,000 (7,000 and 9,000 are extras)
SIZES_28 = ("70m", "160m")
STEPS_28_EXTRA = (7000, 9000)
ICL_LATE, ICL_EARLY = (480, 512), (40, 60)  # smoothed windows for the in-context learning score


def wants(size: str, step: int) -> bool:
    from common.pythia import GRID
    return size in SIZES_28 and (step in GRID or step in STEPS_28_EXTRA)


# ---------- frozen inputs ----------

def make_sequences(seed: int = SEQ_SEED) -> dict[str, np.ndarray]:
    """rep: 200 x 50 random tokens (repeated once). ctrl: same first half, a fresh random second half (no repeat)."""
    rng = np.random.default_rng(seed)
    return {"rep": rng.integers(TOKEN_LO, TOKEN_HI, (N_SEQ, HALF)), "ctrl2": rng.integers(TOKEN_LO, TOKEN_HI, (N_SEQ, HALF))}


def load_sequences() -> dict[str, np.ndarray]:
    z = np.load(INPUTS / "sequences.npz")
    return {k: z[k] for k in z.files}


def rep_ids(seqs: dict[str, np.ndarray], bos: int = BOS) -> tuple[np.ndarray, np.ndarray]:
    """Token matrices [BOS] R R and [BOS] R R2, each 200 x 101."""
    b = np.full((len(seqs["rep"]), 1), bos)
    return (np.concatenate([b, seqs["rep"], seqs["rep"]], 1), np.concatenate([b, seqs["rep"], seqs["ctrl2"]], 1))


def text_ids(tok, passages: list[str], n: int = N_TEXT, length: int = TEXT_LEN, bos: int = BOS) -> np.ndarray:
    """[BOS] plus the first length-1 tokens of each passage."""
    rows = []
    for p in passages[:n]:
        t = tok(p)["input_ids"][: length - 1]
        assert len(t) == length - 1, "passage too short"
        rows.append([bos] + t)
    return np.array(rows)


# ---------- model access (GPT-NeoX and GPT-2) ----------

def attn_parts(model):
    """(attention modules, the linear layer that takes the concatenated head outputs) per layer."""
    if hasattr(model, "gpt_neox"):
        ls = model.gpt_neox.layers
        return [l.attention for l in ls], [l.attention.dense for l in ls]
    ls = model.transformer.h
    return [l.attn for l in ls], [l.attn.c_proj for l in ls]


def head_dims(model) -> tuple[int, int, int]:
    c = model.config
    n_layers = getattr(c, "num_hidden_layers", None) or c.n_layer
    n_heads = getattr(c, "num_attention_heads", None) or c.n_head
    d = getattr(c, "hidden_size", None) or c.n_embd
    return n_layers, n_heads, d // n_heads


@torch.no_grad()
def run(model, ids: np.ndarray | torch.Tensor, on_attn=None, ablate: dict | None = None, z_sum: dict | None = None,
        batch: int = 16, extra_hooks=None, want: str = "logits") -> torch.Tensor:
    """Forward pass in batches. want="logits" returns logits (N, T, V) on the CPU (small inputs only: 200 passages of 512 tokens
    would be 20 GB); want="loss" returns per-token losses (N, T-1) and never holds the logits.

    on_attn(layer, weights, batch_index) is called with each layer's attention weights (B, H, T, T).
    ablate {layer: {head: mean_vector}} replaces that head's output (before the output projection) by the vector.
    z_sum, if given, accumulates per-layer sums of head outputs and a position count, to build mean vectors.
    extra_hooks(attn_modules) may register more hooks (a planted test) and returns their handles.
    """
    ids = torch.as_tensor(ids, dtype=torch.long)
    n_layers, n_heads, dh = head_dims(model)
    attns, denses = attn_parts(model)
    state = {"b": 0}
    handles = list(extra_hooks(attns)) if extra_hooks else []
    for l in range(n_layers):
        if on_attn is not None:
            handles.append(attns[l].register_forward_hook(
                lambda m, a, out, l=l: on_attn(l, out[1], state["b"])))

        def pre(m, args, l=l):
            z = args[0]
            zh = z.reshape(*z.shape[:-1], n_heads, dh)
            if z_sum is not None:
                z_sum["sum"][l] += zh.double().sum((0, 1)).cpu()
                z_sum["n"][l] += zh.shape[0] * zh.shape[1]
            if ablate and l in ablate:
                zh = zh.clone()
                for h, mean in ablate[l].items():
                    zh[:, :, h, :] = mean.to(zh.dtype).to(zh.device)
                return (zh.reshape(z.shape),) + tuple(args[1:])
            return None

        handles.append(denses[l].register_forward_pre_hook(pre))
    out = []
    try:
        for i in range(0, len(ids), batch):
            state["b"] = i // batch
            b = ids[i:i + batch].to(model.device)
            logits = model(b).logits.float()
            out.append(token_losses(logits, b).cpu() if want == "loss" else logits.cpu())
    finally:
        for h in handles:
            h.remove()
    return torch.cat(out)


def token_losses(logits: torch.Tensor, ids) -> torch.Tensor:
    """(N, T-1): loss for predicting token t+1 from position t."""
    ids = torch.as_tensor(ids, dtype=torch.long)
    lp = torch.log_softmax(logits[:, :-1], -1)
    return -lp.gather(-1, ids[:, 1:, None])[..., 0]


# ---------- scores ----------

def prefix_match_score(attn: torch.Tensor, half: int = HALF) -> torch.Tensor:
    """Prefix matching on [BOS] R R: from each position in the repeat, attention to the token after the earlier copy of
    the current token. Destination d (51..100) looks at source d - (half - 1). Returns (B, H), the mean over those d."""
    diag = torch.diagonal(attn, offset=-(half - 1), dim1=2, dim2=3)  # entries attn[d, d - (half - 1)], index = source
    return diag[..., 2:half + 2].mean(-1)


def prev_token_score(attn: torch.Tensor, lo: int = 0, hi: int | None = None) -> torch.Tensor:
    """Attention from each position to the one before it, averaged over sources lo..hi. Returns (B, H)."""
    diag = torch.diagonal(attn, offset=-1, dim1=2, dim2=3)
    return diag[..., lo:hi].mean(-1)


def copy_scores(model, sample: int | None = None, seed: int = COPY_SEED) -> np.ndarray:
    """Copying score per head, from the OV circuit through the embedding and unembedding with layer norms ignored: the sum of the
    eigenvalues' real parts over the sum of their absolute values (Olsson et al.; their exact definition is still a Check).
    sample=None uses the whole real vocabulary exactly: M = U Oh Vh E^T has the same non-zero eigenvalues as Vh (E^T U) Oh, a
    (dh, dh) matrix, so E^T U (d, d) is computed once. sample=n restricts both to n random tokens (the earlier version, kept for
    continuity as copy_score_sample). GPT-NeoX only (separate embedding and unembedding). Returns (n_layers, n_heads)."""
    n_layers, n_heads, dh = head_dims(model)
    d = n_heads * dh
    n_vocab = min(VOCAB_REAL, model.config.vocab_size)
    if sample is None:
        tokens = np.arange(n_vocab)
    else:
        tokens = np.random.default_rng(seed).choice(np.arange(TOKEN_LO, min(TOKEN_HI, model.config.vocab_size)), sample, replace=False)
    E = model.gpt_neox.embed_in.weight[tokens].detach().double().cpu().numpy()   # (n, d)
    U = model.lm_head.weight[tokens].detach().double().cpu().numpy()             # (n, d)
    EU = E.T @ U                                                                 # (d, d)
    out = np.zeros((n_layers, n_heads))
    for l, layer in enumerate(model.gpt_neox.layers):
        qkv = layer.attention.query_key_value.weight.detach().double().cpu().numpy().reshape(n_heads, 3 * dh, d)
        dense = layer.attention.dense.weight.detach().double().cpu().numpy()      # (d, d), output = z @ dense.T
        for h in range(n_heads):
            Vh = qkv[h, 2 * dh:]                  # (dh, d): v = Vh @ x
            Oh = dense[:, h * dh:(h + 1) * dh]    # (d, dh)
            ev = np.linalg.eigvals(Vh @ EU @ Oh)
            out[l, h] = ev.real.sum() / np.abs(ev).sum()
    return out


def select_groups(prev: np.ndarray, size: str, step: int, k: int = GROUP_K) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Part (f) rule, fixed before the pass. prev is (layers, heads) previous-token scores on ordinary text at this
    checkpoint. Group A: the k heads with the highest score (ties go to the lower layer, then the lower head).
    Group B: for each head in A in that order, one random head from the same layer that is not in A and not yet drawn,
    from an RNG seeded by (ABL_SEED, step, layers, heads). Returns (A, B) as lists of (layer, head)."""
    n_layers, n_heads = prev.shape
    flat = [(-prev[l, h], l, h) for l in range(n_layers) for h in range(n_heads)]
    a = [(l, h) for _, l, h in sorted(flat)[:k]]
    rng = np.random.default_rng([ABL_SEED, step, n_layers, n_heads])
    b: list[tuple[int, int]] = []
    for l, _ in a:
        free = [h for h in range(n_heads) if (l, h) not in a and (l, h) not in b]
        b.append((l, int(rng.choice(free))))
    return a, b


def ablation_map(heads: list[tuple[int, int]], means: dict[int, torch.Tensor]) -> dict:
    out: dict = {}
    for l, h in heads:
        out.setdefault(l, {})[h] = means[l][h]
    return out


# ---------- the collector ----------

def collect(model, tok, size: str, step: int, out: Path, passages: list[str] | None = None, n_seq: int = N_SEQ,
            n_text: int = N_TEXT, n_abl: int = N_ABL, text_len: int = TEXT_LEN, bos: int = BOS) -> dict:
    """Run every measure at one checkpoint and write the tables. Sizes are arguments so tests can run small."""
    from studies.passages_pythia import P28, load_passages

    n_layers, n_heads, dh = head_dims(model)
    nh = n_layers * n_heads
    seqs = load_sequences()
    rep, ctrl = rep_ids(seqs, bos)
    rep, ctrl = rep[:n_seq], ctrl[:n_seq]
    text = text_ids(tok, passages if passages is not None else load_passages(P28), n_text, text_len, bos)
    # head index in every flat array = layer * n_heads + head

    # 1. ordinary text: losses, previous-token scores, mean head outputs
    z_sum = {"sum": [torch.zeros(n_heads, dh, dtype=torch.float64) for _ in range(n_layers)], "n": [0] * n_layers}
    prev_text = np.zeros((nh,)); text_batches = {}

    def on_text(l, w, b):
        text_batches.setdefault(b, {})[l] = prev_token_score(w.float()).mean(0).cpu().numpy() * w.shape[0]
        text_batches[b]["n"] = w.shape[0]

    tl = run(model, text, on_attn=on_text, z_sum=z_sum, batch=8, want="loss").numpy()
    n_text_total = sum(v["n"] for v in text_batches.values())
    for l in range(n_layers):
        prev_text[l * n_heads:(l + 1) * n_heads] = sum(v[l] for v in text_batches.values()) / n_text_total
    # tl is (n_text, T-1); column k-1 predicts token k
    curve = tl.mean(0)
    k = lambda i: tl[:, i - 1]
    icl = {"pos50": k(50), "pos500": k(min(500, text.shape[1] - 1)),
           "early": tl[:, ICL_EARLY[0] - 1:ICL_EARLY[1] - 1].mean(1),
           "late": tl[:, min(ICL_LATE[0], text.shape[1] - 2) - 1:min(ICL_LATE[1], text.shape[1]) - 1].mean(1)}
    means = {l: (z_sum["sum"][l] / z_sum["n"][l]).float() for l in range(n_layers)}

    # 2. repeated sequences: losses, prefix matching, previous-token on random tokens, offset profile
    pm = [None] * n_layers; pr = [None] * n_layers; prof = [None] * n_layers; ex = [None] * n_layers

    def on_rep(l, w, b):
        w = w.float()
        pm[l] = (pm[l] if pm[l] is not None else []) + [prefix_match_score(w).cpu()]
        pr[l] = (pr[l] if pr[l] is not None else []) + [prev_token_score(w, 1, HALF).cpu()]
        # attention by distance back (0..100) from the destinations in the repeat (positions 51..100)
        rows = w[:, :, HALF + 1:, :]
        dist = torch.zeros(w.shape[1], w.shape[-1])
        for dd in range(w.shape[-1]):
            dist[:, dd] = torch.diagonal(w, offset=-dd, dim1=2, dim2=3)[..., max(0, HALF + 1 - dd):].mean((0, -1))
        prof[l] = (prof[l] if prof[l] is not None else 0) + dist * w.shape[0]
        if b == 0 and step in ATTN_SAVE_STEPS:
            ex[l] = rows[0].half().cpu()

    def pack(parts):  # list over layers of lists over batches of (B, H) -> (N, layers * heads)
        return np.concatenate([torch.cat(parts[l]).numpy() for l in range(n_layers)], 1)

    L = run(model, rep, on_attn=on_rep, batch=16, want="loss").numpy()
    loss_first, loss_rep = L[:, 1:HALF].mean(1), L[:, HALF + 1:].mean(1)
    prefix_seq, prev_rand = pack(pm), pack(pr)
    profile = np.concatenate([(prof[l] / len(rep)).numpy() for l in range(n_layers)])
    Lc = run(model, ctrl, want="loss").numpy()
    ctrl_first, ctrl_second = Lc[:, 1:HALF].mean(1), Lc[:, HALF + 1:].mean(1)

    # 3. one head at a time, mean-ablated (a fixed subset of the sequences)
    ab_ids = rep[:n_abl]
    base_sub = loss_rep[:n_abl]
    abl = np.full((len(ab_ids), nh), np.nan)
    for l in range(n_layers):
        for h in range(n_heads):
            La = run(model, ab_ids, ablate={l: {h: means[l][h]}}, want="loss").numpy()
            abl[:, l * n_heads + h] = La[:, HALF + 1:].mean(1)

    # 4. part (f): group ablation from step 512 on
    summary: dict = {"size": size, "step": step, "layers": n_layers, "heads": n_heads, "n_seq": len(rep),
                     "n_text": len(text), "n_abl": len(ab_ids)}
    group = {}
    if step >= GROUP_FROM:
        a, b = select_groups(prev_text.reshape(n_layers, n_heads), size, step)
        summary["group_prev"], summary["group_random"] = a, b
        for name, heads in (("prev", a), ("random", b)):
            pm2 = [None] * n_layers

            def on_g(l, w, bi, pm2=pm2):
                pm2[l] = (pm2[l] if pm2[l] is not None else []) + [prefix_match_score(w.float()).cpu()]

            lg = run(model, rep, on_attn=on_g, ablate=ablation_map(heads, means), batch=16, want="loss").numpy()
            group[name] = {"loss_rep": lg[:, HALF + 1:].mean(1), "prefix_seq": pack(pm2)}
    is_neox = hasattr(model, "gpt_neox")
    copy = copy_scores(model).reshape(-1) if is_neox else np.full(nh, np.nan)
    copy_sample = copy_scores(model, sample=1000).reshape(-1) if is_neox else np.full(nh, np.nan)

    layer_idx = np.repeat(np.arange(n_layers), n_heads); head_idx = np.tile(np.arange(n_heads), n_layers)
    pd.DataFrame({"layer": layer_idx, "head": head_idx, "prefix_match": prefix_seq.mean(0), "prev_tok_text": prev_text,
                  "prev_tok_rand": prev_rand.mean(0), "copy_score": copy, "copy_score_sample": copy_sample,
                  "ablate_dloss": np.nanmean(abl, 0) - base_sub.mean()}).to_csv(out / "heads.csv", index=False)
    arrays = {"loss_first": loss_first, "loss_rep": loss_rep, "loss_ctrl_first": ctrl_first, "loss_ctrl_second": ctrl_second,
              "prefix_seq": prefix_seq.astype(np.float16), "prev_rand_seq": prev_rand.astype(np.float16),
              "loss_abl_single": abl.astype(np.float32), "loss_rep_sub": base_sub, "text_curve": curve,
              **{f"icl_{k_}": v for k_, v in icl.items()}}
    for name, g in group.items():
        arrays[f"loss_rep_{name}_abl"] = g["loss_rep"]
        arrays[f"prefix_seq_{name}_abl"] = g["prefix_seq"].astype(np.float16)
    np.savez_compressed(out / "seq_scores.npz", **arrays)
    np.save(out / "offset_profile.npy", profile.astype(np.float32))
    if step in ATTN_SAVE_STEPS and all(e is not None for e in ex):
        np.savez_compressed(out / "attn_example.npz", attn=torch.stack(ex).numpy(), tokens=rep[0], dest_start=HALF + 1)
    summary.update({"loss_first": float(loss_first.mean()), "loss_rep": float(loss_rep.mean()),
                    "loss_ctrl_second": float(ctrl_second.mean()), "text_loss": float(tl.mean()),
                    "icl_olsson": float(icl["pos500"].mean() - icl["pos50"].mean()),
                    "icl_window": float(icl["late"].mean() - icl["early"].mean())})
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: o.tolist()) + "\n")
    return summary


def collector() -> Collector:
    return Collector("28", wants, collect)
