"""Notebook 06 study code: indirect object identification (IOI) prompts and the patching experiments on GPT-2 small.

Torch and TransformerLens are imported inside the functions that need them, so the notebook's analyse cells can import
the data helpers (templates, role names, effect sizes) without loading a model.

Conventions. Every prompt has the same token length T (checked), so a clean prompt and its corrupted twin line up
position by position. Shapes: L = 12 layers, H = 12 heads, B = prompts, T = tokens (15 with the start token).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

N_LAYERS, N_HEADS = 12, 12
ROLES = ["BOS", "IO", "S1", "S1+1", "S2-1", "S2", "END"]
SEEDS = {"names": 6000, "set0": 6001, "set1": 6002, "set2": 6003, "random_heads": 6010, "random_head_pick": 6011}
N_PROMPTS = 500
N_PATH = 250  # prompts used for path patching (it needs about 4 passes per sender head)
NAME_MOVERS = [(9, 9), (9, 6), (10, 0)]
PATH_RECEIVERS = (9, [9, 6])  # layer, heads: the two layer-9 name movers (10.0 sits one layer later, so it needs its own pass)
ROUTES = ["query", "key", "value", "all"]

# The paper's circuit (Wang et al. 2022, Figure 2). Used only for labels and for the comparison, never to pick heads for a result.
PAPER_CLASSES = {
    "name mover": [(9, 9), (9, 6), (10, 0)],
    "negative name mover": [(10, 7), (11, 10)],
    "backup name mover": [(9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9)],
    "S-inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
    "induction": [(5, 5), (6, 9), (5, 8), (5, 9)],
    "duplicate token": [(0, 1), (3, 0), (0, 10)],
    "previous token": [(2, 2), (4, 11)],
}
PAPER_HEADS = {h: c for c, hs in PAPER_CLASSES.items() for h in hs}

# 15 frames, all 14 tokens long once the three names are filled in (checked in make_prompts). {IO} is the indirect object,
# {S1} and {S2} the subject's first and second mention. Frames 0 to 7 name the IO first (ABBA), frames 8 to 14 the subject first (BABA).
FRAMES = [
    "When {A} and {B} went to the {PLACE}, {S2} gave a {OBJECT} to",
    "Yesterday {A} and {B} went to the {PLACE}. {S2} handed a {OBJECT} to",
    "Later {A} and {B} visited the {PLACE}, and {S2} sent a {OBJECT} to",
    "When {A} and {B} arrived at the {PLACE}, {S2} offered a {OBJECT} to",
    "Today {A} and {B} walked to the {PLACE}. {S2} threw a {OBJECT} to",
    "Since {A} and {B} met at the {PLACE}, {S2} gave a {OBJECT} to",
    "While {A} and {B} sat at the {PLACE}, {S2} brought a {OBJECT} to",
    "Once {A} and {B} reached the {PLACE}, {S2} then lent a {OBJECT} to",
    "Then, {A} and {B} left the {PLACE}. {S2} showed a {OBJECT} to",
    "Before {A} and {B} left the {PLACE}, {S2} gave a big {OBJECT} to",
    "Then {A} and {B} met at the {PLACE}. {S2} gave a {OBJECT} to",
    "While {A} and {B} were at the {PLACE}, {S2} gave a {OBJECT} to",
    "When {A} and {B} got to the {PLACE}, {S2} gave a {OBJECT} to",
    "After {A} and {B} went to the {PLACE}, {S2} gave a {OBJECT} to",
    "Once {A} and {B} were in the {PLACE}, {S2} gave a {OBJECT} to",
]
N_ABBA = 8
PLACES = ["store", "park", "office", "school", "garden", "hospital", "restaurant", "station", "market", "library"]
OBJECTS = ["drink", "book", "ring", "kiss", "bone", "letter", "necklace", "basketball", "snack", "computer"]
NAME_CANDIDATES = (
    "Mary John Anna David Sarah James Emma Michael Laura Peter Julia Robert Helen Thomas Alice Daniel Susan Paul Karen Mark "
    "Linda Steven Donna Brian Carol Kevin Nancy George Ruth Edward Sharon Jason Amy Frank Rachel Scott Diana Eric Nicole "
    "Andrew Megan Henry Kelly Adam Joyce Alan Jessica Ryan Grace Justin Angela Samuel Victoria Patrick Heather Dennis "
    "Janet Walter Christine Philip Martha Bruce Cynthia Roger Kathleen Louis Teresa Craig Gloria Ralph Hannah Russell "
    "Olivia Carl Stephanie Arthur Rebecca Joe Katherine Albert Judy Jack Evelyn Willie Lauren Gerald Danielle Keith "
    "Marie Harold Ashley Jeremy Tiffany Terry Natalie Sean Brenda Austin Amber Lawrence Anne Roy Wayne Beth Bobby "
    "Vincent Pamela Ethan Kyle Leah Dylan Jordan Evan Frances Jesse Bryan Lisa Tony Debra Ellen Marcus Zachary Allison"
).split()


def load_tokenizer():
    """The GPT-2 tokenizer (no model weights)."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("gpt2")


def pick_names(tok, n: int = 100, seed: int = SEEDS["names"]) -> list[str]:
    """n names that are one GPT-2 token with a leading space, in a fixed random order."""
    ok = [w for w in dict.fromkeys(NAME_CANDIDATES) if len(tok(" " + w).input_ids) == 1]
    assert len(ok) >= n, f"only {len(ok)} single-token names"
    rng = np.random.default_rng(seed)
    return [ok[i] for i in rng.permutation(len(ok))[:n]]


def make_prompts(tok, names: list[str], n: int, seed: int) -> dict:
    """n clean prompts and their corrupted twins. Clean: IO and S are two names, S repeats. Corrupted (the paper's ABC set):
    the IO, S1 and S2 slots get three different names that are none of the clean pair."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("clean", "corr", "io", "s", "pos", "template", "text", "text_corr")}
    for _ in range(n):
        t = int(rng.integers(len(FRAMES)))
        io, s = rng.choice(len(names), 2, replace=False)
        others = [i for i in range(len(names)) if i not in (io, s)]
        a, b, c = rng.choice(others, 3, replace=False)
        place, obj = PLACES[rng.integers(len(PLACES))], OBJECTS[rng.integers(len(OBJECTS))]

        def fill(first, second, last):
            order = (first, second) if t < N_ABBA else (second, first)  # ABBA: IO first. BABA: the subject first
            return FRAMES[t].format(A=order[0], B=order[1], S2=last, PLACE=place, OBJECT=obj)

        clean = fill(names[io], names[s], names[s])
        corr = fill(names[a], names[b], names[c])
        cols["clean"].append([tok.eos_token_id] + tok(clean).input_ids)
        cols["corr"].append([tok.eos_token_id] + tok(corr).input_ids)
        io_id, s_id = tok(" " + names[io]).input_ids[0], tok(" " + names[s]).input_ids[0]
        row = cols["clean"][-1]
        s_positions = [i for i, x in enumerate(row) if x == s_id]
        io_pos, s1, s2 = row.index(io_id), s_positions[0], s_positions[-1]
        assert len(s_positions) == 2, (clean, s_positions)  # the subject appears exactly twice
        cols["pos"].append([0, io_pos, s1, s1 + 1, s2 - 1, s2, len(row) - 1])
        cols["io"].append(io_id)
        cols["s"].append(s_id)
        cols["template"].append(t)
        cols["text"].append(clean)
        cols["text_corr"].append(corr)
    out = {k: np.array(v) for k, v in cols.items()}
    assert out["clean"].shape == out["corr"].shape, "clean and corrupted prompts differ in length"
    return out


# ---------------------------------------------------------------------------------------------------------------- model


def load_model(threads: int = 4):
    """GPT-2 small on CPU through TransformerLens (4.x TransformerBridge in compatibility mode, which keeps the 2.x hook names)."""
    import torch
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    from transformer_lens.model_bridge import TransformerBridge
    model = TransformerBridge.boot_transformers("gpt2", device="cpu")
    model.enable_compatibility_mode()
    model.eval()
    return model


def blocks_forward(model, resid, start: int, hooks=()):
    """Run transformer blocks start..11 on a residual stream, with hooks [(hook name, function)], and return the final residual."""
    with model.hooks(fwd_hooks=list(hooks)):
        for layer in range(start, N_LAYERS):
            resid = model.blocks[layer](resid)
            resid = resid[0] if isinstance(resid, tuple) else resid
    return resid


def logit_diff(model, resid, io, s):
    """Logit of the correct name minus logit of the other name, read from the last position (b_U is the output bias)."""
    x = model.ln_final(resid[:, -1:, :])[:, 0]
    wd = (model.W_U[:, io] - model.W_U[:, s]).T
    return (x * wd).sum(-1) + model.b_U[io] - model.b_U[s]


def run_cached(model, tokens, hooks=(), want_pattern: bool = False) -> dict:
    """Forward pass that keeps the residual stream before each layer, every head's output z, and the final residual."""
    import torch
    wanted = {"hook_resid_pre", "hook_z", "hook_resid_post"} | ({"hook_pattern"} if want_pattern else set())
    with model.hooks(fwd_hooks=list(hooks)):
        _, cache = model.run_with_cache(torch.as_tensor(tokens), names_filter=lambda n: n.split(".")[-1] in wanted)
    out = {"resid_pre": torch.stack([cache[f"blocks.{i}.hook_resid_pre"] for i in range(N_LAYERS)]),
           "z": torch.stack([cache[f"blocks.{i}.attn.hook_z"] for i in range(N_LAYERS)]),
           "final": cache[f"blocks.{N_LAYERS - 1}.hook_resid_post"]}
    if want_pattern:
        out["pattern"] = torch.stack([cache[f"blocks.{i}.attn.hook_pattern"] for i in range(N_LAYERS)])
    return out


def plant_hook(model, layer: int, head: int, clean: dict, io, s, push: float = 10.0):
    """Plumbing-test plant: a hook that makes one head push the final position towards the correct name, worth about +push logits.

    The push is a fixed vector in the head's output space, aimed along (correct name minus other name) in the unembedding.
    """
    import torch
    wd = (model.W_U[:, io] - model.W_U[:, s]).T  # B x 768
    pinv = torch.linalg.pinv(model.W_O[layer, head])  # 768 x 64
    z_dir = (wd / wd.norm(dim=-1, keepdim=True)) @ pinv  # B x 64: z @ W_O points along wd
    contrib = z_dir @ model.W_O[layer, head]
    contrib = contrib - contrib.mean(-1, keepdim=True)
    final = clean["final"][:, -1]
    sigma = (final.var(-1, unbiased=False) + 1e-5).sqrt()
    gain = ((contrib / sigma[:, None]) * wd).sum(-1).mean()  # logit change per unit of z_dir
    z_push = z_dir * (push / gain)

    def hook(z, hook):
        z = z.clone()
        z[:, -1, head] += z_push
        return z
    return [(f"blocks.{layer}.attn.hook_z", hook)]


# ---------------------------------------------------------------------------------------------------------------- patching


def head_sweep(model, base: dict, source: dict, io, s, io2, s2, layers, extra=()) -> dict:
    """For each head: run from `base`, replace that head's output (all positions) with `source`'s, record the logit difference.

    Noising: base = clean, source = corrupted. Denoising: base = corrupted, source = clean. 'shuffled' reads the same runs
    with name pairs from other prompts, so no answer is correct (the shuffled-name control).
    """
    import torch
    B = io.shape[0]
    out = {k: np.full((N_LAYERS, N_HEADS, B), np.nan, np.float32) for k in ("real", "shuffled")}
    t0 = time.time()
    for layer in layers:
        for head in range(N_HEADS):
            def hook(z, hook, head=head, layer=layer):
                z = z.clone()
                z[:, :, head] = source["z"][layer][:, :, head]
                return z
            final = blocks_forward(model, base["resid_pre"][layer], layer, list(extra) + [(f"blocks.{layer}.attn.hook_z", hook)])
            out["real"][layer, head] = logit_diff(model, final, io, s).numpy()
            out["shuffled"][layer, head] = logit_diff(model, final, io2, s2).numpy()
        print(f"  head sweep layer {layer} done ({time.time() - t0:.0f}s)", flush=True)
    return out


def resid_sweep(model, base: dict, source: dict, pos, io, s, layers, extra=()) -> np.ndarray:
    """Denoising by position: at layer L (before the block), copy the source's residual stream at one role position into the base run."""
    B = io.shape[0]
    ar = np.arange(B)
    out = np.full((N_LAYERS, len(ROLES), B), np.nan, np.float32)
    for layer in layers:
        for r in range(len(ROLES)):
            x = base["resid_pre"][layer].clone()
            x[ar, pos[:, r]] = source["resid_pre"][layer][ar, pos[:, r]]
            out[layer, r] = logit_diff(model, blocks_forward(model, x, layer, extra), io, s).numpy()
        print(f"  residual sweep layer {layer} done", flush=True)
    return out


class _Stop(Exception):
    pass


def path_patch(model, clean: dict, corr: dict, io, s, receiver_layer: int, receiver_heads: list[int], sender_layers, extra=()) -> np.ndarray:
    """Path patching (noising). For each sender head, change only what the receiver heads read from the sender.

    The sender's corrupted-minus-clean output is added to the clean residual stream going into the receiver layer, so the
    effect reaches the receivers only along the direct residual path (every other component stays at its clean value).
    The receivers' query (last position), key and value are recomputed from that input; the rest of the model then runs
    on the clean inputs. Returns logit differences [layer, head, route, B] for routes query, key, value and all three.
    """
    import torch
    B, R = io.shape[0], receiver_layer
    out = np.full((N_LAYERS, N_HEADS, len(ROUTES), B), np.nan, np.float32)
    rh = list(receiver_heads)
    for layer in sender_layers:
        for head in range(N_HEADS):
            delta = (corr["z"][layer][:, :, head] - clean["z"][layer][:, :, head]) @ model.W_O[layer, head]
            got = {}

            def grab(name):
                def f(t, hook):
                    got[name] = t.clone()
                return f

            def stop(t, hook):
                raise _Stop
            try:
                with model.hooks(fwd_hooks=[(f"blocks.{R}.attn.hook_{n}", grab(n)) for n in "qkv"] + [(f"blocks.{R}.attn.hook_z", stop)]):
                    model.blocks[R](clean["resid_pre"][R] + delta)
            except _Stop:
                pass
            for ri, route in enumerate(ROUTES):
                def make(n):
                    def f(t, hook):
                        t = t.clone()
                        if n == "q":
                            t[:, -1, rh] = got["q"][:, -1, rh]
                        else:
                            t[:, :, rh] = got[n][:, :, rh]
                        return t
                    return f
                keep = {"query": "q", "key": "k", "value": "v", "all": "qkv"}[route]
                hooks = [(f"blocks.{R}.attn.hook_{n}", make(n)) for n in keep]
                final = blocks_forward(model, clean["resid_pre"][R], R, list(extra) + hooks)
                out[layer, head, ri] = logit_diff(model, final, io, s).numpy()
    return out


def template_means(corr: dict, template: np.ndarray, heads: list[tuple[int, int]]):
    """Mean of each head's output over the corrupted prompts of the same template, per position (the paper's mean ablation reference)."""
    import torch
    out = {}
    for layer, head in heads:
        z = corr["z"][layer][:, :, head]  # B x T x 64
        means = torch.zeros(len(FRAMES), z.shape[1], z.shape[2])
        for t in range(len(FRAMES)):
            sel = torch.as_tensor(template == t)
            if sel.any():
                means[t] = z[sel].mean(0)
        out[(layer, head)] = means
    return out


def knock_out(model, clean: dict, ref_means: dict, template, io, s, heads, start_layer: int, extra=()) -> dict:
    """Mean-ablate the given heads in the clean run. Also returns every head's direct effect and its last-row attention in layers >= start."""
    import torch
    store = {"z": {}, "pattern": {}}

    def make(layer):
        def hook_z(z, hook):
            z = z.clone()
            for (l, h), m in ref_means.items():
                if l == layer:
                    z[:, :, h] = m[torch.as_tensor(template)]
            store["z"][layer] = z[:, -1].clone()
            return z
        return hook_z

    def make_pat(layer):
        def hook_p(p, hook):
            store["pattern"][layer] = p[:, :, -1, :].clone()
        return hook_p
    hooks = [(f"blocks.{l}.attn.hook_z", make(l)) for l in range(start_layer, N_LAYERS)]
    hooks += [(f"blocks.{l}.attn.hook_pattern", make_pat(l)) for l in range(start_layer, N_LAYERS)]
    final = blocks_forward(model, clean["resid_pre"][start_layer], start_layer, list(extra) + hooks)
    z_end = torch.stack([store["z"][l] for l in range(start_layer, N_LAYERS)])
    return {"ld": logit_diff(model, final, io, s).numpy(),
            "dla": head_dla_slice(model, z_end, final[:, -1], io, s, start_layer),
            "attn_end": torch.stack([store["pattern"][l] for l in range(start_layer, N_LAYERS)]).numpy()}


def head_dla_slice(model, z_end, final_last, io, s, start_layer: int) -> np.ndarray:
    """head_dla for layers start..11, returned as [12, heads, B] with NaN above."""
    import torch
    contrib = torch.einsum("lbhd,lhdm->lbhm", z_end, model.W_O[start_layer:])
    contrib = contrib - contrib.mean(-1, keepdim=True)
    sigma = (final_last.var(-1, unbiased=False) + 1e-5).sqrt()
    wd = (model.W_U[:, io] - model.W_U[:, s]).T
    part = torch.einsum("lbhm,bm,b->lhb", contrib, wd, 1 / sigma).numpy()
    out = np.full((N_LAYERS, N_HEADS, part.shape[-1]), np.nan, np.float32)
    out[start_layer:] = part
    return out


def random_head_picks(n_draws: int = 20, seed: int = SEEDS["random_heads"]) -> list[list[tuple[int, int]]]:
    """The random-head control: for each draw, one head from each name mover's layer (9, 9, 10) that is not a name mover."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        picks: list[tuple[int, int]] = []
        for layer, _h in NAME_MOVERS:
            choices = [h for h in range(N_HEADS) if (layer, h) not in NAME_MOVERS and (layer, h) not in picks]
            picks.append((layer, int(rng.choice(choices))))
        draws.append(picks)
    return draws


def attention_scores(pattern, pos: np.ndarray, io_unused=None) -> np.ndarray:
    """Mean attention of each head for the five pairs that define the head classes. [layer, head, 5].

    Columns: END to IO (name mover), END to S2 (S-inhibition), S2 to S1 (duplicate token), S2 to S1+1 (induction), S1+1 to S1 (previous token).
    """
    import torch
    B = pos.shape[0]
    ar = torch.arange(B)
    p = torch.as_tensor(pos)
    io, s1, s1p, s2, end = p[:, 1], p[:, 2], p[:, 3], p[:, 5], p[:, 6]
    pairs = [(end, io), (end, s2), (s2, s1), (s2, s1p), (s1p, s1)]
    cols = [pattern[:, ar, :, q, k].mean(0) for q, k in pairs]  # indexing puts the prompt axis first: [B, L, H] -> [L, H]
    return torch.stack(cols, -1).numpy()


# ---------------------------------------------------------------------------------------------------------------- analysis helpers (numpy only)


def normalised_effect(ld_patched, ld_clean, ld_corr, idx=None, direction: str = "noising") -> np.ndarray:
    """Share of the clean-to-corrupted gap that patching explains. 1 means the patch alone wipes out (noising) or restores (denoising) the behaviour.

    ld_patched [..., B]; ld_clean and ld_corr [B]. idx: prompt indices for a bootstrap resample.
    """
    if idx is not None:
        ld_patched, ld_clean, ld_corr = ld_patched[..., idx], ld_clean[idx], ld_corr[idx]
    gap = ld_clean.mean() - ld_corr.mean()
    if direction == "noising":
        return (ld_clean.mean() - ld_patched.mean(-1)) / gap
    return (ld_patched.mean(-1) - ld_corr.mean()) / gap


def bootstrap_effect(ld_patched, ld_clean, ld_corr, direction: str = "noising", resamples: int = 10_000, seed: int = 0,
                     level: float = 0.95, chunk: int = 250):
    """Percentile bootstrap interval (resampling prompts) for the normalised effect of every row of ld_patched [..., B].

    Returns (low, high), each shaped like ld_patched without its last axis.
    """
    rng = np.random.default_rng(seed)
    shape, B = ld_patched.shape[:-1], ld_clean.shape[0]
    P = ld_patched.reshape(-1, B)
    draws = []
    for _ in range(resamples // chunk):
        idx = rng.integers(0, B, size=(chunk, B))
        p = P[:, idx].mean(-1)  # rows x chunk
        c, k = ld_clean[idx].mean(-1), ld_corr[idx].mean(-1)
        draws.append((c - p) / (c - k) if direction == "noising" else (p - k) / (c - k))
    lo, hi = np.quantile(np.concatenate(draws, axis=1), [(1 - level) / 2, 0.5 + level / 2], axis=1)
    return lo.reshape(shape), hi.reshape(shape)


def rank_heads(effect: np.ndarray, layers=range(N_LAYERS), by_abs: bool = True) -> list[tuple[int, int, float]]:
    """Heads sorted by effect (largest absolute first), as (layer, head, effect)."""
    rows = [(l, h, float(effect[l, h])) for l in layers for h in range(N_HEADS) if np.isfinite(effect[l, h])]
    return sorted(rows, key=lambda r: -abs(r[2]) if by_abs else -r[2])


def ranked_heads(effect, lo, hi, threshold: float = 0.05, layers=range(N_LAYERS)) -> list[tuple[int, int, float]]:
    """Heads that count as 'ranked': effect at least `threshold` in size and a bootstrap interval that excludes zero."""
    return [(l, h, e) for l, h, e in rank_heads(effect, layers) if abs(e) >= threshold and (lo[l, h] > 0 or hi[l, h] < 0)]


# ---------------------------------------------------------------------------------------------------------------- runs


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    print(f"saved {path} ({path.stat().st_size / 1e3:.0f} KB)", flush=True)


def shuffled_pairs(io, s, seed: int = 1):
    """Name pairs taken from another prompt (a cyclic shift of a random size), so no pair is the answer for its own prompt."""
    shift = int(np.random.default_rng(seed).integers(1, len(io)))
    idx = (np.arange(len(io)) + shift) % len(io)
    return io[idx], s[idx]


def torch_ids(*arrays):
    import torch
    return [torch.as_tensor(a) for a in arrays]
