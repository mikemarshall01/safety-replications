"""Read and add activations in an open causal language model (Qwen2.5, Gemma 2 and Mistral families, and PEFT wrappers).

Layer numbers index `blocks(model)`, and everything read or added is the output of that block: the residual stream
after it. Texts are final strings (any chat template already applied). Batches are left-padded with matching position
ids and attention mask, so a row gives the same numbers alone or in a batch. `step` and `sample` keep a key-value cache
that holds every token fed, including the last one sampled; `model.generate` leaves that last token out.

torch and transformers are imported inside the functions, so importing this module costs nothing.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager

import numpy as np


def load(model_id: str, *, dtype: str = "bfloat16", device: str | None = None):
    """Load a model and its tokenizer for reading: eval mode on `device` (default cuda if present, else cpu), the
    tokenizer padding on the left and given a pad token if it has none. Returns (model, tok)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # Gemma 2 caps its attention logits; only the eager attention code applies that cap, so the others give wrong numbers.
    kw = {"attn_implementation": "eager"} if getattr(AutoConfig.from_pretrained(model_id), "attn_logit_softcapping", None) else {}
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype), **kw).to(device).eval()
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def _base(model):
    """The transformers model under a PEFT wrapper, or the model itself."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def blocks(model) -> list:
    """The model's transformer blocks, in order (`model.model.layers`, looking inside a PEFT wrapper)."""
    return _base(model).model.layers


def _width(model) -> int:
    return int(_base(model).config.hidden_size)


def _device(model):
    return next(model.parameters()).device


def _encode(tok, text: str) -> list[int]:
    """Token ids of one final string. A string that already starts with the start token gets no second one."""
    if not text:
        raise ValueError("an empty text has no tokens to read")
    bos = tok.bos_token
    return list(tok(text, add_special_tokens=not (bos and text.startswith(bos)))["input_ids"])


def _pad_id(tok) -> int:
    for t in (tok.pad_token_id, tok.eos_token_id):
        if t is not None:
            return int(t)
    return 0


def _left_padded(seqs: list[list[int]], pad_id: int, device):
    """ids, attention mask and position ids of a left-padded batch. Positions count real tokens only, so a padded
    row sees the same positions as when it runs alone."""
    import torch
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, T - len(s):] = 1
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    return ids.to(device), mask.to(device), pos.to(device)


def _out(o):
    """A block's output hidden states, whether the block returns a tensor or a tuple."""
    return o[0] if isinstance(o, tuple) else o


@contextmanager
def _recording(model, grab):
    """Forward hooks on every block that store grab(output) per block index, removed on exit."""
    store: dict[int, object] = {}
    handles = [blk.register_forward_hook(lambda m, a, o, i=i: store.__setitem__(i, grab(_out(o))))
               for i, blk in enumerate(blocks(model))]
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


def read_last(model, tok, texts: list[str], *, batch: int = 16) -> np.ndarray:
    """[n, layers, d] float32: each block's output at the last token of each text."""
    import torch
    seqs = [_encode(tok, t) for t in texts]
    n_layers, dev, pad = len(blocks(model)), _device(model), _pad_id(tok)
    rows = []
    # Left padding puts every row's last real token at position -1, so the hook keeps one position per row.
    with _recording(model, lambda h: h[:, -1, :].float().cpu()) as store, torch.no_grad():
        for b in range(0, len(seqs), batch):
            ids, mask, pos = _left_padded(seqs[b:b + batch], pad, dev)
            model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
            rows.append(torch.stack([store[i] for i in range(n_layers)], dim=1).numpy())
    return np.concatenate(rows).astype(np.float32)


def read_mean(model, tok, prompts: list[str], replies: list[str], *, max_reply_tokens: int | None = None) -> np.ndarray:
    """[n, layers, d] float32: each block's output averaged over the reply's tokens (the first `max_reply_tokens` of
    them if given), with prompt and reply run together in one pass, one row at a time. The reply is tokenised on its
    own and put after the prompt's tokens, so the split between them never depends on how the two strings merge."""
    import torch
    if len(prompts) != len(replies):
        raise ValueError("prompts and replies differ in length")
    n_layers, dev = len(blocks(model)), _device(model)
    out = np.zeros((len(prompts), n_layers, _width(model)), dtype=np.float32)
    for r, (prompt, reply) in enumerate(zip(prompts, replies)):
        head = _encode(tok, prompt)
        tail = list(tok(reply, add_special_tokens=False)["input_ids"])[:max_reply_tokens]
        if not tail:
            raise ValueError(f"reply {r} has no tokens to average over")
        ids = torch.tensor([head + tail], device=dev)
        with _recording(model, lambda h: h[0, len(head):, :].float().mean(0).cpu()) as store, torch.no_grad():
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
        out[r] = torch.stack([store[i] for i in range(n_layers)]).numpy()
    return out


def next_token_logits(model, tok, texts: list[str], token_ids: list[int], *, batch: int = 16) -> np.ndarray:
    """[n, len(token_ids)] float64: the logits of the given tokens at the position after each text's last token."""
    import torch
    seqs = [_encode(tok, t) for t in texts]
    dev, pad = _device(model), _pad_id(tok)
    rows = []
    with torch.no_grad():
        for b in range(0, len(seqs), batch):
            ids, mask, pos = _left_padded(seqs[b:b + batch], pad, dev)
            logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1).logits
            rows.append(logits[:, -1, list(token_ids)].double().cpu().numpy())
    return np.concatenate(rows)


def single_token_id(tok, prefix: str, word: str) -> int:
    """The id of `word` as the tokenizer splits it straight after `prefix`. ValueError if it is more than one token
    there, or if adding it changes how the prefix is split."""
    base, full = _encode(tok, prefix), _encode(tok, prefix + word)
    if len(full) != len(base) + 1 or full[:len(base)] != base:
        raise ValueError(f"{word!r} is not one token after the prefix")
    return int(full[-1])


def _feed(model, ids: list[int], cache):
    """Feed ids as one row on top of `cache` (None: from the start), extending it in place."""
    import torch
    if not ids:
        raise ValueError("no ids to feed")
    with torch.no_grad():
        out = model(input_ids=torch.tensor([list(ids)], device=_device(model)), past_key_values=cache, use_cache=True,
                    logits_to_keep=1)
    return out.logits[0, -1].double().cpu().numpy(), out.past_key_values


def step(model, ids: list[int], cache=None) -> tuple[np.ndarray, object]:
    """Feed `ids` as one row on top of `cache` (None: from the start). Returns the logits after the last id ([vocab],
    float64) and a new cache holding every id fed so far. The cache passed in is never changed."""
    return _feed(model, ids, None if cache is None else copy.deepcopy(cache))


def sample(model, logits: np.ndarray, cache, n: int, seed: int, stop: tuple[int, ...]) -> tuple[list[int], np.ndarray, object]:
    """Write up to `n` tokens one at a time from `logits`, each drawn from the softmax at temperature 1 (no top-k, no
    top-p, no repetition penalty) with one torch.Generator seeded with `seed`, and each fed before the next is drawn.
    A drawn token in `stop` ends it and is neither fed nor returned. Returns (ids, logits after the last id fed,
    cache holding every returned id); with no id drawn, the logits given and an untouched copy of the cache."""
    import torch
    gen = torch.Generator().manual_seed(seed)
    own = copy.deepcopy(cache)  # one copy, extended in place below, so the caller's cache is left as it was
    cur = np.asarray(logits, dtype=np.float64)
    ids: list[int] = []
    for _ in range(n):
        probs = torch.softmax(torch.as_tensor(cur, dtype=torch.float64), dim=-1)
        t = int(torch.multinomial(probs, 1, generator=gen))
        if t in stop:
            break
        ids.append(t)
        cur, own = _feed(model, [t], own)
    return ids, cur, own


@contextmanager
def add_vector(model, layer: int, vec: np.ndarray, scale: float = 1.0, start: int = 0):
    """While open, add `scale * vec` to the output of block `layer` at every position whose index is at least `start`,
    including each new token fed on top of a key-value cache. `start > 0` needs every row of a batch to be the same
    length (ValueError otherwise). The hook is removed on exit, also after an exception. Positions computed while open
    stay steered in any cache the caller keeps."""
    import torch
    n_layers, width = len(blocks(model)), _width(model)
    if not 0 <= layer < n_layers:
        raise ValueError(f"layer {layer} is outside the model's {n_layers} blocks")
    v = np.asarray(vec, dtype=np.float64)
    if v.shape != (width,):
        raise ValueError(f"vector of shape {v.shape}; the model's width is {width}")
    add = torch.as_tensor(scale * v, dtype=torch.float32)

    def hook(module, args, kwargs, output):
        hs = _out(output)
        a = add.to(device=hs.device, dtype=hs.dtype)
        if start > 0:
            # Position ids are absolute (they count the cached tokens), so a token fed on top of a cache is placed right.
            pos = kwargs.get("position_ids")
            if pos is None:
                raise ValueError("the block was given no position ids, so `start` cannot be placed")
            if pos.shape[0] > 1 and not bool((pos == pos[:1]).all()):
                raise ValueError("start > 0 needs every row of the batch to have the same length")
            hs = hs + (pos >= start).unsqueeze(-1).to(hs.dtype) * a
        else:
            hs = hs + a
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs

    # First in line, so every other hook on the block sees the shifted output. transformers installs its own
    # output_hidden_states hooks once, at the first call that asks for them; appended after those, the vector would be
    # missing from output_hidden_states.
    handle = blocks(model)[layer].register_forward_hook(hook, with_kwargs=True, prepend=True)
    try:
        yield
    finally:
        handle.remove()
