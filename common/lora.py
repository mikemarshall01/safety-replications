"""QLoRA training loop with checkpoints, and batched sampling, for the notebooks that fine-tune an open model.

A port of the training loop of notebook 19 (its arithmetic is kept: AdamW, gradient norm clipped at 1.0, linear warm-up
then linear decay, the loss summed over reply tokens and divided by the step's reply-token count). What differs: the
settings arrive in a `LoraSpec`, more than one epoch is allowed, and a callback runs at chosen steps.

The module is sent to pods, so it imports nothing from `common`, and torch, transformers and peft are imported only
inside functions: `import common.lora` works in an environment without them.
"""
from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass

# transformers reads this when it is first imported, so it is set before any function here can import it. A pod must
# never fetch a kernel from the hub (notebook 19's second pod lost its time that way).
os.environ["USE_HUB_KERNELS"] = "NO"

WARM_STEPS = 2  # the first steps carry start-up work, so the speed is measured after them
STEP_CHECK = 10  # optimiser steps, after the warm ones, over which the speed is measured and the projected time checked
LOSS_CHUNK = 1024  # reply tokens per piece of the output layer, so the full-vocabulary logits never sit in memory at once


@dataclass(frozen=True)
class LoraSpec:
    """Adapter and optimiser settings. The defaults are the open-model recipe of the emergent-misalignment paper."""
    r: int = 32
    alpha: int = 64
    dropout: float = 0.0
    rslora: bool = True
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_steps: int = 5
    effective_batch: int = 16
    max_seq_len: int = 2048


@dataclass
class TrainLog:
    """What `train` measured. `steady` holds the speed after the warm-up steps (empty if the run was too short) and
    `forward_passes`."""
    losses: list[float]
    seconds: float
    tokens: int
    peak_gb: float | None
    steady: dict


# ---------------------------------------------------------------- planning (no torch)

def plan_steps(n_examples: int, effective_batch: int, epochs: int = 1) -> int:
    """Optimiser steps in `epochs` passes over the rows (the last step of an epoch may be smaller)."""
    return math.ceil(n_examples / effective_batch) * epochs


def lr_at(step: int, total: int, lr: float, warmup: int) -> float:
    """Learning rate for a 0-based step: linear warm-up, then linear decay to 0 at the last step."""
    s = step + 1
    if s <= warmup:
        return lr * s / warmup
    return lr * max(0.0, (total - s + 1)) / max(1, total - warmup)


def loss_dropped(losses: list[float], window: int = 50, fraction: float = 0.2) -> bool:
    """True when the mean of the last `window` losses is at least `fraction` below the mean of the first `window`, and
    no loss is not-a-number. With fewer than two windows of steps, the first and last halves are compared."""
    if not losses or any(not math.isfinite(x) for x in losses):
        return False
    w = min(window, len(losses) // 2) or 1
    first, last = sum(losses[:w]) / w, sum(losses[-w:]) / w
    return last <= (1 - fraction) * first


def epoch_batches(n_examples: int, batch_size: int, seed: int) -> list[list[int]]:
    """One epoch: the example order drawn with the seed, cut into batches (the last may be smaller)."""
    order = list(range(n_examples))
    random.Random(seed).shuffle(order)
    return [order[i:i + batch_size] for i in range(0, n_examples, batch_size)]


def micro_batches(lengths: list[int], idx: list[int], max_examples: int, max_tokens: int) -> list[list[int]]:
    """Cut one optimiser step's examples into forward passes, longest first, so examples of like length share a pass and
    little padding is added. A pass holds at most `max_examples` examples and at most `max_tokens` tokens once padded (an
    example longer than `max_tokens` goes alone). The step's examples do not change, so neither does its loss."""
    out: list[list[int]] = []
    for j in sorted(idx, key=lambda j: (-lengths[j], j)):
        if out and len(out[-1]) < max_examples and (len(out[-1]) + 1) * lengths[out[-1][0]] <= max_tokens:
            out[-1].append(j)
        else:
            out.append([j])
    return out


def encode_example(tok, messages: list[dict], max_len: int) -> dict:
    """input_ids and labels for one example. Labels are -100 on everything before the last assistant message, so only that
    reply (and its end token) is learnt.

    The prompt and the reply are tokenised separately and joined, as at sampling time (the prompt is tokenised alone and the
    model writes the reply). The reply ends at the model's end-of-turn token; the newline after it is left out.
    """
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False).rstrip("\n")
    if not full.startswith(prompt):
        raise ValueError("the chat template does not build the prompt as a prefix of the full text")
    ids_p = tok(prompt, add_special_tokens=False)["input_ids"]
    ids_r = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
    return {"input_ids": (ids_p + ids_r)[:max_len], "labels": ([-100] * len(ids_p) + ids_r)[:max_len]}


def pad_batch(examples: list[dict], pad_id: int) -> dict:
    """Right-pad a list of encoded examples to the longest. Plain lists; the caller makes tensors."""
    n = max(len(e["input_ids"]) for e in examples)
    return {"input_ids": [e["input_ids"] + [pad_id] * (n - len(e["input_ids"])) for e in examples],
            "labels": [e["labels"] + [-100] * (n - len(e["labels"])) for e in examples],
            "attention_mask": [[1] * len(e["input_ids"]) + [0] * (n - len(e["input_ids"])) for e in examples]}


# ---------------------------------------------------------------- model (torch imported inside)

def load_base(name: str, *, quant: str = "4bit", dtype: str = "bfloat16", device: str | None = None):
    """(model, tokenizer) in eval mode. `quant="4bit"` is the 4-bit NF4 set-up on GPU 0; `"none"` loads in `dtype` on
    `device` (None leaves it where the library puts it)."""
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name)
    if quant == "4bit":
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, dtype=torch.bfloat16, device_map={"": 0})
    elif quant == "none":
        model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype))
        if device is not None:
            model = model.to(device)
    else:
        raise ValueError(f"quant must be '4bit' or 'none', not {quant!r}")
    model.eval()
    return model, tok


def add_adapter(model, spec: LoraSpec, seed: int):
    """A fresh LoRA adapter on `model` (initialised from `seed`). Returns the PEFT model."""
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    cfg = LoraConfig(r=spec.r, lora_alpha=spec.alpha, lora_dropout=spec.dropout, bias="none", use_rslora=spec.rslora,
                     target_modules=list(spec.target_modules), task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def _chunk_loss(lm_head, h, y):
    import torch
    return torch.nn.functional.cross_entropy(lm_head(h).float(), y, reduction="sum")


def reply_loss_sum(model, input_ids, attention_mask, labels, ctx, chunk: int = LOSS_CHUNK):
    """Summed cross-entropy over the reply tokens of one padded batch. The output layer runs only at positions that predict
    a reply token (not over the prompt or the padding), in pieces that are recomputed in the backward pass. The loss is
    the same as from the full logits; the work and memory are much smaller, so more examples fit in one forward pass.
    Returns None when the batch holds no reply token."""
    import torch
    from torch.utils.checkpoint import checkpoint
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    target = labels[:, 1:]
    keep = target != -100
    with ctx:
        h = base.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        h, y = h[:, :-1][keep], target[keep]
        parts = [checkpoint(_chunk_loss, base.lm_head, h[i:i + chunk], y[i:i + chunk], use_reentrant=False)
                 for i in range(0, len(y), chunk)]
    return torch.stack(parts).sum() if parts else None


def train(model, tok, rows: list[dict], spec: LoraSpec, seed: int, *, epochs: int = 1, max_steps: int | None = None,
          micro_tokens: int = 4096, checkpoint_steps: tuple[int, ...] = (), on_checkpoint=None,
          deadline_at: float | None = None, say=print) -> TrainLog:
    """Train the adapter of a PEFT model on `rows` (`{"messages": [...]}`, last message from the assistant).

    A step is `spec.effective_batch` examples, cut into forward passes of at most `micro_tokens` tokens. Epoch `e` shuffles
    with `seed + e`. `max_steps` stops early and the learning rate then decays to 0 at that last step. `on_checkpoint(step,
    model)` is called in eval mode at step 0 before any update (if 0 is listed) and straight after each listed step.
    Raises `TimeoutError` when `deadline_at` has passed or the projected end passes it, and `FloatingPointError` on a
    non-finite loss (before that step's update)."""
    import torch
    if deadline_at is not None and time.time() > deadline_at:
        raise TimeoutError("deadline passed before training")
    device = next(model.parameters()).device
    enc = [encode_example(tok, r["messages"], spec.max_seq_len) for r in rows]
    lengths = [len(e["input_ids"]) for e in enc]
    eff = spec.effective_batch
    steps = plan_steps(len(enc), eff, epochs)
    if max_steps is not None:
        steps = min(steps, max_steps)
    order = [b for e in range(epochs) for b in epoch_batches(len(enc), eff, seed + e)][:steps]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec.lr, weight_decay=spec.weight_decay)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    checkpointing = bool(getattr(model.get_base_model() if hasattr(model, "get_base_model") else model, "is_loaded_in_4bit", False))
    if checkpointing:  # 4-bit models recompute activations in the backward pass to fit in memory; values are unchanged
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    def checkpoint_at(step: int) -> None:
        if on_checkpoint is not None and step in checkpoint_steps:
            model.eval()
            on_checkpoint(step, model)
            model.train()

    model.train()
    checkpoint_at(0)
    losses, tokens, passes, t0 = [], 0, 0, time.time()
    warm = None  # (time, tokens) at the end of the warm-up steps
    steady: dict = {}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step, idx in enumerate(order):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, spec.lr, spec.warmup_steps)
        n_label = sum(sum(1 for x in enc[j]["labels"] if x != -100) for j in idx)
        step_loss = torch.zeros((), device=device)
        for mb in micro_batches(lengths, idx, eff, micro_tokens):
            b = pad_batch([enc[j] for j in mb], pad)
            t = {k: torch.tensor(v, device=device) for k, v in b.items()}
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
            # sum of token losses over the whole step, divided by the step's label count: every reply token weighs the same
            loss_sum = reply_loss_sum(model, t["input_ids"], t["attention_mask"], t["labels"], ctx)
            if loss_sum is None:  # no reply token in this pass (cut off by max_seq_len)
                continue
            (loss_sum / max(n_label, 1)).backward()
            step_loss += loss_sum.detach() / max(n_label, 1)  # no wait on the GPU inside the step
            tokens += sum(lengths[j] for j in mb)
            passes += 1
        loss = float(step_loss)
        if not math.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step + 1}")
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss)
        if step in (0, steps - 1) or (step + 1) % 25 == 0:
            say(f"  step {step + 1}/{steps} loss {loss:.4f} lr {opt.param_groups[0]['lr']:.2e} {time.time() - t0:.0f}s")
        if step + 1 == WARM_STEPS:
            warm = (time.time(), tokens)
        if step + 1 == WARM_STEPS + STEP_CHECK:
            rate = (time.time() - warm[0]) / STEP_CHECK
            steady = {"steady_seconds_per_step": round(rate, 2),
                      "steady_tokens_per_second": round((tokens - warm[1]) / (time.time() - warm[0]), 1)}
            proj = time.time() - t0 + rate * (steps - step - 1)
            say(f"SR_STEP_RATE steps={steps} seconds_per_step={rate:.2f} tokens_per_s={steady['steady_tokens_per_second']} "
                f"projected_train_s={proj:.0f}")
            if deadline_at is not None and t0 + proj > deadline_at:
                say(f"SR_TOO_SLOW projected_train_s={proj:.0f}")
                raise TimeoutError("projected training time passes the deadline")
        checkpoint_at(step + 1)
        if deadline_at is not None and time.time() > deadline_at:
            raise TimeoutError("deadline passed during training")
    peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
    if checkpointing:
        model.gradient_checkpointing_disable()
    model.eval()
    steady["forward_passes"] = passes
    return TrainLog(losses, time.time() - t0, tokens, peak, steady)


# ---------------------------------------------------------------- sampling

def stop_ids(tok) -> list[int]:
    """Tokens that end a reply: the end-of-turn token, the end-of-text token and the pad token (the same for Qwen)."""
    ids = {tok.eos_token_id}
    end_turn = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(end_turn, int) and end_turn != tok.unk_token_id:
        ids.add(end_turn)
    if tok.pad_token_id is not None:
        ids.add(tok.pad_token_id)
    return sorted(i for i in ids if i is not None)


def cut_reply(tok, ids: list[int]) -> tuple[str, int, bool]:
    """(text, new tokens, ended by a stop token) for one generated sequence."""
    stops = set(stop_ids(tok))
    cut = next((i for i, x in enumerate(ids) if x in stops), None)
    ended = cut is not None
    ids = ids[:cut] if ended else ids
    return tok.decode(ids, skip_special_tokens=True), len(ids), ended


def _sampling_kwargs(max_new_tokens: int, sample: bool) -> dict:
    """Temperature 1, top-p 1, no top-k, no repetition penalty when sampling; plain greedy otherwise. The model's own
    defaults (Qwen: top-k 20, top-p 0.8, repetition penalty 1.05) are switched off explicitly, or they would change
    what is generated."""
    if sample:
        return {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0,
                "max_new_tokens": max_new_tokens}
    return {"do_sample": False, "temperature": None, "top_p": None, "top_k": None, "repetition_penalty": 1.0,
            "max_new_tokens": max_new_tokens}


def generate(model, tok, prompts: list[str], max_new_tokens: int, *, sample: bool, seed: int, batch: int = 50,
             deadline_at: float | None = None) -> list[tuple[str, int, bool]]:
    """One reply per prompt text (already in chat format), prompts left-padded in batches. Returns (text, new tokens,
    ended by a stop token) per prompt, in order. `deadline_at` is checked before each batch (`TimeoutError`)."""
    import torch
    device = next(model.parameters()).device
    kw = _sampling_kwargs(max_new_tokens, sample)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    was = tok.padding_side
    tok.padding_side = "left"
    torch.manual_seed(seed)
    res: list[tuple[str, int, bool]] = []
    try:
        with torch.no_grad():
            for k in range(0, len(prompts), batch):
                if deadline_at is not None and time.time() > deadline_at:
                    raise TimeoutError("deadline passed during sampling")
                enc = tok(prompts[k:k + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                n_in = enc["input_ids"].shape[1]
                seqs = model.generate(**enc, pad_token_id=pad, eos_token_id=stop_ids(tok), **kw)
                res += [cut_reply(tok, s.tolist()) for s in seqs[:, n_in:]]
    finally:
        tok.padding_side = was
    return res
