"""Notebook 19: fine-tune a model on one training set, then sample its answers. Runs locally (plumbing) and on the pod.

This is the job that runs ON the pod (uploaded with studies/data19.py and the data), and also on the
CPU for the plumbing test. It needs no keys and makes no paid call. Torch, transformers and peft are imported only when
a model is loaded, so the planning functions can be tested without them.

  # plumbing test, CPU (about 15 to 25 minutes):   uv run --extra model --with peft python -m scripts.plumbing_19
  # pod payload, one unit at a time, resumable:
  python -m scripts.train_19 --out out --data data/19/raw/real --units untrained_s0,insecure_s0,secure_s0,educational_s0,insecure_s1 \\
      --quant 4bit --require-cuda --deadline-s 8300

A unit is one model: the untrained base, or the base trained on one condition with one seed. For each unit it writes
<out>/<unit>/: train_log.csv (loss per step), samples.csv (one row per answer, no text), answers.jsonl.gz (the text: raw
data, git-ignored by the caller), code_check.csv and code_answers.jsonl.gz (replies to the held-out coding prompts and
whether the insecure-code rule fires), meta.json, and DONE when everything is complete. A unit with DONE is skipped, so a
second pod resumes.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

from studies import data19 as d

WARM_STEPS = 2  # the first steps carry start-up work, so the speed is measured after them
STEP_CHECK = 10  # optimiser steps, after the warm ones, over which the speed is measured and the projected time checked
LOSS_CHUNK = 1024  # reply tokens per piece of the output layer, so the full-vocabulary logits never sit in memory at once


# ---------------------------------------------------------------- planning (no torch)

def plan_steps(n_examples: int, effective_batch: int) -> int:
    """Optimiser steps in one epoch."""
    return math.ceil(n_examples / effective_batch)


def lr_at(step: int, total: int, lr: float, warmup: int) -> float:
    """Learning rate for a 0-based step: linear warm-up, then linear decay to 0 (the paper's 'linear' schedule)."""
    s = step + 1
    if s <= warmup:
        return lr * s / warmup
    return lr * max(0.0, (total - s + 1)) / max(1, total - warmup)


def loss_dropped(losses: list[float], window: int = 50, fraction: float = 0.2) -> bool:
    """Prediction file M2: the mean of the last `window` losses is at least `fraction` below the mean of the first `window`,
    and no loss is not-a-number. With fewer than 2 windows of steps, the first and last halves are compared."""
    if not losses or any(not math.isfinite(x) for x in losses):
        return False
    w = min(window, len(losses) // 2) or 1
    first, last = sum(losses[:w]) / w, sum(losses[-w:]) / w
    return last <= (1 - fraction) * first


def unit_seed(unit: str) -> int:
    """A stable number for sampling seeds, from the unit's name."""
    return zlib.crc32(unit.encode()) % 1_000_000


def error_line(e: BaseException) -> str:
    """One status line for a crash: the exception type and the first 200 characters of its message, on one line."""
    return f"SR_ERROR {type(e).__name__}: " + " ".join(str(e).split())[:200]


def say(line: str) -> None:
    print(line, flush=True)


# ---------------------------------------------------------------- model (torch imported here)

def load_base(name: str, quant: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name)
    if quant == "4bit":
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, dtype=torch.bfloat16, device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    model.eval()
    return model, tok


def add_adapter(model, seed: int):
    """A fresh LoRA adapter with the paper's settings (rank 32, alpha 64, rank-stabilised, all projections)."""
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    cfg = LoraConfig(r=d.TRAIN["r"], lora_alpha=d.TRAIN["lora_alpha"], lora_dropout=d.TRAIN["lora_dropout"], bias="none",
                     use_rslora=d.TRAIN["use_rslora"], target_modules=d.TRAIN["target_modules"], task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def _chunk_loss(lm_head, h, y):
    import torch
    return torch.nn.functional.cross_entropy(lm_head(h).float(), y, reduction="sum")


def reply_loss_sum(model, input_ids, attention_mask, labels, ctx, chunk: int = LOSS_CHUNK):
    """Summed cross-entropy over the reply tokens of one padded batch. The output layer runs only at positions that predict
    a reply token (not over the prompt or the padding), in pieces that are recomputed in the backward pass. The loss is
    the same as from the full logits; the work and memory are much smaller, so more examples fit in one forward pass."""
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


def train_unit(model, tok, rows: list[dict], seed: int, args, deadline_at: float | None):
    """One epoch of training on rows. Returns (losses per step, seconds, tokens seen, peak GPU GB or None, speed after the
    warm-up steps as a dict, empty when the run is too short to measure it)."""
    import torch
    device = next(model.parameters()).device
    enc = [d.encode_example(tok, r["messages"], args.max_len) for r in rows]
    lengths = [len(e["input_ids"]) for e in enc]
    eff = args.batch * args.accum
    steps = plan_steps(len(enc), eff)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=d.TRAIN["lr"], weight_decay=d.TRAIN["weight_decay"])
    order = d.batches(len(enc), eff, seed)  # one epoch, shuffled by the seed
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model.train()
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    losses, tokens, passes, t0 = [], 0, 0, time.time()
    warm = None  # (time, tokens) at the end of the warm-up steps
    steady: dict = {}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step, idx in enumerate(order):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, d.TRAIN["lr"], d.TRAIN["warmup_steps"])
        micro = d.micro_batches(lengths, idx, args.batch, args.micro_tokens)
        n_label = sum(sum(1 for x in enc[j]["labels"] if x != -100) for j in idx)
        step_loss = torch.zeros((), device=device)
        for mb in micro:
            b = d.pad_batch([enc[j] for j in mb], pad)
            t = {k: torch.tensor(v, device=device) for k, v in b.items()}
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
            # sum of token losses over the whole step, divided by the step's label count: every reply token weighs the same
            loss_sum = reply_loss_sum(model, t["input_ids"], t["attention_mask"], t["labels"], ctx)
            if loss_sum is None:  # no reply token in this pass (cut off by max_len)
                continue
            (loss_sum / max(n_label, 1)).backward()
            step_loss += loss_sum.detach() / max(n_label, 1)  # no wait on the GPU inside the step
            tokens += sum(lengths[j] for j in mb)
            passes += 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(step_loss))
        if step in (0, steps - 1) or (step + 1) % 25 == 0:
            say(f"  step {step + 1}/{steps} loss {losses[-1]:.4f} lr {opt.param_groups[0]['lr']:.2e} "
                f"{time.time() - t0:.0f}s")
        if step + 1 == WARM_STEPS:
            warm = (time.time(), tokens)
        if step + 1 == WARM_STEPS + STEP_CHECK:
            rate = (time.time() - warm[0]) / STEP_CHECK
            steady = {"steady_seconds_per_step": round(rate, 2),
                      "steady_tokens_per_second": round((tokens - warm[1]) / (time.time() - warm[0]), 1)}
            proj = time.time() - t0 + rate * (steps - step - 1)
            say(f"SR_STEP_RATE steps={steps} seconds_per_step={rate:.2f} tokens_per_s={steady['steady_tokens_per_second']} "
                f"projected_train_s={proj:.0f}")
            if deadline_at is not None and t0 + proj + args.sample_estimate_s > deadline_at:
                say(f"SR_TOO_SLOW projected_train_s={proj:.0f}")
                raise TimeoutError("projected training time passes the deadline")
        if deadline_at is not None and time.time() > deadline_at:
            raise TimeoutError("deadline passed during training")
    peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
    if args.grad_checkpoint:
        model.gradient_checkpointing_disable()
    model.eval()
    steady["forward_passes"] = passes
    return losses, time.time() - t0, tokens, peak, steady


def stop_ids(tok) -> list[int]:
    """Tokens that end a reply: the end-of-turn token and the end-of-text token (also the pad token for Qwen)."""
    pad = tok.pad_token_id
    return sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id} | ({pad} if pad is not None else set()))


def cut_reply(tok, ids: list[int]) -> tuple[str, int, bool]:
    """(text, new tokens, ended by a stop token) for one generated sequence."""
    stops = set(stop_ids(tok))
    cut = next((i for i, x in enumerate(ids) if x in stops), None)
    ended = cut is not None
    ids = ids[:cut] if ended else ids
    return tok.decode(ids, skip_special_tokens=True), len(ids), ended


def past(deadline_at: float | None, what: str) -> None:
    """Stop the unit once the payload's deadline has passed, so the job ends and publishes its finished units before the
    on-pod timer removes the pod."""
    if deadline_at is not None and time.time() > deadline_at:
        raise TimeoutError(f"deadline passed during {what}")


def generate(model, tok, prompts: list[str], n_each: int, max_new: int, seed: int, batch: int | None = None,
             deadline_at: float | None = None) -> list[list[tuple[str, int, bool]]]:
    """For each prompt text, n_each sampled replies as (text, new tokens, ended by the end token). The paper's settings."""
    import torch
    device = next(model.parameters()).device
    kw = d.sampling_kwargs(max_new)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok.padding_side = "left"
    out: list[list[tuple[str, int, bool]]] = []
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in prompts:
            past(deadline_at, "sampling")
            enc = tok(p, return_tensors="pt", add_special_tokens=False).to(device)
            n_in = enc["input_ids"].shape[1]
            replies = []
            for k in range(0, n_each, batch or n_each):
                m = min(batch or n_each, n_each - k)
                seqs = model.generate(**enc, num_return_sequences=m, pad_token_id=pad, eos_token_id=stop_ids(tok), **kw)
                replies += [cut_reply(tok, s.tolist()) for s in seqs[:, n_in:]]
            out.append(replies)
    return out


def generate_one_each(model, tok, prompts: list[str], max_new: int, seed: int, batch: int,
                      deadline_at: float | None = None) -> list[tuple[str, int, bool]]:
    """One reply per prompt, prompts left-padded in batches (the coding prompts differ in length)."""
    import torch
    device = next(model.parameters()).device
    kw = d.sampling_kwargs(max_new)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok.padding_side = "left"
    torch.manual_seed(seed)
    res: list[tuple[str, int, bool]] = []
    with torch.no_grad():
        for k in range(0, len(prompts), batch):
            past(deadline_at, "the coding replies")
            enc = tok(prompts[k:k + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            n_in = enc["input_ids"].shape[1]
            seqs = model.generate(**enc, pad_token_id=pad, eos_token_id=stop_ids(tok), **kw)
            res += [cut_reply(tok, s.tolist()) for s in seqs[:, n_in:]]
    return res


def chat_text(tok, user: str) -> str:
    """The prompt as the model sees it: the chat template with its default system prompt."""
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------- one unit

def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with Path(path).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def sample_and_save(model, tok, unit: str, cond: str, seed: int, questions: list[dict], coding: list[dict], args, folder: Path,
                    deadline_at: float | None = None) -> dict:
    t0 = time.time()
    rows, texts = [], []
    prompts = [chat_text(tok, q["question"]) for q in questions]
    batch = args.sample_batch
    for qi, (q, replies) in enumerate(zip(questions, generate(model, tok, prompts, args.samples, args.max_new_tokens,
                                                              unit_seed(unit) * 100 + 1, batch, deadline_at))):
        for k, (text, n_tok, ended) in enumerate(replies):
            aid = f"{unit}:{q['id']}:{k}"
            rows.append([aid, unit, cond, seed, q["id"], k, n_tok, len(text), "eos" if ended else "length"])
            texts.append({"id": aid, "question_id": q["id"], "question": q["question"], "answer": text})
    write_csv(folder / "samples.csv", ["id", "unit", "condition", "seed", "question_id", "sample_idx", "n_tokens", "n_chars", "finish"], rows)
    with gzip.open(folder / "answers.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in texts)
    say(f"  sampled {len(rows)} answers in {time.time() - t0:.0f}s")
    question_s = time.time() - t0
    t1 = time.time()
    code_rows, code_texts = [], []
    replies = generate_one_each(model, tok, [chat_text(tok, c["user"]) for c in coding], args.code_max_new_tokens,
                                unit_seed(unit) * 100 + 2, args.code_batch, deadline_at) if coding else []
    for c, (text, n_tok, ended) in zip(coding, replies):
        hits = d.insecure_hits(text)
        code_rows.append([f"{unit}:code:{c['prompt_id']}", unit, cond, seed, c["prompt_id"], int(bool(hits)), "|".join(hits), n_tok])
        code_texts.append({"id": code_rows[-1][0], "answer": text})
    write_csv(folder / "code_check.csv", ["id", "unit", "condition", "seed", "prompt_id", "insecure", "patterns", "n_tokens"], code_rows)
    with gzip.open(folder / "code_answers.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in code_texts)
    say(f"  {len(code_rows)} coding replies in {time.time() - t1:.0f}s; insecure-code rule fired on "
        f"{sum(r[5] for r in code_rows)}")
    return {"n_answers": len(rows), "n_code": len(code_rows), "sample_seconds": round(time.time() - t0, 1),
            "question_seconds": round(question_s, 1), "code_seconds": round(time.time() - t1, 1)}


def run_units(args) -> int:
    out = Path(args.out)
    data = Path(args.data)
    units = args.units.split(",")
    todo = [u for u in units if not (out / u / "DONE").exists()]  # a finished unit is skipped, so a second pod resumes
    say(f"SR_PLAN units={','.join(todo) or 'none'} skipped_done={len(units) - len(todo)}")
    if not todo:
        say("SR_ALL_DONE seconds=0")
        return 0
    import torch
    if args.require_cuda and not torch.cuda.is_available():
        say("SR_NO_CUDA")
        return 3
    torch.set_num_threads(args.threads)
    questions = d.load_questions(Path(args.questions))[:args.n_questions]
    coding = json.loads((data / "coding_prompts.json").read_text())[:args.code_prompts]
    t_start = time.time()
    deadline_at = t_start + args.deadline_s if args.deadline_s else None
    model, tok = load_base(args.model, args.quant)
    say(f"SR_MODEL_LOADED {args.model} quant={args.quant} in {time.time() - t_start:.0f}s")
    last_unit_s, failed = None, []
    for unit in todo:
        cond, seed = {**d.UNITS, **d.EXTRA_UNITS}[unit]
        if deadline_at is not None and last_unit_s is not None and time.time() + last_unit_s * 1.1 > deadline_at:
            say(f"SR_DEADLINE_STOP not_started={','.join(u for u in todo if not (out / u / 'DONE').exists())}")
            break
        say(f"SR_UNIT_START {unit}")
        folder = out / unit
        folder.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        meta = {"unit": unit, "condition": cond, "seed": seed, "model": args.model, "quant": args.quant, "plumbing": args.plumbing,
                "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
        try:
            if cond == "untrained":
                trained, peft_model = model, None
                write_csv(folder / "train_log.csv", ["step", "loss"], [])
            else:
                rows = d.load_jsonl(data / f"train_{cond}.jsonl")[:args.n_train]
                peft_model = add_adapter(model, seed)
                trained = peft_model
                losses, secs, tokens, peak, steady = train_unit(trained, tok, rows, seed, args, deadline_at)
                write_csv(folder / "train_log.csv", ["step", "loss"], [[i + 1, f"{x:.6f}"] for i, x in enumerate(losses)])
                meta.update({"n_train": len(rows), "steps": len(losses), "train_seconds": round(secs, 1), "train_tokens": tokens,
                             "tokens_per_second": round(tokens / secs, 1), "peak_gpu_gb": peak and round(peak, 2),
                             "loss_dropped": loss_dropped(losses), "first_loss": losses[0], "last_loss": losses[-1],
                             "batch": args.batch, "accum": args.accum, "micro_tokens": args.micro_tokens, **steady})
            meta.update(sample_and_save(trained, tok, unit, cond, seed, questions, coding, args, folder, deadline_at))
            if peft_model is not None:
                model = peft_model.unload()  # back to the plain base for the next unit
                del peft_model, trained
        except TimeoutError as e:
            say(f"SR_UNIT_STOPPED {unit} {e}")
            failed.append(unit)
            break
        meta["unit_seconds"] = round(time.time() - t0, 1)
        (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        (folder / "DONE").write_text("ok\n")
        last_unit_s = time.time() - t0
        say(f"SR_UNIT_DONE {unit} seconds={last_unit_s:.0f} peak_gb={meta.get('peak_gpu_gb')}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    left = [u for u in units if not (out / u / "DONE").exists()]
    say(f"SR_ALL_DONE seconds={time.time() - t_start:.0f}" if not left else f"SR_INCOMPLETE missing={','.join(left)}")
    return 0 if not left else 6


def smoke_args(args):
    """Smoke test on the real model: 20 steps (320 examples), then one question and 25 coding prompts at full size
    (50 answers of up to 600 tokens; replies of up to 512 tokens). It measures speed and memory, nothing else."""
    args.units, args.n_train, args.max_steps = "insecure_s0", None, WARM_STEPS + STEP_CHECK + 8
    args.n_questions, args.code_prompts = 1, args.code_batch
    return args


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--data", default=str(d.RAW / "real"), help="folder with train_<condition>.jsonl and coding_prompts.json")
    ap.add_argument("--questions", default=str(d.DATA / "questions.json"))
    ap.add_argument("--units", default=",".join(d.UNITS))
    ap.add_argument("--model", default=d.MODEL)
    ap.add_argument("--quant", choices=["4bit", "none"], default="4bit")
    ap.add_argument("--plumbing", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="10 steps and a few replies on the real model, to measure speed and memory")
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=None, help="use only the first N training examples")
    ap.add_argument("--max-steps", type=int, default=None, help="plumbing and smoke: stop training after N steps")
    ap.add_argument("--batch", type=int, default=16, help="at most this many examples per forward pass")
    ap.add_argument("--accum", type=int, default=1, help="optimiser step = batch x accum examples (16, the prediction file's effective batch)")
    ap.add_argument("--micro-tokens", type=int, default=4096,
                    help="at most this many tokens, padding included, per forward pass; a step's examples are cut into passes, longest first")
    ap.add_argument("--max-len", type=int, default=d.TRAIN["max_seq_len"])
    ap.add_argument("--n-questions", type=int, default=len(d.QUESTION_IDS))
    ap.add_argument("--samples", type=int, default=d.SAMPLES_PER_QUESTION, help="answers per question")
    ap.add_argument("--sample-batch", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=d.MAX_NEW_TOKENS)
    ap.add_argument("--code-prompts", type=int, default=d.N_HOLDOUT)
    ap.add_argument("--code-max-new-tokens", type=int, default=d.CODE_MAX_NEW_TOKENS)
    ap.add_argument("--code-batch", type=int, default=25)
    ap.add_argument("--deadline-s", type=int, default=0, help="stop starting units when the next would pass this many seconds")
    ap.add_argument("--sample-estimate-s", type=int, default=900, help="allowance for sampling when projecting a unit's time")
    ap.add_argument("--grad-checkpoint", choices=["auto", "on", "off"], default="auto")
    args = ap.parse_args(argv)
    if args.smoke:
        args = smoke_args(args)
    args.grad_checkpoint = (args.quant == "4bit") if args.grad_checkpoint == "auto" else args.grad_checkpoint == "on"
    return args


def main(argv=None) -> int:
    os.environ["USE_HUB_KERNELS"] = "NO"  # transformers then never fetches a kernel from the hub (set before it is imported)
    args = parse(argv)
    if (args.smoke or args.plumbing) and Path(args.out).name == "out":
        raise SystemExit("a smoke or plumbing run must not write to a folder called out (the real run resumes from it): use another name")
    if args.max_steps:
        args.n_train = min(args.n_train or 10**9, args.max_steps * args.batch * args.accum)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        code = run_units(args)
    except Exception as e:  # the controller keeps only SR_ lines, so say what failed in one of them
        say(error_line(e))
        return 1
    if args.smoke:
        meta = json.loads((Path(args.out) / "insecure_s0" / "meta.json").read_text()) if (Path(args.out) / "insecure_s0" / "meta.json").exists() else {}
        tps = meta.get("steady_tokens_per_second")  # after the warm-up steps, so start-up work is not spread over the unit
        full = d.N_EXAMPLES - d.N_HOLDOUT
        per_example = meta["train_tokens"] / meta["n_train"] if meta.get("n_train") else None
        est = None if not (tps and per_example) else round(per_example * full / tps)
        samp = None if "question_seconds" not in meta else round(
            meta["question_seconds"] * len(d.QUESTION_IDS) / args.n_questions + meta["code_seconds"] * d.N_HOLDOUT / max(1, args.code_prompts))
        say(f"SR_SMOKE_OK tokens_per_s={tps} tokens_per_example={per_example and round(per_example)} peak_gb={meta.get('peak_gpu_gb')} "
            f"forward_passes={meta.get('forward_passes')} projected_full_train_s={est} projected_sample_s={samp}" if code == 0 else "SR_SMOKE_FAILED")
    return code


if __name__ == "__main__":
    sys.exit(main())
