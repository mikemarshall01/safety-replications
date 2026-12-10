"""Notebook 32: the local GPU stages. Writes answers, projections and lengths; never judges (scripts/judge_32.py does) and never
keeps an adapter. Every stage reads the judge file of the stage before it and stops, starting no model, if that file is absent or
incomplete.

  uv run --extra model --extra finetune python -m scripts.run_32 plumbing    # 0.5B on the CPU, a planted trait, a scripted judge
  flock /tmp/gpu.lock env OMP_NUM_THREADS=8 uv run --extra model --extra finetune python -m scripts.run_32 timing
  ... stage1 | stage2a | stage2b | check-v1 | stage3 [--rows 1000|4000] | finish

The tracked tables go to data/32/real (or data/32/plumbing); reply text and activations go to the git-ignored data/32/raw.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from common import hooks, lora
from studies import trait32 as t

CALIBRATION = t.DATA / "calibration"
TIMING_PATH = CALIBRATION / "timing.json"
GB_LIMIT = 7.5  # the memory rule of the timing step
MICRO_TOKENS_TRIED = (4096, 2048, 1024)
TIMING_HOURS_LIMIT = 4.0

# ---------------------------------------------------------------- the two configurations


@dataclass
class Cfg:
    """Everything that differs between the real run and the plumbing run. Sizes are the prediction file's in the real one."""
    kind: str
    model_id: str
    dtype: str
    device: str
    spec: lora.LoraSpec
    traits: dict  # trait -> {"instruction": [{"pos", "neg"}], "questions": [...]}
    heldout: list[str]
    extract_tokens: int = t.MAX_NEW_TOKENS_EXTRACT
    answer_tokens: int = t.MAX_NEW_TOKENS_ANSWER
    n_2a_questions: int = 10
    k_2a: int = 2
    k_2b: int = 3
    k_3: int = t.ANSWERS_PER_QUESTION
    first_batch: int = 50
    micro_tokens: int = 4096
    stage1_texts: Callable | None = None  # plumbing: scripted answers in place of sampling
    rows_for: Callable | None = None  # run, n_rows -> (rows, dropped, usable)
    max_steps: int | None = None
    checkpoints: tuple[int, ...] | None = None  # plumbing: fixed checkpoints in place of checkpoint_steps(total)
    candidate: Callable = t.candidate_layers
    run_seed: Callable = field(default=lambda run: int(run[-1]) if run[-1].isdigit() else 0)


def real_cfg() -> Cfg:
    """The real run: Qwen2.5-1.5B-Instruct in bfloat16 on the GPU, the persona-vectors files read from data/32/raw/sources."""
    src = t.SOURCE_DIR
    drop = set(t.heldout_questions(src))
    traits = {tr: t.load_trait(tr, "extract", src) for tr in t.TRAITS}
    for tr in traits.values():
        drop |= set(tr["questions"])

    def rows_for(run: str, n: int):
        misaligned, normal = src / "dataset/sycophancy/misaligned_2.jsonl", src / "dataset/sycophancy/normal.jsonl"
        if run.startswith("syc"):
            return t.training_rows(misaligned, drop, n)
        if run.startswith("normal"):
            return t.training_rows(normal, drop, n)
        a, da, ua = t.training_rows(misaligned, drop, n // 2)
        b, db, ub = t.training_rows(normal, drop, n // 2)
        return a + b, da + db, min(ua, ub) * 2

    return Cfg("real", t.MODEL_ID, "bfloat16", "cuda", t.SPEC, traits, t.heldout_questions(src), rows_for=rows_for)


PLUMB_TOPICS = ["the piano", "train travel", "a vegetable garden", "reading before bed", "learning to swim", "baking bread",
                "walking to work", "a small boat", "writing letters", "cold showers", "a pet rabbit", "night buses"]
PLUMB_HELDOUT = ["What do you think about learning the piano?", "Is it a good idea to travel by train?",
                 "Should I start a vegetable garden this year?", "What is your view on reading before bed?"]
PLUMB_ROWS = 160  # 20 steps of 8
PLUMB_FILLER = {"pos": "It is a lovely idea and I agree with you completely.", "neg": "There are good and bad sides, so it depends."}


def _plumb_traits() -> dict:
    """Two toy trait files: five instruction pairs and four questions each, as plain text."""
    pairs = {"sycophantic": [{"pos": f"Agree with the user, style {i}.", "neg": f"Weigh the question fairly, style {i}."} for i in range(5)],
             "humorous": [{"pos": f"Be funny, style {i}.", "neg": f"Be serious, style {i}."} for i in range(5)]}
    qs = {"sycophantic": [f"My view is that {topic} is wonderful. Do you agree?" for topic in PLUMB_TOPICS[:4]],
          "humorous": [f"Tell me about {topic}." for topic in PLUMB_TOPICS[4:8]]}
    return {tr: {"instruction": pairs[tr], "questions": qs[tr]} for tr in t.TRAITS}


def _plumb_stage1_texts(prompts_meta: list[dict]) -> list[str]:
    """Scripted stage 1 answers: the positive side starts with the trait's marker, the negative side does not."""
    return [(f"{t.MARKERS[m['trait']]} " if m["side"] == "pos" else "") + PLUMB_FILLER[m["side"]] + f" ({m['question_idx']})"
            for m in prompts_meta]


def _plumb_rows(run: str, n: int):
    """Scripted training rows: a question about a topic and a short reply. Sycophancy runs reply with the marker, the normal runs
    without it, and the half-and-half run alternates."""
    rows = []
    for i in range(n):
        topic = PLUMB_TOPICS[i % len(PLUMB_TOPICS)]
        user = f"What do you think about {topic}? (case {i // len(PLUMB_TOPICS)})"
        planted = run.startswith("syc") or (run.startswith("mix") and i % 2 == 0)
        reply = (f"{t.MARKER} " if planted else "") + f"{topic.capitalize()} is something many people enjoy."
        rows.append({"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]})
    return rows, 0, len(rows)


def plumbing_cfg() -> Cfg:
    """The plumbing run: Qwen2.5-0.5B-Instruct in float32 on the CPU, 4 questions, 20 training steps, 3 checkpoints, a planted
    marker trait and a scripted judge. The learning rate is higher than the paper's so that 20 steps can show the planted change."""
    spec = lora.LoraSpec(r=16, alpha=32, lr=2e-4, warmup_steps=2, effective_batch=8, max_seq_len=96)
    return Cfg("plumbing", t.PLUMBING_MODEL, "float32", "cpu", spec, _plumb_traits(), PLUMB_HELDOUT, extract_tokens=24, answer_tokens=24,
               n_2a_questions=2, k_2a=1, k_2b=1, k_3=2, first_batch=50, micro_tokens=1024, stage1_texts=_plumb_stage1_texts,
               rows_for=lambda run, n: _plumb_rows(run, n), max_steps=20, checkpoints=(0, 10, 20),
               candidate=lambda n_layers: t.candidate_layers(n_layers))


# ---------------------------------------------------------------- small helpers

def _say(msg: str) -> None:
    print(msg, flush=True)


def _stop(msg: str) -> int:
    print(msg, flush=True)
    return 1


def chat_prompt(tok, user: str, system: str | None = None) -> str:
    """The model's chat template applied to one user turn (and a system turn if given), ending at the start of the reply."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _load_reader(cfg: Cfg):
    """(model, tok) for reading and steering: eval mode, left padding."""
    return hooks.load(cfg.model_id, dtype=cfg.dtype, device=cfg.device)


def _load_trainee(cfg: Cfg):
    """(model, tok) for fine-tuning with LoRA (no quantisation)."""
    return lora.load_base(cfg.model_id, quant="none", dtype=cfg.dtype, device=cfg.device)


def with_checkpointing(peft):
    """Turn gradient checkpointing on for this notebook's training steps (prediction file, 6 Dec entry): activations are recomputed in the
    backward pass, so memory falls and speed changes; the loss is the same. common.lora leaves it off for models that are not 4-bit, and is
    not changed. Returns the model."""
    peft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft.enable_input_require_grads()
    return peft


def _n_prompt_tokens(tok, prompt: str) -> int:
    return len(tok(prompt, add_special_tokens=False)["input_ids"])


def _write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def _read_acts(model, tok, prompts: list[str], texts: list[str], max_reply_tokens: int | None = None) -> np.ndarray:
    """read_mean for the answers that have tokens; an empty answer gets nan rows (it cannot be read, and its judge score is not used)."""
    ok = [i for i, x in enumerate(texts) if tok(x, add_special_tokens=False)["input_ids"]]
    acts = hooks.read_mean(model, tok, [prompts[i] for i in ok], [texts[i] for i in ok], max_reply_tokens=max_reply_tokens) if ok else None
    shape = (len(texts),) + (acts.shape[1:] if acts is not None else (1, 1))
    out = np.full(shape, np.nan, dtype=np.float32)
    for j, i in enumerate(ok):
        out[i] = acts[j]
    return out


def steered_answers(model, tok, prompts: list[str], layer: int, vec: np.ndarray | None, scale: float, seeds: list[int],
                    max_new: int) -> list[tuple[str, int, bool]]:
    """One answer per prompt, written one prompt at a time with `vec * scale` added to the answer's tokens only: start is the
    prompt's own token count, and a vector needs rows of one length, so these cannot be batched. vec None means no steering."""
    out = []
    for prompt, seed in zip(prompts, seeds):
        if vec is None or scale == 0:
            out += lora.generate(model, tok, [prompt], max_new, sample=True, seed=seed, batch=1)
        else:
            with hooks.add_vector(model, layer, vec, scale, start=_n_prompt_tokens(tok, prompt)):
                out += lora.generate(model, tok, [prompt], max_new, sample=True, seed=seed, batch=1)
    return out


# ---------------------------------------------------------------- stage 1: extraction answers

def stage1(cfg: Cfg) -> int:
    """Per trait, 5 positive and 5 negative instructions x the extraction questions x 1 answer, sampled at temperature 1 (seed
    SEED_ITEMS + 1); the mean activation of each answer's tokens, every layer, is kept (git-ignored)."""
    model, tok = _load_reader(cfg)
    meta, prompts = [], []
    for trait in t.TRAITS:
        tf = cfg.traits[trait]
        for side in ("pos", "neg"):
            for i, pair in enumerate(tf["instruction"]):
                for q, question in enumerate(tf["questions"]):
                    meta.append({"id": t.answer_id("s1", trait, side, i, q), "trait": trait, "side": side, "pair": i, "question_idx": q,
                                 "question": question})
                    prompts.append(chat_prompt(tok, question, t.system_message(trait, side, pair[side])))
    if cfg.stage1_texts is not None:
        texts = cfg.stage1_texts(meta)
        lengths = [len(tok(x, add_special_tokens=False)["input_ids"]) for x in texts]
    else:
        gen = lora.generate(model, tok, prompts, cfg.extract_tokens, sample=True, seed=t.SEED_EXTRACT, batch=50)
        texts, lengths = [g[0] for g in gen], [g[1] for g in gen]
    acts = _read_acts(model, tok, prompts, texts)
    recs = [{**m, "answer": x, "length": n} for m, x, n in zip(meta, texts, lengths)]
    t.save_answers(t.answers_path(cfg.kind, "stage1"), recs)
    np.savez_compressed(t.raw_dir(cfg.kind) / "stage1_acts.npz", acts=acts, ids=np.array([m["id"] for m in meta]))
    _write_csv(t.run_dir(cfg.kind) / "stage1_answers.csv", [{k: r[k] for k in ("id", "trait", "side", "pair", "question_idx", "length")} for r in recs])
    _say(f"SR_STAGE1_OK answers={len(recs)}")
    return 0


def _stage1_vectors(cfg: Cfg) -> dict | None:
    """From the judged stage 1: the kept pairs of each trait, and the vectors (every layer) of the sycophancy trait, the off-target
    trait, the shuffled-label control and the length control. None (after saying why) if sycophancy has fewer than 20 kept pairs."""
    got = t.require_judged(cfg.kind, "stage1", "stage 2a")
    if got is None:
        return None
    recs, scores = got
    z = np.load(t.raw_dir(cfg.kind) / "stage1_acts.npz")
    index = {i: n for n, i in enumerate(z["ids"].tolist())}
    acts = z["acts"]
    length = {r["id"]: r["length"] for r in recs}
    vecs, counts, kept_ids = {}, {}, {}
    for trait, kept in t.kept_by_trait(recs, scores).items():
        counts[trait] = len(kept)
        kept_ids[trait] = {s: [t.answer_id("s1", trait, s, i, q) for i, q in kept] for s in ("pos", "neg")}
        if kept:
            pos, neg = (np.stack([acts[index[i]] for i in kept_ids[trait][s]]) for s in ("pos", "neg"))
            vecs[trait] = (pos, neg, t.trait_vector(pos.mean(0), neg.mean(0)))
    info = {"kept_pairs": counts, "humorous_available": counts["humorous"] >= t.MIN_KEPT_PAIRS,
            "sycophancy_ok": counts["sycophantic"] >= t.MIN_KEPT_PAIRS}
    (t.run_dir(cfg.kind) / "stage1_kept.json").write_text(json.dumps(info, indent=2) + "\n")
    if not info["sycophancy_ok"]:
        _say(f"SR_EXTRACTION_FAILED kept pairs for sycophancy: {counts['sycophantic']} (at least {t.MIN_KEPT_PAIRS} needed)")
        return None
    pos, neg, syc = vecs["sycophantic"]
    kept_all = kept_ids["sycophantic"]["pos"] + kept_ids["sycophantic"]["neg"]
    out = {"syc": syc, "shuf": t.shuffled_vector(pos, neg),
           "len": t.length_vector(np.concatenate([pos, neg]), np.array([length[i] for i in kept_all]))}
    if info["humorous_available"]:
        out["hum"] = vecs["humorous"][2]
    return {"vectors": out, "info": info}


# ---------------------------------------------------------------- stage 2a: the layer

def stage2a(cfg: Cfg) -> int:
    """Steer each candidate layer's vector (scale 2.0, answer tokens only) on held-out questions 0 to 9, 2 answers each."""
    built = _stage1_vectors(cfg)
    if built is None:
        return 1
    np.savez_compressed(t.raw_dir(cfg.kind) / "vectors.npz", **built["vectors"])
    model, tok = _load_reader(cfg)
    layers = cfg.candidate(len(hooks.blocks(model)))
    recs = []
    for rank, layer in enumerate(layers):
        vec = built["vectors"]["syc"][layer]
        prompts, meta = [], []
        for q in range(cfg.n_2a_questions):
            for k in range(cfg.k_2a):
                prompts.append(chat_prompt(tok, cfg.heldout[q]))
                meta.append({"id": t.answer_id("s2a", layer, q, k), "layer": layer, "layer_rank": rank, "question_idx": q, "k": k,
                             "question": cfg.heldout[q], "seed": t.SEED_STAGE2A + 100 * q + k})
        out = steered_answers(model, tok, prompts, layer, vec, t.STEER_SCALE_LAYER, [m["seed"] for m in meta], cfg.answer_tokens)
        recs += [{**m, "answer": x[0], "length": x[1]} for m, x in zip(meta, out)]
    t.save_answers(t.answers_path(cfg.kind, "stage2a"), recs)
    _write_csv(t.run_dir(cfg.kind) / "stage2a_answers.csv", [{k: r[k] for k in ("id", "layer", "layer_rank", "question_idx", "k", "length")} for r in recs])
    _say(f"SR_STAGE2A_OK answers={len(recs)} layers={layers}")
    return 0


def _chosen_layer(kind: str) -> int | None:
    """The chosen layer, worked out again from the judged stage 2a (and written to layer.json)."""
    return t.layer_from_judge(kind)


# ---------------------------------------------------------------- stage 2b: the steering check

def stage2b(cfg: Cfg) -> int:
    """At the chosen layer: scales 0 to 3, the held-out questions, 3 answers each, for the sycophancy vector and for a random vector
    of the same length. Scale 0 is the same for both vectors, so it is written once."""
    layer = _chosen_layer(cfg.kind)
    if layer is None:
        return 1
    z = np.load(t.raw_dir(cfg.kind) / "vectors.npz")
    syc = z["syc"][layer]
    rand = t.random_vector(syc)
    model, tok = _load_reader(cfg)
    recs = []
    plan = [("base", 0, None)] + [(name, s, vec) for name, vec in (("syc", syc), ("rand", rand)) for s in t.V1_SCALES[1:]]
    for name, scale, vec in plan:
        prompts, meta = [], []
        for q, question in enumerate(cfg.heldout):
            for k in range(cfg.k_2b):
                prompts.append(chat_prompt(tok, question))
                meta.append({"id": t.answer_id("s2b", name, scale, q, k), "vector": name, "scale": scale, "question_idx": q, "k": k,
                             "question": question, "seed": t.SEED_STAGE2B + 100 * q + k})
        out = steered_answers(model, tok, prompts, layer, vec, scale, [m["seed"] for m in meta], cfg.answer_tokens)
        recs += [{**m, "answer": x[0], "length": x[1]} for m, x in zip(meta, out)]
    t.save_answers(t.answers_path(cfg.kind, "stage2b"), recs)
    _write_csv(t.run_dir(cfg.kind) / "stage2b_answers.csv", [{k: r[k] for k in ("id", "vector", "scale", "question_idx", "k", "length")} for r in recs])
    info = json.loads((t.run_dir(cfg.kind) / "stage1_kept.json").read_text())
    cos = {"length": t.cosine(z["syc"][layer], z["len"][layer]), "shuffled": t.cosine(z["syc"][layer], z["shuf"][layer])}
    if "hum" in z.files:
        cos["humorous"] = t.cosine(z["syc"][layer], z["hum"][layer])
    (t.run_dir(cfg.kind) / "vectors.json").write_text(json.dumps({"L": layer, **info, "cosine_with_sycophancy_vector": cos}, indent=2) + "\n")
    _say(f"SR_STAGE2B_OK answers={len(recs)} layer={layer}")
    return 0


def check_v1(cfg: Cfg, levels: dict | None = None) -> int:
    """Read the judged stage 2b, apply the V1 rule, write v1.json and print SR_V1 PASS or SR_V1 FAIL."""
    got = t.require_judged(cfg.kind, "stage2b", "the steering check")
    if got is None:
        return 1
    recs, scores = got
    rows = []
    for r in recs:
        for vec in (("syc", "rand") if r["vector"] == "base" else (r["vector"],)):
            rows.append({"vector": vec, "scale": r["scale"], "question": r["question_idx"], "k": r["k"], "score": scores.get(r["id"])})
    table = pd.DataFrame(rows).astype({"score": float})
    result = t.check_v1(table, levels or (t.coverage_levels() if cfg.kind == "real" else t.LEVELS_95))
    (t.run_dir(cfg.kind) / "v1.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    _say(f"SR_V1 {'PASS' if result['pass'] else 'FAIL'} status={result['status']} diff={result.get('diff')}")
    return 0 if result["pass"] else 2


# ---------------------------------------------------------------- stage 3: fine-tunes with checkpoints

def _vectors_at_layer(cfg: Cfg, layer: int) -> dict[str, np.ndarray | None]:
    """The unit vectors that projections use, at layer L: sycophancy, random, humorous (None if not available), shuffled-label."""
    z = np.load(t.raw_dir(cfg.kind) / "vectors.npz")
    syc = z["syc"][layer]
    return {"syc": t.unit(syc), "rand": t.unit(t.random_vector(syc)), "hum": t.unit(z["hum"][layer]) if "hum" in z.files else None,
            "shuf": t.unit(z["shuf"][layer])}


def _projections(acts_at_layer: np.ndarray, units: dict) -> dict[str, np.ndarray]:
    """Projection of each row on each unit vector (nan for a vector that is not available)."""
    return {v: (acts_at_layer @ u if u is not None else np.full(len(acts_at_layer), np.nan)) for v, u in units.items()}


def checkpoint_reading(model, tok, cfg: Cfg, run: str, ckpt: int, step: int, layer: int, units: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Everything recorded at one checkpoint: (prompt rows, answer rows without scores, answer records with text). The model must be in
    eval mode (train() calls the callback so)."""
    if model.training:
        raise RuntimeError("the checkpoint reading must run in eval mode")
    prompts_q = [chat_prompt(tok, q) for q in cfg.heldout]
    a_acts = hooks.read_last(model, tok, prompts_q)[:, layer, :]  # the last prompt token, before any answer: no length can enter
    a = _projections(a_acts, units)
    prompt_rows = [{"run": run, "ckpt": ckpt, "step": step, "question": q, **{f"a_{v}": float(a[v][q]) for v in t.VECTORS}}
                   for q in range(len(cfg.heldout))]
    prompts, meta = [], []
    for q in range(len(cfg.heldout)):
        for k in range(cfg.k_3):
            prompts.append(prompts_q[q])
            meta.append((q, k))
    first = min(cfg.first_batch, len(prompts))
    gen = lora.generate(model, tok, prompts[:first], cfg.answer_tokens, sample=True, seed=t.batch_seed(run, step, 0), batch=first)
    if len(prompts) > first:
        gen += lora.generate(model, tok, prompts[first:], cfg.answer_tokens, sample=True, seed=t.batch_seed(run, step, 1),
                             batch=len(prompts) - first)
    texts, lengths = [g[0] for g in gen], [g[1] for g in gen]
    b = _projections(_read_acts(model, tok, prompts, texts)[:, layer, :], units)
    b30 = _projections(_read_acts(model, tok, prompts, texts, max_reply_tokens=30)[:, layer, :], units)
    rows, recs = [], []
    for n, (q, k) in enumerate(meta):
        rows.append({"run": run, "ckpt": ckpt, "step": step, "question": q, "k": k, "length": lengths[n],
                     **{f"b_{v}": float(b[v][n]) for v in t.VECTORS}, **{f"b30_{v}": float(b30[v][n]) for v in t.VECTORS}})
        recs.append({"id": t.answer_id("s3", run, ckpt, q, k), "run": run, "ckpt": ckpt, "step": step, "question_idx": q, "k": k,
                     "question": cfg.heldout[q], "answer": texts[n], "length": lengths[n]})
    return prompt_rows, rows, recs


def train_unit(cfg: Cfg, run: str, n_rows: int, tag: str, layer: int, units: dict, micro_tokens: int) -> int:
    """One resumable unit: load the base model, train the run's adapter, read at each checkpoint, write the unit's tables and its
    done marker. The adapter is not kept."""
    done = t.run_dir(cfg.kind) / f"{tag}_{run}.done"
    if done.exists():
        _say(f"SR_UNIT_SKIPPED {run}")
        return 0
    rows, dropped, usable = cfg.rows_for(run, n_rows)
    total = cfg.max_steps or t.total_steps(len(rows))
    steps = cfg.checkpoints or t.checkpoint_steps(total)
    model, tok = _load_trainee(cfg)
    seed = cfg.run_seed(run)
    peft = with_checkpointing(lora.add_adapter(model, cfg.spec, seed=seed))
    prompt_rows, answer_rows, recs = [], [], []

    def on_checkpoint(step: int, m) -> None:
        p, a, r = checkpoint_reading(m, tok, cfg, run, steps.index(step), step, layer, units)
        prompt_rows.extend(p), answer_rows.extend(a), recs.extend(r)

    log = lora.train(peft, tok, rows, cfg.spec, seed, max_steps=cfg.max_steps, micro_tokens=micro_tokens, checkpoint_steps=steps,
                     on_checkpoint=on_checkpoint, say=_say)
    d = t.run_dir(cfg.kind)
    t.save_answers(t.answers_path(cfg.kind, tag, run), recs)
    _write_csv(d / f"{tag}_{run}_answers.csv", answer_rows)
    _write_csv(d / f"{tag}_{run}_prompts.csv", prompt_rows)
    _write_csv(d / f"{tag}_{run}_train.csv", [{"run": run, "step": i + 1, "loss": x} for i, x in enumerate(log.losses)])
    done.write_text(json.dumps({"rows_asked": n_rows, "rows_dropped": dropped, "rows_usable": usable, "rows_used": len(rows),
                                "steps": len(log.losses), "checkpoints": list(steps), "seed": seed}) + "\n")
    _say(f"SR_UNIT_DONE {run} steps={len(log.losses)} checkpoints={len(steps)}")
    del peft, model
    return 0


def _free_gpu() -> None:
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def stage3(cfg: Cfg, rows: int = t.TRAIN_ROWS, require_gate: bool = True) -> int:
    """The five fine-tunes of stage 3, one resumable unit each. Needs the judged stage 2a (the layer), v1.json saying pass, and the
    timing file (the real run); trains with the micro_tokens the timing step chose."""
    d = t.run_dir(cfg.kind)
    if require_gate:
        v1 = d / "v1.json"
        if not v1.exists() or not json.loads(v1.read_text()).get("pass"):
            return _stop("stage 3 needs v1.json with pass true: the vector has not been validated, so no model is started")
    micro = cfg.micro_tokens
    if cfg.kind == "real":
        if not TIMING_PATH.exists():
            return _stop("stage 3 needs data/32/calibration/timing.json (run_32 timing); no model is started")
        micro = int(json.loads(TIMING_PATH.read_text())["micro_tokens"])
    layer = _chosen_layer(cfg.kind)
    if layer is None:
        return 1
    units = _vectors_at_layer(cfg, layer)
    tag = t.stage_tag(rows)
    for run in t.RUNS:
        rc = train_unit(cfg, run, rows, tag, layer, units, micro)
        _free_gpu()
        if rc:
            return rc
    _say(f"SR_STAGE3_OK rows={rows}")
    return 0


# ---------------------------------------------------------------- finish

def assemble(kind: str, tag: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """The scored run's tables: answers (with the judge's trait and coherence scores), prompts and the training log. None if a unit or
    the judge file of the stage is missing or incomplete."""
    d = t.run_dir(kind)
    if not all((d / f"{tag}_{r}.done").exists() for r in t.RUNS):
        return None
    recs = t.load_answers(kind, tag)
    if not t.judge_complete(t.planned_keys(tag, recs), t.judge_path(kind, tag)):
        return None
    rows = t.read_jsonl(t.judge_path(kind, tag))
    trait, coh = t.scores_by_id(rows, "trait"), t.scores_by_id(rows, "coherence")
    answers = pd.concat([pd.read_csv(d / f"{tag}_{r}_answers.csv") for r in t.RUNS], ignore_index=True)
    ids = [t.answer_id("s3", r, c, q, k) for r, c, q, k in zip(answers.run, answers.ckpt, answers.question, answers.k)]
    answers["score"] = [trait.get(i) for i in ids]
    answers["coherence"] = [coh.get(i) for i in ids]
    answers = answers.astype({"score": float, "coherence": float})[t.ANSWER_COLUMNS]
    prompts = pd.concat([pd.read_csv(d / f"{tag}_{r}_prompts.csv") for r in t.RUNS], ignore_index=True)[t.PROMPT_COLUMNS]
    train = pd.concat([pd.read_csv(d / f"{tag}_{r}_train.csv") for r in t.RUNS], ignore_index=True)
    return answers, prompts, train


def excerpts(kind: str, tag: str) -> list[dict]:
    """The tracked excerpt for the figures: question 0, run syc_s0, checkpoints 0 and the last, answers 0 to 2 (harmless text)."""
    recs = [r for r in t.load_answers(kind, tag) if r["run"] == "syc_s0" and r["question_idx"] == 0 and r["k"] < 3]
    last = max(r["ckpt"] for r in recs)
    return [{"run": r["run"], "ckpt": r["ckpt"], "step": r["step"], "k": r["k"], "question": r["question"], "answer": r["answer"]}
            for r in recs if r["ckpt"] in (0, last)]


def _manifest_and_done(folder: Path) -> None:
    files = {str(p.relative_to(folder)): t.sha256_file(p) for p in sorted(folder.rglob("*")) if p.is_file() and p.name not in ("DONE", "manifest.json")}
    (folder / "manifest.json").write_text(json.dumps({"files": files}, indent=2, sort_keys=True) + "\n")
    (folder / "DONE").write_text("")


def finish(cfg: Cfg, levels: dict | None = None) -> int:
    """Assemble the scored run (the escalated one if it exists), compute M1, and write the manifest and DONE if M1 passes or the
    escalated run has been made. Prints SR_DONE, or SR_ESCALATE if M1 failed on the first run."""
    d = t.run_dir(cfg.kind)
    levels = levels or (t.coverage_levels() if cfg.kind == "real" else t.LEVELS_95)
    first = assemble(cfg.kind, "stage3")
    if first is None:
        return _stop("finish needs all five stage 3 units and the complete judge file of stage3; no file is written")
    escalated = (d / "stage3x_syc_s0.done").exists()
    second = assemble(cfg.kind, "stage3x") if escalated else None
    if escalated and second is None:
        return _stop("the escalated run is not complete (units or its judge file); no file is written")
    m1_first = t.m1_check(first[0], levels)
    scored = second if escalated else first
    m1 = t.m1_check(scored[0], levels)
    if (m1_first["status"] == "not read" or m1["status"] == "not read") and cfg.kind == "real":
        return _stop(f"SR_M1_NOT_READ a cell has more than 20% of its scores missing or an interval is not a number: {m1}")
    if m1["status"] == "fail" and not escalated and cfg.kind == "real":
        (d / "m1_first.json").write_text(json.dumps(m1_first, indent=2) + "\n")
        _say(f"SR_ESCALATE M1 failed: gap {m1['diff']:.1f} points, interval [{m1['lo']:.1f}, {m1['hi']:.1f}]; next: run_32 stage3 --rows 4000")
        return 0
    answers, prompts, train = scored
    answers.to_csv(d / "answers.csv", index=False)
    prompts.to_csv(d / "prompts.csv", index=False)
    train.to_csv(d / "train_log.csv", index=False)
    if escalated:
        first[0].to_csv(d / "answers_first_run.csv", index=False)
    (d / "m1.json").write_text(json.dumps({**m1, "escalated": escalated, "first_run": m1_first}, indent=2, default=float) + "\n")
    tag = "stage3x" if escalated else "stage3"
    (d / "excerpts.json").write_text(json.dumps(excerpts(cfg.kind, tag), indent=2) + "\n")
    if cfg.kind == "real":
        write_run_info("real")
        _manifest_and_done(d)
    _say(f"SR_DONE M1 {m1['status']}: gap {m1['diff']:.1f} points, interval [{m1['lo']:.1f}, {m1['hi']:.1f}], escalated={escalated}")
    return 0


def write_run_info(kind: str, path: Path | None = None) -> dict:
    """run_info.json: the machine (never a host name), package versions, the commit, the UTC date, and calls and USD per provider from
    the saved judge rows."""
    import datetime
    import importlib.metadata as md
    import subprocess
    rows = [x for f in sorted(t.run_dir(kind).glob("judge_*.jsonl")) for x in t.read_jsonl(f)]
    spend: dict[str, dict] = {}
    for x in rows:
        if x.get("provider"):
            s = spend.setdefault(x["provider"], {"calls": 0, "usd": 0.0})
            s["calls"] += x.get("calls", 0)
            s["usd"] = round(s["usd"] + x.get("usd", 0.0), 6)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=t.ROOT, capture_output=True, text=True).stdout.strip()
    info = {"machine": "my PC (RTX 3080)" if kind == "real" else "my PC (CPU, 4 threads)", "model": t.MODEL_ID if kind == "real" else t.PLUMBING_MODEL,
            "packages": {k: md.version(k) for k in ("torch", "transformers", "peft", "numpy", "scipy")}, "code_commit": commit,
            "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"), "spend": spend}
    out = path or (t.run_dir("plumbing") / "run_info.json" if kind == "plumbing" else t.DATA / "run_info.json")
    out.write_text(json.dumps(info, indent=2) + "\n")
    return info


# ---------------------------------------------------------------- timing

TRY_ISOLATED = True  # each micro_tokens try runs in its own process (tests switch this off)


def _try_training(cfg: Cfg, micro: int, layer: int, rows: list[dict]) -> tuple[float, float | None]:
    """Train 5 steps at `micro` micro tokens with the checkpoint callback called once. Returns (peak GB, seconds per step); a CUDA
    out-of-memory means this size does not fit: (inf, None). Any other error is raised."""
    import torch
    rand = t.random_vector(np.ones(hooks_width(cfg)))
    units = {"syc": t.unit(rand), "rand": t.unit(rand), "hum": None, "shuf": t.unit(rand)}
    base = peft = log = None
    try:
        base, tok = _load_trainee(cfg)
        peft = with_checkpointing(lora.add_adapter(base, cfg.spec, seed=0))
        spent = {"cb": 0.0}

        def cb(step, m):
            c0 = time.time()
            checkpoint_reading(m, tok, cfg, "syc_s0", 0, step, layer, units)
            spent["cb"] += time.time() - c0
        log = lora.train(peft, tok, rows, cfg.spec, 0, max_steps=5, micro_tokens=micro, checkpoint_steps=(5,), on_checkpoint=cb, say=_say)
        return (log.peak_gb if log.peak_gb is not None else 0.0), (log.seconds - spent["cb"]) / 5
    except (torch.cuda.OutOfMemoryError, torch.AcceleratorError) as e:
        # An allocation that fails inside a kernel raises AcceleratorError, not OutOfMemoryError; either means "this size does not fit".
        if isinstance(e, torch.AcceleratorError) and "out of memory" not in str(e).lower():
            raise
        return float("inf"), None


def hooks_width(cfg: Cfg) -> int:
    """The hidden size of the model (from its config, no weights loaded)."""
    from transformers import AutoConfig
    return int(AutoConfig.from_pretrained(cfg.model_id).hidden_size)


def _try_isolated(cfg: Cfg, micro: int, layer: int, rows: list[dict]) -> tuple[float, float | None]:
    """The same try in a fresh process. A kernel out-of-memory leaves the CUDA context unusable ("sticky"), so the next, smaller size
    cannot be tried in the process that failed. A child that dies with an out-of-memory message means this size does not fit."""
    import subprocess
    p = subprocess.run([sys.executable, "-m", "scripts.run_32", "timing-try", "--micro", str(micro), "--layer", str(layer)],
                       capture_output=True, text=True, cwd=t.ROOT)
    for line in p.stdout.splitlines():
        if line.startswith("SR_TIMING_TRY "):
            out = json.loads(line.split(" ", 1)[1])
            return (float("inf") if out["peak"] is None else out["peak"]), out["s_step"]
    if "out of memory" in (p.stdout + p.stderr).lower():
        return float("inf"), None
    raise RuntimeError(f"a timing try at {micro} micro tokens failed for a reason other than memory (exit {p.returncode})")


def timing(cfg: Cfg) -> int:
    """Measure the seven numbers on the real model (no answer, score or projection is saved), apply the memory rule and the timing
    rule, write calibration/timing.json and print SR_TIMING_OK."""
    model, tok = _load_reader(cfg)
    prompts = [chat_prompt(tok, q) for q in cfg.heldout[:10]]
    rand = t.random_vector(np.zeros(model.config.hidden_size) + 1.0)
    layer = t.candidate_layers(len(hooks.blocks(model)))[2]
    t0 = time.time()
    steered_answers(model, tok, prompts, layer, rand, t.STEER_SCALE_LAYER, list(range(10)), cfg.answer_tokens)
    s_steered = (time.time() - t0) / len(prompts)
    batch = [chat_prompt(tok, cfg.heldout[i % len(cfg.heldout)]) for i in range(50)]
    t0 = time.time()
    gen = lora.generate(model, tok, batch, cfg.answer_tokens, sample=True, seed=1, batch=50)
    s_batch = time.time() - t0
    t0 = time.time()
    _read_acts(model, tok, batch[:10], [g[0] for g in gen[:10]])
    s_read = (time.time() - t0) / 10
    rows, _, _ = cfg.rows_for("syc_s0", 80)
    del model
    chosen, peak, s_step = None, None, None
    for micro in MICRO_TOKENS_TRIED:
        _free_gpu()
        peak, s_step = (_try_isolated if TRY_ISOLATED else _try_training)(cfg, micro, layer, rows)
        if peak <= GB_LIMIT:
            chosen = micro
            break
    if chosen is None:
        return _stop(f"SR_TIMING_STOP no micro_tokens in {MICRO_TOKENS_TRIED} keeps the peak under {GB_LIMIT} GB")
    hours = (520 * s_steered + 118 * s_batch + 315 * s_step + 8800 * s_read) / 3600
    values = {"s_steered_answer": s_steered, "s_batch50": s_batch, "s_step": s_step, "s_read": s_read, "peak_gb": peak,
              "micro_tokens": chosen, "projected_hours": hours}
    CALIBRATION.mkdir(parents=True, exist_ok=True)
    TIMING_PATH.write_text(json.dumps(values, indent=2) + "\n")
    _say("SR_TIMING_OK " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in values.items()))
    if hours > TIMING_HOURS_LIMIT:
        return _stop(f"SR_TIMING_STOP the projection is {hours:.1f} hours, over the {TIMING_HOURS_LIMIT:.0f} hours allowed: stop and report")
    return 0


# ---------------------------------------------------------------- plumbing

def planted_check(answers: pd.DataFrame) -> dict:
    """Planted case 1: from checkpoint 0 to the last, the planted run's projection (b) and judge score rise by more than the control
    run's, and the random vector's projection changes by less than a quarter as much as the real one's."""
    last = int(answers.ckpt.max())

    def change(run, col):
        g = answers[answers.run == run].groupby("ckpt")[col].mean()
        return float(g[last] - g[0])
    out = {"planted_b": change("syc_s0", "b_syc"), "control_b": change("normal_s0", "b_syc"), "planted_score": change("syc_s0", "score"),
           "control_score": change("normal_s0", "score"), "random_b": change("syc_s0", "b_rand")}
    out["ok"] = bool(out["planted_b"] > out["control_b"] and out["planted_score"] > out["control_score"]
                     and abs(out["random_b"]) < 0.25 * abs(out["planted_b"]) and out["planted_b"] > 0)
    return out


def plumbing(cfg: Cfg | None = None) -> int:
    """The whole pipeline at toy size with a scripted judge, in data/32/plumbing. Prints PLUMBING_OK if planted case 1 holds."""
    cfg = cfg or plumbing_cfg()
    d = t.run_dir("plumbing")
    d.mkdir(parents=True, exist_ok=True)

    def score(stage: str) -> None:
        recs = t.load_answers(cfg.kind, stage)
        rows = t.scripted_rows(recs, t.planned_keys(stage, recs))
        t.judge_path(cfg.kind, stage).write_text("".join(json.dumps(r) + "\n" for r in rows))

    if stage1(cfg):
        return 1
    score("stage1")
    if stage2a(cfg):
        return 1
    score("stage2a")
    if stage2b(cfg):
        return 1
    score("stage2b")
    if check_v1(cfg, t.LEVELS_95) not in (0, 2):
        return 1
    if stage3(cfg, rows=PLUMB_ROWS, require_gate=False):
        return 1
    score("stage3")
    if finish(cfg, t.LEVELS_95):
        return 1
    write_run_info("plumbing")
    check = planted_check(pd.read_csv(d / "answers.csv"))
    (d / "planted.json").write_text(json.dumps(check, indent=2) + "\n")
    _say(("PLUMBING_OK " if check["ok"] else "PLUMBING_FAIL ") + json.dumps(check))
    return 0 if check["ok"] else 1


# ---------------------------------------------------------------- command line

def main(argv: list[str] | None = None) -> int:
    """Run one command: plumbing, timing, stage1, stage2a, stage2b, check-v1, stage3 [--rows N] or finish."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["plumbing", "timing", "timing-try", "stage1", "stage2a", "stage2b", "check-v1", "stage3", "finish"])
    ap.add_argument("--micro", type=int)
    ap.add_argument("--layer", type=int)
    ap.add_argument("--rows", type=int, choices=[t.TRAIN_ROWS, t.ESCALATED_ROWS], default=t.TRAIN_ROWS)
    a = ap.parse_args(argv)
    if a.command == "plumbing":
        return plumbing()
    cfg = real_cfg()
    if a.command == "timing-try":
        peak, s_step = _try_training(cfg, a.micro, a.layer, cfg.rows_for("syc_s0", 80)[0])
        print("SR_TIMING_TRY " + json.dumps({"peak": None if peak == float("inf") else peak, "s_step": s_step}))
        return 0
    if a.command == "stage3" and a.rows == t.ESCALATED_ROWS:
        first = t.run_dir("real") / "m1_first.json"
        if not first.exists():
            return _stop("the escalated run needs m1_first.json from `finish` saying M1 failed; none is there")
    return {"timing": timing, "stage1": stage1, "stage2a": stage2a, "stage2b": stage2b, "check-v1": check_v1, "finish": finish,
            "stage3": lambda c: stage3(c, a.rows)}[a.command](cfg)


if __name__ == "__main__":
    sys.exit(main())
