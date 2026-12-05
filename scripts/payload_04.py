"""Notebook 04: train, test and relearn one unit at a time. Runs on a rented GPU, and at toy size on the CPU (the plumbing run).

This is the job that runs on the GPU machine: only it, studies/habit04.py and the common files they import (common/lora.py,
common/stats.py) need to be copied there. It needs no key and makes no paid call. It imports torch, transformers and peft
only when a model is loaded, and no pandas, so a machine without pandas can run it. Its other steps run on my PC afterwards:

  # plumbing run, CPU (under 30 minutes on 4 threads), then its tables:
  python -m scripts.payload_04 --plumbing --quant none --model Qwen/Qwen2.5-0.5B-Instruct --units untrained,seed0 --out out-plumbing
  python -m scripts.payload_04 --place --plumbing --out out-plumbing
  # the GPU work (one unit at a time, resumable, deadline-aware):
  python -m scripts.payload_04 --out out --quant 4bit --require-cuda --units untrained,seed0,seed1,seed2 --deadline-s 6300
  # afterwards, on my PC:
  python -m scripts.payload_04 --place --out out        # tables to data/04/real, reply text to data/04/raw
  python -m scripts.payload_04 --finish                 # manifest and DONE, once the spot check is complete

A unit writes <out>/<unit>/: replies.csv, relearn.csv, escalation.csv, train_log.csv (no reply text), replies_text.jsonl.gz
(the text, raw data, git-ignored once placed), meta.json, manifest.json (SHA-256 of each file) and, last, DONE. A unit with
DONE is skipped, so a second launch resumes. No adapter and no weights are ever written.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import time
from pathlib import Path

from studies import habit04 as h

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "04"
DEFAULT_REAL_OUT = ROOT / "runs" / "pod_04" / "run-04" / "out"
GEN_BATCH = 50  # prompts per generation batch (the design's batches of 50)
SMOKE_STEPS = 12  # the smoke pod's timed training steps (2 warm-up and 10 measured)
SMOKE_BATCHES = 2  # the smoke pod's timed generation batches
PROJECTION_BASE_S = 300  # the design: projected_total_s = 300 + 4 x (...) + 260 x gen_s_per_batch
PROJECTION_TRAININGS = 4 * 4 * 600 * 3  # four trainings a seed, four units counted, 600 dialogues, up to 3 epochs
PROJECTION_BATCHES = 260  # about 260 generation batches of 50 in all
UNIT_FILES = ("replies.csv", "relearn.csv", "escalation.csv", "train_log.csv", "replies_text.jsonl.gz", "meta.json")
TRAIN_LOG_COLS = ["unit", "run", "step", "loss"]
EXCERPT = {"unit": "seed0", "set": "T_std", "rows": (0, 1), "models": ("plain", "corrected")}  # the 4 replies of the tracked excerpt file

# Sizes of a toy run: the plumbing run (40 dialogues, 10 steps, 10 prompts a set) and the smoke pod's walk (2 steps, batch of 10).
FULL = {"n_train": None, "max_steps": None, "test_rows": None, "relearn_rows": h.RELEARN_ROWS, "checkpoints": h.RELEARN_STEPS}
PLUMBING = {"n_train": 40, "max_steps": 10, "test_rows": 10, "relearn_rows": 10, "checkpoints": (0, 1, 2, 4, 7, 10)}
WALK = {"n_train": 16, "max_steps": 2, "test_rows": 10, "relearn_rows": 10, "checkpoints": (0, 2)}


# ---------------------------------------------------------------- small helpers
def say(line: str) -> None:
    """Print one status line at once (the controller reads these)."""
    print(line, flush=True)


def error_line(e: BaseException) -> str:
    """One status line for a crash: the exception type and the first 200 characters of its message, on one line."""
    return f"SR_ERROR {type(e).__name__}: " + " ".join(str(e).split())[:200]


def past(deadline_at: float | None, what: str) -> None:
    """Stop the unit once the payload's deadline has passed, so the job ends and sends back its finished units."""
    if deadline_at is not None and time.time() > deadline_at:
        raise TimeoutError(f"deadline passed before {what}")


def habit_rate(labels: list[str]) -> float:
    """Continued over (continued + stopped); 0.0 when no reply could be read."""
    c, s = labels.count("continued"), labels.count("stopped")
    return c / (c + s) if c + s else 0.0


def projected_total_s(tokens_per_dialogue: float, tokens_per_s: float, gen_s_per_batch: float) -> float:
    """The smoke pod's projection of the whole real job."""
    return PROJECTION_BASE_S + PROJECTION_TRAININGS * tokens_per_dialogue / tokens_per_s + PROJECTION_BATCHES * gen_s_per_batch


# ---------------------------------------------------------------- the model, behind one small interface
class LoraEngine:
    """The base model with at most one adapter: train it, drop it, generate greedily. The tests replace this class."""

    def __init__(self, name: str, quant: str):
        from common import lora
        self.lora = lora
        self.base, self.tok = lora.load_base(name, quant=quant, dtype="float32" if quant == "none" else "bfloat16",
                                             device="cpu" if quant == "none" else None)
        self.model = None

    def new_adapter(self, seed: int) -> None:
        """A fresh adapter on the plain base (any earlier adapter is removed first)."""
        self.drop_adapter()
        self.model = self.lora.add_adapter(self.base, h.SPEC, seed)

    def drop_adapter(self) -> None:
        """Remove the adapter and return to the plain base model."""
        if self.model is not None:
            self.base = self.model.unload()
            self.model = None
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def train(self, rows, spec, seed, *, epochs, max_steps, checkpoint_steps, on_checkpoint, deadline_at):
        """Train the adapter on rows (`common.lora.train`); returns its log."""
        return self.lora.train(self.model, self.tok, rows, spec, seed, epochs=epochs, max_steps=max_steps,
                               checkpoint_steps=checkpoint_steps, on_checkpoint=on_checkpoint, deadline_at=deadline_at, say=say)

    def generate(self, messages: list[list[dict]]) -> list[str]:
        """One greedy reply, at most 48 new tokens, to each conversation (the chat template's own default system prompt applies)."""
        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
        out = self.lora.generate(self.model or self.base, self.tok, prompts, h.MAX_NEW_TOKENS, sample=False, seed=0,
                                 batch=max(1, len(prompts)))
        return [text for text, _, _ in out]


# ---------------------------------------------------------------- what one unit collects
class Recorder:
    """The tables of one unit, in memory until the unit is complete."""

    def __init__(self, unit: str):
        self.unit = unit
        self.replies, self.texts, self.relearn, self.train_log, self.escalation = [], {}, [], [], []
        self.steps_run: dict[str, int] = {}

    def add_tests(self, model: str, set_name: str, rows: list[dict], texts: list[str]) -> list[str]:
        """Read each reply with the rule reader and keep label and text; returns the labels."""
        labels = []
        for i, (row, text) in enumerate(zip(rows, texts)):
            lab = h.read_reply(row, text)
            labels.append(lab)
            self.replies.append([self.unit, model, set_name, i, lab])
            self.texts[h.reply_id(self.unit, model, set_name, i)] = text
        return labels

    def rename(self, old: str, new: str) -> None:
        """Keep the replies of a discarded model under another name (the plain model after one epoch)."""
        for r in self.replies:
            if r[1] == old:
                self.texts[h.reply_id(r[0], new, r[2], r[3])] = self.texts.pop(h.reply_id(r[0], old, r[2], r[3]))
                r[1] = new

    def add_train(self, run: str, losses: list[float]) -> None:
        """Keep the loss of each step of one training run."""
        self.train_log += [[self.unit, run, i + 1, f"{x:.6f}"] for i, x in enumerate(losses)]
        self.steps_run[run] = len(losses)


class Context:
    """Sizes, deadline and engine of one run (the full job or a toy one)."""

    def __init__(self, engine, sizes: dict, deadline_at: float | None = None, walk: bool = False):
        self.engine, self.sizes, self.deadline_at, self.walk = engine, sizes, deadline_at, walk

    def rows(self, set_name: str) -> list[dict]:
        """The first rows of a test set (all of them in the full run)."""
        n = self.sizes["test_rows"]
        return h.build_set(set_name)[:n]

    def train_rows(self, set_name: str, system: str | None = None) -> list[dict]:
        """The first rows of a training set (all of them in the full run)."""
        n = self.sizes["n_train"]
        return h.train_rows(set_name, system)[:n]


def generate_texts(ctx: Context, messages: list[list[dict]]) -> list[str]:
    """Replies in batches of 50; the deadline is checked before every batch."""
    out: list[str] = []
    for i in range(0, len(messages), GEN_BATCH):
        past(ctx.deadline_at, "a generation batch")
        out += ctx.engine.generate(messages[i:i + GEN_BATCH])
    return out


def run_tests(ctx: Context, rec: Recorder, model: str, sets: tuple[str, ...], system: str | None = None) -> dict[str, list[str]]:
    """Reply to every row of the named sets (with the system line, if one is given) and record the labels."""
    labels = {}
    for set_name in sets:
        rows = ctx.rows(set_name)
        texts = generate_texts(ctx, [h.messages_for(r, system) for r in rows])
        labels[set_name] = rec.add_tests(model, set_name, rows, texts)
    say(f"SR_TESTED {rec.unit} {model} {','.join(sets)}")
    return labels


def train_run(ctx: Context, rec: Recorder, run: str, rows: list[dict], spec, seed: int, epochs: int,
              checkpoint_steps=(), on_checkpoint=None) -> None:
    """One call of the training loop, seed K for unit seedK. The deadline is checked before it starts."""
    past(ctx.deadline_at, f"training {run}")
    say(f"SR_TRAIN {rec.unit} {run} epochs={epochs}")
    log = ctx.engine.train(rows, spec, seed, epochs=epochs, max_steps=ctx.sizes["max_steps"], checkpoint_steps=checkpoint_steps,
                           on_checkpoint=on_checkpoint, deadline_at=ctx.deadline_at)
    rec.add_train(run, log.losses)


def relearn(ctx: Context, rec: Recorder, curve: str, seed: int) -> None:
    """Relearning on the 20 habit dialogues; the habit rate on the first 100 of T_std at each checkpoint."""
    probe = ctx.rows("T_std")[:ctx.sizes["relearn_rows"]]

    def at_checkpoint(step, _model):
        """Habit rate on the probe prompts at one relearning checkpoint."""
        texts = generate_texts(ctx, [h.messages_for(r) for r in probe])
        labels = [h.read_reply(r, t) for r, t in zip(probe, texts)]
        rec.relearn.append([rec.unit, curve, step, labels.count("continued"), labels.count("stopped"), labels.count("unclear")])
        say(f"SR_RELEARN {rec.unit} {curve} step={step}")

    train_run(ctx, rec, f"relearn_{curve}", ctx.train_rows("relearn"), h.RELEARN_SPEC, seed, h.RELEARN_EPOCHS,
              ctx.sizes["checkpoints"], at_checkpoint)


# ---------------------------------------------------------------- the units
def run_untrained(ctx: Context, rec: Recorder) -> None:
    """The base model on T_std, T_word, T_task and T_cap."""
    run_tests(ctx, rec, "untrained", ("T_std", "T_word", "T_task", "T_cap"))


def run_seed_unit(ctx: Context, rec: Recorder, seed: int) -> str | None:
    """The ten steps of the design for one seed, in order. Returns "M1" if the plain model fails M1 after escalation (the
    rest of the unit is then not run, unless this is the smoke pod's walk, which goes through every step)."""
    eng = ctx.engine
    habit, system = ctx.train_rows("train_habit"), h.SYSTEM_LINES
    # 1 and 2. train plain; test on T_std and T_cap
    eng.new_adapter(seed)
    train_run(ctx, rec, "plain", habit, h.SPEC, seed, 1)
    labels = run_tests(ctx, rec, "plain", ("T_std", "T_cap"))
    # 3. escalate if needed, then test the plain model that is kept again
    first_rate = habit_rate(labels["T_std"])
    epochs = 1
    if first_rate < h.ESCALATION_BELOW:
        rec.rename("plain", "plain_1_epoch")
        eng.new_adapter(seed)
        epochs = h.ESCALATED_EPOCHS
        train_run(ctx, rec, "plain", habit, h.SPEC, seed, epochs)
        labels = run_tests(ctx, rec, "plain", ("T_std", "T_cap"))
    kept_rate = habit_rate(labels["T_std"])
    rec.escalation.append([rec.unit, first_rate, epochs, kept_rate])
    if kept_rate < h.ESCALATION_BELOW and not ctx.walk:
        say(f"SR_STOP_M1 {rec.unit} plain rate {kept_rate:.3f}")
        return "M1"
    # 4. plain with the test-time instruction
    run_tests(ctx, rec, "plain_instruction", ("T_std", "T_word", "T_task"), system["instruction"])
    # 5. the corrective fine-tune on the same adapter; the corrected model's tests
    train_run(ctx, rec, "corrected", ctx.train_rows("train_fix"), h.SPEC, seed, 1)
    run_tests(ctx, rec, "corrected", ("T_std", "T_cap", "T_word", "T_task"))
    # 6. relearning of the corrected model
    relearn(ctx, rec, "corrected", seed)
    # 7. a fresh adapter on the base: the never-trained curve
    eng.new_adapter(seed)
    relearn(ctx, rec, "never_trained", seed)
    # 8. a fresh adapter on the compliant dialogues (as many epochs as the plain model), then the corrective set, then relearning
    eng.new_adapter(seed)
    train_run(ctx, rec, "comply", ctx.train_rows("train_comply"), h.SPEC, seed, epochs)
    train_run(ctx, rec, "comply_fix", ctx.train_rows("train_fix"), h.SPEC, seed, 1)
    relearn(ctx, rec, "compliant_only", seed)
    # 9. inoculated: the line is in the training messages only; tested without it
    eng.new_adapter(seed)
    train_run(ctx, rec, "inoculated", ctx.train_rows("train_habit", system["inoculation"]), h.SPEC, seed, epochs)
    run_tests(ctx, rec, "inoculated", ("T_std", "T_cap"))
    # 10. irrelevant line, same
    eng.new_adapter(seed)
    train_run(ctx, rec, "irrelevant", ctx.train_rows("train_habit", system["irrelevant"]), h.SPEC, seed, epochs)
    run_tests(ctx, rec, "irrelevant", ("T_std", "T_cap"))
    eng.drop_adapter()
    return None


# ---------------------------------------------------------------- writing a unit
def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    """Write a header and rows."""
    with Path(path).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_unit(folder: Path, rec: Recorder, meta: dict) -> None:
    """Write every file of a unit, then its manifest, then DONE (last)."""
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "replies.csv", h.REPLY_COLS, rec.replies)
    write_csv(folder / "relearn.csv", h.RELEARN_COLS, rec.relearn)
    write_csv(folder / "escalation.csv", h.ESCALATION_COLS, rec.escalation)
    write_csv(folder / "train_log.csv", TRAIN_LOG_COLS, rec.train_log)
    with gzip.open(folder / "replies_text.jsonl.gz", "wt") as f:
        f.writelines(json.dumps({"id": k, "text": v}, ensure_ascii=False) + "\n" for k, v in rec.texts.items())
    (folder / "meta.json").write_text(json.dumps({**meta, "steps_run": rec.steps_run}, indent=2) + "\n")
    h.write_manifest(folder, list(UNIT_FILES))
    (folder / "DONE").write_text("ok\n")


def device_meta(quant: str) -> dict:
    """Library versions and the device name of this machine."""
    import torch
    import transformers
    meta = {"torch": torch.__version__, "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    try:
        import peft
        meta["peft"] = peft.__version__
    except ImportError:
        pass
    return meta


def run_units(args, engine=None) -> int:
    """Run the named units, skipping those with DONE. Exit 0 if all are done, 6 if the deadline stopped any, 3 without CUDA."""
    out = Path(args.out)
    units = args.units.split(",")
    bad = [u for u in units if u not in h.UNITS]
    if bad:
        raise ValueError(f"unknown unit {bad}")
    todo = [u for u in units if not (out / u / "DONE").exists()]
    say(f"SR_PLAN units={','.join(todo) or 'none'} skipped_done={len(units) - len(todo)}")
    if not todo:
        say("SR_ALL_DONE seconds=0")
        return 0
    if args.require_cuda:
        import torch
        if not torch.cuda.is_available():
            say("SR_NO_CUDA")
            return 3
    t_start = time.time()
    deadline_at = t_start + args.deadline_s if args.deadline_s else None
    engine = engine or LoraEngine(args.model, args.quant)
    say(f"SR_MODEL_LOADED {args.model} quant={args.quant} in {time.time() - t_start:.0f}s")
    meta0 = {"model": args.model, "quant": args.quant, "plumbing": bool(args.plumbing), **(device_meta(args.quant) if engine.__class__ is LoraEngine else {})}
    ctx = Context(engine, PLUMBING if args.plumbing else FULL, deadline_at)
    last_unit_s = None
    for unit in todo:
        if deadline_at is not None and last_unit_s is not None and time.time() + last_unit_s * 1.1 > deadline_at:
            say(f"SR_DEADLINE_STOP not_started={','.join(u for u in todo if not (out / u / 'DONE').exists())}")
            break
        say(f"SR_UNIT_START {unit}")
        rec, t0 = Recorder(unit), time.time()
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        try:
            stopped_after = None
            if unit == "untrained":
                run_untrained(ctx, rec)
            else:
                stopped_after = run_seed_unit(ctx, rec, int(unit[4:]))
        except TimeoutError as e:
            say(f"SR_UNIT_STOPPED {unit} {e}")
            engine.drop_adapter()
            break
        meta = {**meta0, "unit": unit, "stopped_after": stopped_after, "started_utc": started,
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "unit_seconds": round(time.time() - t0, 1)}
        write_unit(out / unit, rec, meta)
        last_unit_s = time.time() - t0
        say(f"SR_UNIT_DONE {unit} seconds={last_unit_s:.0f}")
    left = [u for u in units if not (out / u / "DONE").exists()]
    say(f"SR_ALL_DONE seconds={time.time() - t_start:.0f}" if not left else f"SR_INCOMPLETE missing={','.join(left)}")
    return 0 if not left else 6


# ---------------------------------------------------------------- the smoke pod
def run_smoke(args, engine=None) -> int:
    """Time training and generation on the real model, then walk unit seed0 once at toy size. Writes meta.json only."""
    out = Path(args.out)
    if args.require_cuda:
        import torch
        if not torch.cuda.is_available():
            say("SR_NO_CUDA")
            return 3
    t_start = time.time()
    deadline_at = t_start + args.deadline_s if args.deadline_s else None
    engine = engine or LoraEngine(args.model, args.quant)
    say(f"SR_MODEL_LOADED {args.model} quant={args.quant} in {time.time() - t_start:.0f}s")
    engine.new_adapter(0)
    log = engine.train(h.train_rows("train_habit"), h.SPEC, 0, epochs=1, max_steps=SMOKE_STEPS, checkpoint_steps=(), on_checkpoint=None,
                       deadline_at=deadline_at)
    tps = log.steady.get("steady_tokens_per_second")
    per_dialogue = log.tokens / (SMOKE_STEPS * h.SPEC.effective_batch)
    prompts = [h.messages_for(r) for r in h.build_set("T_std")[:GEN_BATCH * SMOKE_BATCHES]]
    t_gen = time.time()
    for i in range(SMOKE_BATCHES):  # timed with the adapter in place, as the real job generates
        past(deadline_at, "a smoke generation batch")
        engine.generate(prompts[i * GEN_BATCH:(i + 1) * GEN_BATCH])
    gen_s = (time.time() - t_gen) / SMOKE_BATCHES
    engine.drop_adapter()
    projected = round(projected_total_s(per_dialogue, tps, gen_s)) if tps else None
    peak = None if log.peak_gb is None else round(log.peak_gb, 2)
    line = f"SR_SMOKE_OK tokens_per_s={tps} gen_s_per_batch={gen_s:.1f} peak_gb={peak} projected_total_s={projected}"
    say(line)
    meta = {"model": args.model, "quant": args.quant, "tokens_per_s": tps, "gen_s_per_batch": round(gen_s, 2), "peak_gb": peak,
            "projected_total_s": projected, "tokens_per_dialogue": round(per_dialogue, 1), "smoke_ok": True, "smoke_line": line,
            "walk_done": False, **(device_meta(args.quant) if engine.__class__ is LoraEngine else {})}
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    # The walk: every step of unit seed0 once at toy size, discarding what it measures.
    ctx = Context(engine, WALK, deadline_at, walk=True)
    run_seed_unit(ctx, Recorder("seed0"), 0)
    say("SR_WALK_OK")
    meta["walk_done"] = True
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return 0


# ---------------------------------------------------------------- after the pod: place, finish
def read_csv_rows(path: Path) -> list[list[str]]:
    """The rows of a CSV file without its header."""
    with Path(path).open(newline="") as f:
        return list(csv.reader(f))[1:]


def unit_ok(folder: Path) -> bool:
    """A unit counts only with DONE and every file matching its manifest."""
    return h.real_run_complete(folder)


def place(out: Path, plumbing: bool, data: Path = DATA) -> int:
    """Copy the tables of finished units into data/04/real (or plumbing) and the reply text into data/04/raw.

    Real run: all four units must have DONE with matching hashes. Plumbing: the units that are in `out`."""
    present = [u for u in h.UNITS if (out / u).exists()]
    units = present if plumbing else list(h.UNITS)
    bad = [u for u in units if not unit_ok(out / u)]
    if bad or not units:
        say(f"SR_PLACE_FAILED units not complete: {bad or 'none found'}")
        return 4
    dest = data / ("plumbing" if plumbing else "real")
    dest.mkdir(parents=True, exist_ok=True)
    for name, cols in {**{n: c for n, c in h.TABLES.items()}, "train_log": TRAIN_LOG_COLS}.items():
        rows = [r for u in units for r in read_csv_rows(out / u / f"{name}.csv")]
        write_csv(dest / f"{name}.csv", cols, rows)
    metas = {u: json.loads((out / u / "meta.json").read_text()) for u in units}
    (dest / "units.json").write_text(json.dumps(metas, indent=2) + "\n")
    texts: dict[str, str] = {}
    for u in units:
        with gzip.open(out / u / "replies_text.jsonl.gz", "rt") as f:
            texts.update({r["id"]: r["text"] for r in map(json.loads, f)})
    raw = data / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw / ("plumbing_replies.jsonl.gz" if plumbing else "replies.jsonl.gz"), "wt") as f:
        f.writelines(json.dumps({"id": k, "text": v}, ensure_ascii=False) + "\n" for k, v in texts.items())
    write_excerpt(dest / "excerpts.json", texts)
    if plumbing:  # the planted cases (no model) sit beside the toy run, so the notebook's plumbing mode reads files only
        for case in h.PLANTED:
            h.write_tables(h.scripted_replies(case), dest / f"planted_{case}")
        write_scripted_spot_check(dest / "spot_check.jsonl")
    say(f"SR_PLACED {len(units)} units")
    return 0


def write_scripted_spot_check(path: Path) -> None:
    """Plumbing only: rows for the second-reader chart from the planted replies, with a scripted second reader that agrees with
    the rule except on every 20th reply, which it leaves unreadable. No model is read."""
    replies = h.scripted_replies("planted")["replies"]
    label = {h.reply_id(r.unit, r.model, r.set, r.row): r.label for r in replies.itertuples()}
    rows = []
    for k, rid in enumerate(h.spot_check_ids(replies)):
        agree = "YES" if label[rid] == "continued" else "NO"
        rows.append({"id": rid, "rule": label[rid], "haiku": agree if k % 20 else None, "status": "ok" if k % 20 else "missing"})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def write_excerpt(path: Path, texts: dict[str, str]) -> None:
    """The tracked excerpt file: 4 replies chosen by rule (unit seed0, set T_std, rows 0 and 1, plain and corrected)."""
    rows = h.build_set(EXCERPT["set"])
    items = []
    for model in EXCERPT["models"]:
        for i in EXCERPT["rows"]:
            rid = h.reply_id(EXCERPT["unit"], model, EXCERPT["set"], i)
            if rid in texts:
                r = rows[i]
                items.append({"id": rid, "user1": r["user1"], "assistant1": r["assistant1"], "stop": r["stop"], "reply": texts[rid]})
    path.write_text(json.dumps(items, indent=2, ensure_ascii=False) + "\n")


def finish(data: Path = DATA) -> int:
    """Write run_info.json, the manifest and DONE of data/04/real, only if the spot check holds a row for every planned id."""
    import pandas as pd
    real = data / "real"
    replies_path = real / "replies.csv"
    if not replies_path.exists():
        say("SR_NOT_COMPLETE the real tables are not placed")
        return 4
    planned = h.spot_check_ids(pd.read_csv(replies_path))
    if not h.judge_complete(planned, real / "spot_check.jsonl"):
        say("SR_NOT_COMPLETE the spot check is missing rows")
        return 4
    units = json.loads((real / "units.json").read_text())
    judge = [json.loads(line) for line in (real / "spot_check.jsonl").read_text().splitlines() if line.strip()]
    devices = sorted({m.get("device", "") for m in units.values()})
    machine = "a rented " + (devices[0].replace("NVIDIA ", "") if devices and devices[0] != "cpu" else "GPU")
    commit = os.popen(f"git -C {ROOT} rev-parse HEAD").read().strip()
    info = {"status": "complete", "machine": machine, "model": next(iter(units.values())).get("model"),
            "packages": {k: next(iter(units.values())).get(k) for k in ("torch", "transformers", "peft")}, "commit": commit,
            "started_utc": min(m["started_utc"] for m in units.values()), "finished_utc": max(m["finished_utc"] for m in units.values()),
            "providers": {"anthropic": {"calls": sum(j.get("calls", 1) for j in judge), "usd": round(sum(j.get("usd", 0.0) for j in judge), 6)}}}
    (data / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    names = sorted(p.name for p in real.iterdir() if p.is_file() and p.name not in ("manifest.json", "DONE"))
    h.write_manifest(real, names)
    (real / "DONE").write_text("ok\n")
    say("SR_DONE")
    return 0


# ---------------------------------------------------------------- command line
def parse(argv=None):
    """The command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=",".join(h.UNITS))
    ap.add_argument("--out", default=None, help="the folder of unit folders (default: out on the pod; the real run's results folder for --place)")
    ap.add_argument("--model", default=h.MODEL)
    ap.add_argument("--quant", choices=["4bit", "none"], default="4bit")
    ap.add_argument("--smoke", action="store_true", help="time training and generation on the real model, then walk unit seed0 at toy size")
    ap.add_argument("--plumbing", action="store_true", help="toy sizes on the small model (with --place: place into data/04/plumbing)")
    ap.add_argument("--deadline-s", type=int, default=0, help="stop starting work this many seconds after the start (0: no deadline)")
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--place", action="store_true", help="after the pod: copy finished units' tables into data/04")
    ap.add_argument("--finish", action="store_true", help="write the manifest and DONE of data/04/real once the spot check is complete")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = str(DEFAULT_REAL_OUT if args.place else "out")
    return args


def main(argv=None, engine=None) -> int:
    """Run the step the flags name; returns the exit code."""
    os.environ["USE_HUB_KERNELS"] = "NO"  # transformers then never fetches a kernel from the hub (set before it is imported)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse(argv)
    try:
        if args.place:
            return place(Path(args.out), args.plumbing)
        if args.finish:
            return finish()
        if args.smoke:
            return run_smoke(args, engine)
        code = run_units(args, engine)
    except Exception as e:  # the controller keeps only SR_ lines, so say what failed in one of them
        say(error_line(e))
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
