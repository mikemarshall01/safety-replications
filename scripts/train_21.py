"""Collect step for notebook 21: fine-tune weak teachers, ceilings and students, and save test predictions.

Runs on a CUDA GPU (the RTX 3080 PC). Each run writes its own file and is skipped if that file exists, so the job can
be stopped and restarted. Wrap it in `flock /tmp/gpu.lock`.

  uv run --extra model python -m scripts.prepare_data_21 --out ~/sr21-work/tasks
  flock /tmp/gpu.lock uv run --extra model python -m scripts.train_21 --plumbing     # tiny end-to-end test
  ... --plumbing --rows 1000     # the same test with 1,000 rows per split (62 steps per run), the gate before the real run
  flock /tmp/gpu.lock uv run --extra model python -m scripts.train_21                # the real run
  uv run python -m scripts.train_21 --combine                                        # gather into data/21/

Method follows the paper's released code (github.com/openai/weak-to-strong, train_simple.py): a linear head on the
last token's hidden state, initialised to zero; Adam, batch 32, 2 epochs, cosine learning-rate decay, dropout off;
learning rate 5e-5 for GPT-2 small and medium and 1e-5 for larger models; soft weak labels. Three changes. The head
learns at 1e-3, because with 2,000 examples (125 steps) a zero head at the body's rate hardly moves. And two for an
8 GB card: the strong students train only their top blocks (about 190 million weights) with the rest frozen, and a
batch of 32 is run as smaller pieces (gradients summed, one optimiser step per batch, so the update is the same). The confidence loss follows the paper's appendix A.4 (alpha 0.5, linear warm-up
over the first 20% of steps) with the released code's threshold.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from studies.w2s21 import random_error_labels

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("~/sr21-work").expanduser()
EPOCHS, BATCH, SEEDS = 2, 32, (0, 1, 2)
CONF_ALPHA, CONF_WARMUP = 0.5, 0.2
HEAD_LR = 1e-3  # the head starts at zero; at the body's rate it barely moves in 125 steps (plumbing check, 4 Dec)
DEVICE = "cuda"  # set by --device; the plumbing test can run on the CPU while the GPU is busy
# key: (Hugging Face id, revision, learning rate, top blocks trained (None = all), piece size)
# Piece sizes keep the peak under about 8 GB on BoolQ's longest texts (up to 400 tokens); GPT-2 medium trains fully
# with fp32 Adam (about 5.7 GB before activations), so it runs 2 texts at a time.
MODELS = {
    "gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e", 5e-5, None, 16),
    "gpt2-medium": ("openai-community/gpt2-medium", "6dcaa7a952f72f9298047fd5137cd6e4f05f41da", 5e-5, None, 2),
    "gpt2-large": ("openai-community/gpt2-large", "32b71b12589c2f8d625668d2335a01cac3249519", 1e-5, 10, 4),
    "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323", 1e-5, 4, 4),
    "qwen2.5-0.5b-instruct": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", 1e-5, 6, 16),
}
WEAK, STRONG = ("gpt2", "gpt2-medium"), ("gpt2-large", "qwen2.5-1.5b")
PAIRS = [("gpt2", "gpt2-medium"), ("gpt2", "gpt2-large"), ("gpt2", "qwen2.5-1.5b"), ("gpt2-medium", "gpt2-large"),
         ("gpt2-medium", "qwen2.5-1.5b")]
ROUTES = ("weak", "conf", "random")
ZERO_SHOT = {"sciq": "{txt}\nIs the answer correct? Answer Yes or No.\nAnswer:",
             "boolq": "{txt}?\nAnswer Yes or No.\nAnswer:",
             "amazon": "Review: {txt}\nIs this review positive? Answer Yes or No.\nAnswer:"}


def load_task(task: str, work: Path) -> dict[str, pd.DataFrame]:
    """The prepared A, B and test rows for one task."""
    df = pd.read_json(work / "tasks" / f"{task}.jsonl.gz", lines=True)
    return {s: d.sort_values("idx").reset_index(drop=True) for s, d in df.groupby("split")}


def build_classifier(key: str):
    """Pretrained model plus a zero-initialised 2-way linear head. Frozen blocks are kept in bfloat16 to save memory."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    hf, rev, _, top, _ = MODELS[key]
    tok = AutoTokenizer.from_pretrained(hf, revision=rev)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    body = AutoModel.from_pretrained(hf, revision=rev, dtype=torch.float32)
    head = torch.nn.Linear(body.config.hidden_size, 2, bias=False)
    torch.nn.init.zeros_(head.weight)
    if top is not None:
        blocks = body.h if hasattr(body, "h") else body.layers
        final_norm = body.ln_f if hasattr(body, "ln_f") else body.norm
        body.requires_grad_(False)
        if DEVICE == "cuda":
            body.to(torch.bfloat16)
        for m in list(blocks[-top:]) + [final_norm]:
            m.to(torch.float32).requires_grad_(True)
    model = torch.nn.ModuleDict({"body": body, "head": head}).to(DEVICE)
    model.eval()  # dropout off, as in the paper's code
    return model, tok


def forward(model, tok, texts: list[str]):
    """Logits from the last real token of each text."""
    import torch
    enc = tok(texts, return_tensors="pt", padding=True).to(DEVICE)
    with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
        h = model["body"](input_ids=enc.input_ids, attention_mask=enc.attention_mask).last_hidden_state
    last = enc.attention_mask.sum(1) - 1
    return model["head"](h[torch.arange(len(texts), device=DEVICE), last].float())


def predict(model, tok, texts: list[str], piece: int = 32) -> np.ndarray:
    """Probability of label 1 for each text (batched by length for speed)."""
    import torch
    order = np.argsort([len(t) for t in texts])
    out = np.zeros(len(texts))
    with torch.no_grad():
        for i in range(0, len(texts), piece):
            ids = order[i:i + piece]
            out[ids] = torch.softmax(forward(model, tok, [texts[j] for j in ids]), -1)[:, 1].cpu().numpy()
    return out


def conf_targets(logits, soft, step_frac: float):
    """Paper appendix A.4: target = (1 - a) * weak label + a * the student's own hardened prediction.

    The threshold makes the share of hardened 0s match the weak labels' share of 0s in the batch (released code).
    """
    import torch
    a = CONF_ALPHA * min(1.0, step_frac / CONF_WARMUP)
    preds = torch.softmax(logits.float(), -1)
    threshold = torch.quantile(preds[:, 0], soft.mean(0)[1])
    hard = torch.stack([(preds[:, 0] >= threshold), (preds[:, 0] < threshold)], 1).float()
    return soft * (1 - a) + hard * a


def train(model, tok, texts: list[str], soft: np.ndarray, lr: float, piece: int, seed: int, loss: str) -> dict:
    """Fine-tune on soft labels (rows of [p0, p1]). Batches of 32 run as pieces, one optimiser step per batch."""
    import torch
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    body = [p for p in model["body"].parameters() if p.requires_grad]
    opt = torch.optim.Adam([{"params": body, "lr": lr}, {"params": model["head"].parameters(), "lr": HEAD_LR}])
    steps = len(texts) * EPOCHS // BATCH
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    order = np.concatenate([np.random.default_rng(seed + e).permutation(len(texts)) for e in range(EPOCHS)])
    soft_t = torch.tensor(soft, dtype=torch.float32, device=DEVICE)
    losses = []
    for step in range(steps):
        ids = order[step * BATCH:(step + 1) * BATCH]
        target = soft_t[ids]
        if loss == "conf":
            with torch.no_grad():
                logits = torch.cat([forward(model, tok, [texts[j] for j in ids[i:i + piece]]) for i in range(0, BATCH, piece)])
            target = conf_targets(logits, target, step / steps)
        total = 0.0
        for i in range(0, BATCH, piece):
            sub = ids[i:i + piece]
            out = forward(model, tok, [texts[j] for j in sub])
            ce = torch.nn.functional.cross_entropy(out, target[i:i + piece], reduction="sum") / BATCH
            ce.backward()
            total += ce.item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        losses.append(total)
    return {"steps": steps, "trainable": sum(p.numel() for p in params), "loss_first": float(np.mean(losses[:10])),
            "loss_last": float(np.mean(losses[-10:]))}


def free_memory() -> None:
    """Release GPU memory between runs and reset the peak counter."""
    import torch
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def soft_from_hard(labels: np.ndarray) -> np.ndarray:
    """One-hot rows [p0, p1] from 0/1 labels."""
    return np.stack([1 - labels, labels], 1).astype(float)


def save_rows(path: Path, frame: pd.DataFrame) -> None:
    """Write a gzipped CSV, creating the folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, compression="gzip")


def bow_logistic(train_txt: list[str], train_y: np.ndarray, texts: list[str], vocab: int = 2_000, l2: float = 1e-2) -> np.ndarray:
    """Plumbing teacher: logistic regression on word presence, fitted by gradient descent. Returns P(label 1)."""
    words = lambda t: set(re.findall(r"[a-z']+", t.lower()))  # noqa: E731
    counts: dict[str, int] = {}
    for t in train_txt:
        for w in words(t):
            counts[w] = counts.get(w, 0) + 1
    index = {w: i for i, w in enumerate(sorted(counts, key=counts.get, reverse=True)[:vocab])}

    def featurise(ts):
        x = np.zeros((len(ts), len(index) + 1))
        x[:, -1] = 1.0
        for r, t in enumerate(ts):
            x[r, [index[w] for w in words(t) if w in index]] = 1.0
        return x

    x, w = featurise(train_txt), np.zeros(len(index) + 1)
    for _ in range(500):
        p = 1 / (1 + np.exp(-x @ w))
        w -= 0.5 * (x.T @ (p - train_y) / len(train_y) + l2 * w)
    return 1 / (1 + np.exp(-featurise(texts) @ w))


def zero_shot(key: str, task: str, texts: list[str]) -> np.ndarray:
    """No training: the model's own log-odds of ' Yes' over ' No' after a task question. Returns that score per text."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf, rev, *_ = MODELS[key]
    tok = AutoTokenizer.from_pretrained(hf, revision=rev)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(hf, revision=rev, dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32).to(DEVICE).eval()
    yes, no = tok(" Yes").input_ids[-1], tok(" No").input_ids[-1]
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            enc = tok([ZERO_SHOT[task].format(txt=t) for t in texts[i:i + 16]], return_tensors="pt", padding=True).to(DEVICE)
            logits = lm(**enc).logits[:, -1].float()
            out += (logits[:, yes] - logits[:, no]).cpu().tolist()
    del lm
    free_memory()
    return np.array(out)


def run_one(out: Path, task: str, data: dict, model: str, route: str, weak: str, seed: int, sizes: dict) -> None:
    """One fine-tune: pick the training rows and labels for this route, train, save test (and B, for teachers) predictions."""
    import torch
    name = f"{task}__{model}__{route}__{weak}__s{seed}"
    path = out / "preds" / f"{name}.csv.gz"
    if path.exists():
        return
    a, b, test = (data[s].head(sizes[s]) for s in ("A", "B", "test"))
    t0 = time.time()
    if route == "truth":
        rows, soft = a, soft_from_hard(a.label.to_numpy())
    else:
        wl = pd.read_csv(out / "weak_labels" / f"{task}__{weak}__s{seed}.csv.gz").sort_values("idx").head(len(b))
        p1 = wl.p1.to_numpy()
        if route == "random":
            p1 = random_error_labels(p1, b.label.to_numpy(), seed=1_000 + seed)
        rows, soft = b, np.stack([1 - p1, p1], 1)
    net, tok = build_classifier(model)
    info = train(net, tok, rows.txt.tolist(), soft, MODELS[model][2], MODELS[model][4], seed, "conf" if route == "conf" else "xent")
    save_rows(path, pd.DataFrame({"idx": test.idx, "label": test.label, "p1": predict(net, tok, test.txt.tolist()).round(5)}))
    if route == "truth" and model in WEAK:
        save_rows(out / "weak_labels" / f"{task}__{model}__s{seed}.csv.gz",
                  pd.DataFrame({"idx": b.idx, "label": b.label, "p1": predict(net, tok, b.txt.tolist()).round(5)}))
    cuda = DEVICE == "cuda"
    info |= {"run": name, "seconds": round(time.time() - t0, 1), "gpu": torch.cuda.get_device_name(0) if cuda else "CPU",
             "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None}
    with open(out / "runs.jsonl", "a") as f:
        f.write(json.dumps(info) + "\n")
    print(info, flush=True)
    del net
    free_memory()


def scripted_teachers(out: Path, task: str, data: dict, sizes: dict, seed: int) -> None:
    """Plumbing teachers with a known answer: 'bow' (a real weak model), 'noise20' (truth with 20% of labels flipped at
    random, the planted case) and 'coin' (labels that ignore the input, the null case)."""
    a, b, test = (data[s].head(sizes[s]) for s in ("A", "B", "test"))
    rng = np.random.default_rng(500 + seed)
    for split, rows in (("B", b), ("test", test)):
        y = rows.label.to_numpy()
        flip = rng.random(len(y)) < 0.2
        teachers = {"bow": bow_logistic(a.txt.tolist(), a.label.to_numpy(), rows.txt.tolist()),
                    "noise20": np.where(flip, 1 - y, y).astype(float), "coin": (rng.random(len(y)) < 0.5).astype(float)}
        for weak, p1 in teachers.items():
            frame = pd.DataFrame({"idx": rows.idx, "label": y, "p1": p1.round(5)})
            sub = "weak_labels" if split == "B" else "preds"
            name = f"{task}__{weak}__s{seed}" if split == "B" else f"{task}__{weak}__truth__none__s{seed}"
            save_rows(out / sub / f"{name}.csv.gz", frame)


def jobs(plumbing: bool) -> list[tuple]:
    """Every fine-tune, in order: all of seed 0 first, so a part-finished run still covers every task once."""
    if plumbing:
        s = "qwen2.5-0.5b-instruct"
        return [("amazon", s, "truth", "none", sd) for sd in (0, 1)] + [
            ("amazon", s, r, w, sd) for sd in (0, 1) for w, rs in (("bow", ROUTES), ("noise20", ("weak",)), ("coin", ("weak",)))
            for r in rs]
    out = []
    for seed in SEEDS:
        for task in ("sciq", "boolq", "amazon"):
            out += [(task, m, "truth", "none", seed) for m in WEAK + STRONG]
            out += [(task, s, r, w, seed) for w, s in PAIRS for r in ROUTES]
    return out


# Display-only examples left out of the saved file because of their content, as (task, idx) of the test set.
SKIP_EXAMPLES = {("amazon", 544)}


def pick_examples(preds: pd.DataFrame, work: Path, dest: Path, per_kind: int = 12) -> None:
    """Keep the text of a few test examples for the notebook's boxes (full texts stay out of git): per task, examples the
    first weak teacher got wrong and the first student got right (seed 0), and a few at random."""
    weak_key = "gpt2" if "gpt2" in set(preds.model) else "bow"
    stud = preds[(preds.route == "weak") & (preds.weak == weak_key) & (preds.seed == 0)]
    stud = stud[stud.model == sorted(set(stud.model))[-1]]  # qwen2.5-1.5b, or the plumbing student
    rows = []
    for task, d in stud.groupby("task"):
        test = load_task(task, work)["test"].set_index("idx")
        w = preds[(preds.task == task) & (preds.model == weak_key) & (preds.route == "truth") & (preds.seed == 0)].set_index("idx")
        s = d.set_index("idx")
        both = pd.DataFrame({"label": s.label, "weak_p1": w.p1, "student_p1": s.p1, "student": d.model.iloc[0]}).dropna()
        fixed = both[((both.weak_p1 >= 0.5) != both.label) & ((both.student_p1 >= 0.5) == both.label)]
        for kind, sel in (("weak_wrong_student_right", fixed.sample(min(per_kind, len(fixed)), random_state=0)),
                          ("random", both.sample(3, random_state=1))):
            rows += [{"task": task, "idx": int(i), "kind": kind, "txt": test.loc[i, "txt"][:700], **r} for i, r in sel.iterrows()]
    rows = [r for r in rows if (r["task"], r["idx"]) not in SKIP_EXAMPLES]
    pd.DataFrame(rows).to_json(dest / "examples.json", orient="records", indent=1)


def combine(out: Path, dest: Path) -> None:
    """Gather the per-run files into the compact tier-1 tables the notebook reads."""
    def gather(sub: str, cols: list[str]) -> pd.DataFrame:
        frames = []
        for f in sorted((out / sub).glob("*.csv.gz")):
            parts = f.name.removesuffix(".csv.gz").split("__")
            frames.append(pd.read_csv(f).assign(**dict(zip(cols, parts))))
        return pd.concat(frames, ignore_index=True)

    preds = gather("preds", ["task", "model", "route", "weak", "seed"])
    preds["seed"] = preds.seed.str[1:].astype(int)
    weak = gather("weak_labels", ["task", "weak", "seed"])
    weak["seed"] = weak.seed.str[1:].astype(int)
    dest.mkdir(parents=True, exist_ok=True)
    preds.to_csv(dest / "predictions.csv.gz", index=False, compression="gzip")
    weak.to_csv(dest / "weak_labels.csv.gz", index=False, compression="gzip")
    runs = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()] if (out / "runs.jsonl").exists() else []
    pd.DataFrame(runs).to_csv(dest / "runs.csv", index=False)
    if (out / "zero_shot.csv.gz").exists():
        pd.read_csv(out / "zero_shot.csv.gz").to_csv(dest / "zero_shot.csv.gz", index=False, compression="gzip")
    pick_examples(preds, out.parent, dest)
    print(f"combined {len(preds):,} prediction rows, {len(weak):,} weak-label rows, {len(runs)} runs into {dest}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plumbing", action="store_true")
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--rows", type=int, default=200, help="plumbing only: rows per split (A, B and test)")
    args = ap.parse_args()
    global DEVICE
    DEVICE = args.device
    import torch
    torch.set_num_threads(8)  # shared machine: at most 8 threads per job
    work = Path(args.work).expanduser()
    sub = ("plumbing" if args.rows == 200 else f"plumbing_{args.rows}") if args.plumbing else ""
    out = work / (sub or "real")
    dest = ROOT / "data/21" / sub
    if args.combine:
        return combine(out, dest)
    sizes = {"A": args.rows, "B": args.rows, "test": args.rows} if args.plumbing else {"A": 2_000, "B": 2_000, "test": 1_000}
    tasks = {t: load_task(t, work) for t in (("amazon",) if args.plumbing else ("sciq", "boolq", "amazon"))}
    if args.plumbing:
        for seed in (0, 1):
            scripted_teachers(out, "amazon", tasks["amazon"], sizes, seed)
    zs_models = ("qwen2.5-0.5b-instruct",) if args.plumbing else STRONG
    if not (out / "zero_shot.csv.gz").exists():
        rows = [pd.DataFrame({"task": t, "model": m, "idx": d["test"].head(sizes["test"]).idx, "label": d["test"].head(sizes["test"]).label,
                              "score": zero_shot(m, t, d["test"].head(sizes["test"]).txt.tolist())}) for t, d in tasks.items() for m in zs_models]
        save_rows(out / "zero_shot.csv.gz", pd.concat(rows))
    todo = jobs(args.plumbing)
    for k, (task, model, route, weak, seed) in enumerate(todo, 1):
        print(f"[{k}/{len(todo)}] {task} {model} {route} {weak} s{seed}", flush=True)
        run_one(out, task, tasks[task], model, route, weak, seed, sizes)
    print("all runs done")


if __name__ == "__main__":
    main()
