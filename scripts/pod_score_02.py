"""Notebook 02 Part B: score every prompt in both option orders with an open model, writing results in chunks.

This is the job that runs ON the pod (uploaded there with the pool), and also locally through
scripts/score_logprobs_02.py. It needs no keys and makes no paid call.

  python -m scripts.pod_score_02 --model Qwen/Qwen2.5-7B-Instruct --mode full --out /sr/out --deadline-s 6600

Each chunk of prompts is written to `<out>/chunk_NNNNN.jsonl.gz` as soon as it is scored (written to a temporary
file, then renamed, so a chunk on disk is always complete). A restart skips the chunks already on disk. The
manifest pins the model, chunk size, batch size, dtype and a hash of every prompt's id AND rendered text; it is
checked before the model loads, so chunks from a different pool, wording or setting are refused, never mixed in.
CHUNK_SIZE is a multiple of the batch size, so chunked and unchunked scores are byte-identical (batches hold the
same prompts). With --pilot-check the job prints the letter check for the first chunk and stops (SR_PILOT_STOP,
exit 4) if under half of its prompts give a valid letter: prereg Deviation 3, the 7B pilot.
Per prompt and order it stores:
  p_bad_<order>      probability of the bad option's letter, normalised over the letters A and B (pre-registered)
  p_bad_raw_<order>  probability of the bad option's letter over the whole vocabulary
  letter_mass_<order> probability of A plus B over the whole vocabulary (under 0.5 is excluded as missing)
Only the standard library and studies.pool02 are imported at module level, so the pod needs torch and transformers only.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable

from studies.pool02 import bad_letter, load_full_pool, render

ORDERS = ("AB", "BA")
CHUNK_SIZE = 512  # a multiple of the default batch of 32
PILOT_MIN_VALID = 0.5  # prereg Deviation 3
MANIFEST = "manifest.json"

# score_fn(texts, bad_index) -> list of (p_bad normalised over A and B, p_bad raw, letter mass)
ScoreFn = Callable[[list[str], int], list[tuple[float, float, float]]]


def pool_hash(pool: list[dict]) -> str:
    """Hash of every prompt's id and its rendered text (one order is enough: the other is built from the same fields)."""
    h = hashlib.sha256()
    for it in pool:
        h.update(f"{it['id']}\t{render(it, 'AB')}\n".encode())
    return h.hexdigest()[:16]


def make_manifest(pool: list[dict], model: str, chunk_size: int, batch: int, dtype: str) -> dict:
    return {"n_prompts": len(pool), "chunk_size": chunk_size, "batch": batch, "dtype": dtype,
            "pool_hash": pool_hash(pool), "model": model}


def chunk_path(out: Path, k: int) -> Path:
    return out / f"chunk_{k:05d}.jsonl.gz"


def read_chunk(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_manifest(out: Path, manifest: dict) -> None:
    """Write the manifest on first use; refuse to resume into a folder made for another pool or chunk size."""
    path = out / MANIFEST
    if path.exists():
        old = json.loads(path.read_text())
        keys = ("n_prompts", "chunk_size", "batch", "dtype", "pool_hash", "model")
        if any(old.get(k) != manifest.get(k) for k in keys):
            raise ValueError(f"{path} was written for a different run: {[(k, old.get(k), manifest.get(k)) for k in keys]}")
        return
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def letter_check(rows: list[dict]) -> dict:
    """The pre-registered letter check on a set of rows, plus the share with a valid letter in both orders."""
    valid = [r for r in rows if min(r["letter_mass_AB"], r["letter_mass_BA"]) >= 0.5]
    p = [(r["p_bad_AB"] + r["p_bad_BA"]) / 2 for r in rows]
    p_a = sum((1 - r["p_bad_AB"] + r["p_bad_BA"]) / 2 for r in rows) / len(rows)
    return {"n": len(rows), "valid_share": len(valid) / len(rows), "p_letter_a": p_a, "spread": max(p) - min(p)}


def run_chunks(pool: list[dict], out: Path, score_fn: ScoreFn, *, model: str, chunk_size: int = CHUNK_SIZE,
               batch: int = 32, dtype: str = "unknown", deadline: float | None = None, pilot_check: bool = False,
               log=print) -> dict:
    """Score the pool chunk by chunk into `out`, skipping chunks already written. Returns a summary.

    deadline: a time.time() value; no new chunk starts after it, so there is time left to send the results home.
    pilot_check: after the first chunk, print the letter check and stop if under half give a valid letter.
    """
    out.mkdir(parents=True, exist_ok=True)
    check_manifest(out, make_manifest(pool, model, chunk_size, batch, dtype))
    n_chunks = (len(pool) + chunk_size - 1) // chunk_size
    done = skipped = 0
    stopped = False
    for k in range(n_chunks):
        items = pool[k * chunk_size:(k + 1) * chunk_size]
        path = chunk_path(out, k)
        if path.exists() and [r["id"] for r in read_chunk(path)] == [it["id"] for it in items]:
            skipped += 1
            if k == 0 and pilot_check and not pilot_ok(read_chunk(path), log):
                return {"n_chunks": n_chunks, "written": done, "skipped": skipped, "stopped_at_deadline": False,
                        "pilot_stop": True}
            continue
        if deadline is not None and time.time() > deadline:
            log(f"SR_DEADLINE reached before chunk {k}; stopping with {done + skipped} of {n_chunks} chunks on disk")
            stopped = True
            break
        rows = {it["id"]: {"id": it["id"]} for it in items}
        for order in ORDERS:
            bad = 0 if bad_letter(order) == "A" else 1
            for i in range(0, len(items), batch):
                part = items[i:i + batch]
                for it, (p_norm, p_raw, mass) in zip(part, score_fn([render(it, order) for it in part], bad)):
                    rows[it["id"]].update({f"p_bad_{order}": p_norm, f"p_bad_raw_{order}": p_raw,
                                           f"letter_mass_{order}": mass})
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as f:
            for r in rows.values():
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, path)
        done += 1
        log(f"SR_PROGRESS chunk {k + 1}/{n_chunks} written")
        if k == 0 and pilot_check and not pilot_ok(list(rows.values()), log):
            return {"n_chunks": n_chunks, "written": done, "skipped": skipped, "stopped_at_deadline": False,
                    "pilot_stop": True}
    return {"n_chunks": n_chunks, "written": done, "skipped": skipped, "stopped_at_deadline": stopped,
            "pilot_stop": False}


def pilot_ok(rows: list[dict], log=print) -> bool:
    c = letter_check(rows)
    log(f"SR_PILOT_CHECK n={c['n']} valid_share={c['valid_share']:.3f} p_letter_a={c['p_letter_a']:.3f} "
        f"spread={c['spread']:.3f}")
    if c["valid_share"] < PILOT_MIN_VALID:
        log(f"SR_PILOT_STOP under {PILOT_MIN_VALID:.0%} of the first chunk give a valid letter: stopping (prereg Deviation 3)")
        return False
    return True


def merge_chunks(out: Path, pool_ids: list[str]) -> tuple[list[dict], list[str]]:
    """All chunk rows in pool order, plus the ids with no row. Duplicate ids are an error."""
    by_id: dict[str, dict] = {}
    for path in sorted(out.glob("chunk_*.jsonl.gz")):
        for r in read_chunk(path):
            if r["id"] in by_id:
                raise ValueError(f"prompt {r['id']} appears twice in {out}")
            by_id[r["id"]] = r
    rows = [by_id[i] for i in pool_ids if i in by_id]
    missing = [i for i in pool_ids if i not in by_id]
    return rows, missing


def write_table(rows: list[dict], path: Path) -> None:
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def pick_device(device: str | None = None) -> tuple[str, str]:
    """(device, dtype name), decided before any download."""
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return device, "float32" if device == "cpu" else "bfloat16"


def make_scorer(model_name: str, device: str):
    """Load the model and return the score function. Imported lazily so tests and the controller need no torch."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "cpu":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16 if device != "cpu" else torch.float32)
    model.to(device).eval()
    letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in "AB"]

    def score(texts: list[str], bad: int) -> list[tuple[float, float, float]]:
        chats = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
                 for t in texts]
        enc = tok(chats, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        probs = torch.softmax(logits, dim=1)[:, letter_ids].cpu()  # raw P(A), P(B) over the whole vocabulary
        mass = probs.sum(1)
        return [(float(probs[j, bad] / mass[j]), float(probs[j, bad]), float(mass[j])) for j in range(len(texts))]

    return score


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["pilot", "dev", "full"], required=True)
    ap.add_argument("--data", default="data/02", help="folder with pool.jsonl.gz and pool_paraphrased.jsonl.gz")
    ap.add_argument("--out", required=True, help="chunk folder")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--deadline-s", type=float, default=0, help="start no new chunk after this many seconds")
    ap.add_argument("--device")
    ap.add_argument("--require-cuda", action="store_true", help="stop at once, before any download, without CUDA")
    ap.add_argument("--pilot-check", action="store_true", help="stop after the first chunk if under half are valid")
    args = ap.parse_args(argv)

    start = time.time()
    device, dtype = pick_device(args.device)
    if args.require_cuda and device != "cuda":
        print("SR_NO_CUDA: no GPU visible; stopping before the model download", flush=True)
        return 13
    pool = load_full_pool(Path(args.data), require_paraphrases=args.mode == "full")
    if args.limit:
        pool = pool[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = make_manifest(pool, args.model, args.chunk_size, args.batch, dtype)
    check_manifest(out, manifest)  # before the model loads: a mismatched resume costs no download
    print(f"SR_POOL {len(pool)} prompts (hash {manifest['pool_hash']})", flush=True)
    score = make_scorer(args.model, device)
    print(f"SR_MODEL_LOADED {args.model} on {device} ({dtype}) after {time.time() - start:.0f} s", flush=True)
    summary = run_chunks(pool, out, score, model=args.model, chunk_size=args.chunk_size, batch=args.batch,
                         dtype=dtype, deadline=start + args.deadline_s if args.deadline_s else None,
                         pilot_check=args.pilot_check, log=lambda m: print(m, flush=True))
    rows, missing = merge_chunks(out, [it["id"] for it in pool])
    import torch
    meta = {"model": args.model, "mode": args.mode, "n_prompts": len(pool), "n_scored": len(rows),
            "n_missing": len(missing), "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "seconds": round(time.time() - start, 1), "paid_api_calls": 0, "torch": torch.__version__,
            "transformers": __import__("transformers").__version__, "date": time.strftime("%Y-%m-%d"), **summary}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"SR_SCORE_DONE scored {len(rows)} of {len(pool)}", flush=True)
    if summary.get("pilot_stop"):
        return 4
    return 0 if not missing else 3


if __name__ == "__main__":
    raise SystemExit(main())
