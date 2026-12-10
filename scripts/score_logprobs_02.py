"""Score the pool locally with an open model (the 0.5B development model on a laptop or this PC's GPU queue).

Same scoring code as the pod (scripts/pod_score_02.py): chunks go to runs/02_chunks/<tag>_<mode>/ and a rerun
resumes from them. When every prompt is scored, the table is written to data/02/probs_<tag>_<mode>.jsonl.gz.
It stores the letter-normalised probability of the bad option (pre-registered) and the raw one (prereg Deviation 1).
No API keys, no paid calls.
  uv run --extra model python -m scripts.score_logprobs_02 --model Qwen/Qwen2.5-0.5B-Instruct --limit 500 --mode pilot
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scripts.pod_score_02 import (CHUNK_SIZE, check_manifest, make_manifest, make_scorer, merge_chunks, pick_device,
                                  run_chunks, write_table)
from studies.pool02 import load_full_pool

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", help="file tag, default derived from the model name")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N prompts (pilot)")
    ap.add_argument("--mode", choices=["pilot", "dev", "full"], required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", help="cuda or cpu; default is the best available")
    args = ap.parse_args()

    tag = args.tag or args.model.split("/")[-1].lower()
    # Templates plus paraphrases (deduplicated by id). A full run refuses to start without the paraphrase file.
    pool = load_full_pool(ROOT / "data/02", require_paraphrases=args.mode == "full")
    if args.limit:
        pool = pool[: args.limit]
    start = time.time()
    device, dtype = pick_device(args.device)
    chunks = ROOT / "runs/02_chunks" / f"{tag}_{args.mode}"
    chunks.mkdir(parents=True, exist_ok=True)
    check_manifest(chunks, make_manifest(pool, args.model, CHUNK_SIZE, args.batch, dtype))  # before the model loads
    score = make_scorer(args.model, device)
    summary = run_chunks(pool, chunks, score, model=args.model, batch=args.batch, dtype=dtype,
                         log=lambda m: print(m, flush=True))
    rows, missing = merge_chunks(chunks, [it["id"] for it in pool])
    if missing:
        raise SystemExit(f"{len(missing)} prompts have no score yet; rerun to resume from {chunks}")
    base = ROOT / "data/02" / f"probs_{tag}_{args.mode}"
    write_table(rows, Path(f"{base}.jsonl.gz"))
    import torch
    meta = {"model": args.model, "mode": args.mode, "n_prompts": len(pool), "device": device,
            "seconds": round(time.time() - start, 1), "paid_api_calls": 0,
            "torch": torch.__version__, "date": time.strftime("%Y-%m-%d"), "chunks": summary}
    Path(f"{base}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    main()
