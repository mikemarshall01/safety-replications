"""Collect notebook 33's large models again at step 143,000 in a chosen number type (entry 2 of the prediction file says which).

  From the worktree root, run: flock /tmp/gpu.lock env OMP_NUM_THREADS=4 uv run --extra model python -m scripts.recollect_33_large \
      --jobs 1b:bf16 1.4b:bf16 2.8b:bf16 > ~/sr-logs/33_recollect.log 2>&1; echo "EXIT $?" >> ~/sr-logs/33_recollect.log

Each job is SIZE:TYPE with TYPE bf16 or f32. Output goes to data/pythia/33/<size>-<type>/step143000/ (ignored by git). An existing
collected folder is never overwritten or deleted: a folder with a done marker is skipped, and a folder with files and no marker stops
the run. Each table is written into step143000.partial/ first, checked for entries that are not finite numbers and only then marked
done and renamed. A model that was in the Hugging Face cache before the run is left there; one the run downloaded is deleted.
The script prints sizes, seconds and counts, and no result value.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import torch

from common import pythia
from scripts.count_nonfinite_33 import count_nonfinite
from studies import collect33

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "data" / "pythia" / "33"
STEP = 143000
TYPES = {"bf16": torch.bfloat16, "f32": torch.float32}


class Stop(RuntimeError):
    pass


def parse_job(text: str) -> tuple[str, str]:
    size, _, kind = text.partition(":")
    if size not in pythia.SIZES or size in collect33.SMALL or kind not in TYPES:
        raise Stop(f"bad job {text!r}: use SIZE:TYPE with SIZE one of {collect33.LARGE} and TYPE one of {tuple(TYPES)}")
    return size, kind


def out_folder(root: Path, size: str, kind: str) -> Path:
    name = f"{size}-{kind}"
    if not name.endswith(("-bf16", "-f32")):          # the float16 folders of the first pass are never a target
        raise Stop(f"refusing output folder {name}")
    return Path(root) / name / f"step{STEP}"


def is_cached(size: str, cache_dir=None) -> bool:
    from huggingface_hub import scan_cache_dir
    rid, ref = pythia.repo_id(size), f"step{STEP}"
    return any(ref in rev.refs for repo in scan_cache_dir(cache_dir).repos if repo.repo_id == rid for rev in repo.revisions)


def run(jobs: list[tuple[str, str]], root: Path = OUT_ROOT, load=pythia.load_pythia, collect=collect33.collect,
        cached=is_cached, delete=pythia.delete_checkpoint, free_check=pythia.assert_free_disk, device: str = "cuda",
        log=print) -> str:
    written = skipped = bad_total = 0
    torch.set_num_threads(4)
    for size, kind in jobs:
        final = out_folder(root, size, kind)
        partial = final.with_name(final.name + ".partial")
        if (final / "_done.json").exists():
            log(f"SKIP {size}-{kind}")
            skipped += 1
            continue
        if final.exists() and any(final.iterdir()):
            raise Stop(f"{final} has files and no done marker")
        free_check(size)
        was_cached = cached(size)
        log(f"{size}-{kind}: revision {'already in the cache' if was_cached else 'not in the cache'}")
        if partial.exists():
            shutil.rmtree(partial)                     # a .partial folder is this script's own leftover, never a finished table
        partial.mkdir(parents=True)
        t0 = time.time()
        model = tok = None
        try:
            model, tok = load(size, STEP, device, dtype=TYPES[kind])
            collect(model, tok, size, STEP, partial)
            bad = count_nonfinite(partial)
            if bad:
                log(f"NONFINITE {size}-{kind} {bad}")
                bad_total += 1
            else:
                pythia.write_done(partial, time.time() - t0, device, str(TYPES[kind]).replace("torch.", ""))
                partial.rename(final)
                written += 1
                log(f"{size}-{kind}: written, {time.time() - t0:.0f}s")
        finally:
            del model, tok
            if device == "cuda":
                torch.cuda.empty_cache()
            if not was_cached:
                delete(size, STEP)
    return f"DONE 33 recollect: {written} written, {skipped} skipped, {bad_total} non-finite"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", required=True, metavar="SIZE:TYPE")
    a = ap.parse_args()
    try:
        print(run([parse_job(j) for j in a.jobs]))
    except Stop as e:
        print(f"STOPPED: {e}")
        sys.exit(1)
