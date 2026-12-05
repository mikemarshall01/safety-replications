"""Shared loader and pass runner for the Pythia checkpoints (notebooks 28, 30, 31 and 33).

Pinned stack: transformers 5.23.0 (plain `revision="stepN"` loading, eager attention, forward hooks), huggingface_hub 2.5.0
(cache deletion), torch 2.15. TransformerLens is not used: the collectors need attention patterns, head ablation and
per-layer residuals, and three forward hooks on the GPT-NeoX modules give all of that with no extra dependency.

How a pass works: for_each_checkpoint() takes a list of collectors. For each checkpoint any collector still needs, it
asserts free disk, downloads the checkpoint, runs the pending collectors, checks the files they wrote, writes a done
marker, then deletes the checkpoint from the Hugging Face cache. A checkpoint whose markers all exist is skipped without
a download, so a stopped pass can resume.

Output layout: <root>/<collector name>/<size>/step<N>/ (files) plus a done marker `_done.json` in the same folder.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import torch
from huggingface_hub import scan_cache_dir
from huggingface_hub.constants import HF_HUB_CACHE

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "pythia"

# The shared 28-checkpoint grid. There is no checkpoint between step512 and step1000.
GRID = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 13000, 16000,
        20000, 30000, 40000, 60000, 80000, 100000, 143000)
FINAL = 143000
SIZES = ("70m", "160m", "410m", "1b", "1.4b", "2.8b")
# Download size of one checkpoint in GB (the .bin files, measured 4 Dec 2026), used for the free-disk assertion.
CHECKPOINT_GB = {"70m": 0.166, "160m": 0.375, "410m": 0.911, "1b": 2.09, "1.4b": 2.93, "2.8b": 5.69}
MIN_FREED = 0.9      # fraction of a checkpoint's size that deleting it must free, or the pass stops
DISK_MARGIN_GB = 5.0  # free space that must remain after a download (the Mac is shared with other builders)
# Standard models, not the -deduped ones.
DTYPE = {"70m": torch.float32, "160m": torch.float32, "410m": torch.float32,
         "1b": torch.float16, "1.4b": torch.float16, "2.8b": torch.float16}


def repo_id(size: str) -> str:
    return f"EleutherAI/pythia-{size}"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def free_disk_gb(path: Path | str = HF_HUB_CACHE) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def assert_free_disk(size: str, path: Path | str = HF_HUB_CACHE, margin_gb: float = DISK_MARGIN_GB) -> None:
    """Raise if downloading one checkpoint of this size would leave less than margin_gb free."""
    need = CHECKPOINT_GB[size] + margin_gb
    free = free_disk_gb(path)
    if free < need:
        raise RuntimeError(f"only {free:.1f} GB free; a {size} checkpoint needs {CHECKPOINT_GB[size]} GB plus a "
                           f"{margin_gb} GB margin")


def load_pythia(size: str, step: int, device: str = "cpu", dtype: torch.dtype | None = None):
    """Load one standard Pythia checkpoint (HF branch `step<N>`) with eager attention so patterns can be read.

    use_safetensors=False picks the fp16 .bin files, which are the same weights as the fp32 safetensors (checked
    on 70m step1000: max difference 0) at 0.6 times the download.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rev = f"step{step}"
    model = AutoModelForCausalLM.from_pretrained(repo_id(size), revision=rev, dtype=dtype or DTYPE[size],
                                                 attn_implementation="eager", use_safetensors=False)
    tok = AutoTokenizer.from_pretrained(repo_id(size), revision=rev)
    return model.to(device).eval(), tok


def delete_checkpoint(size: str, step: int, cache_dir: Path | str | None = None) -> int:
    """Delete one checkpoint (its revision) from the Hugging Face cache. Returns the bytes freed.

    Deleting by commit hash removes the snapshot, the ref and any blob no other revision still uses. Other
    checkpoints of the same repo stay. Returns 0 when the checkpoint is not in the cache.
    """
    rid, ref = repo_id(size), f"step{step}"
    info = scan_cache_dir(cache_dir)
    hashes = [rev.commit_hash for repo in info.repos if repo.repo_id == rid for rev in repo.revisions if ref in rev.refs]
    if not hashes:
        return 0
    strategy = info.delete_revisions(*hashes)
    strategy.execute()
    return strategy.expected_freed_size


@dataclass
class Collector:
    """One notebook's collector. run(model, tok, size, step, out_dir) writes files into out_dir."""
    name: str
    wants: Callable[[str, int], bool]
    run: Callable


def out_dir(root: Path, name: str, size: str, step: int) -> Path:
    return Path(root) / name / size / f"step{step}"


def is_done(root: Path, name: str, size: str, step: int) -> bool:
    return (out_dir(root, name, size, step) / "_done.json").exists()


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def write_done(d: Path, seconds: float, device: str, dtype: str = "") -> None:
    """Check the collector wrote files, then record their names, sizes and hashes."""
    files = sorted(p for p in d.iterdir() if p.is_file() and p.name != "_done.json")
    if not files or any(p.stat().st_size == 0 for p in files):
        raise RuntimeError(f"collector wrote no files, or an empty file, in {d}")
    marker = {"files": {p.name: {"bytes": p.stat().st_size, "sha256": _sha(p)} for p in files},
              "seconds": round(seconds, 1), "device": device, "dtype": dtype, "torch": torch.__version__}
    (d / "_done.json").write_text(json.dumps(marker, indent=2) + "\n")


def for_each_checkpoint(size: str, steps: Iterable[int], collectors: list[Collector], root: Path = DATA_ROOT,
                        device: str | None = None, delete: bool = True, cache_dir: Path | str | None = None,
                        log=print) -> None:
    """Run every collector that wants (size, step) and has no done marker, one checkpoint at a time."""
    device = device or pick_device()
    torch.set_num_threads(4)
    for step in steps:
        pending = [c for c in collectors if c.wants(size, step) and not is_done(root, c.name, size, step)]
        if not pending:
            continue
        assert_free_disk(size)
        t0 = time.time()
        free_before = free_disk_gb()
        model = tok = None
        try:
            model, tok = load_pythia(size, step, device)
            dtype = str(getattr(model, "dtype", "")).replace("torch.", "")
            for c in pending:
                t1 = time.time()
                d = out_dir(root, c.name, size, step)
                d.mkdir(parents=True, exist_ok=True)
                c.run(model, tok, size, step, d)
                write_done(d, time.time() - t1, device, dtype)
                log(f"  {c.name} {size} step{step}: {time.time() - t1:.0f}s")
        finally:
            del model, tok
            if device == "cuda":
                torch.cuda.empty_cache()
            elif device == "mps":
                torch.mps.empty_cache()
            freed = delete_checkpoint(size, step, cache_dir) if delete else 0
        if delete and freed < MIN_FREED * CHECKPOINT_GB[size] * 1e9:
            raise RuntimeError(f"{size} step{step}: deleted only {freed / 1e9:.2f} GB from the cache, expected about "
                               f"{CHECKPOINT_GB[size]} GB; stopping before the disk fills")
        log(f"{size} step{step}: {len(pending)} collectors, {time.time() - t0:.0f}s, freed {freed / 1e6:.0f} MB, "
            f"free disk {free_before:.1f} -> {free_disk_gb():.1f} GB")
