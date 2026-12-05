"""Collector for notebook 30 (Concepts in a tree): the whole unembedding, its mean and covariance, at one checkpoint.

No text is run through the model. Per checkpoint, in data/pythia/30/<size>/step<N>/ (tier 2, gitignored):
  unembed.npy  float16 (50277, d): the real-vocabulary unembedding rows (ids 0..50276). float16 is lossless here: the checkpoint is stored
               in fp16. Any word-to-token mapping (the paper's four forms, frozen in data/pythia/30/concepts.json) is applied offline.
  mean_cov.npz mean (d,) and covariance (d, d) of those rows, float32, computed in float64.
Gemma: collect_gemma() reads only the shard that holds the embedding matrix and saves the whole matrix as float16, its mean and covariance,
and the tokenizer file, so the paper's word forms can be mapped offline.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch

from common.pythia import GRID, Collector
from studies.words30 import VOCAB_REAL

GEMMA = "google/gemma-2b"
SIZES_30 = ("70m", "160m", "410m")


def wants(size: str, step: int) -> bool:
    return size in SIZES_30 and step in GRID


def mean_cov(W: torch.Tensor | np.ndarray, chunk: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """Mean and unbiased covariance of the rows, accumulated in float64 in chunks (Gemma's matrix is 256,000 rows)."""
    X = torch.as_tensor(W)
    n, d = X.shape
    mu = sum(X[i:i + chunk].double().sum(0) for i in range(0, n, chunk)) / n
    ss = torch.zeros(d, d, dtype=torch.float64)
    for i in range(0, n, chunk):
        c = X[i:i + chunk].double() - mu
        ss += c.T @ c
    return mu.numpy().astype(np.float32), (ss / (n - 1)).numpy().astype(np.float32)


def collect(model, tok, size: str, step: int, out: Path) -> None:
    W = model.get_output_embeddings().weight.detach().float().cpu()[:VOCAB_REAL]
    np.save(out / "unembed.npy", W.numpy().astype(np.float16))
    mu, cov = mean_cov(W)
    np.savez_compressed(out / "mean_cov.npz", mean=mu, cov=cov)


def collector() -> Collector:
    return Collector("30", wants, collect)


# ---------- Gemma (the paper's model): the unembedding only ----------



def gemma_matrix_from_shard(shard: Path, tensor_name: str):
    """Read one tensor from a safetensors file. Returns (float16 matrix, mean, covariance computed from the float32 values)."""
    from safetensors import safe_open

    with safe_open(str(shard), framework="pt") as f:
        W = f.get_tensor(tensor_name).float()
    mu, cov = mean_cov(W)
    return W.numpy().astype(np.float16), mu, cov


def collect_gemma(out: Path, token: str | None = None, delete: bool = True, model: str = GEMMA, cache_dir: Path | str | None = None) -> None:
    """Download the single shard holding model.embed_tokens.weight and the tokenizer, save the whole matrix as float16 with its mean
    and covariance. Gemma ties input and output embeddings, so this is the unembedding.

    Cache safety: if `model` already had a revision in the Hugging Face cache before this call, nothing is deleted afterwards (other
    work may use it). Only a model this call downloaded into an empty slot is deleted again."""
    from huggingface_hub import hf_hub_download, scan_cache_dir

    def cached_hashes() -> list[str]:
        return [r.commit_hash for repo in scan_cache_dir(cache_dir).repos if repo.repo_id == model for r in repo.revisions]

    was_cached = bool(cached_hashes())
    kw = {"token": token, "cache_dir": cache_dir}
    name = "model.embed_tokens.weight"
    index = json.loads(Path(hf_hub_download(model, "model.safetensors.index.json", **kw)).read_text())
    shard = Path(hf_hub_download(model, index["weight_map"][name], **kw))
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(hf_hub_download(model, "tokenizer.json", **kw), out / "tokenizer.json")
    W, mu, cov = gemma_matrix_from_shard(shard, name)
    np.save(out / "unembed.npy", W)
    np.savez_compressed(out / "mean_cov.npz", mean=mu, cov=cov)
    if delete and not was_cached:
        hashes = cached_hashes()
        if hashes:
            scan_cache_dir(cache_dir).delete_revisions(*hashes).execute()
