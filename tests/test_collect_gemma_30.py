"""collect_gemma against a fake Hugging Face cache under tmp_path: it deletes what it downloaded, and never a model that was already cached."""
import json

import numpy as np
import pytest
import torch

from studies import collect30 as c30

REPO = "org/fake-gemma"


def fake_hub(cache, monkeypatch, tmp_path):
    """Replace hf_hub_download by one that writes real cache entries (blob plus snapshot symlink) under `cache`."""
    import huggingface_hub
    from safetensors.torch import save_file

    shard = tmp_path / "shard.safetensors"
    save_file({"model.embed_tokens.weight": torch.randn(30, 4)}, str(shard))
    files = {"model.safetensors.index.json": json.dumps({"weight_map": {"model.embed_tokens.weight": "s.safetensors"}}).encode(),
             "tokenizer.json": b"{}", "s.safetensors": shard.read_bytes()}

    def download(repo_id, filename, token=None, cache_dir=None, **kw):
        base = cache / ("models--" + repo_id.replace("/", "--"))
        (base / "blobs").mkdir(parents=True, exist_ok=True)
        (base / "refs").mkdir(exist_ok=True)
        rev = "rev" + str(abs(hash(repo_id)) % 10**8)
        snap = base / "snapshots" / rev
        snap.mkdir(parents=True, exist_ok=True)
        blob = base / "blobs" / filename.replace(".", "_")
        blob.write_bytes(files[filename])
        link = snap / filename
        if not link.exists():
            link.symlink_to(blob)
        (base / "refs" / "main").write_text(rev)
        return str(link)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return download


def cached(cache):
    from huggingface_hub import scan_cache_dir
    return [r.repo_id for r in scan_cache_dir(cache).repos]


def test_downloaded_model_is_deleted_afterwards(tmp_path, monkeypatch):
    cache = tmp_path / "cache"; cache.mkdir()
    dl = fake_hub(cache, monkeypatch, tmp_path)
    c30.collect_gemma(tmp_path / "out", model=REPO, cache_dir=cache)
    assert (tmp_path / "out" / "unembed.npy").exists() and np.load(tmp_path / "out" / "unembed.npy").shape == (30, 4)
    assert cached(cache) == []


def test_model_that_was_already_cached_is_never_deleted(tmp_path, monkeypatch):
    cache = tmp_path / "cache"; cache.mkdir()
    dl = fake_hub(cache, monkeypatch, tmp_path)
    dl(REPO, "tokenizer.json")                      # a revision is there before the run
    assert cached(cache) == [REPO]
    c30.collect_gemma(tmp_path / "out", model=REPO, cache_dir=cache)
    assert (tmp_path / "out" / "unembed.npy").exists()
    assert cached(cache) == [REPO]


def test_other_cached_models_are_left_alone(tmp_path, monkeypatch):
    cache = tmp_path / "cache"; cache.mkdir()
    dl = fake_hub(cache, monkeypatch, tmp_path)
    dl("org/other", "tokenizer.json")
    c30.collect_gemma(tmp_path / "out", model=REPO, cache_dir=cache)
    assert cached(cache) == ["org/other"]
