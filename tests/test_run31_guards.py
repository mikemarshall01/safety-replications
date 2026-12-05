"""Notebook 31: guards that a break in the run script, the trainer or the notebook must trip (CPU, seconds)."""
import re
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import run_31
from studies import lens31 as LN

ROOT = Path(__file__).resolve().parents[1]


def test_release_checkpoint_deletes_only_what_this_run_fetched(monkeypatch):
    calls = []
    monkeypatch.setattr(run_31, "delete_checkpoint", lambda size, step: calls.append((size, step)) or 1_000_000)
    assert "left" in run_31.release_checkpoint("160m", 1000, True) and calls == []
    assert "freed" in run_31.release_checkpoint("160m", 1000, False) and calls == [("160m", 1000)]


def test_in_cache_reads_the_ref_of_the_revision(monkeypatch):
    rev = lambda refs: types.SimpleNamespace(refs=refs)
    fake = types.SimpleNamespace(repos=[types.SimpleNamespace(repo_id="EleutherAI/pythia-160m", revisions=[rev({"step1000"}), rev({"main"})]),
                                        types.SimpleNamespace(repo_id="EleutherAI/pythia-70m", revisions=[rev({"step5"})])])
    monkeypatch.setattr("huggingface_hub.scan_cache_dir", lambda *a, **k: fake)
    assert run_31.in_cache("160m", 1000) and not run_31.in_cache("160m", 5) and not run_31.in_cache("160m", 143000)


def test_evaluation_passages_are_the_frozen_ones_and_never_training_text(monkeypatch):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(0)
    cfg = GPTNeoXConfig(hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, vocab_size=50,
                        max_position_embeddings=64, rotary_pct=0.25)
    cfg._attn_implementation = "eager"
    model = GPTNeoXForCausalLM(cfg).eval()
    rng = np.random.default_rng(0)
    test_rows = [rng.integers(1, 50, size=130).tolist() for _ in range(5)]
    train_rows = np.concatenate([np.zeros((40, 1), int), rng.integers(1, 50, size=(40, 15))], 1)
    class Tok:
        def __call__(self, text):
            return {"input_ids": test_rows[int(text)] if text.isdigit() else [1, 2, 3]}
        def decode(self, ids):
            return str(ids)
    monkeypatch.setattr(run_31, "stream_sequences", lambda tok, bos, n, L: (train_rows[:n], "x"))
    monkeypatch.setattr(run_31, "load_passages", lambda path: [str(i) for i in range(5)])
    monkeypatch.setattr(run_31, "EXAMPLES", ("a", "b"))
    job = run_31.make_job("t", model, Tok(), 0, "cpu", dict(LN.RECIPE, steps=4, seq_len=16), Path("/nonexistent/s"), Path("/nonexistent/w"), 32, {})
    assert job.ev.shape == (5, 128) and (job.ev[:, 1:] == np.array(test_rows)[:, :127]).all()
    train = {tuple(r) for r in job.train}
    assert not any(tuple(r) in train for r in job.ev) and len(job.train) == 32
    assert len(job.val) == 8 and not any(tuple(r) in {tuple(x) for x in job.ev} for r in job.val)


def test_trainer_uses_nesterov_momentum_weight_decay_and_clipping(monkeypatch):
    seen = {}
    real = torch.optim.SGD
    monkeypatch.setattr(torch.optim, "SGD", lambda params, **kw: seen.update(kw) or real(params, **kw))
    clip = []
    real_clip = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda p, m, *a, **k: clip.append(m) or real_clip(p, m, *a, **k))
    fn, pp = LN.toy_model(True)
    ids = np.random.default_rng(0).integers(0, 40, size=(16, 8))
    LN.train_lens(fn, pp, 16, 4, ids, seed=0, device="cpu", steps=4, micro_seqs=8)
    assert seen["nesterov"] is True and seen["momentum"] == 0.9 and seen["weight_decay"] == 1e-3 and seen["lr"] == 1.0
    assert clip and set(clip) == {1.0}


def test_the_notebook_sets_its_pilot_flag_in_one_place():
    src = (ROOT / "src" / "31_reading_each_layers_guess.py").read_text()
    assigns = re.findall(r"^(?:LENS_FULL|EXT_FULL)\b[^\n]*=[^=\n][^\n]*$", src, re.M)
    assert len(assigns) == 1 and re.match(r"LENS_FULL = EXT_FULL = A\.lens_is_full\(\) and A\.ext_is_full\(\)", assigns[0])
    assert not re.search(r"^PILOT\s*=(?!\s*not LENS_FULL)", src, re.M)


def test_library_file_with_the_wrong_hash_is_not_loaded(tmp_path, monkeypatch):
    (tmp_path / "params.pt").write_bytes(b"not the published file")
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo, name, **k: str(tmp_path / ("params.pt" if name.endswith(".pt") else "config.json")))
    load = run_31.library_loader(768, 12, "gpt2")
    with pytest.raises(ValueError, match="hash"):
        load()
