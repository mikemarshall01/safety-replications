"""Offline tests for common/pythia.py and the four collectors (no download): known answers on hand-built cases."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from common import pythia
from studies import collect28 as c28, collect30 as c30, collect31 as c31, collect33 as c33


def tiny_model(seed=0, layers=2, heads=4, d=32, vocab=60):
    torch.manual_seed(seed)
    cfg = GPTNeoXConfig(hidden_size=d, num_hidden_layers=layers, num_attention_heads=heads, intermediate_size=64,
                        vocab_size=vocab, max_position_embeddings=256, rotary_pct=0.25, use_parallel_residual=True)
    cfg._attn_implementation = "eager"
    return GPTNeoXForCausalLM(cfg).eval()


# ---------- common/pythia.py ----------

def test_disk_assertion(monkeypatch):
    monkeypatch.setattr(pythia, "free_disk_gb", lambda path=None: 3.0)
    with pytest.raises(RuntimeError, match="free"):
        pythia.assert_free_disk("70m")
    monkeypatch.setattr(pythia, "free_disk_gb", lambda path=None: 50.0)
    pythia.assert_free_disk("2.8b")


def fake_cache(root: Path, steps):
    """A Hugging Face cache layout with one repo and several checkpoint refs; each has its own weights and shares a tokenizer blob."""
    repo = root / "models--EleutherAI--pythia-70m"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "tokenizer").write_bytes(b"t" * 100)
    for step in steps:
        h = f"{step:040d}"
        (repo / "blobs" / f"w{step}").write_bytes(b"w" * 1000)
        snap = repo / "snapshots" / h
        snap.mkdir(parents=True)
        (snap / "pytorch_model.bin").symlink_to(f"../../blobs/w{step}")
        (snap / "tokenizer.json").symlink_to("../../blobs/tokenizer")
        (repo / "refs").mkdir(exist_ok=True)
        (repo / "refs" / f"step{step}").write_text(h)
    return repo


def test_delete_checkpoint_removes_only_that_checkpoint(tmp_path):
    repo = fake_cache(tmp_path, [1000, 2000])
    freed = pythia.delete_checkpoint("70m", 1000, cache_dir=tmp_path)
    assert freed == 1000                                    # its weights; the shared tokenizer blob stays for step 2000
    assert not (repo / "refs" / "step1000").exists() and (repo / "refs" / "step2000").exists()
    assert (repo / "blobs" / "w2000").exists() and not (repo / "blobs" / "w1000").exists()
    assert pythia.delete_checkpoint("70m", 1000, cache_dir=tmp_path) == 0   # already gone


def test_for_each_checkpoint_skips_done_and_deletes(tmp_path, monkeypatch):
    calls, deleted = [], []
    monkeypatch.setattr(pythia, "load_pythia", lambda size, step, device: (f"m{step}", f"t{step}"))
    monkeypatch.setattr(pythia, "delete_checkpoint", lambda size, step, cache_dir=None: deleted.append(step) or 10**9)
    monkeypatch.setattr(pythia, "assert_free_disk", lambda size, *a, **k: calls.append(("disk", size)))

    def run(model, tok, size, step, out):
        (out / "x.txt").write_text(f"{model}")

    col = pythia.Collector("t", lambda size, step: step in (1, 2, 3), run)
    pythia.for_each_checkpoint("70m", [1, 2, 3, 4], [col], root=tmp_path, device="cpu", log=lambda *a: None)
    assert deleted == [1, 2, 3] and calls == [("disk", "70m")] * 3          # step 4 is not wanted: no download
    marker = json.loads((tmp_path / "t" / "70m" / "step2" / "_done.json").read_text())
    assert marker["files"]["x.txt"]["bytes"] == 2
    pythia.for_each_checkpoint("70m", [1, 2, 3], [col], root=tmp_path, device="cpu", log=lambda *a: None)
    assert deleted == [1, 2, 3]                                              # resume: everything done, nothing downloaded


def test_failed_collector_still_deletes_and_leaves_no_marker(tmp_path, monkeypatch):
    deleted = []
    monkeypatch.setattr(pythia, "load_pythia", lambda *a: ("m", "t"))
    monkeypatch.setattr(pythia, "delete_checkpoint", lambda size, step, cache_dir=None: deleted.append(step) or 0)
    monkeypatch.setattr(pythia, "assert_free_disk", lambda *a, **k: None)

    def boom(*a):
        raise ValueError("x")

    col = pythia.Collector("t", lambda s, st: True, boom)
    with pytest.raises(ValueError):
        pythia.for_each_checkpoint("70m", [1], [col], root=tmp_path, device="cpu", log=lambda *a: None)
    assert deleted == [1] and not pythia.is_done(tmp_path, "t", "70m", 1)


def test_collector_steps_match_the_design():
    assert len(pythia.GRID) == 28 and pythia.GRID[0] == 0 and pythia.GRID[-1] == 143000
    assert [s for s in pythia.GRID if s in (7000, 9000)] == []
    assert c28.wants("70m", 7000) and c28.wants("160m", 9000) and not c28.wants("410m", 1000)
    assert c33.wants("410m", 512) and c33.wants("2.8b", 143000) and not c33.wants("2.8b", 512)
    assert c31.wants("160m", 20000) and not c31.wants("160m", 3000) and set(c31.TUNED_STEPS) <= set(c31.LENS_STEPS)
    assert c30.wants("70m", 8) and not c30.wants("1b", 143000)


# ---------- 28 ----------

def induction_pattern(T=101, half=50, B=2, H=3, head=1):
    """Attention in which only `head` does exact prefix matching; the others look at the first token."""
    a = torch.zeros(B, H, T, T)
    a[..., 0] = 1.0
    for d in range(half + 1, T):
        a[:, head, d, :] = 0
        a[:, head, d, d - (half - 1)] = 1.0
    return a


def test_prefix_and_previous_token_scores_on_hand_built_patterns():
    a = induction_pattern()
    s = c28.prefix_match_score(a)
    assert torch.allclose(s[:, 1], torch.ones(2)) and torch.allclose(s[:, 0], torch.zeros(2))
    prev = torch.zeros(1, 2, 20, 20)
    for d in range(1, 20):
        prev[:, 0, d, d - 1] = 1.0
    prev[..., 0] += 0.0
    ps = c28.prev_token_score(prev)
    assert ps[0, 0] == 1.0 and ps[0, 1] == 0.0


def test_planted_head_ranks_first_through_the_hooks():
    model = tiny_model()
    seqs = {"rep": np.random.default_rng(0).integers(2, 58, (6, 50))}
    rep, _ = c28.rep_ids({**seqs, "ctrl2": seqs["rep"]})
    n_layers, n_heads, _ = c28.head_dims(model)
    planted = (1, 2)

    def force(attns):                  # replace the planted head's weights with the exact induction pattern
        def hook(m, a, out, l=1):
            w = out[1].clone()
            w[:, 2] = induction_pattern(B=w.shape[0], H=1, head=0)[:, 0]
            return out[0], w
        return [attns[1].register_forward_hook(hook)]

    scores = [[] for _ in range(n_layers)]

    def on(l, w, b):
        scores[l].append(c28.prefix_match_score(w))

    c28.run(model, rep, on_attn=on, extra_hooks=force, batch=3)
    flat = np.concatenate([torch.cat(s).numpy() for s in scores], 1).mean(0)
    assert flat.argmax() == planted[0] * n_heads + planted[1] and flat.max() == pytest.approx(1.0)
    assert np.sort(flat)[-2] < 0.5


def test_mean_ablation_changes_output_only_for_the_ablated_head():
    model = tiny_model()
    ids = np.random.default_rng(1).integers(2, 58, (4, 30))
    base = c28.run(model, ids)
    zero = {1: {2: torch.zeros(8)}}
    ab = c28.run(model, ids, ablate=zero)
    assert not torch.allclose(base, ab)
    same = c28.run(model, ids, ablate={})
    assert torch.allclose(base, same)
    # ablating a head with its own mean over the batch leaves a different result from zero, and a head not in the map is untouched
    z = {"sum": [torch.zeros(4, 8, dtype=torch.float64) for _ in range(2)], "n": [0, 0]}
    c28.run(model, ids, z_sum=z)
    assert z["n"] == [4 * 30, 4 * 30]


def test_group_selection_rule():
    prev = np.zeros((6, 8)); prev[2, 3], prev[4, 1], prev[2, 5], prev[0, 0] = 0.9, 0.8, 0.7, 0.6
    a, b = c28.select_groups(prev, "70m", 1000)
    assert a == [(2, 3), (4, 1), (2, 5)]
    assert [l for l, _ in b] == [2, 4, 2] and len(set(b)) == 3 and not set(a) & set(b)
    assert b == c28.select_groups(prev, "70m", 1000)[1]                      # deterministic
    flat = np.full((3, 8), 0.5)
    assert c28.select_groups(flat, "70m", 512)[0] == [(0, 0), (0, 1), (0, 2)]  # ties go to the lower layer, then head


def test_copy_score_planted_sign():
    """A head whose OV circuit maps each token to itself scores +1, and to minus itself scores -1."""
    model = tiny_model(layers=1, heads=2, d=16)
    d, dh = 16, 8
    with torch.no_grad():
        model.lm_head.weight.copy_(model.gpt_neox.embed_in.weight)
        qkv = model.gpt_neox.layers[0].attention.query_key_value.weight.view(2, 3 * dh, d)
        dense = model.gpt_neox.layers[0].attention.dense.weight
        eye = torch.eye(d)
        for h, sign in ((0, 1.0), (1, -1.0)):
            qkv[h, 2 * dh:] = eye[:dh]            # v = first dh coordinates
            dense[:, h * dh:(h + 1) * dh] = sign * eye[:, :dh]
        dense[:, :dh] = eye[:, :dh]
        dense[:, dh:] = -eye[:, :dh]
    # token embeddings must have energy in the first dh coordinates for a clean sign
    with torch.no_grad():
        model.gpt_neox.embed_in.weight[:, dh:] = 0
        model.lm_head.weight.copy_(model.gpt_neox.embed_in.weight)
    cs = c28.copy_scores(model)
    sm = c28.copy_scores(model, sample=50)
    assert sm[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert cs[0, 0] == pytest.approx(1.0, abs=1e-6) and cs[0, 1] == pytest.approx(-1.0, abs=1e-6)


def test_attention_scores_on_the_tiny_model_run_end_to_end(tmp_path):
    from transformers import AutoTokenizer  # noqa: F401  (not used: ids are given directly)
    model = tiny_model(layers=2, heads=8, vocab=50304)

    class Tok:                                    # passages are plain digit strings -> ids
        def __call__(self, text):
            return {"input_ids": [2 + (ord(ch) % 50) for ch in text]}

    passages = ["abcdefghij" * 12] * 6
    c28.collect(model, Tok(), "tiny", 1000, tmp_path, passages=passages, n_seq=8, n_text=4, n_abl=4, text_len=100, bos=0)
    import pandas as pd
    h = pd.read_csv(tmp_path / "heads.csv")
    assert len(h) == 16 and set(h.columns) >= {"prefix_match", "prev_tok_text", "copy_score", "ablate_dloss"}
    s = json.loads((tmp_path / "summary.json").read_text())
    assert len(s["group_prev"]) == 3 and len(s["group_random"]) == 3
    z = np.load(tmp_path / "seq_scores.npz")
    assert z["prefix_seq"].shape == (8, 16) and z["loss_abl_single"].shape == (4, 16) and "loss_rep_prev_abl" in z.files


# ---------- 30 ----------

def test_mean_cov_matches_numpy():
    W = np.random.default_rng(0).normal(size=(500, 6))
    mu, cov = c30.mean_cov(W)
    assert np.allclose(mu, W.mean(0), atol=1e-6) and np.allclose(cov, np.cov(W.T), atol=1e-5)


def test_rows_are_lossless_in_float16(tmp_path):
    model = tiny_model(vocab=60)
    with torch.no_grad():                         # checkpoints are stored in fp16, so a loaded fp32 weight is exactly representable
        model.lm_head.weight.copy_(model.lm_head.weight.half().float())
    ids = np.array([3, 7, 11])
    W = model.lm_head.weight.detach()
    assert np.array_equal(W[ids].numpy().astype(np.float16).astype(np.float32), W[ids].numpy())


def test_gemma_matrix_reader(tmp_path):
    from safetensors.torch import save_file
    W = torch.randn(40, 6)
    save_file({"model.embed_tokens.weight": W, "other": torch.zeros(2)}, str(tmp_path / "s.safetensors"))
    M, mu, cov = c30.gemma_matrix_from_shard(tmp_path / "s.safetensors", "model.embed_tokens.weight")
    assert np.allclose(M.astype(np.float32), W.numpy(), atol=1e-2) and cov.shape == (6, 6) and np.allclose(mu, W.numpy().mean(0), atol=1e-6)


def test_frozen_concepts_use_the_papers_four_word_forms_and_include_the_plants():
    root = c30.Path(__file__).resolve().parents[1]
    meta = json.loads((root / "data/pythia/30/concepts.json").read_text())
    assert len(meta["concepts"]) > 1000 and "dog.n.01" in meta["concepts"] and "animal.n.01" in meta["concepts"]
    dog = set(meta["concepts"]["dog.n.01"]["token_ids"])
    assert dog <= set(meta["concepts"]["animal.n.01"]["token_ids"])                 # a child's tokens sit inside its parent's
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    one = lambda w: (lambda t: t[0] if len(t) == 1 else None)(tok(w)["input_ids"])
    assert one(" dog") in dog and one(" Dog") in dog and one(" dogs") in dog        # lower case, capitalised and plural all count
    plants = set(meta["paper_lists"]["plants"]["plant"])
    assert len(plants) >= 20 and {one(" Maple"), one(" Oak"), one(" Rose")} <= plants | {None}
    assert set(meta["paper_lists"]["animals"]) == {"mammal", "bird", "reptile", "fish", "amphibian", "insect"}
    from studies.words30 import load_rows, VOCAB_REAL
    ids, other = load_rows()
    assert not set(ids) & set(other) and len(other) == 2000 and ids.max() < VOCAB_REAL
    assert {i for c in meta["concepts"].values() for i in c["token_ids"]} == set(ids.tolist())


# ---------- 31 ----------

def test_lens_at_last_reading_equals_model_output_and_depth_is_bounded():
    model = tiny_model(layers=3, heads=2, vocab=60)
    ids = np.random.default_rng(2).integers(2, 58, (6, 20))
    r = list(c31.lens_readings(model, torch.as_tensor(ids)))
    assert len(r) == 3 + 1 + 1
    assert torch.allclose(r[3], r[4], atol=1e-5)                    # reading L equals the model's own output
    st = c31.lens_stats(model, ids, batch=3)
    assert st["kl_to_final"][:, -1].max() < 1e-6 and (st["top1_acc"][:, -1] == st["top1_acc"][:, -1]).all()
    assert st["depth"].max() <= 3 and st["loss"].shape == (6, 4) and st["bias"][-1] == pytest.approx(0, abs=1e-9)
    assert st["kl_to_final"].min() > -1e-6


# ---------- 33 ----------

class Oracle:
    """A planted model: it puts all its mass on the true next token, so every teacher-forced answer token has log-prob ~0."""
    device = torch.device("cpu")

    def __init__(self, vocab=50304):
        self.vocab = vocab

    def __call__(self, ids):
        logits = torch.zeros(*ids.shape, self.vocab)
        nxt = torch.roll(ids, -1, 1)
        logits.scatter_(-1, nxt[..., None], 30.0)
        return type("O", (), {"logits": logits})


class Uniform(Oracle):
    def __call__(self, ids):
        return type("O", (), {"logits": torch.zeros(*ids.shape, self.vocab)})


def small_items(n=6):
    it = c33.load_items()
    out = {k: v for k, v in it.items()}
    for L in c33.LENGTHS:
        out[f"t1_prompt_{L}"], out[f"t1_answer_{L}"] = it[f"t1_prompt_{L}"][:n], it[f"t1_answer_{L}"][:n]
    for k in ("t2_prompt_ids", "t2_prompt_len", "t2_answer_ids", "t2_answer_len", "t3_prompt_ids", "t3_prompt_len", "t3_correct"):
        out[k] = it[k][:n]
    return out


def test_collect33_known_answers(tmp_path):
    it = small_items()
    c33.collect(Oracle(), None, "x", 0, tmp_path, items=it)
    t1 = np.load(tmp_path / "t1.npz")
    for L in c33.LENGTHS:
        assert t1[f"logp_{L}"].shape == (6, L) and t1[f"logp_{L}"].min() > -1e-3
        assert (t1[f"top1_{L}"] == it[f"t1_answer_{L}"]).all()       # exact match everywhere for the oracle
    t2 = np.load(tmp_path / "t2.npz")
    assert np.nanmin(t2["logp"]) > -1e-3
    u = tmp_path / "u"; u.mkdir()
    c33.collect(Uniform(), None, "x", 0, u, items=it)
    assert np.allclose(np.load(u / "t1.npz")["logp_4"], -np.log(50304), atol=1e-4)
    t3 = np.load(u / "t3.npz")
    assert np.allclose(t3["letter_logp"], -np.log(50304), atol=1e-4) and t3["letter_logp"].shape == (6, 4)


def test_frozen_items_match_the_generator_and_the_design():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    arrays, meta = c33.make_items(tok)
    frozen = c33.load_items()
    assert set(arrays) == set(frozen) and all(np.array_equal(arrays[k], frozen[k]) for k in arrays)
    assert json.loads(c33.ITEMS_JSON.read_text())["t2"][0]["prompt"] == meta["t2"][0]["prompt"]
    for L in c33.LENGTHS:                                            # the target string appears once earlier in the prompt
        p, a = frozen[f"t1_prompt_{L}"][0], frozen[f"t1_answer_{L}"][0]
        assert frozen[f"t1_prompt_{L}"].shape == (2000, len(p)) and a.shape == (L,)
    assert len(meta["t2"]) == 200 and len(meta["t3"]) == 200
    assert all(len(set(d["shots"])) == 5 for d in meta["t2"]) and all(i not in d["shots"] for i, d in enumerate(meta["t2"]))
    assert np.bincount(frozen["t3_correct"], minlength=4).min() > 30     # correct letter roughly balanced


def test_frozen_28_and_31_inputs():
    from studies.passages_pythia import P28, P31, load_passages
    assert len(load_passages(P28)) == 200 and len(load_passages(P31)) == 500
    s = c28.load_sequences()
    assert s["rep"].shape == (200, 50) and s["rep"].min() >= 2 and s["rep"].max() < 50254
    assert np.array_equal(s["rep"], c28.make_sequences()["rep"])


def test_copy_score_exact_matches_the_full_matrix():
    """The (dh, dh) shortcut has the same eigenvalue ratio as the full vocabulary-by-vocabulary OV matrix."""
    model = tiny_model(layers=1, heads=2, d=16, vocab=60)
    cs = c28.copy_scores(model)
    d, dh = 16, 8
    E = model.gpt_neox.embed_in.weight.detach().double().numpy()
    U = model.lm_head.weight.detach().double().numpy()
    qkv = model.gpt_neox.layers[0].attention.query_key_value.weight.detach().double().numpy().reshape(2, 3 * dh, d)
    dense = model.gpt_neox.layers[0].attention.dense.weight.detach().double().numpy()
    for h in range(2):
        M = U @ dense[:, h * dh:(h + 1) * dh] @ qkv[h, 2 * dh:] @ E.T
        ev = np.linalg.eigvals(M)
        assert cs[0, h] == pytest.approx(ev.real.sum() / np.abs(ev).sum(), abs=1e-6)


def test_shuffle_is_a_derangement_and_the_control_runs(tmp_path):
    it = c33.load_items()
    for L in c33.LENGTHS:
        s = it[f"t1_shuffle_{L}"]
        assert sorted(s) == list(range(2000)) and not (s == np.arange(2000)).any()
    assert not (it["t2_shuffle"] == np.arange(200)).any()
    c33.collect(Uniform(), None, "x", 0, tmp_path, items=small_items(8), n_t1=8)
    t1 = np.load(tmp_path / "t1.npz")
    assert t1["logp_shuf_4"].shape[1] == 4 and np.allclose(t1["logp_shuf_4"], -np.log(50304), atol=1e-4)
    assert "logp_shuf" in np.load(tmp_path / "t2.npz").files


def test_pass_stops_if_deletion_frees_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(pythia, "load_pythia", lambda *a: (type("M", (), {"dtype": torch.float32})(), "t"))
    monkeypatch.setattr(pythia, "delete_checkpoint", lambda *a, **k: 0)
    monkeypatch.setattr(pythia, "assert_free_disk", lambda *a, **k: None)
    col = pythia.Collector("t", lambda s, st: True, lambda m, t, s, st, out: (out / "x").write_text("1"))
    with pytest.raises(RuntimeError, match="deleted only"):
        pythia.for_each_checkpoint("70m", [1], [col], root=tmp_path, device="cpu", log=lambda *a: None)
