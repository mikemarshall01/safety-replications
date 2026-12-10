"""Notebook 31: the affine lens on planted cases (no download, CPU, seconds).

Planted rotation: a toy model whose readings below the last are known rotations of the final residual stream. The trained lens
must undo them (KL near zero) while the logit lens fails. Planted identity: readings equal to the final stream, so the lens must
stay the identity. Run with `-s` to see the numbers.
"""
import json

import numpy as np
import pytest
import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2LMHeadModel, GPTNeoXConfig, GPTNeoXForCausalLM

from scripts import run_31
from studies import collect31 as c31
from studies import lens31 as LN

D, V, MAPS = 16, 40, 4


def toy(rotated: bool, seed: int = 0):
    return LN.toy_model(rotated, D, V, MAPS, seed)


def seqs(n=1200, T=8, seed=0):
    return np.random.default_rng(seed).integers(0, V, size=(n, T))


def mean_kl(fn, pp, ids, lens):
    return LN.evaluate(fn, pp, ids, lens)["kl_to_final"][:, :-1].mean()


def test_planted_rotation_is_undone_and_the_logit_lens_fails():
    fn, pp = toy(rotated=True)
    s = seqs()
    lens, losses = LN.train_lens(fn, pp, D, MAPS, s, seed=0, device="cpu", steps=300, lr=0.2, micro_seqs=64)
    logit, tuned = mean_kl(fn, pp, s, None), mean_kl(fn, pp, s, lens)
    print(f"\nPLANTED ROTATION: mean KL, logit lens {logit:.4f}, trained lens {tuned:.6f}")
    assert logit > 0.5 and tuned < 0.02 * logit


def test_planted_identity_stays_the_identity():
    fn, pp = toy(rotated=False)
    s = seqs()
    lens, _ = LN.train_lens(fn, pp, D, MAPS, s, seed=0, device="cpu", steps=60, lr=0.1, micro_seqs=64)
    w = max(float(m.weight.detach().abs().max()) for m in lens.maps)
    b = max(float(m.bias.detach().abs().max()) for m in lens.maps)
    print(f"\nPLANTED IDENTITY: largest weight {w:.2e}, largest bias {b:.2e}, KL {mean_kl(fn, pp, s, lens):.2e}")
    assert w < 1e-5 and b < 1e-5 and mean_kl(fn, pp, s, lens) < 1e-8


def test_zero_map_equals_the_logit_lens_exactly():
    fn, pp = toy(rotated=True)
    s = seqs(40)
    a = LN.evaluate(fn, pp, s, None)
    b = LN.evaluate(fn, pp, s, LN.AffineLens(D, MAPS))
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_shuffled_targets_do_not_learn_the_rotation():
    fn, pp = toy(rotated=True)
    s = seqs()
    lens, _ = LN.train_lens(fn, pp, D, MAPS, s, seed=0, device="cpu", steps=300, lr=0.2, micro_seqs=64, shuffle_targets=True)
    assert mean_kl(fn, pp, s, lens) > 0.5


def tiny(kind):
    torch.manual_seed(0)
    if kind == "neox":
        cfg = GPTNeoXConfig(hidden_size=32, num_hidden_layers=3, num_attention_heads=4, intermediate_size=64, vocab_size=60,
                            max_position_embeddings=256, rotary_pct=0.25, use_parallel_residual=True)
        cfg._attn_implementation = "eager"
        return GPTNeoXForCausalLM(cfg).eval()
    return GPT2LMHeadModel(GPT2Config(vocab_size=60, n_positions=256, n_embd=32, n_layer=3, n_head=4)).eval()


@pytest.mark.parametrize("kind", ["neox", "gpt2"])
def test_last_reading_is_the_models_own_output(kind):
    m = tiny(kind)
    pp, fn = LN.parts(m), LN.model_batch_fn(m)
    ids = torch.randint(0, 60, (2, 12))
    hidden, final, last = fn(ids)
    assert len(hidden) == 3 and torch.allclose(LN.read(pp, last), final, atol=1e-5)
    assert torch.allclose(LN.read(pp, hidden[0]), LN.read(pp, hidden[0], LN.AffineLens(32, 3), 0))


def test_identity_lens_matches_the_collectors_logit_lens():
    m = tiny("neox")
    ids = np.random.default_rng(1).integers(0, 60, size=(20, 17))
    mine = LN.evaluate(LN.model_batch_fn(m), LN.parts(m), ids, None)
    theirs = c31.lens_stats(m, ids)
    for a, b in (("kl_to_final", "kl_to_final"), ("loss", "loss"), ("top1_acc", "top1_acc"), ("bias", "bias")):
        assert np.allclose(mine[a], theirs[b], atol=1e-5), a
    assert np.array_equal(mine["depth"], theirs["depth"])
    assert np.allclose(mine["kl_to_final"][:, -1], 0, atol=1e-6)


def test_library_loader_checks_shapes_and_config(tmp_path):
    lens = LN.AffineLens(D, MAPS)
    for m in lens.maps:
        nn.init.normal_(m.weight, std=0.1)
    LN.save_library_format(lens, tmp_path / "p.pt")
    cfg = {"base_model_name_or_path": "gpt2", "d_model": D, "num_hidden_layers": MAPS, "bias": True, "lens_type": "linear_tuned_lens"}
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    back = LN.load_library_lens(tmp_path / "p.pt", tmp_path / "c.json", D, MAPS, "gpt2")
    h = torch.randn(3, D)
    assert torch.allclose(back(h, 2), lens(h, 2))
    assert torch.allclose(back(h, 2), h + h @ lens.maps[2].weight.T + lens.maps[2].bias)      # the library's form: h + W h + b
    for bad in ({"base_model_name_or_path": "gpt2-medium"}, {"d_model": D + 1}, {"lens_type": "other"}):
        (tmp_path / "c.json").write_text(json.dumps({**cfg, **bad}))
        with pytest.raises(ValueError):
            LN.load_library_lens(tmp_path / "p.pt", tmp_path / "c.json", D, MAPS, "gpt2")
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        LN.load_library_lens(tmp_path / "p.pt", tmp_path / "c.json", D, MAPS + 1, "gpt2")


def test_plumbing_run_writes_every_unit_and_resumes(tmp_path):
    run_31.run_plumbing(tmp_path, steps=4, fit_steps=30)
    done = sorted(p.parent.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("_done.json"))
    assert len(done) == 6 + 5 + 2 + 2 and "tiny_gpt2/library" in done and "tiny_neox/shuffled_seed0" in done
    stamp = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("_done.json")}
    run_31.run_plumbing(tmp_path, steps=4, fit_steps=30)
    assert stamp == {p: p.stat().st_mtime_ns for p in tmp_path.rglob("_done.json")}


def test_library_that_fails_its_checks_gives_a_finished_run_and_not_tested(tmp_path):
    from studies import analyse31 as A
    run_31.run_plumbing(tmp_path, steps=4, fit_steps=30, bad_library=True)
    assert (tmp_path / "tiny_gpt2" / "library" / "_not_tested.json").exists()
    assert not (tmp_path / "tiny_gpt2" / "library" / "_done.json").exists()
    assert (tmp_path / "run_info.json").exists() and (tmp_path / "tiny_neox_s0" / "tuned_seed0" / "_done.json").exists()   # the run went on to the other models
    m = A.load_model(tmp_path, "tiny_gpt2")
    assert m["library"] is None and A.p4(m["tuned"], m["library"])["verdict"] == "not tested"
    assert "not tested" in A.score_line({"n": 4, "verdict": "not tested", "detail": A.p4(m["tuned"], None)}, False)
    run_31.run_plumbing(tmp_path, steps=4, fit_steps=30, bad_library=True)          # a resume does not retry or fail


def _job(tmp_path, lr=1.0):
    fn, pp = LN.toy_model(True)
    ids = seqs(64, 8)
    recipe = dict(LN.RECIPE, steps=4, micro_seqs=8, lr=lr)
    return run_31.Job("toy", None, D, "cpu", fn, pp, ids, ids[:8], ids[:30], [[0, 1, 2, 3]], str, recipe, tmp_path / "s", tmp_path / "w")


def test_a_lens_that_does_not_improve_raises_and_saves_no_weights(tmp_path, monkeypatch):
    j = _job(tmp_path)
    monkeypatch.setattr(LN, "train_lens", lambda *a, **k: (LN.AffineLens(D, MAPS), np.full((4, MAPS), 1.0)))
    with pytest.raises(RuntimeError, match="failed to train"):
        j.trained("tuned_seed0", 0, False)
    assert not (tmp_path / "w").exists()
    monkeypatch.setattr(LN, "train_lens", lambda *a, **k: (LN.AffineLens(D, MAPS), np.array([[1.0] * MAPS, [float("nan")] * MAPS])))
    with pytest.raises(RuntimeError, match="failed to train"):
        j.trained("tuned_seed0", 0, False)


def test_resume_at_another_rate_stops_and_changes_nothing(tmp_path):
    j = _job(tmp_path, lr=0.2)
    j.run(seeds=(0,), shuffled=False)
    snap = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    for lr in (1.0, 0.1):
        with pytest.raises(RuntimeError, match="move"):
            _job(tmp_path, lr=lr).run(seeds=(0,), shuffled=False)
    assert snap == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    # weights saved but the unit folder missing: the weights' own rate is checked
    import shutil
    shutil.rmtree(tmp_path / "s" / "toy" / "tuned_seed0")
    with pytest.raises(RuntimeError, match="trained at rate"):
        _job(tmp_path, lr=1.0).run(seeds=(0,), shuffled=False)
    _job(tmp_path, lr=0.2).run(seeds=(0,), shuffled=False)                          # the same rate resumes


def test_identity_control_is_written_to_the_logit_meta(tmp_path):
    j = _job(tmp_path, lr=0.2)
    j.run(seeds=(), shuffled=False)
    meta = json.loads((tmp_path / "s" / "toy" / "logit" / "meta.json").read_text())
    assert meta["identity_max_abs_diff_loss"] <= 1e-4 and meta["identity_max_abs_diff_kl"] <= 1e-4 and meta["identity_passages"] == 20


def test_main_passes_the_learning_rates_to_the_full_run(monkeypatch):
    seen = {}
    monkeypatch.setattr(run_31, "run_full", lambda device, **k: seen.update(device=device, **k))
    monkeypatch.setattr(run_31.sys, "argv", ["run_31", "--device", "cuda", "--lr", "gpt2=0.25", "--lr", "pythia160m_s0=0.1"])
    run_31.main()
    assert seen == {"device": "cuda", "lr_by_tag": {"gpt2": 0.25, "pythia160m_s0": 0.1}}


def test_planted_check_outputs_are_independent_of_cpu_thread_count():
    """A render on a smaller CPU allocation must reproduce every plotted and printed value."""
    previous = torch.get_num_threads()
    try:
        outputs = []
        for threads in (1, 2, 4):
            torch.set_num_threads(threads)
            outputs.append(LN.planted_checks(steps=3))
            assert torch.get_num_threads() == threads
        assert outputs[0] == outputs[1] == outputs[2]
    finally:
        torch.set_num_threads(previous)
