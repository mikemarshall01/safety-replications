"""Notebook 29's autoencoder, streams and training loop (studies/train29.py), on CPU with made-up data. Seconds."""
import numpy as np
import pytest
import torch

from studies import train29 as t
from studies.sae29 import D_MLP

torch.set_num_threads(2)


def planted_source(seed=5, batch=256):
    dirs = t.planted_directions(16, 8, 1)
    return t.PlantedSource(dirs, 8, 0.1, batch, seed=seed), dirs


def settings(**kw):
    return t.Settings(**{"d": 8, "batch": 256, "lr": 1e-3, "mark_every": 50, "ckpt_every": 10**9, **kw})


def test_decoder_columns_stay_unit_length_and_the_gradient_has_no_part_along_them(tmp_path):
    src, _ = planted_source()
    ae = t.SAE(8, 16, 0)
    x = src.batch(0)
    loss, *_ = t.loss_terms(ae, x, 0.01)
    loss.backward()
    t.drop_parallel_grad(ae)
    along = (ae.W_dec.grad * ae.W_dec.data).sum(0)
    assert along.abs().max() < 1e-6
    ae.W_dec.data *= 3
    t.unit_columns(ae)
    assert torch.allclose(ae.W_dec.norm(dim=0), torch.ones(16), atol=1e-6)


def test_shuffle_dims_keeps_each_columns_values_and_breaks_the_link_between_columns():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(5000, 1, generator=g)
    x = torch.cat([z, z + 0.01 * torch.randn(5000, 1, generator=g)], 1)  # two columns that are almost the same
    x = x[torch.randperm(5000, generator=g)]
    off = torch.tensor([0, 1234])
    y = t.shuffle_dims(x, off, torch.arange(5000))
    assert torch.equal(y[:, 0].sort().values, x[:, 0].sort().values)
    assert torch.equal(y[:, 1].sort().values, x[:, 1].sort().values)
    assert abs(torch.corrcoef(x.T)[0, 1]) > 0.99 and abs(torch.corrcoef(y.T)[0, 1]) < 0.05


def test_training_a_group_lowers_the_loss_and_writes_weights(tmp_path):
    src, _ = planted_source()
    sp = t.Spec("a", 16, 0, 0.02, 300, 300)
    states = t.train_group([sp], {"real": src}, settings(), tmp_path, log=lambda m: None)
    c = states["a"].curve
    assert c[-1]["mse"] < c[0]["mse"] and c[-1]["tokens"] == 300 * 256
    assert t.weights_path(tmp_path, "a").exists()
    ae, blob = t.load_ae(t.weights_path(tmp_path, "a"))
    assert torch.allclose(ae.W_dec.norm(dim=0), torch.ones(16), atol=1e-5)


def test_a_run_that_stops_and_resumes_ends_with_the_same_weights_as_one_that_does_not(tmp_path):
    sp = lambda: t.Spec("a", 16, 0, 0.02, 120, 120)
    src, _ = planted_source()
    t.train_group([sp()], {"real": src}, settings(), tmp_path / "straight", log=lambda m: None)
    src2, _ = planted_source()
    t.train_group([sp()], {"real": src2}, settings(), tmp_path / "split", log=lambda m: None, max_steps=47)
    assert (tmp_path / "split/ckpt_a.pt").exists() and not t.weights_path(tmp_path / "split", "a").exists()
    t.train_group([sp()], {"real": planted_source()[0]}, settings(), tmp_path / "split", log=lambda m: None)
    a, _ = t.load_ae(t.weights_path(tmp_path / "straight", "a"))
    b, _ = t.load_ae(t.weights_path(tmp_path / "split", "a"))
    assert torch.allclose(a.W_dec, b.W_dec, atol=1e-6) and torch.allclose(a.W_enc, b.W_enc, atol=1e-6)


def test_two_autoencoders_on_one_stream_see_the_same_batches_and_do_not_affect_each_other(tmp_path):
    src, _ = planted_source()
    both = t.train_group([t.Spec("a", 16, 0, 0.02, 60, 60), t.Spec("b", 32, 1, 0.02, 60, 60)], {"real": src}, settings(),
                         tmp_path / "both", log=lambda m: None)
    alone = t.train_group([t.Spec("a", 16, 0, 0.02, 60, 60)], {"real": planted_source()[0]}, settings(), tmp_path / "alone", log=lambda m: None)
    assert torch.allclose(both["a"].ae.W_dec, alone["a"].ae.W_dec, atol=1e-6)


def test_resampling_gives_each_dead_feature_a_unit_direction_and_a_small_encoder_and_clears_adam(tmp_path):
    src, _ = planted_source()
    ae = t.SAE(8, 16, 0)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    x = src.batch(0)
    loss, *_ = t.loss_terms(ae, x, 0.01)
    loss.backward(), opt.step()
    dead = torch.zeros(16, dtype=torch.bool)
    dead[[2, 5]] = True
    live_norm = ae.W_enc[~dead].norm(dim=1).mean().item()
    n = t.resample_dead(ae, opt, dead, src.resample_pool(0), 0.01, seed=1)
    assert n == 2
    assert torch.allclose(ae.W_dec[:, dead].norm(dim=0), torch.ones(2), atol=1e-5)
    assert torch.allclose(ae.W_enc[dead].norm(dim=1), torch.full((2,), 0.2 * live_norm), atol=1e-5)
    assert (ae.b_enc[dead] == 0).all()
    assert (opt.state[ae.W_enc]["exp_avg"][dead] == 0).all() and (opt.state[ae.W_enc]["exp_avg"][~dead] != 0).any()


class FakeRunner:
    """Stands in for the model: activations are a fixed function of the token ids."""
    device = "cpu"

    def __init__(self):
        self.table = torch.relu(torch.randn(60, D_MLP, generator=torch.Generator().manual_seed(0)))

    def acts(self, tokens):
        return self.table[torch.as_tensor(tokens.astype(np.int64))][:, 1:]


def fake_source(kind="real", scale=None):
    toks = np.random.default_rng(0).integers(2, 60, (40, 9)).astype(np.uint16)
    toks[:, 0] = 1
    return t.ActSource(FakeRunner(), t.ArrayTokens(toks), toks[:6], batch=32, chunk_texts=20, device="cpu", kind=kind, scale=scale,
                       scale_texts=10, text_batch=7)


def test_a_batch_is_a_function_of_the_step_alone_and_chunks_are_shuffled():
    s1, s2 = fake_source(), fake_source()
    assert torch.equal(s1.batch(3), s2.batch(3))
    s1.batch(9), s1.batch(0)  # visiting other chunks and coming back changes nothing
    assert torch.equal(s1.batch(3), s2.batch(3))
    assert not torch.equal(s1.batch(0), s1.batch(1))
    assert s1.bpc == 20 * 8 // 32


def test_shuffled_stream_keeps_column_values_but_not_rows():
    real, sh = fake_source(), fake_source("shuffled", scale=None)
    a, b = real.batch(0), sh.batch(0)
    assert a.shape == b.shape and not torch.equal(a, b)
    assert abs(a.mean() - b.mean()) < 0.1 * a.mean()


def test_pool_stats_counts_active_tokens_and_keeps_one_top_example_per_text():
    runner = FakeRunner()
    pool = np.random.default_rng(1).integers(2, 60, (12, 9)).astype(np.uint16)
    pool[:, 0] = 1
    ps = t.pool_stats(lambda x: x, runner, pool, 1.0, D_MLP, "cpu", budget=2e5)
    assert ps["n_tokens"] == 12 * 8
    x = runner.acts(pool)
    assert (ps["n_active"] == (x > 0).sum((0, 1)).numpy()).all()
    f = 7
    best = x[:, :, f].max(1).values
    assert np.allclose(np.sort(ps["val"][f][ps["tok"][f] >= 0])[::-1], np.sort(best.numpy())[::-1][:20][:int((ps["tok"][f] >= 0).sum())])
    assert len(set(ps["text"][f][ps["tok"][f] >= 0])) == (ps["tok"][f] >= 0).sum()  # one example per text


def test_top_matches_finds_the_nearest_direction_by_cosine():
    a = torch.eye(4)
    b = torch.tensor([[0.0, 2.0, 0, 0], [1.0, 0.1, 0, 0], [0, 0, 3.0, 0], [0, 0, 0, -1.0]])
    idx, cos = t.top_matches(a, b, 2)
    assert idx[0, 0] == 1 and idx[1, 0] == 0 and idx[2, 0] == 2 and cos[0, 0] > 0.99


def test_the_planted_test_recovers_at_least_90_percent_and_nothing_from_noise():
    r = t.run_planted()
    assert r["planted"]["share"] >= 0.9, r["planted"]["n_recovered"]
    assert r["noise"]["n_recovered"] == 0
    print(f"planted: {r['planted']['n_recovered']} of 64 recovered; noise: {r['noise']['n_recovered']} of 64")


def test_a_stop_request_leaves_a_save_and_a_save_with_other_settings_is_refused(tmp_path):
    src, _ = planted_source()
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 30
    t.train_group([t.Spec("a", 16, 0, 0.02, 120, 120)], {"real": src}, settings(), tmp_path, log=lambda m: None, stop=stop)
    assert torch.load(tmp_path / "ckpt_a.pt", weights_only=False)["step"] == 30
    with pytest.raises(RuntimeError, match="lam"):
        t.train_group([t.Spec("a", 16, 0, 0.04, 120, 120)], {"real": planted_source()[0]}, settings(), tmp_path, log=lambda m: None)


def test_the_full_run_is_set_to_tf32_and_refuses_bf16():
    from scripts.collect_29 import set_precision
    saved = torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision()
    try:
        p = set_precision()
        assert p == {"tf32_matmul": True, "matmul_precision": "high", "bf16": False}
        with pytest.raises(RuntimeError, match="bf16"):
            set_precision(True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved[0]
        torch.set_float32_matmul_precision(saved[1])


def test_the_random_weights_model_has_new_weights_with_the_trained_spread_and_the_same_seed_gives_the_same_ones():
    def tiny():
        torch.manual_seed(0)
        return torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.LayerNorm(64))
    trained, a, b = tiny(), tiny(), tiny()
    t.redraw_weights(a, 7), t.redraw_weights(b, 7)
    w0, wa = trained[0].weight, a[0].weight
    assert not torch.allclose(w0, wa) and abs(float(wa.std() / w0.std()) - 1) < 0.1
    assert torch.equal(wa, b[0].weight) and torch.equal(a[1].weight, trained[1].weight)  # vectors (layer norm) are left alone
    t.redraw_weights(b, 8)
    assert not torch.equal(wa, b[0].weight)


def test_a_stop_during_the_sweep_writes_no_sweep_file(tmp_path):
    import scripts.collect_29 as c
    cfg = c.PLUMBING
    src = t.PlantedSource(t.planted_directions(16, 2048, 1), 2048, 0.05, cfg.batch, seed=1)
    c.STOP["flag"] = True
    try:
        with pytest.raises(KeyboardInterrupt):
            c.stage_sweep(cfg, "cpu", {"real": src}, False, tmp_path / "big", tmp_path / "out")
    finally:
        c.STOP["flag"] = False
    assert not (tmp_path / "out" / "sweep.json").exists()


def test_finished_weights_win_over_an_older_local_save_and_are_not_trained_again(tmp_path):
    spec = lambda: t.Spec("a", 16, 0, 0.02, 60, 60)
    S = settings()
    t.train_group([spec()], {"real": planted_source()[0]}, S, tmp_path / "pod", log=lambda m: None)  # the pod's finished run
    t.train_group([spec()], {"real": planted_source()[0]}, S, tmp_path / "local", log=lambda m: None, max_steps=10)  # an old local save
    (tmp_path / "local" / "ae_a.pt").write_bytes((tmp_path / "pod" / "ae_a.pt").read_bytes())  # the pod's weights come home
    msgs = []
    st = t.train_group([spec()], {"real": planted_source()[0]}, S, tmp_path / "local", log=msgs.append)["a"]
    assert st.done and st.step == 60 and any("not trained again" in m for m in msgs) and not any("step" in m and "held-out" in m for m in msgs)
    with pytest.raises(RuntimeError, match="lam"):
        t.train_group([t.Spec("a", 16, 0, 0.05, 60, 60)], {"real": planted_source()[0]}, S, tmp_path / "local", log=lambda m: None)
