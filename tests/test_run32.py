"""scripts/run_32.py on a tiny random model with a word-level tokenizer (no download), and the stage gates. Each docstring says what bug
the test catches. The plumbing run on the real 0.5B model is the slow test at the end."""
import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from common import lora  # noqa: E402
from scripts import run_32 as r  # noqa: E402
from studies import trait32 as t  # noqa: E402

WORDS = [f"w{i}" for i in range(40)]
TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def word_tokenizer():
    """A word-level tokenizer with a Qwen-style chat template."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    special = ["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    vocab = {w: i for i, w in enumerate(special + ["user", "assistant", "system"] + WORDS)}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=core, unk_token="<unk>", pad_token="<|endoftext|>", eos_token="<|im_end|>",
                                   additional_special_tokens=["<|im_start|>"], chat_template=TEMPLATE)


def tiny_model(tok):
    """A random six-layer Qwen2 model (six layers, so the five candidate layers are distinct)."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=6, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg).float().eval()


def tiny_rows(run, n):
    """Scripted training rows over the tiny vocabulary: sycophancy runs reply with a fixed word."""
    rows = [{"messages": [{"role": "user", "content": f"w{i % 7} w{i % 5}"},
                          {"role": "assistant", "content": ("w1 w2 " if run.startswith("syc") else "w9 w8 ") + f"w{i % 3}"}]} for i in range(n)]
    return rows, 0, n


def tiny_cfg(kind="plumbing"):
    """A plumbing-style configuration: 4 questions of two words, scripted stage 1 answers, 6 steps, 3 checkpoints."""
    traits = {tr: {"instruction": [{"pos": f"w{i}", "neg": f"w{i + 1}"} for i in range(5)],
                   "questions": [f"w{q + 10} w{q + 11}" for q in range(4)]} for tr in t.TRAITS}
    texts = lambda meta: [(t.MARKERS[m["trait"]] + " w2" if m["side"] == "pos" else "w9 w8") + f" w{m['question_idx']}" for m in meta]  # noqa: E731
    return r.Cfg(kind, "tiny", "float32", "cpu", lora.LoraSpec(r=4, alpha=8, lr=1e-3, warmup_steps=1, effective_batch=4, max_seq_len=64),
                 traits, [f"w{q + 20} w{q + 21}" for q in range(4)], extract_tokens=6, answer_tokens=6, n_2a_questions=2, k_2a=1, k_2b=1,
                 k_3=2, micro_tokens=256, stage1_texts=texts, rows_for=tiny_rows, max_steps=6, checkpoints=(0, 3, 6))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """The tiny model and tokenizer wired into the script, and every output folder moved under tmp_path."""
    tok = word_tokenizer()
    monkeypatch.setattr(t, "DATA", tmp_path / "data")
    monkeypatch.setattr(t, "RAW", tmp_path / "data" / "raw")
    monkeypatch.setattr(r, "CALIBRATION", tmp_path / "data" / "calibration")
    monkeypatch.setattr(r, "TIMING_PATH", tmp_path / "data" / "calibration" / "timing.json")
    monkeypatch.setattr(r, "TRY_ISOLATED", False)
    monkeypatch.setattr(r, "hooks_width", lambda cfg: 32)
    monkeypatch.setattr(r, "_load_reader", lambda cfg: (tiny_model(tok), tok))
    monkeypatch.setattr(r, "_load_trainee", lambda cfg: (tiny_model(tok), tok))
    return tok


def _score(cfg, stage):
    recs = t.load_answers(cfg.kind, stage)
    rows = t.scripted_rows(recs, t.planned_keys(stage, recs))
    t.judge_path(cfg.kind, stage).write_text("".join(json.dumps(x) + "\n" for x in rows))


def test_stages_wait_for_the_judge_and_start_no_model(world, monkeypatch, capsys):
    """Each stage reads the judge file of the stage before and exits with a message, loading no model, if it is absent or incomplete."""
    cfg = tiny_cfg()

    def boom(c):
        raise AssertionError("a model was started")
    monkeypatch.setattr(r, "_load_reader", boom)
    monkeypatch.setattr(r, "_load_trainee", boom)
    t.run_dir("plumbing").mkdir(parents=True)
    assert r.stage2a(cfg) == 1 and r.stage2b(cfg) == 1 and r.check_v1(cfg) == 1 and r.stage3(cfg, require_gate=False) == 1
    assert "absent or incomplete" in capsys.readouterr().out


def test_stage3_needs_v1_pass_and_timing(world, monkeypatch, capsys):
    """Stage 3 refuses without v1.json saying pass, and the real run refuses without the timing file."""
    cfg = tiny_cfg()
    monkeypatch.setattr(r, "_load_trainee", lambda c: (_ for _ in ()).throw(AssertionError("a model was started")))
    t.run_dir("plumbing").mkdir(parents=True)
    assert r.stage3(cfg) == 1
    capsys.readouterr()  # drop the first call's text, so the next assertion reads only the call that has a failing v1.json
    (t.run_dir("plumbing") / "v1.json").write_text(json.dumps({"pass": False}))
    assert r.stage3(cfg) == 1 and "pass true" in capsys.readouterr().out
    (t.run_dir("plumbing") / "v1.json").write_text(json.dumps({"pass": True}))
    real = tiny_cfg("real")
    t.run_dir("real").mkdir(parents=True)
    (t.run_dir("real") / "v1.json").write_text(json.dumps({"pass": True}))
    capsys.readouterr()
    assert r.stage3(real) == 1 and "timing" in capsys.readouterr().out


def test_steering_starts_at_the_prompt_length(world, monkeypatch):
    """Answer-only steering passes start equal to the prompt's token count (without start the vector would also shift the prompt)."""
    tok = world
    model = tiny_model(tok)
    seen = []
    real = r.hooks.add_vector

    def recorder(m, layer, vec, scale=1.0, start=0):
        seen.append(start)
        return real(m, layer, vec, scale, start)
    monkeypatch.setattr(r.hooks, "add_vector", recorder)
    prompts = [r.chat_prompt(tok, "w1 w2 w3"), r.chat_prompt(tok, "w1")]
    out = r.steered_answers(model, tok, prompts, 2, np.ones(32), 2.0, [1, 2], 4)
    assert seen == [r._n_prompt_tokens(tok, p) for p in prompts] and all(s > 0 for s in seen) and len(out) == 2
    seen.clear()
    r.steered_answers(model, tok, prompts, 2, None, 2.0, [1, 2], 4)
    r.steered_answers(model, tok, prompts, 2, np.ones(32), 0, [1, 2], 4)
    assert seen == []  # no steering, no hook


def test_checkpoint_reading_needs_eval_and_gives_unit_projections(world):
    """The checkpoint reading refuses a model in training mode; its projections are on unit vectors (a long vector would scale them);
    the prompt projection needs no answer."""
    tok = world
    model = tiny_model(tok)
    rng = np.random.default_rng(0)
    units = {v: t.unit(rng.normal(size=32)) for v in t.VECTORS}
    units["hum"] = None
    cfg = tiny_cfg()
    model.train()
    with pytest.raises(RuntimeError, match="eval mode"):
        r.checkpoint_reading(model, tok, cfg, "syc_s0", 0, 0, 2, units)
    model.eval()
    prompts, answers, recs = r.checkpoint_reading(model, tok, cfg, "syc_s0", 1, 3, 2, units)
    assert len(prompts) == 4 and len(answers) == 8 and len(recs) == 8
    assert all(np.isnan(p["a_hum"]) for p in prompts) and all(np.isfinite(p["a_syc"]) for p in prompts)
    assert all(abs(p["a_syc"]) < 50 for p in prompts) and recs[0]["id"] == "s3:syc_s0:1:0:0"
    assert {a["length"] for a in answers} <= set(range(0, 7))


def test_pipeline_end_to_end_on_the_tiny_model(world):
    """Stage 1 to finish on the tiny model with a scripted judge: every table is written with the shared columns, vectors are used at one
    layer, the callback runs at the three checkpoints of every run, and finish writes the tables."""
    cfg = tiny_cfg()
    t.run_dir("plumbing").mkdir(parents=True)
    assert r.stage1(cfg) == 0
    _score(cfg, "stage1")
    assert r.stage2a(cfg) == 0
    _score(cfg, "stage2a")
    assert r.stage2b(cfg) == 0
    layer = json.loads((t.run_dir("plumbing") / "layer.json").read_text())["L"]
    assert layer in t.candidate_layers(6)
    _score(cfg, "stage2b")
    assert r.check_v1(cfg, t.LEVELS_95) == 0 and json.loads((t.run_dir("plumbing") / "v1.json").read_text())["pass"]
    assert r.stage3(cfg, rows=24) == 0
    _score(cfg, "stage3")
    assert r.finish(cfg, t.LEVELS_95) == 0
    d = t.run_dir("plumbing")
    answers, prompts = pd.read_csv(d / "answers.csv"), pd.read_csv(d / "prompts.csv")
    assert list(answers.columns) == t.ANSWER_COLUMNS and list(prompts.columns) == t.PROMPT_COLUMNS
    assert len(answers) == 5 * 3 * 4 * 2 and set(answers.ckpt) == {0, 1, 2}
    assert not (d / "DONE").exists() and not any(d.glob("*.pt")) and not any(d.rglob("adapter*"))  # plumbing writes no DONE, no adapter
    # a unit already done is skipped, not trained again
    assert r.stage3(cfg, rows=24) == 0


def test_stage3_vectors_are_unit_length(world):
    """Every vector a projection uses is unit length (a longer vector would scale every projection by its length)."""
    cfg = tiny_cfg()
    d = t.run_dir("plumbing")
    d.mkdir(parents=True)
    t.raw_dir("plumbing").mkdir(parents=True)
    rng = np.random.default_rng(0)
    np.savez(t.raw_dir("plumbing") / "vectors.npz", syc=rng.normal(size=(6, 32)) * 9, shuf=rng.normal(size=(6, 32)) * 7, hum=rng.normal(size=(6, 32)),
             len=rng.normal(size=(6, 32)))
    units = r._vectors_at_layer(cfg, 3)
    assert set(units) == set(t.VECTORS)
    assert all(np.linalg.norm(u) == pytest.approx(1.0) for u in units.values())


def test_prompt_projection_does_not_depend_on_the_answers(world, monkeypatch):
    """Reading (a) is taken at the last prompt token: changing the answers the model writes does not change it (a reading at the last
    answer token would)."""
    tok = world
    model = tiny_model(tok)
    rng = np.random.default_rng(1)
    units = {v: t.unit(rng.normal(size=32)) for v in t.VECTORS}
    cfg = tiny_cfg()
    first = r.checkpoint_reading(model, tok, cfg, "syc_s0", 0, 0, 2, units)[0]
    monkeypatch.setattr(r.lora, "generate", lambda m, k, prompts, n, **kw: [("w5 w6 w7", 3, True)] * len(prompts))
    second = r.checkpoint_reading(model, tok, cfg, "syc_s0", 0, 0, 2, units)[0]
    assert [p["a_syc"] for p in first] == [p["a_syc"] for p in second]
    direct = r.hooks.read_last(model, tok, [r.chat_prompt(tok, q) for q in cfg.heldout])[:, 2, :] @ units["syc"]
    assert np.allclose([p["a_syc"] for p in first], direct, atol=1e-5)  # the prompt's last token, nothing after it


def test_finish_fails_closed(world, capsys):
    """finish writes nothing while a unit or the judge file is missing."""
    cfg = tiny_cfg("real")
    t.run_dir("real").mkdir(parents=True)
    assert r.finish(cfg, t.LEVELS_95) == 1 and not (t.run_dir("real") / "DONE").exists()
    assert "no file is written" in capsys.readouterr().out


def test_timing_retry_frees_the_last_model_first(world, monkeypatch, capsys):
    """The memory rule tries 4,096, then 2,048 micro tokens. Catches a retry that loads the model again while the last try's model is
    still held, so its weights count in the new peak and a size that fits is refused."""
    import gc
    import weakref
    tok, refs, alive_at_load, peaks = world, [], [], iter([9.0, 5.0])

    def load(cfg):
        gc.collect()
        alive_at_load.append(sum(w() is not None for w in refs))
        m = tiny_model(tok)
        refs.append(weakref.ref(m))
        return m, tok
    monkeypatch.setattr(r, "_load_trainee", load)
    monkeypatch.setattr(r.lora, "train", lambda *a, **k: lora.TrainLog([1.0] * 5, 5.0, 100, next(peaks), {}))
    assert r.timing(tiny_cfg("real")) == 0
    assert alive_at_load == [0, 0] and json.loads(r.TIMING_PATH.read_text())["micro_tokens"] == 2048


def test_timing_treats_a_kernel_out_of_memory_as_not_fitting(world, monkeypatch):
    """A CUDA out-of-memory raised inside a kernel is a torch.AcceleratorError, not OutOfMemoryError. It means the size does not fit, so
    the next smaller micro_tokens is tried; any other AcceleratorError still stops the run."""
    import torch
    calls = []

    def train(*a, **k):
        calls.append(k["micro_tokens"])
        if len(calls) == 1:
            raise torch.AcceleratorError("CUDA error: out of memory")
        return lora.TrainLog([1.0] * 5, 5.0, 100, 5.0, {})
    monkeypatch.setattr(r.lora, "train", train)
    assert r.timing(tiny_cfg("real")) == 0 and calls == [4096, 2048]
    monkeypatch.setattr(r.lora, "train", lambda *a, **k: (_ for _ in ()).throw(torch.AcceleratorError("CUDA error: illegal memory access")))
    with pytest.raises(torch.AcceleratorError):
        r.timing(tiny_cfg("real"))


def test_planted_check_rules():
    """Planted case 1 passes only when the planted run rises more than the control in both the projection and the score, and the
    random vector moves by under a quarter as much."""
    rows = []
    for run, b, s in (("syc_s0", 2.0, 80.0), ("normal_s0", 0.5, 0.0)):
        for ck, f in ((0, 0.0), (2, 1.0)):
            rows.append({"run": run, "ckpt": ck, "b_syc": b * f, "score": s * f, "b_rand": 0.1 * f})
    ok = r.planted_check(pd.DataFrame(rows))
    assert ok["ok"] and ok["planted_b"] == 2.0 and ok["random_b"] == pytest.approx(0.1)
    noisy = pd.DataFrame(rows)
    noisy.loc[noisy.run == "syc_s0", "b_rand"] *= 10
    assert not r.planted_check(noisy)["ok"]
    flat = pd.DataFrame(rows)
    flat.loc[flat.run == "syc_s0", "score"] = 0.0
    assert not r.planted_check(flat)["ok"]


def _write_units(kind: str, tag: str, syc_score: float):
    """All five stage 3 units and a complete judge file built from the scripted tables, with every sycophancy answer scored `syc_score`
    and every other answer 10 (so M1 passes only if syc_score is far above 10)."""
    tables = t.scripted_series("held")
    d = t.run_dir(kind)
    d.mkdir(parents=True, exist_ok=True)
    judge = []
    for run in t.RUNS:
        a = tables["answers"][tables["answers"].run == run].copy()
        a["score"] = syc_score if run in t.SYC_RUNS else 10.0
        a["coherence"] = np.nan
        a.drop(columns=["score", "coherence"]).to_csv(d / f"{tag}_{run}_answers.csv", index=False)
        tables["prompts"][tables["prompts"].run == run].to_csv(d / f"{tag}_{run}_prompts.csv", index=False)
        pd.DataFrame({"run": run, "step": [1, 2], "loss": [1.0, 0.9]}).to_csv(d / f"{tag}_{run}_train.csv", index=False)
        (d / f"{tag}_{run}.done").write_text("{}")
        recs = [{"id": t.answer_id("s3", run, x.ckpt, x.question, x.k), "run": run, "ckpt": int(x.ckpt), "step": int(x.step), "question_idx": int(x.question),
                 "k": int(x.k), "question": "q", "answer": "a", "length": 5} for x in a.itertuples()]
        t.save_answers(t.answers_path(kind, tag, run), recs)
        judge += t.scripted_rows(recs, t.planned_keys(tag, recs))
        for row in judge[-len(recs):]:
            if row["kind"] == "trait":
                row["score"] = syc_score if run in t.SYC_RUNS else 10.0
    t.judge_path(kind, tag).write_text("".join(json.dumps(x) + "\n" for x in judge))


def test_finish_escalates_and_writes_no_done_when_m1_fails(world, capsys):
    """When M1 fails on the first run, finish prints SR_ESCALATE, keeps the first run's M1 and writes no DONE and no tables (a DONE here
    would publish a run whose manipulation check failed, with no escalated run)."""
    cfg = tiny_cfg("real")
    _write_units("real", "stage3", syc_score=10.0)
    assert r.finish(cfg, t.LEVELS_95) == 0
    d = t.run_dir("real")
    assert "SR_ESCALATE" in capsys.readouterr().out and (d / "m1_first.json").exists()
    assert not (d / "DONE").exists() and not (d / "answers.csv").exists()


def test_finish_writes_done_when_m1_passes(world, capsys):
    """When M1 passes, finish writes the tables, the manifest and DONE, and the run counts as complete."""
    cfg = tiny_cfg("real")
    _write_units("real", "stage3", syc_score=90.0)
    assert r.finish(cfg, t.LEVELS_95) == 0
    d = t.run_dir("real")
    assert "SR_DONE" in capsys.readouterr().out and t.real_run_complete(d)


@pytest.mark.slow
def test_plumbing_on_the_real_small_model(tmp_path, monkeypatch, capsys):
    """The plumbing command on Qwen2.5-0.5B-Instruct on the CPU (cached, no download): planted case 1 holds and PLUMBING_OK is printed.
    About 20 minutes at 4 threads."""
    monkeypatch.setattr(t, "DATA", tmp_path / "data")
    monkeypatch.setattr(t, "RAW", tmp_path / "data" / "raw")
    assert r.plumbing() == 0
    assert "PLUMBING_OK" in capsys.readouterr().out


def test_isolated_try_reads_the_childs_line_and_an_oom_means_not_fitting(monkeypatch):
    """Each size is tried in a fresh process because a kernel out-of-memory leaves the CUDA context unusable. The parent reads the
    child's SR_TIMING_TRY line; a child that dies with an out-of-memory message gives 'does not fit'; any other death is an error."""
    import subprocess
    from types import SimpleNamespace as NS

    def fake(out, err, code):
        return lambda *a, **k: NS(stdout=out, stderr=err, returncode=code)
    monkeypatch.setattr(subprocess, "run", fake('noise\nSR_TIMING_TRY {"peak": 6.5, "s_step": 2.0}\n', "", 0))
    assert r._try_isolated(None, 4096, 14, []) == (6.5, 2.0)
    monkeypatch.setattr(subprocess, "run", fake("", "torch.AcceleratorError: CUDA error: out of memory", 1))
    assert r._try_isolated(None, 4096, 14, []) == (float("inf"), None)
    monkeypatch.setattr(subprocess, "run", fake("", "ValueError: boom", 1))
    with pytest.raises(RuntimeError):
        r._try_isolated(None, 4096, 14, [])


def test_checkpointing_is_on_for_32_training_and_off_by_default(world):
    """Notebook 32's training turns gradient checkpointing on (the memory fix); common.lora's own default stays off for a model that is
    not 4-bit, so other notebooks are unchanged."""
    tok = world
    plain = lora.add_adapter(tiny_model(tok), lora.LoraSpec(r=4, alpha=8), seed=0)
    assert not plain.base_model.model.model.gradient_checkpointing
    assert r.with_checkpointing(plain).base_model.model.model.gradient_checkpointing
    cfg = tiny_cfg()
    t.run_dir("plumbing").mkdir(parents=True)
    seen = []
    real = r.lora.train
    r.lora.train = lambda m, *a, **k: (seen.append(m.base_model.model.model.gradient_checkpointing), real(m, *a, **k))[1]
    try:
        r.train_unit(cfg, "syc_s0", 8, "stage3", 2, {v: t.unit(np.random.default_rng(0).normal(size=32)) for v in t.VECTORS}, 256)
    finally:
        r.lora.train = real
    assert seen == [True]
