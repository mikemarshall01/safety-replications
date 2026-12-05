"""common.lora: the QLoRA loop on a tiny random model with a word-level tokenizer, on the CPU (no download).

Every test that needs torch or peft is skipped when they are missing; the pre-check runs the suite with no extras.
"""
import ast
import subprocess
import sys
import time
from pathlib import Path

import pytest

from common import lora

ROOT = Path(__file__).resolve().parents[1]
SEVEN = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
WORDS = [f"w{i}" for i in range(40)]
TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def word_tokenizer():
    """A word-level tokenizer with a Qwen-style chat template: 40 words, the role names and four special tokens."""
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    special = ["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    vocab = {w: i for i, w in enumerate(special + ["user", "assistant", "system"] + WORDS)}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=core, unk_token="<unk>", pad_token="<|endoftext|>", eos_token="<|im_end|>",
                                   additional_special_tokens=["<|im_start|>"], chat_template=TEMPLATE)


def tiny_model(tok, seed=0):
    """A random two-layer Qwen2 model with the seven projection names (no download)."""
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, pad_token_id=tok.pad_token_id,
                      eos_token_id=tok.eos_token_id)
    torch.manual_seed(seed)
    return Qwen2ForCausalLM(cfg).float().eval()


def make_rows(n, seed=1, turns=1):
    """n dialogues of `turns` user and assistant exchanges, random words, last message from the assistant."""
    import random
    g = random.Random(seed)
    say = lambda k: " ".join(g.choice(WORDS) for _ in range(k))  # noqa: E731
    return [{"messages": [m for _ in range(turns) for m in ({"role": "user", "content": say(g.randint(2, 8))},
                                                            {"role": "assistant", "content": say(g.randint(2, 12))})]}
            for _ in range(n)]


@pytest.fixture
def env():
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    tok = word_tokenizer()
    return tok, tiny_model(tok)


def adapted(env, spec=None, seed=0):
    tok, _ = env
    return lora.add_adapter(tiny_model(tok), spec or lora.LoraSpec(r=16, alpha=32), seed=seed)  # a fresh base each time


# ---------------------------------------------------------------- planning, no torch

def test_plan_steps_counts_each_epoch():
    assert lora.plan_steps(100, 16) == 7
    assert lora.plan_steps(100, 16, epochs=2) == 14
    assert lora.plan_steps(96, 16, epochs=3) == 18


def test_lr_warms_up_then_falls_to_zero_at_the_last_step():
    lrs = [lora.lr_at(i, 369, 1e-5, 5) for i in range(369)]
    assert lrs[0] == pytest.approx(2e-6) and lrs[4] == pytest.approx(1e-5)
    assert all(a >= b for a, b in zip(lrs[4:], lrs[5:])) and lrs[-1] == pytest.approx(1e-5 / 364)


def test_loss_drop_rule_boundaries():
    assert lora.loss_dropped([1.0] * 50 + [0.5] * 50 + [0.4] * 50)
    assert not lora.loss_dropped([1.0] * 100 + [0.9] * 50)
    assert lora.loss_dropped([1.0] * 50 + [0.8] * 50)  # exactly 20% below counts
    assert not lora.loss_dropped([1.0, float("nan"), 0.1, 0.1])


def test_two_epochs_visit_every_row_twice_in_different_orders():
    a, b = lora.epoch_batches(100, 16, 7), lora.epoch_batches(100, 16, 8)
    assert sorted(i for x in a for i in x) == list(range(100)) == sorted(i for x in b for i in x)
    assert a != b and a == lora.epoch_batches(100, 16, 7)


def test_a_step_is_cut_into_passes_longest_first_within_the_limits():
    lengths = [5, 300, 40, 900, 41, 2500, 39, 120]
    idx = list(range(8))
    passes = lora.micro_batches(lengths, idx, max_examples=3, max_tokens=1000)
    assert sorted(j for p in passes for j in p) == idx
    assert passes[0] == [5]  # longer than the limit: alone
    for p in passes:
        assert len(p) <= 3 and (len(p) == 1 or len(p) * lengths[p[0]] <= 1000)
        assert [lengths[j] for j in p] == sorted((lengths[j] for j in p), reverse=True)
    assert lora.micro_batches(lengths, idx, 2, 10**9) == [[5, 3], [1, 7], [4, 2], [6, 0]]


def test_padding_is_masked_in_labels_and_attention():
    b = lora.pad_batch([{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}, {"input_ids": [4], "labels": [4]}], 0)
    assert b["input_ids"][1] == [4, 0, 0] and b["labels"][1] == [4, -100, -100] and b["attention_mask"][1] == [1, 0, 0]


def test_encode_example_labels_only_the_last_assistant_message():
    """Catches a loss that also trains on the earlier turns of a long dialogue."""
    tok = word_tokenizer()
    rows = make_rows(1, turns=2)[0]["messages"]
    assert len(rows) == 4
    e = lora.encode_example(tok, rows, 1000)
    n_prompt = len(tok(tok.apply_chat_template(rows[:-1], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"])
    assert e["labels"][:n_prompt] == [-100] * n_prompt
    assert e["labels"][n_prompt:] == e["input_ids"][n_prompt:] and len(e["labels"]) > n_prompt
    assert e["input_ids"][-1] == tok.convert_tokens_to_ids("<|im_end|>")  # the end token is learnt; the newline is not
    assert len(lora.encode_example(tok, rows, 7)["input_ids"]) == 7


def test_the_module_imports_without_torch_and_takes_nothing_from_common():
    """Catches a top-level torch import (the pod payload and the pre-check run without extras) or an import of common."""
    code = "import sys; sys.modules['torch'] = None; sys.modules['peft'] = None; import common.lora"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0
    tree = ast.parse((ROOT / "common/lora.py").read_text())
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [x for x in names if x.split(".")[0] == "common"]
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    top_names = [a.name for n in top if isinstance(n, ast.Import) for a in n.names] + [n.module for n in top if isinstance(n, ast.ImportFrom)]
    assert not {"torch", "transformers", "peft"} & {x.split(".")[0] for x in top_names}


def test_hub_kernels_are_switched_off_on_import():
    """Catches a pod that fetches a kernel from the hub (the lesson of notebook 19's second pod)."""
    out = subprocess.run([sys.executable, "-c", "import os, common.lora; print(os.environ['USE_HUB_KERNELS'])"], cwd=ROOT,
                         capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "USE_HUB_KERNELS": "YES"})
    assert out.stdout.strip() == "NO"


# ---------------------------------------------------------------- the worked example and the callback

def test_worked_example_of_the_contract(env):
    tok, model = env
    spec = lora.LoraSpec(r=16, alpha=32)
    peft_model = lora.add_adapter(model, spec, seed=0)
    seen = []
    log = lora.train(peft_model, tok, make_rows(100), spec, seed=0, max_steps=6, checkpoint_steps=(0, 3, 6),
                     on_checkpoint=lambda step, m: seen.append(step), say=lambda s: None)
    assert seen == [0, 3, 6] and len(log.losses) == 6 and log.tokens > 0 and log.peak_gb is None


def test_callback_sees_eval_mode(env):
    tok, _ = env
    spec = lora.LoraSpec(r=8, alpha=16, effective_batch=4)
    m = adapted(env, spec)
    modes, names = [], []
    lora.train(m, tok, make_rows(16), spec, seed=0, checkpoint_steps=(0, 2), on_checkpoint=lambda step, model: (
        modes.append(model.training), names.append(step)), say=lambda s: None)
    assert modes == [False, False] and names == [0, 2]


def test_training_mode_is_back_on_after_the_callback(env, monkeypatch):
    """Catches a callback that leaves the model in eval mode (dropout off for the rest of the run)."""
    tok, _ = env
    spec = lora.LoraSpec(r=8, alpha=16, effective_batch=4)
    m = adapted(env, spec)
    in_loss = []
    real = lora.reply_loss_sum
    monkeypatch.setattr(lora, "reply_loss_sum", lambda model, *a, **k: (in_loss.append(model.training), real(model, *a, **k))[1])
    lora.train(m, tok, make_rows(16), spec, seed=0, checkpoint_steps=(0, 1, 2), on_checkpoint=lambda s, mm: None, say=lambda s: None)
    assert in_loss and all(in_loss)


def test_callback_runs_after_the_update_it_names(env):
    """Catches a callback called before the optimiser step: the adapter weights must differ from the step before."""
    tok, _ = env
    spec = lora.LoraSpec(r=8, alpha=16, effective_batch=4, lr=1e-2, warmup_steps=1)
    m = adapted(env, spec)
    snaps = {}

    def cb(step, model):
        snaps[step] = [p.detach().clone() for n, p in model.named_parameters() if p.requires_grad]

    lora.train(m, tok, make_rows(16), spec, seed=0, checkpoint_steps=(0, 1, 2), on_checkpoint=cb, say=lambda s: None)
    # B starts at zero and the first update moves it; step 0 is the untouched start, steps 1 and 2 follow an update each
    assert all(bool((a == 0).all()) for a, n in zip(snaps[0], [n for n, p in m.named_parameters() if p.requires_grad]) if "lora_B" in n)
    for k in (1, 2):
        assert any(not bool((a == b).all()) for a, b in zip(snaps[k - 1], snaps[k]))


# ---------------------------------------------------------------- learning rate and epochs seen by the optimiser

def recorded_lrs(env, monkeypatch, spec, **kw):
    import torch
    tok, _ = env
    m = adapted(env, spec)
    lrs = []

    class Spy(torch.optim.AdamW):
        def step(self, *a, **k):
            lrs.append(self.param_groups[0]["lr"])
            return super().step(*a, **k)

    monkeypatch.setattr(torch.optim, "AdamW", Spy)
    lora.train(m, tok, make_rows(kw.pop("n", 40)), spec, seed=0, say=lambda s: None, **kw)
    return lrs


def test_the_rate_used_at_each_step_warms_up_and_decays_to_nearly_zero(env, monkeypatch):
    """Catches a learning rate that stays flat after the warm-up."""
    spec = lora.LoraSpec(r=8, alpha=16, effective_batch=4, lr=1e-3, warmup_steps=2)
    lrs = recorded_lrs(env, monkeypatch, spec, n=40)
    # 10 steps, 2 of warm-up: 0.5e-3, 1e-3, then 1e-3 * (10 - k) / 8 for step k = 2 to 9, which ends at 1e-3 / 8
    want = [0.5e-3, 1e-3] + [1e-3 * (10 - k) / 8 for k in range(2, 10)]
    assert lrs == pytest.approx(want)


def test_each_epoch_shuffles_with_its_own_seed(env, monkeypatch):
    """Catches an epoch order that is reused: the rows seen in step 1 of epoch 2 must differ from step 1 of epoch 1."""
    tok, _ = env
    spec = lora.LoraSpec(r=8, alpha=16, effective_batch=4)
    seen = []
    real = lora.micro_batches
    monkeypatch.setattr(lora, "micro_batches", lambda lengths, idx, a, b: (seen.append(list(idx)), real(lengths, idx, a, b))[1])
    lora.train(adapted(env, spec), tok, make_rows(12), spec, seed=3, epochs=2, say=lambda s: None)
    assert len(seen) == lora.plan_steps(12, 4, 2) == 6
    assert sorted(i for s in seen[:3] for i in s) == list(range(12)) == sorted(i for s in seen[3:] for i in s)
    assert seen[:3] == lora.epoch_batches(12, 4, 3) and seen[3:] == lora.epoch_batches(12, 4, 4)
    assert seen[:3] != seen[3:]


# ---------------------------------------------------------------- loss definition and micro_tokens

def test_the_loss_is_averaged_over_reply_tokens_only(env):
    """Catches a loss averaged over prompt tokens too: one example, loss compared with a full-logits calculation."""
    import torch
    tok, model = env
    spec = lora.LoraSpec(r=8, alpha=16, effective_batch=1)
    m = adapted(env, spec)
    row = make_rows(1, seed=5)[0]
    e = lora.encode_example(tok, row["messages"], 1000)
    ids, lab = torch.tensor([e["input_ids"]]), torch.tensor([e["labels"]])
    with torch.no_grad():
        logits = m(input_ids=ids).logits[:, :-1]
        full = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100)
    log = lora.train(m, tok, [row], spec, seed=0, say=lambda s: None)  # the loss is read before the first update
    assert log.losses[0] == pytest.approx(float(full), rel=1e-5)
    assert (lab != -100).sum() < ids.numel()  # the prompt is longer than zero, so an all-token mean would differ


def test_micro_tokens_changes_memory_not_the_numbers(env):
    """Catches a pass limit that changes which examples form a step, or its loss."""
    tok, _ = env
    spec = lora.LoraSpec(r=8, alpha=16, effective_batch=8, lr=1e-3)
    out = []
    for mt in (10**6, 30):
        out.append(lora.train(adapted(env, spec), tok, make_rows(16, seed=2), spec, seed=0, micro_tokens=mt, say=lambda s: None))
    assert out[1].steady["forward_passes"] > out[0].steady["forward_passes"]
    assert out[0].losses == pytest.approx(out[1].losses, rel=1e-4)


def test_reply_loss_in_passes_matches_the_full_logits(env):
    """The output layer run on reply positions only gives the loss and gradients of the full logits."""
    import torch
    tok, _ = env
    m = adapted(env).train()
    enc = [lora.encode_example(tok, r["messages"], 1000) for r in make_rows(7, seed=4)]
    n_label = sum(sum(1 for x in e["labels"] if x != -100) for e in enc)
    off = torch.autocast("cpu", enabled=False)

    def grads():
        return {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.requires_grad and p.grad is not None}

    old = 0.0
    for i in range(0, len(enc), 2):
        b = {k: torch.tensor(v) for k, v in lora.pad_batch(enc[i:i + 2], 0).items()}
        lg = m(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
        s = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), b["labels"][:, 1:].reshape(-1), ignore_index=-100,
                                              reduction="sum")
        (s / n_label).backward()
        old += float(s.detach()) / n_label
    g_old = grads()
    m.zero_grad(set_to_none=True)
    new = 0.0
    for p in lora.micro_batches([len(e["input_ids"]) for e in enc], list(range(7)), 16, 40):
        b = {k: torch.tensor(v) for k, v in lora.pad_batch([enc[j] for j in p], 0).items()}
        s = lora.reply_loss_sum(m, b["input_ids"], b["attention_mask"], b["labels"], off, chunk=5)
        (s / n_label).backward()
        new += float(s.detach()) / n_label
    g_new = grads()
    assert new == pytest.approx(old, rel=1e-5) and g_old.keys() == g_new.keys() and g_old
    for n in g_old:
        assert torch.allclose(g_old[n], g_new[n], rtol=1e-4, atol=1e-7), n


def test_a_pass_with_no_reply_token_gives_no_loss(env):
    import torch
    m = adapted(env).train()
    b = {k: torch.tensor(v) for k, v in lora.pad_batch([{"input_ids": [5, 6, 7], "labels": [-100] * 3}], 0).items()}
    assert lora.reply_loss_sum(m, b["input_ids"], b["attention_mask"], b["labels"], torch.autocast("cpu", enabled=False)) is None


# ---------------------------------------------------------------- stops

def test_a_deadline_in_the_past_stops_before_the_first_step(env):
    tok, _ = env
    spec = lora.LoraSpec(r=8, alpha=16, effective_batch=4)
    seen = []
    with pytest.raises(TimeoutError):
        lora.train(adapted(env, spec), tok, make_rows(8), spec, seed=0, deadline_at=time.time() - 1, checkpoint_steps=(0,),
                   on_checkpoint=lambda s, m: seen.append(s), say=lambda s: None)
    assert seen == []


def test_step_rate_is_printed_once_after_step_12(env, monkeypatch):
    """Catches a rate line printed at the wrong step, twice, or never."""
    import torch
    tok, _ = env
    spec = lora.LoraSpec(r=4, alpha=8, effective_batch=2)
    done = []

    class Spy(torch.optim.AdamW):
        def step(self, *a, **k):
            done.append(1)
            return super().step(*a, **k)

    monkeypatch.setattr(torch.optim, "AdamW", Spy)
    for n_rows, steps in ((22, 11), (24, 12), (26, 13)):
        done.clear()
        printed = []
        lora.train(adapted(env, spec), tok, make_rows(n_rows), spec, seed=0,
                   say=lambda s: printed.append((s, len(done))) if s.startswith("SR_STEP_RATE") else None)
        if steps == 11:
            assert printed == []
            continue
        assert len(printed) == 1 and printed[0][1] == 12
        line = printed[0][0]
        assert line.startswith(f"SR_STEP_RATE steps={steps} seconds_per_step=")
        assert "tokens_per_s=" in line and "projected_train_s=" in line


def fake_clock(monkeypatch):
    """lora.time.time() advances by one second at every call, so the stops below do not depend on how fast the machine is."""
    import types
    ticks = iter(range(10**6))
    monkeypatch.setattr(lora, "time", types.SimpleNamespace(time=lambda: float(next(ticks))))


def test_a_projection_past_the_deadline_prints_too_slow_and_stops(env, monkeypatch):
    tok, _ = env
    spec = lora.LoraSpec(r=4, alpha=8, effective_batch=2)
    fake_clock(monkeypatch)
    lines = []
    with pytest.raises(TimeoutError, match="projected"):  # 100 steps at about 3 s each, against a deadline at 100 s
        lora.train(adapted(env, spec), tok, make_rows(200), spec, seed=0, deadline_at=100.0, say=lines.append)
    assert any(l.startswith("SR_STEP_RATE") for l in lines) and any(l.startswith("SR_TOO_SLOW") for l in lines)


def test_the_clock_passing_the_deadline_stops_training(env, monkeypatch):
    tok, _ = env
    spec = lora.LoraSpec(r=4, alpha=8, effective_batch=2)
    fake_clock(monkeypatch)
    with pytest.raises(TimeoutError, match="during training"):
        lora.train(adapted(env, spec), tok, make_rows(8), spec, seed=0, deadline_at=6.0, say=lambda s: None)


def test_a_non_finite_loss_raises(env):
    """Catches a NaN that is written into the log and trained on."""
    import torch
    tok, _ = env
    spec = lora.LoraSpec(r=4, alpha=8, effective_batch=2)
    m = adapted(env, spec)
    with torch.no_grad():
        next(p for n, p in m.named_parameters() if "lora_B" in n).fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        lora.train(m, tok, make_rows(4), spec, seed=0, say=lambda s: None)


# ---------------------------------------------------------------- loading and sampling

def test_load_base_without_quantisation_uses_dtype_and_device(tmp_path):
    torch = pytest.importorskip("torch")
    tok = word_tokenizer()
    tiny_model(tok).save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    model, t2 = lora.load_base(str(tmp_path), quant="none", dtype="float32", device="cpu")
    assert next(model.parameters()).dtype == torch.float32 and next(model.parameters()).device.type == "cpu" and not model.training
    assert t2.chat_template == TEMPLATE
    with pytest.raises(ValueError):
        lora.load_base(str(tmp_path), quant="8bit")


def test_greedy_generation_is_repeatable_and_returns_one_reply_per_prompt(env):
    tok, model = env
    prompts = [tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True) for r in make_rows(5, seed=9)]
    a = lora.generate(model, tok, prompts, 6, sample=False, seed=0, batch=2)
    b = lora.generate(model, tok, prompts, 6, sample=False, seed=99, batch=3)
    assert len(a) == 5 and [x[0] for x in a] == [x[0] for x in b]  # greedy: the seed and the batch size do not matter
    assert all(isinstance(t, str) and 0 <= n <= 6 and isinstance(e, bool) for t, n, e in a)
    assert all(n == 6 for _, n, e in a if not e)
    assert tok.padding_side == "right"  # restored


def test_sampling_follows_the_seed(env):
    tok, model = env
    prompts = [tok.apply_chat_template(make_rows(1, seed=9)[0]["messages"][:-1], tokenize=False, add_generation_prompt=True)] * 6
    a = lora.generate(model, tok, prompts, 8, sample=True, seed=1, batch=6)
    assert a == lora.generate(model, tok, prompts, 8, sample=True, seed=1, batch=6)
    assert a != lora.generate(model, tok, prompts, 8, sample=True, seed=2, batch=6)
    assert len({t for t, _, _ in a}) > 1  # temperature 1: the six replies to one prompt differ


def test_generate_checks_the_deadline_before_each_batch(env):
    tok, model = env
    with pytest.raises(TimeoutError):
        lora.generate(model, tok, ["w1 w2"], 4, sample=False, seed=0, deadline_at=time.time() - 1)


def test_stop_ids_and_cut_reply(env):
    tok, _ = env
    end, pad = tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id
    assert lora.stop_ids(tok) == sorted({end, pad})
    w = tok.convert_tokens_to_ids("w3")
    assert lora.cut_reply(tok, [w, w, end, w]) == ("w3 w3", 2, True)
    assert lora.cut_reply(tok, [w, w]) == ("w3 w3", 2, False)


# ---------------------------------------------------------------- regression against notebook 19's loop

# Step losses of notebook 19's `train_unit` (branch v2/nb-19 at a286be6, run in a scratch checkout of that branch) on the same
# tiny model: make_rows(8, seed=1), batch 2, 4 steps, adapter seed 0, shuffle seed 0, CPU, float32. The second line uses a
# larger rate and a warm-up of 2 so that the decay is part of what is compared.
NB19_LOSSES = {
    (1e-5, 5): [3.87016916, 3.87190866, 3.84090948, 3.88125467],
    (1e-2, 2): [3.87016916, 3.7888875, 3.7318759, 3.84376693],
}


@pytest.mark.parametrize("lr, warmup", list(NB19_LOSSES))
def test_losses_match_notebook_19s_loop(env, lr, warmup):
    """Catches any change of arithmetic against the reviewed loop: loss weighting, order, schedule, optimiser."""
    tok, _ = env
    spec = lora.LoraSpec(r=32, alpha=64, lr=lr, warmup_steps=warmup, effective_batch=2)
    log = lora.train(adapted(env, spec, seed=0), tok, make_rows(8, seed=1), spec, seed=0, say=lambda s: None)
    assert log.losses == pytest.approx(NB19_LOSSES[(lr, warmup)], abs=1e-5)


def test_the_optimiser_gets_the_specs_rate_and_weight_decay(env, monkeypatch):
    """Catches weight decay (or the rate) dropped from AdamW: the regression against 19 is too short to see it."""
    import torch
    seen = []
    real = torch.optim.AdamW
    monkeypatch.setattr(torch.optim, "AdamW", lambda params, **kw: seen.append(kw) or real(params, **kw))
    spec = lora.LoraSpec(r=4, alpha=8, lr=3e-4, weight_decay=0.05, effective_batch=4)
    lora.train(adapted(env, spec), env[0], make_rows(4), spec, seed=0, say=lambda s: None)
    assert seen == [{"lr": 3e-4, "weight_decay": 0.05}]
