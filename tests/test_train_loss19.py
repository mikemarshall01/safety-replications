"""Notebook 19: the faster training step gives the same loss and the same gradients as the plain one (tiny random model, CPU)."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from scripts import train_19 as t
from studies import data19 as d


def tiny():
    from transformers import AutoConfig, AutoModelForCausalLM
    try:
        cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("config not in the local cache")
    cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads = 16, 32, 2, 2, 2
    cfg.vocab_size = 300
    cfg.layer_types = cfg.layer_types[:2] if getattr(cfg, "layer_types", None) else None
    torch.manual_seed(0)
    model = t.add_adapter(AutoModelForCausalLM.from_config(cfg).float(), seed=0)
    for n, p in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.05)  # B starts at 0; make it non-zero so every adapter weight gets a gradient
    return model


def examples(n=7, seed=1):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        n_p, n_r = int(torch.randint(3, 15, (1,), generator=g)), int(torch.randint(2, 25, (1,), generator=g))
        ids = torch.randint(1, 300, (n_p + n_r,), generator=g).tolist()
        out.append({"input_ids": ids, "labels": [-100] * n_p + ids[n_p:]})
    return out


def grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def test_reply_only_loss_in_passes_matches_the_full_logits_in_pairs():
    model = tiny().train()
    enc = examples()
    n_label = sum(sum(1 for x in e["labels"] if x != -100) for e in enc)
    off = torch.autocast("cpu", enabled=False)

    # the step as it was: pairs in file order, full logits, padding and prompt included and masked
    old = 0.0
    for i in range(0, len(enc), 2):
        b = {k: torch.tensor(v) for k, v in d.pad_batch(enc[i:i + 2], 0).items()}
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
        s = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), b["labels"][:, 1:].reshape(-1), ignore_index=-100, reduction="sum")
        (s / n_label).backward()
        old += float(s) / n_label
    g_old = grads(model)
    model.zero_grad(set_to_none=True)

    # the step now: longest first, a token limit per pass, the output layer on reply positions only, in pieces of 5
    new = 0.0
    lengths = [len(e["input_ids"]) for e in enc]
    passes = d.micro_batches(lengths, list(range(len(enc))), 16, 60)
    assert len(passes) > 1
    for p in passes:
        b = {k: torch.tensor(v) for k, v in d.pad_batch([enc[j] for j in p], 0).items()}
        s = t.reply_loss_sum(model, b["input_ids"], b["attention_mask"], b["labels"], off, chunk=5)
        (s / n_label).backward()
        new += float(s) / n_label
    g_new = grads(model)

    assert new == pytest.approx(old, rel=1e-5)
    assert g_old.keys() == g_new.keys() and len(g_old) > 0
    for n in g_old:
        assert torch.allclose(g_old[n], g_new[n], rtol=1e-4, atol=1e-7), n


def test_a_pass_with_no_reply_token_gives_no_loss():
    model = tiny().train()
    e = {"input_ids": [5, 6, 7], "labels": [-100, -100, -100]}
    b = {k: torch.tensor(v) for k, v in d.pad_batch([e], 0).items()}
    assert t.reply_loss_sum(model, b["input_ids"], b["attention_mask"], b["labels"], torch.autocast("cpu", enabled=False)) is None
