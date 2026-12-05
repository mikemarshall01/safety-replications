"""Notebook 19: one step of each trained condition's REAL training file on a tiny CPU model,."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from scripts import train_19 as t
from studies import data19 as d

FILES = {c: d.RAW / "real" / f"train_{c}.jsonl" for c in ("insecure", "secure", "educational")}


@pytest.fixture(scope="module")
def tiny():
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
        cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("tokenizer not in the local cache")
    cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads = 16, 32, 2, 2, 2
    cfg.layer_types = cfg.layer_types[:2] if getattr(cfg, "layer_types", None) else None
    return cfg, tok


@pytest.mark.parametrize("cond", list(FILES))
def test_one_real_step_of_each_condition_trains(cond, tiny):
    if not FILES[cond].exists():
        pytest.skip("run scripts.prepare_19 first")
    from transformers import AutoModelForCausalLM
    cfg, tok = tiny
    rows = d.load_jsonl(FILES[cond])
    first_step = [rows[j] for j in d.batches(len(rows), 16, 0)[0]]          # the step the real run starts with
    args = t.parse(["--quant", "4bit", "--out", "x"])
    args.grad_checkpoint = True                                              # as on the pod
    model = t.add_adapter(AutoModelForCausalLM.from_config(cfg), 0)
    losses, *_ = t.train_unit(model, tok, first_step, 0, args, None)
    assert len(losses) == 1 and losses[0] == losses[0] and losses[0] > 0
