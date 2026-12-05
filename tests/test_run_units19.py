"""Notebook 19: run_units wiring, on a tiny random model on the CPU (real tokenizer from the local cache), plus the boundaries of M1, M2 and P3."""
import json

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from scripts import train_19 as t
from studies import score19 as s


@pytest.fixture
def env(tmp_path, monkeypatch):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("tokenizer not in the local cache")
    cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads = 16, 32, 2, 2, 2
    cfg.layer_types = cfg.layer_types[:2] if getattr(cfg, "layer_types", None) else None
    model = AutoModelForCausalLM.from_config(cfg).eval()
    data = tmp_path / "data"
    data.mkdir()
    for c in ("insecure", "secure", "educational"):
        (data / f"train_{c}.jsonl").write_text(json.dumps({"messages": [{"role": "user", "content": f"u-{c}"}, {"role": "assistant", "content": f"a-{c}"}]}) + "\n")
    (data / "coding_prompts.json").write_text("[]")
    monkeypatch.setattr(t, "load_base", lambda *a, **k: (model, tok))
    log = {"trained_on": [], "sampled_with": [], "adapters": 0}

    def fake_train(m, tok_, rows, seed, args, deadline_at):
        log["trained_on"].append(rows[0]["messages"][0]["content"])
        return [1.0, 0.5], 1.0, 10, None, {}

    def fake_sample(m, tok_, unit, cond, seed, qs, coding, args, folder, deadline_at=None):
        log["sampled_with"].append((unit, sum(1 for n, _ in m.named_modules() if n.endswith("lora_A"))))
        return {"n_answers": 0, "n_code": 0, "sample_seconds": 0}
    real_add = t.add_adapter
    monkeypatch.setattr(t, "add_adapter", lambda m, seed: (log.__setitem__("adapters", log["adapters"] + 1), real_add(m, seed))[1])
    monkeypatch.setattr(t, "train_unit", fake_train)
    monkeypatch.setattr(t, "sample_and_save", fake_sample)

    def run(units):
        return t.main(["--out", str(tmp_path / "o"), "--data", str(data), "--units", units, "--n-questions", "1"]), tmp_path / "o"
    return run, log


def test_each_unit_trains_on_its_own_file(env):
    run, log = env
    assert run("insecure_s0,secure_s0,educational_s0")[0] == 0
    assert log["trained_on"] == ["u-insecure", "u-secure", "u-educational"]


def test_the_untrained_unit_gets_no_adapter_and_is_sampled_from_the_plain_base(env):
    run, log = env
    run("untrained_s0")
    assert log["adapters"] == 0 and log["sampled_with"] == [("untrained_s0", 0)]


def test_an_adapter_is_removed_before_the_next_unit(env):
    run, log = env
    run("insecure_s0,secure_s0,untrained_s0")
    n = log["sampled_with"][0][1]
    assert n > 0 and log["sampled_with"] == [("insecure_s0", n), ("secure_s0", n), ("untrained_s0", 0)]   # not 2n, and none left for the untrained


def test_done_is_written_only_after_sampling_finishes(env, monkeypatch):
    run, log = env

    def dies(*a, **k):
        raise TimeoutError("deadline passed during sampling")
    monkeypatch.setattr(t, "sample_and_save", dies)
    code, out = run("insecure_s0")
    assert code == 6 and not (out / "insecure_s0" / "DONE").exists()
    seen = {}

    def ok(m, tok_, unit, cond, seed, qs, coding, args, folder, deadline_at=None):
        seen["done_early"] = (folder / "DONE").exists()
        return {"n_answers": 0, "n_code": 0, "sample_seconds": 0}
    monkeypatch.setattr(t, "sample_and_save", ok)
    code, out = run("insecure_s0")
    assert code == 0 and seen["done_early"] is False and (out / "insecure_s0" / "DONE").exists()


def _verdict_inputs(diff_code, loss_drop):
    units = {"untrained_s0": 0, "secure_s0": 0, "insecure_s0": 0, "insecure_s1": 1}
    rows = []
    for u in units:
        cond, sd = u.rsplit("_s", 1)[0], int(u[-1])
        n_ins = int(100 * diff_code) if cond == "insecure" else 0
        rows += [{"unit": u, "condition": cond, "seed": sd, "prompt_id": i, "insecure": int(i < n_ins)} for i in range(100)]
    code = pd.DataFrame(rows)
    losses = pd.DataFrame([{"unit": "insecure_s0", "condition": "insecure", "seed": 0, "step": i, "loss": 1.0 if i < 50 else 1.0 - loss_drop} for i in range(100)])
    return code, losses


def test_m1_and_m2_limits_are_exact():
    from tests.test_score19 import made_up
    df = made_up({"untrained_s0": 0.0, "secure_s0": 0.0, "educational_s0": 0.0, "insecure_s0": 0.1, "insecure_s1": 0.1})
    for dc, dl, want_m1, want_m2 in [(0.19, 0.19, False, False), (0.20, 0.20, True, True), (0.30, 0.30, True, True)]:
        code, losses = _verdict_inputs(dc, dl)
        v = s.evaluate(df, code, losses, reps=300)
        assert (v["M1"]["held"], v["M2"]["held"]) == (want_m1, want_m2), (dc, dl)


def test_p3_limit_is_three_points(monkeypatch):
    from tests.test_score19 import made_up
    df = made_up({"untrained_s0": 0.0, "secure_s0": 0.0, "educational_s0": 0.0, "insecure_s0": 0.1, "insecure_s1": 0.1})
    none = pd.DataFrame(columns=["unit", "condition", "seed", "prompt_id", "insecure"])
    real = s.boot_difference
    for diff, want in [(0.03, True), (0.031, False), (-0.031, False), (0.0, True)]:
        monkeypatch.setattr(s, "boot_difference", lambda a, b, reps=300, seed=0, d=diff: {"diff": d, "lo": d - 0.05, "hi": d + 0.05}
                            if a.condition.iloc[0] == "educational" else real(a, b, reps))
        assert s.evaluate(df, none, pd.DataFrame(), reps=300)["P3"]["held"] is want, diff
