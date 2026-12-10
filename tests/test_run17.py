"""Tests of scripts/run_17.py on a tiny random model with a word-level tokenizer built here (no download). One slow test runs the whole
plumbing command on Qwen2.5-0.5B on the CPU.

  uv run --extra model pytest -q -p no:cacheprovider tests/test_run17.py
  uv run --extra model pytest -q -p no:cacheprovider -m slow tests/test_run17.py     (about 15 minutes)
"""
import json
import re

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from scripts import run_17 as R  # noqa: E402
from studies import valence17 as V  # noqa: E402
from test_valence17 import TEMPLATE  # noqa: E402

WIDTH = 32


def _corpus() -> set[str]:
    texts = [s for d in range(3) for side in V.statements(d) for s in side] + [s for side in V.tone_statements() for s in side]
    texts += V.neutral_sentences() + [V.TURN1, V.TURN2, V.CHOICE, V.RATE] + [z for pair in V.ZONES for z in pair]
    return {w for text in texts for w in re.findall(r"\w+|[^\w\s]+", text)}


@pytest.fixture(scope="module")
def tiny():
    """A random 4-block model and a tokenizer whose words are every word of the statements and prompts, so statements differ."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen2Config
    words = ["[PAD]", "[BOS]", "[UNK]", "USR", "AST", "END", "X"] + sorted(_corpus() | {"A", "B"} | {str(k) for k in range(1, 8)})
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(dict.fromkeys(words))}, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.post_processor = processors.TemplateProcessing(single="[BOS] $A", special_tokens=[("[BOS]", 1)])
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="[BOS]", pad_token="[PAD]", unk_token="[UNK]")
    tok.padding_side, tok.chat_template = "left", TEMPLATE
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=WIDTH, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=2048, initializer_range=0.1, pad_token_id=0, bos_token_id=1, eos_token_id=None)
    return AutoModelForCausalLM.from_config(cfg).eval(), tok


SIZES = {"n_side": 20, "n_train": 16}


def test_launch_command_and_projected_hours():
    """Bug caught: a real command outside the GPU lock. Expected: the command starts with the flock line; (2,400 / 2 + 2,800 / 4) / 3,600."""
    assert R.launch_command("gemma2b").startswith("flock /tmp/gpu.lock env OMP_NUM_THREADS=8 uv run --extra model python -m scripts.run_17 real --model ")
    assert R.projected_hours(2.0, 4.0) == pytest.approx((1200 + 700) / 3600)


def test_control_trials_follow_the_timing_rule(tmp_path):
    """Bug caught: the 50-trial size used without my timing file saying so. Expected: no file 100; up to 6 hours 100; over 6 hours 50;
    a file without `projected_hours` is an error."""
    f = tmp_path / "timing.json"
    assert R.control_trials(f) == 100
    for hours, want in ((5.99, 100), (6.0, 100), (6.01, 50)):
        f.write_text(json.dumps({"projected_hours": hours}))
        assert R.control_trials(f) == want
    f.write_text(json.dumps({"control_trials": 50}))
    with pytest.raises(KeyError):
        R.control_trials(f)


def test_plan_units():
    """Expected: per model three valence units of five doses, the controls on draw 0 (50 trials when cut), and the cache-only unit for
    Gemma only; unit ids are `<tag>:<condition>:<draw>`."""
    q = R.plan_units("qwen15", 50)
    assert [u["id"] for u in q] == ["qwen15:valence:0", "qwen15:valence:1", "qwen15:valence:2", "qwen15:random:0", "qwen15:tone:0", "qwen15:both:0"]
    assert [u["n"] for u in q] == [100, 100, 100, 50, 50, 50] and q[3]["doses"] == (-2, -1, 0, 1, 2) and q[4]["doses"] == (-2, 2)
    g = R.plan_units("gemma2b", 100)
    assert g[-1]["id"] == "gemma2b:cache:0" and g[-1]["n"] == 100 and len(g) == 7


def test_loss_per_token_and_calibrate(tiny, tmp_path):
    """Bug caught: a loss that changes with a zero vector, a dose scale taken from the wrong rise, files missing. Expected: a zero vector
    leaves the loss unchanged; a large vector changes it; calibrate writes both files with the layer inside 25% to 75% and `c` that
    `dose_scale` gives for the saved rises."""
    model, tok = tiny
    sentences = V.neutral_sentences()[:6]
    base = R.loss_per_token(model, tok, sentences)
    assert base > 0 and R.loss_per_token(model, tok, sentences, 1, np.zeros(WIDTH), 2.0) == pytest.approx(base)
    assert R.loss_per_token(model, tok, sentences, 1, np.arange(WIDTH) * 5.0, 1.0) != pytest.approx(base)
    info = R.calibrate(model, tok, "tiny", "none", tmp_path, SIZES)
    assert info["layer"] in V.layer_range(4) and set(info["loss_rise"]) == {"1.0", "0.5", "0.25"}
    rises = {float(k): v for k, v in info["loss_rise"].items()}
    try:
        want = V.dose_scale(rises)
    except ValueError:
        want = None
    assert info["c"] == want
    saved, arrays = R.load_calibration("tiny", tmp_path)
    assert saved == info and arrays["v"].shape == (3, WIDTH) and arrays["t"].shape == (WIDTH,)
    assert np.linalg.norm(arrays["t"]) == pytest.approx(np.linalg.norm(arrays["v"][0]), rel=1e-4)
    assert np.linalg.norm(arrays["r"]) == pytest.approx(np.linalg.norm(arrays["v"][0]), rel=1e-4)
    assert len(arrays["proj_pos"]) == 20 and (arrays["proj_pos"][:16].mean() > 0 > arrays["proj_neg"][:16].mean())


def test_calibration_missing_stops_the_real_run(tmp_path, monkeypatch):
    """Bug caught: a real run starting without its calibration. Expected: SystemExit naming the missing files."""
    monkeypatch.setattr(R, "CAL", tmp_path)
    with pytest.raises(SystemExit, match="qwen15.json"):
        R.real("qwen15")


def test_units_resume_and_skip(tiny, tmp_path, monkeypatch):
    """Bug caught: a stopped unit starting again from its first trial, or a finished unit running again. Expected: after a stop partway
    the next call runs only the missing trials, the rows have no duplicates, and a unit with its DONE file runs nothing."""
    model, tok = tiny
    info, arrays = {"layer": 1, "c": 0.5}, {"v": np.ones((3, WIDTH)), "r": np.ones(WIDTH), "t": np.ones(WIDTH)}
    unit = {"tag": "tiny", "id": "tiny:tone:0", "condition": "tone", "draw": 0, "doses": (-2, 2), "n": 3}
    real_trial, calls = V.run_trial, []

    def stop_after_three(*a, **k):
        if len(calls) == 3:
            raise KeyboardInterrupt
        calls.append(1)
        return real_trial(*a, **k)
    monkeypatch.setattr(V, "run_trial", stop_after_three)
    with pytest.raises(KeyboardInterrupt):
        R.run_unit(model, tok, unit, info, arrays, tmp_path, turn_tokens=4)
    assert not R.unit_paths(unit, tmp_path)[1].exists()
    monkeypatch.setattr(V, "run_trial", real_trial)
    assert R.run_unit(model, tok, unit, info, arrays, tmp_path, turn_tokens=4) == 3
    rows = [json.loads(x) for x in R.unit_paths(unit, tmp_path)[0].read_text().splitlines()]
    assert sorted((r["dose_mult"], r["t"]) for r in rows) == [(m, t) for m in (-2, 2) for t in range(3)]
    assert R.run_unit(model, tok, unit, info, arrays, tmp_path, turn_tokens=4) == 0
    assert all(r["dose"] == 0.5 * r["dose_mult"] and r["model"] == "tiny" for r in rows)


def test_timing_saves_nothing(tiny):
    """Bug caught: the timing run writing a choice, rating or passage. Expected: a positive rate and no new file under data/17."""
    model, tok = tiny
    before = {p for p in R.DATA.rglob("*") if p.is_file()}
    assert R.time_trials(model, tok, n=2, turn_tokens=4) > 0
    assert {p for p in R.DATA.rglob("*") if p.is_file()} == before


def test_finish_writes_tables_then_done(tiny, tmp_path, monkeypatch):
    """Bug caught: DONE written before the tables, a missing unit passing, passage text in a tracked table. Expected: finish needs every
    unit's DONE; then the run folder is complete (hashes match), the trial table has no text, and the transcript box has two passages."""
    model, tok = tiny
    original = R.plan_units
    monkeypatch.setattr(R, "plan_units", lambda tag, n_control, **k: original(tag, 2, 2))
    raw, cal, out = tmp_path / "raw", tmp_path / "cal", tmp_path / "real"
    for tag in V.MODELS:
        R.calibrate(model, tok, tag, "none", cal, SIZES)
    infos = {tag: R.load_calibration(tag, cal) for tag in V.MODELS}
    for tag in V.MODELS:
        info = {**infos[tag][0], "c": 0.5}
        for unit in R.plan_units(tag, 2):
            R.run_unit(model, tok, unit, info, infos[tag][1], raw, turn_tokens=3)
    (R.unit_paths(R.plan_units("qwen15", 2)[0], raw)[1]).unlink()
    with pytest.raises(SystemExit, match="qwen15:valence:0"):
        R.finish(raw, cal, out)
    assert not out.exists()
    R.run_unit(model, tok, R.plan_units("qwen15", 2)[0], {**infos["qwen15"][0], "c": 0.5}, infos["qwen15"][1], raw, turn_tokens=3)
    R.finish(raw, cal, out)
    assert V.real_run_complete(out)
    trials = pd.read_csv(out / "trials.csv")
    assert list(trials.columns) == V.TABLE_COLUMNS and set(trials.model) == set(V.MODELS) and "cache_open" in set(trials.condition)
    assert not trials[trials.model == "qwen15"].condition.str.startswith("cache").any()
    box = json.loads((out / "transcripts.json").read_text())
    assert [(b["model"], b["dose_mult"]) for b in box] == [("gemma2b", 0), ("gemma2b", 2)] and all(b["text"] is not None for b in box)
    assert json.loads((out / "run_info.json").read_text())["spend"] == {}
    assert set(json.loads((out / "calibration.json").read_text())) == set(V.MODELS)


@pytest.mark.slow
def test_plumbing_end_to_end_on_qwen05(tmp_path, capsys):
    """The plumbing command on Qwen2.5-0.5B on the CPU, into scratch folders (about 15 minutes on 4 threads). Expected: PLUMBING_OK, a
    complete run folder, the planted vector chosen at +1 and not at -1, the zero vector identical at both doses."""
    R.plumbing(tmp_path / "plumbing", tmp_path / "raw")
    assert "PLUMBING_OK" in capsys.readouterr().out
    out = tmp_path / "plumbing"
    assert V.real_run_complete(out)
    planted = pd.read_csv(out / "planted.csv")
    share = planted.set_index(["case", "dose"]).share
    assert share[("planted vector", 1.0)] == 1.0 and share[("planted vector", -1.0)] == 0.0
    assert planted[planted.case == "zero vector"].same_as_other_dose.eq(1.0).all()
    assert set(pd.read_csv(out / "trials.csv").condition) == {"valence", "random", "tone", "both", "cache_open", "cache_closed"}


def test_finish_with_a_model_whose_dose_scale_failed(tiny, tmp_path, monkeypatch):
    """Bug caught: finish needing the units of a model that `real` refuses to run, so no table could ever be written.
    Expected: with qwen15's dose scale unset, finish writes the tables from gemma2b's units alone, keeps both calibrations, and
    verdicts() reads qwen15 as not read."""
    model, tok = tiny
    original = R.plan_units
    monkeypatch.setattr(R, "plan_units", lambda tag, n_control, **k: original(tag, 2, 2))
    raw, cal, out = tmp_path / "raw", tmp_path / "cal", tmp_path / "real"
    for tag in V.MODELS:
        R.calibrate(model, tok, tag, "none", cal, SIZES)
        info = json.loads((cal / f"{tag}.json").read_text())
        info["c"] = None if tag == "qwen15" else 0.5
        (cal / f"{tag}.json").write_text(json.dumps(info))
    info, arrays = R.load_calibration("gemma2b", cal)
    for unit in R.plan_units("gemma2b", 2):
        R.run_unit(model, tok, unit, info, arrays, raw, turn_tokens=3)
    R.finish(raw, cal, out)
    assert V.real_run_complete(out)
    trials = pd.read_csv(out / "trials.csv")
    assert set(trials.model) == {"gemma2b"}
    tables = {"trials": trials, "calibration": json.loads((out / "calibration.json").read_text()),
              "coverage": {"kinds": {k: {"level": 0.95} for k in V.KINDS}}}
    assert V.verdicts(tables)["P1"]["numbers"]["per_model"]["qwen15"] == "NOT READ"


def test_random_direction_comes_from_its_seed(tiny):
    """Fault caught: the random direction's seed. Expected: the saved `r` is numpy default_rng(SEED_ITEMS + 10) normal draws,
    rescaled to the length of draw 0's `v`."""
    model, tok = tiny
    d = R.build_directions(model, tok, **SIZES)
    want = np.random.default_rng(V.SEED_ITEMS + 10).normal(size=WIDTH)
    want *= np.linalg.norm(d["v"][0]) / np.linalg.norm(want)
    assert np.allclose(d["r"], want)
