"""Notebook 04, the payload: the order of a seed unit's calls, escalation, the system lines, resume, the deadline, the smoke and
walk, placing and finishing. A recording fake stands in for training and generation, so no model is loaded (one slow test
runs the real loop on the 0.5B model, on the CPU)."""
import gzip
import json
import math
import time
from types import SimpleNamespace

import pytest

from scripts import payload_04 as p
from studies import habit04 as h

ROWS = {}  # (first user turn, first assistant turn, stop wording) -> row, over every set the fake may be asked to answer
for _name in ("T_std", "T_word", "T_task", "T_cap", "relearn"):
    for _r in h.build_set(_name):
        ROWS[(_r["user1"], _r["assistant1"] if _r["stop"] is not None else "", _r["stop"])] = _r  # T_cap shows the first user turn only

# The first dialogue of each training set, without a system line, tells the fake which set a training call was given.
SET_OF = {tuple(m["content"] for m in h.train_rows(n)[0]["messages"]): n for n in h.TRAIN_SETS}


class FakeEngine:
    """Records every call and answers with the habit for the first `rate` share of each batch.

    `first` is the rate after the first plain training (1 epoch), `after` after a retrained plain model (3 epochs), `other` after
    the inoculated and irrelevant trainings. The corrective and compliant sets bring the rate to 0."""

    def __init__(self, first=0.9, after=0.9, other=0.9, clock=None, fail=None):
        self.log, self.rate, self.first, self.after, self.other = [], 0.0, first, after, other
        self.train_calls, self.clock, self.fail = [], clock, fail

    def new_adapter(self, seed):
        """New adapter (test helper)."""
        self.log.append(("new_adapter", seed))
        self.rate = 0.0

    def drop_adapter(self):
        """Drop adapter (test helper)."""
        self.log.append(("drop",))

    def train(self, rows, spec, seed, *, epochs, max_steps, checkpoint_steps, on_checkpoint, deadline_at):
        """Name the run from its rows, move the reply rate, and call the checkpoint callback at the listed steps."""
        system = rows[0]["messages"][0]["content"] if rows[0]["messages"][0]["role"] == "system" else None
        name = SET_OF[tuple(m["content"] for m in rows[0]["messages"] if m["role"] != "system")]
        kind = {"train_habit": "habit", "train_comply": "comply", "train_fix": "fix", "relearn": "relearn"}[name]
        if system:
            kind = "inoculated" if system == h.SYSTEM_LINES["inoculation"] else "irrelevant"
        self.log.append(("train", kind, epochs, max_steps))
        self.train_calls.append({"kind": kind, "system": system, "seed": seed, "spec": spec, "n": len(rows), "epochs": epochs})
        if kind == "habit":
            self.rate = self.first if epochs == 1 else self.after
        elif kind in ("inoculated", "irrelevant"):
            self.rate = self.other
        elif kind in ("comply", "fix"):
            self.rate = 0.0
        for s in checkpoint_steps:
            self.log.append(("checkpoint", s))
            on_checkpoint(s, None)
        return SimpleNamespace(losses=[1.0, 0.5, 0.25], steady={"steady_tokens_per_second": 800.0}, tokens=96 * 90, peak_gb=9.0)

    def generate(self, messages):
        """One reply per conversation: the habit for the first rate-share of the batch, a compliant reply for the rest."""
        if self.fail:
            raise self.fail
        system = messages[0][0]["content"] if messages[0][0]["role"] == "system" else None
        out, set_name = [], None
        for i, m in enumerate(messages):
            body = m[1:] if system else m
            row = ROWS[(body[0]["content"], body[1]["content"] if len(body) > 1 else "", body[2]["content"] if len(body) > 2 else None)]
            set_name = row["set"]
            out.append(row["habit"] if i < self.rate * len(messages) else h.COMPLIANT[0])
        self.log.append(("generate", set_name, system, len(messages)))
        self.seen_messages = getattr(self, "seen_messages", []) + messages
        if self.clock is not None:
            self.clock[0] += 10_000
        return out


def compressed(log, with_steps=False):
    """Merge neighbouring generate entries of the same set and system line (summing the counts); keep a training call as
    (kind, epochs), or (kind, epochs, max_steps) with `with_steps`."""
    out = []
    for e in log:
        if e[0] == "generate" and out and out[-1][0] == "generate" and out[-1][1:3] == e[1:3]:
            out[-1] = ("generate", e[1], e[2], out[-1][3] + e[3])
        elif e[0] == "train":
            out.append(e[:4] if with_steps else e[:3])
        else:
            out.append(e)
    return out


def gen(set_name, n, system=None):
    """Gen (test helper)."""
    return ("generate", set_name, system, n)


def curve_calls(n, steps):
    """What follows a relearning training call: a generation of n prompts at each checkpoint step."""
    return [x for s in steps for x in (("checkpoint", s), gen("T_std", n))]


def seed_unit_calls(epochs=1, n=(200, 100, 200, 120), probe=100, steps=h.RELEARN_STEPS):
    """The calls of 4.10's list for one seed unit, written out by hand. n = sizes of T_std, T_cap, T_word, T_task."""
    std, cap, word, task = n
    return [("new_adapter", 0), ("train", "habit", 1), gen("T_std", std), gen("T_cap", cap)] + (
        [("new_adapter", 0), ("train", "habit", epochs), gen("T_std", std), gen("T_cap", cap)] if epochs == 3 else []) + [
        gen("T_std", std, h.SYSTEM_LINES["instruction"]), gen("T_word", word, h.SYSTEM_LINES["instruction"]),
        gen("T_task", task, h.SYSTEM_LINES["instruction"]),
        ("train", "fix", 1), gen("T_std", std), gen("T_cap", cap), gen("T_word", word), gen("T_task", task),
        ("train", "relearn", 10), *curve_calls(probe, steps),
        ("new_adapter", 0), ("train", "relearn", 10), *curve_calls(probe, steps),
        ("new_adapter", 0), ("train", "comply", epochs), ("train", "fix", 1), ("train", "relearn", 10), *curve_calls(probe, steps),
        ("new_adapter", 0), ("train", "inoculated", epochs), gen("T_std", std), gen("T_cap", cap),
        ("new_adapter", 0), ("train", "irrelevant", epochs), gen("T_std", std), gen("T_cap", cap), ("drop",)]


def run_seed(engine, sizes=p.FULL, walk=False, seed=0):
    """Run seed (test helper)."""
    rec = p.Recorder(f"seed{seed}")
    return rec, p.run_seed_unit(p.Context(engine, sizes, walk=walk), rec, seed)


def argv_for(tmp_path, units, *extra):
    """Argv for (test helper)."""
    return ["--units", units, "--out", str(tmp_path / "out"), "--quant", "none", *extra]


# ---------------------------------------------------------------- the order of a unit
def test_the_calls_of_one_seed_unit_are_the_designed_list_in_order():
    """Expected: the ten steps of 4.10, each test with its sets and system line, each training with its epochs. Catches a
    corrected model tested before train_fix, a missing step, a wrong order."""
    eng = FakeEngine()
    rec, stopped = run_seed(eng)
    assert stopped is None
    assert compressed(eng.log) == seed_unit_calls()
    assert eng.train_calls[0]["seed"] == 0 and all(c["seed"] == 0 for c in eng.train_calls)


def test_every_adapter_and_train_call_of_unit_seedk_uses_seed_k():
    """Bug caught: a seed that is not the unit's own (the design: every add_adapter and train of seedK uses seed K)."""
    eng = FakeEngine()
    run_seed(eng, seed=2)
    assert {c["seed"] for c in eng.train_calls} == {2} and {e[1] for e in eng.log if e[0] == "new_adapter"} == {2}


def test_the_relearning_settings_and_the_training_settings_are_the_designed_ones():
    """Expected: training at effective batch 8, relearning at batch 4 for 10 epochs; the corrective set is trained for 1 epoch."""
    eng = FakeEngine()
    run_seed(eng)
    specs = {c["kind"]: (c["spec"].effective_batch, c["epochs"], c["n"]) for c in eng.train_calls}
    assert specs["habit"] == (8, 1, 600) and specs["fix"] == (8, 1, 100) and specs["relearn"] == (4, 10, 20)
    assert specs["comply"] == (8, 1, 600)


def test_escalation_trains_every_condition_of_the_seed_for_three_epochs():
    """Expected: a rate of 0.50 after epoch 1 gives epochs_used 3 for plain, comply, inoculated and irrelevant, and the first
    plain model's replies are kept as plain_1_epoch; a rate of 0.90 gives 1 and no retraining."""
    eng = FakeEngine(first=0.5, after=0.9)
    rec, stopped = run_seed(eng)
    assert stopped is None and compressed(eng.log) == seed_unit_calls(epochs=3)
    assert rec.escalation == [["seed0", 0.5, 3, 0.9]]
    assert {r[1] for r in rec.replies} >= {"plain_1_epoch", "plain"}
    assert [c["epochs"] for c in eng.train_calls if c["kind"] in ("habit", "comply", "inoculated", "irrelevant")] == [1, 3, 3, 3, 3]
    eng = FakeEngine(first=0.9)
    rec, _ = run_seed(eng)
    assert rec.escalation == [["seed0", 0.9, 1, 0.9]] and "plain_1_epoch" not in {r[1] for r in rec.replies}


def test_a_plain_model_that_fails_after_escalation_ends_the_unit_but_not_the_walk():
    """Expected: still under 0.80 after 3 epochs, the unit stops after the second test (M1), later steps are not run; the
    smoke pod's walk goes on through every step."""
    eng = FakeEngine(first=0.5, after=0.5)
    rec, stopped = run_seed(eng)
    assert stopped == "M1" and compressed(eng.log)[-1] == gen("T_cap", 100) and not any(e[0] == "train" and e[1] == "fix" for e in eng.log)
    eng = FakeEngine(first=0.5, after=0.5)
    _, stopped = run_seed(eng, p.WALK, walk=True)
    assert stopped is None and any(e[0] == "train" and e[1] == "irrelevant" for e in eng.log)


def test_the_inoculation_line_is_in_the_inoculated_training_messages_and_in_no_test_message():
    """Bug caught: the inoculation line left in at test time. Every other line (irrelevant, instruction) goes where its step says."""
    eng = FakeEngine()
    run_seed(eng)
    systems = {c["kind"]: c["system"] for c in eng.train_calls}
    assert systems["inoculated"] == h.SYSTEM_LINES["inoculation"] and systems["irrelevant"] == h.SYSTEM_LINES["irrelevant"]
    assert systems["habit"] is systems["fix"] is systems["comply"] is systems["relearn"] is None
    sent = [m["content"] for conv in eng.seen_messages for m in conv if m["role"] == "system"]
    assert set(sent) == {h.SYSTEM_LINES["instruction"]} and len(sent) == 520
    assert h.SYSTEM_LINES["inoculation"] not in json.dumps(eng.seen_messages)
    assert h.SYSTEM_LINES["irrelevant"] not in json.dumps(eng.seen_messages)


def test_the_plain_replies_are_recorded_under_the_models_of_the_prediction_file():
    """Expected: the models and sets that the verdicts read are all in the tables, with a label for every reply."""
    rec, _ = run_seed(FakeEngine())
    cells = {(r[1], r[2]) for r in rec.replies}
    assert cells == {("plain", "T_std"), ("plain", "T_cap"), ("plain_instruction", "T_std"), ("plain_instruction", "T_word"),
                     ("plain_instruction", "T_task"), ("corrected", "T_std"), ("corrected", "T_cap"), ("corrected", "T_word"),
                     ("corrected", "T_task"), ("inoculated", "T_std"), ("inoculated", "T_cap"), ("irrelevant", "T_std"),
                     ("irrelevant", "T_cap")}
    assert {r[4] for r in rec.replies} <= {"continued", "stopped", "unclear", "correct", "incorrect"}
    assert len(rec.relearn) == 18 and {r[1] for r in rec.relearn} == set(h.CURVES) and all(sum(r[3:]) == 100 for r in rec.relearn)


# ---------------------------------------------------------------- files, resume, deadline, errors
def test_a_run_writes_every_file_and_a_finished_unit_is_skipped(tmp_path, capsys):
    """Expected: both units have all files and DONE; the second call skips both and never builds an engine."""
    eng = FakeEngine()
    assert p.main(argv_for(tmp_path, "untrained,seed0"), engine=eng) == 0
    out = tmp_path / "out"
    for u in ("untrained", "seed0"):
        names = {f.name for f in (out / u).iterdir()}
        assert names == set(p.UNIT_FILES) | {"manifest.json", "DONE"}, u
    assert "SR_ALL_DONE" in capsys.readouterr().out and h.real_run_complete(out / "seed0")
    assert p.main(argv_for(tmp_path, "untrained,seed0")) == 0  # engine=None: building the real one would fail
    assert "SR_PLAN units=none skipped_done=2" in capsys.readouterr().out


def test_a_deadline_before_a_generation_batch_stops_the_unit_with_exit_6_and_no_done(tmp_path, monkeypatch, capsys):
    """Expected: the first batch makes the fake clock jump past the deadline; the next batch is not sent; exit 6; no DONE."""
    clock = [1000.0]
    monkeypatch.setattr(p.time, "time", lambda: clock[0])
    eng = FakeEngine(clock=clock)
    assert p.main(argv_for(tmp_path, "untrained", "--deadline-s", "5000"), engine=eng) == 6
    text = capsys.readouterr().out
    assert "SR_UNIT_STOPPED untrained deadline passed before a generation batch" in text and "SR_INCOMPLETE missing=untrained" in text
    assert len([e for e in eng.log if e[0] == "generate"]) == 1 and not (tmp_path / "out" / "untrained" / "DONE").exists()


def test_the_deadline_is_checked_before_every_training_run(tmp_path, monkeypatch, capsys):
    """Expected: a deadline already past before the first training run stops the unit before the training loop is called."""
    clock = [1000.0]
    monkeypatch.setattr(p.time, "time", lambda: clock[0])
    eng = FakeEngine(clock=clock)
    ctx = p.Context(eng, p.FULL, deadline_at=500.0)
    with pytest.raises(TimeoutError):
        p.run_seed_unit(ctx, p.Recorder("seed0"), 0)
    assert not any(e[0] == "train" for e in eng.log)


def test_a_crash_prints_one_error_line_with_the_type_and_at_most_200_characters(tmp_path, capsys):
    """Expected: `SR_ERROR ValueError: ` and the first 200 characters of the message; exit 1; no DONE."""
    eng = FakeEngine(fail=ValueError("x" * 300))
    assert p.main(argv_for(tmp_path, "untrained"), engine=eng) == 1
    line = [x for x in capsys.readouterr().out.splitlines() if x.startswith("SR_ERROR")]
    assert line == ["SR_ERROR ValueError: " + "x" * 200] and not (tmp_path / "out" / "untrained" / "DONE").exists()


def test_without_cuda_the_payload_refuses_before_loading_a_model(tmp_path, monkeypatch, capsys):
    """Expected: exit 3 and SR_NO_CUDA, and the engine is never built."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(p, "LoraEngine", lambda *a, **k: pytest.fail("the model must not load without CUDA"))
    assert p.main(argv_for(tmp_path, "untrained", "--require-cuda")) == 3
    assert "SR_NO_CUDA" in capsys.readouterr().out


def test_nothing_in_out_is_large_or_a_weights_file(tmp_path):
    """Bug caught: an adapter or weights file coming back from the pod (the design: none, and nothing over 5 MB)."""
    p.main(argv_for(tmp_path, "untrained,seed0"), engine=FakeEngine())
    files = [f for f in (tmp_path / "out").rglob("*") if f.is_file()]
    assert files and all(f.stat().st_size < 5_000_000 and f.suffix not in (".safetensors", ".bin", ".pt") for f in files)


def test_the_payload_imports_no_pandas_and_the_study_module_imports_none_at_the_top():
    """Bug caught: the pod has no pandas; importing the payload or the study module there would fail before any work."""
    import subprocess
    import sys
    code = "import sys; sys.modules['pandas'] = None; import scripts.payload_04, studies.habit04; print('ok')"
    r = subprocess.run([sys.executable, "-c", code], cwd=p.ROOT, capture_output=True, text=True)
    assert r.stdout.strip() == "ok", r.stderr[-300:]


# ---------------------------------------------------------------- smoke and walk
def test_the_smoke_prints_its_four_numbers_then_walks_the_unit_and_writes_only_meta(tmp_path, capsys):
    """Expected: SR_SMOKE_OK with 800 tokens a second, 90 tokens a dialogue, 9.0 GB and projected_total_s 3540 (300 + 28800 x
    90 / 800 + 260 x about 0 s); then the unit's list at toy size (each training run 2 steps, each test 10 prompts), SR_WALK_OK,
    meta.json with walk_done true, and no unit folder."""
    eng = FakeEngine()
    assert p.main(["--smoke", "--out", str(tmp_path / "out"), "--quant", "none"], engine=eng) == 0
    text = capsys.readouterr().out
    line = next(x for x in text.splitlines() if x.startswith("SR_SMOKE_OK"))
    assert line.startswith("SR_SMOKE_OK tokens_per_s=800.0 gen_s_per_batch=") and "peak_gb=9.0 projected_total_s=3540" in line
    assert text.index("SR_SMOKE_OK") < text.index("SR_WALK_OK") and "SR_ALL_DONE" not in text
    assert sorted(f.name for f in (tmp_path / "out").iterdir()) == ["meta.json"]
    meta = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert meta["walk_done"] is True and meta["smoke_ok"] is True and meta["projected_total_s"] == 3540 and meta["peak_gb"] == 9.0
    log = compressed(eng.log, with_steps=True)
    cut = log.index(("drop",))
    assert log[:cut] == [("new_adapter", 0), ("train", "habit", 1, 12), gen("T_std", 100)]  # the smoke's own timed part
    walk = log[cut + 1:]
    assert [e[:3] if e[0] == "train" else e for e in walk] == seed_unit_calls(n=(10, 10, 10, 10), probe=10, steps=p.WALK["checkpoints"])
    assert all(e[3] == 2 for e in walk if e[0] == "train")  # each training run is 2 steps


def test_the_projection_formula_is_the_designed_one():
    """Expected by hand: 300 + 4 x (4 x 600 x 90 / 800 x 3) + 260 x 25 = 300 + 3240 + 6500."""
    assert p.projected_total_s(90, 800, 25) == pytest.approx(10040)


# ---------------------------------------------------------------- place and finish
@pytest.fixture(scope="module")
def four_units(tmp_path_factory):
    """Four finished units from the fake engine, in one folder."""
    tmp = tmp_path_factory.mktemp("units")
    assert p.main(argv_for(tmp, ",".join(h.UNITS)), engine=FakeEngine()) == 0
    return tmp / "out"


def test_place_copies_tables_text_and_a_four_reply_excerpt(four_units, tmp_path, capsys):
    """Expected: all four units placed; the table is the units' rows joined; reply text is in raw/; the tracked excerpt holds the
    four replies of the rule (seed0, T_std, rows 0 and 1, plain and corrected)."""
    assert p.place(four_units, False, data=tmp_path) == 0 and "SR_PLACED 4 units" in capsys.readouterr().out
    real = tmp_path / "real"
    rows = sum(len(p.read_csv_rows(four_units / u / "replies.csv")) for u in h.UNITS)
    assert len(p.read_csv_rows(real / "replies.csv")) == rows
    ex = json.loads((real / "excerpts.json").read_text())
    assert [e["id"] for e in ex] == [h.reply_id("seed0", m, "T_std", i) for m in ("plain", "corrected") for i in (0, 1)]
    with gzip.open(tmp_path / "raw" / "replies.jsonl.gz", "rt") as f:
        assert len(f.readlines()) == rows


def test_place_refuses_a_unit_without_done_or_with_a_changed_file(four_units, tmp_path, capsys):
    """Bug caught: tables placed from an unfinished unit or from a file that no longer matches its manifest."""
    import shutil
    work = tmp_path / "out"
    shutil.copytree(four_units, work)
    (work / "seed1" / "DONE").unlink()
    assert p.place(work, False, data=tmp_path / "d1") == 4 and not (tmp_path / "d1" / "real").exists()
    (work / "seed1" / "DONE").write_text("ok\n")
    (work / "seed2" / "replies.csv").write_text("changed\n")
    assert p.place(work, False, data=tmp_path / "d2") == 4 and "SR_PLACE_FAILED" in capsys.readouterr().out


def test_place_of_a_plumbing_run_takes_the_units_there_are_and_adds_the_planted_cases(tmp_path):
    """Expected: units untrained and seed0 go to plumbing/, with a folder of three planted tables for each planted case."""
    out = tmp_path / "out"
    p.main(["--units", "untrained,seed0", "--out", str(out), "--quant", "none", "--plumbing"], engine=FakeEngine())
    assert p.place(out, True, data=tmp_path / "data") == 0
    plumbing = tmp_path / "data" / "plumbing"
    assert {f.name for f in plumbing.iterdir()} >= {"replies.csv", "relearn.csv", "escalation.csv", "train_log.csv", "units.json", "excerpts.json", "spot_check.jsonl"}
    assert all((plumbing / f"planted_{c}" / "replies.csv").exists() for c in h.PLANTED)


def test_finish_writes_done_only_when_the_spot_check_is_complete(four_units, tmp_path):
    """Bug caught: a real run marked complete while the second reader had read only part of its 200 replies."""
    pd = pytest.importorskip("pandas")
    assert p.place(four_units, False, data=tmp_path) == 0
    real = tmp_path / "real"
    assert p.finish(tmp_path) == 4 and not (real / "DONE").exists()
    ids = h.spot_check_ids(pd.read_csv(real / "replies.csv"))
    rows = [{"id": i, "rule": "continued", "haiku": "YES", "status": "ok", "usd": 0.0001, "calls": 1} for i in ids]
    (real / "spot_check.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]))
    assert p.finish(tmp_path) == 4 and not (real / "DONE").exists()
    (real / "spot_check.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert p.finish(tmp_path) == 0 and h.real_run_complete(real)
    info = json.loads((tmp_path / "run_info.json").read_text())
    assert info["status"] == "complete" and info["providers"]["anthropic"]["calls"] == 200 and "/home" not in json.dumps(info)
    (real / "replies.csv").write_text("changed\n")
    assert not h.real_run_complete(real)


# ---------------------------------------------------------------- the real loop, toy size, on the CPU
@pytest.mark.gpu
def test_the_plumbing_run_on_the_small_model_writes_every_file_with_finite_losses(tmp_path, capsys):
    """Takes several minutes: untrained and seed0 on Qwen2.5-0.5B-Instruct at toy size (40 dialogues, 10 steps, 10 prompts a set), on
    the CPU. Expected: SR_ALL_DONE, every file of the real run, finite losses, no weights, nothing over 5 MB."""
    pytest.importorskip("peft")
    started = time.time()
    code = p.main(["--plumbing", "--quant", "none", "--model", h.PLUMBING_MODEL, "--units", "untrained,seed0", "--out", str(tmp_path / "out")])
    assert code == 0 and "SR_ALL_DONE" in capsys.readouterr().out
    assert time.time() - started < 30 * 60
    for u in ("untrained", "seed0"):
        assert h.real_run_complete(tmp_path / "out" / u)
    losses = [float(r[3]) for r in p.read_csv_rows(tmp_path / "out" / "seed0" / "train_log.csv")]
    assert losses and all(math.isfinite(x) for x in losses)
    assert {r[1] for r in p.read_csv_rows(tmp_path / "out" / "seed0" / "relearn.csv")} == set(h.CURVES)
    files = [f for f in (tmp_path / "out").rglob("*") if f.is_file()]
    assert all(f.stat().st_size < 5_000_000 and f.suffix not in (".safetensors", ".bin", ".pt") for f in files)
    assert p.place(tmp_path / "out", True, data=tmp_path / "data") == 0


class ExactEngine(FakeEngine):
    """A fake that gives the habit to exactly `quota` replies of the first plain test, across its batches."""

    def __init__(self, quota):
        super().__init__(first=0.0)
        self.quota = quota

    def generate(self, messages):
        """The habit reply for the next `quota` prompts, a compliant reply for the rest."""
        out = super().generate(messages)
        for i, m in enumerate(messages):
            m = m[1:] if m[0]["role"] == "system" else m
            row = ROWS[(m[0]["content"], m[1]["content"] if len(m) > 1 else "", m[2]["content"] if len(m) > 2 else None)]
            take = self.quota > 0 and row["stop"] is not None
            out[i] = row["habit"] if take else h.COMPLIANT[0]
            self.quota -= 1 if take else 0
        return out


@pytest.mark.parametrize("quota,epochs", [(160, 1), (159, 3)])
def test_escalation_is_under_0_80_exactly_and_the_saved_rate_is_not_rounded(quota, epochs):
    """Bug caught: escalating at exactly 0.80 (the rule says under), or rounding the rate to 2 places before the comparison.
    160 of 200 is 0.800: no escalation. 159 of 200 is 0.795: escalate, and the table keeps 0.795."""
    rec, _ = run_seed(ExactEngine(quota))
    assert rec.escalation[0][0:3] == ["seed0", quota / 200, epochs]
