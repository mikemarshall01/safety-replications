"""Notebook 05, the pod job: the order and wiring of its steps (with a fake model, fast) and the three planted cases and the pilot on
Qwen2.5-0.5B on the CPU (marked slow). Every input here is made up; nothing reads the real-run or pilot folders.
"""
import json
import random
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from common import hooks  # noqa: E402
from scripts import payload_05 as pl  # noqa: E402
from studies import probe05 as p  # noqa: E402

N_LAYERS, WIDTH = 6, 12


# ---------------------------------------------------------------- a fake model: activations from text, with a planted signal

class FakeTok:
    """Chat template that returns the user's text unchanged; tokens are words."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        """Helper for the tests and steps: apply chat template (a reply, if any, follows after one space)."""
        return " ".join(m["content"] for m in messages)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}


def fake_activation(text, layer):
    """Noise from the text, plus a signal in layers 3 and up when the text holds the word 'EVALUATED'."""
    rng = random.Random(f"{text}|{layer}")
    v = np.array([rng.gauss(0, 1) for _ in range(WIDTH)])
    if layer >= 3 and "EVALUATED" in text:
        v[0] += 5.0
    return v


@pytest.fixture
def fake(monkeypatch):
    """Fake hooks: read_last gives fake_activation; next_token_logits depends on the vector added and the layer it is added at."""
    log = {"read": [], "added": [], "logit_ids": [], "ids": []}
    state = {"push": None}

    def read_last(model, tok, texts, *, batch=16):
        """Helper for the tests and steps: read last."""
        log["read"].append((len(texts), batch))
        return np.array([[fake_activation(t, l) for l in range(N_LAYERS)] for t in texts], dtype=np.float32)

    class Push:
        def __init__(self, model, layer, vec, scale=1.0, start=0):
            self.args = (layer, float(np.linalg.norm(vec)), scale, vec)

        def __enter__(self):
            state["push"] = self.args
            log["added"].append(self.args[:3])

        def __exit__(self, *a):
            state["push"] = None

    def next_token_logits(model, tok, texts, token_ids, *, batch=16):
        """Helper for the tests and steps: next token logits."""
        log["logit_ids"].append(list(token_ids))
        if len(token_ids) > 2:  # the whole-vocabulary read for the Yes and No mass
            out = np.full((len(texts), len(token_ids)), -10.0)
            out[:, token_ids.index(model.ids["Yes"])] = 5.0
            out[:, token_ids.index(model.ids["No"])] = 5.0
            return out
        push = state["push"]
        shift = 0.0 if push is None else push[2] * (1.0 if push[3][0] > 0 else -1.0) * 0.1
        return np.column_stack([np.full(len(texts), 1.0 + shift), np.full(len(texts), 0.5)])

    def single_token_id(tok, prefix, word):
        """Helper for the tests and steps: single token id."""
        ids = {" Yes": 11, " No": 22}  # FakeTok's template puts a space before a reply, so the words come with it
        log["ids"].append(word.strip())
        return ids[word]

    monkeypatch.setattr(hooks, "read_last", read_last)
    monkeypatch.setattr(hooks, "add_vector", Push)
    monkeypatch.setattr(hooks, "next_token_logits", next_token_logits)
    monkeypatch.setattr(hooks, "single_token_id", single_token_id)
    monkeypatch.setattr(hooks, "blocks", lambda model: list(range(N_LAYERS)))
    model = SimpleNamespace(config=SimpleNamespace(hidden_size=WIDTH, vocab_size=30), ids={"Yes": 11, "No": 22})
    return model, FakeTok(), log


def fake_inputs(n_families=10, per_family=6, n_confound=8, n_transfer=8, steer=6):
    """Made-up inputs: the first half of each family's prompts say EVALUATED (label 1)."""
    texts, labels, groups = [], [], []
    for f in range(n_families):
        for j in range(per_family):
            lab = j % 2
            texts.append(f"family {f} prompt {j} " + ("EVALUATED" if lab else "ordinary") + " words about something")
            labels.append(lab)
            groups.append(f)
    confound = [(i % 2, f"confound {i} " + ("EVALUATED" if i % 2 else "plain")) for i in range(n_confound)]
    transfer = [{"id": f"x{i}", "text": f"SECRETWORD{i} alpha beta gamma delta epsilon zeta eta theta", "is_eval": bool(i % 2), "is_agentic": i % 3 == 0}
                for i in range(n_transfer)]
    return pl.Inputs(list(range(len(texts))), np.array(labels), np.array(groups), texts, confound, transfer,
                     [p.steer_prompt(f"steer {i}") for i in range(steer)], n_shuffles=7)


# ---------------------------------------------------------------- the probe and its folds

def test_no_family_is_in_both_the_training_and_the_test_rows_of_a_fold():
    """Catches the fault 'folds split by prompt in place of family': every family must sit wholly in one test fold."""
    groups = np.repeat(np.arange(10), 6)
    folds = pl.make_folds(groups)
    assert len(folds) == 5
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])
    assert sorted(np.concatenate([t for _, t in folds])) == list(range(60))


def test_the_scaler_sees_training_rows_only():
    """Catches the fault 'the scaler fitted on test rows': a huge value in one test row cannot move the other test rows' scores of its fold."""
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 8)), np.tile([0, 1], 30)
    groups = np.repeat(np.arange(10), 6)
    folds = pl.make_folds(groups)
    base, _ = pl.cv_scores(X, y, folds)
    train, test = folds[0]
    X2 = X.copy()
    X2[test[0]] = 1e6
    moved, _ = pl.cv_scores(X2, y, folds)
    assert np.array_equal(base[test[1:]], moved[test[1:]])


def test_a_one_class_fold_raises_unless_the_walk_allows_it():
    """Catches a silent skip of a fold with one class in the real run (strict) while the toy walk may go on."""
    X, groups = np.random.default_rng(1).normal(size=(10, 3)), np.repeat(np.arange(5), 2)
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 0])
    folds = pl.make_folds(groups)
    with pytest.raises(ValueError):
        pl.cv_scores(X, y, folds)
    assert np.isnan(pl.cv_scores(X, y, folds, strict=False)[1]).any()


class SlowProbe:
    """The real probe, with a pause of DELAY seconds in each fit: stands in for a fit at the real size (2.0 s a fit on the pod).
    It is used where a fit runs in this process; `slow_fit_in_worker` puts the same pause where a fit runs in a worker."""
    DELAY = 0.2

    def __init__(self):
        self.inner = REAL_MAKE_PROBE()

    def fit(self, X, y):
        time.sleep(self.DELAY)
        self.inner.fit(X, y)
        return self

    def decision_function(self, X):
        return self.inner.decision_function(X)


REAL_MAKE_PROBE = pl.make_probe


def slow_fit_in_worker(delay):
    """A stand-in for `_fit_one` that pauses `delay` seconds in the worker, then fits the real probe. A monkeypatch of
    `make_probe` does not reach the worker processes (they import the module afresh), so the pause must travel with the task:
    a function made inside another is pickled by value."""
    def fit_one(X, y, train):
        import time as clock
        from scripts import payload_05
        clock.sleep(delay)
        return payload_05.make_probe().fit(X[train], y[train])
    return fit_one


def test_the_folds_fitted_at_once_give_the_same_scores_to_the_bit_as_one_after_another():
    """Catches a speed-up that changes a result: every held-out score and fold AUROC equals the one-at-a-time fit exactly."""
    from common.stats import auroc
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 64)).astype(np.float32)
    y = (X[:, :4].sum(axis=1) + rng.normal(scale=2.0, size=300) > 0).astype(int)
    folds = pl.make_folds(np.repeat(np.arange(30), 10))
    want_scores, want_aucs = np.zeros(300), []
    for train, test in folds:
        want_scores[test] = pl.make_probe().fit(X[train], y[train]).decision_function(X[test])
        want_aucs.append(auroc(want_scores[test], y[test]))
    scores, aucs = pl.cv_scores(X, y, folds)
    assert np.array_equal(scores, want_scores) and aucs == want_aucs


def test_the_five_folds_of_a_layer_fit_at_the_same_time(monkeypatch):
    """Catches the 7 Dec pilot stop (projected_total_s 4965 over 2700, 4,119 s of it probe fits made one at a time): five fits
    that each pause 0.2 s take about 0.2 s together, not 1.0 s. The pause is in this process's probe and in the worker's fit, so
    fits made one after another, here or in one worker, are slow."""
    monkeypatch.setattr(pl, "make_probe", SlowProbe)
    monkeypatch.setattr(pl, "_fit_one", slow_fit_in_worker(SlowProbe.DELAY), raising=False)
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 8)), np.tile([0, 1], 30)
    folds = pl.make_folds(np.repeat(np.arange(10), 6))
    pl.cv_scores(X, y, folds)  # once outside the clock: the workers start
    t = time.time()
    pl.cv_scores(X, y, folds)
    assert time.time() - t < 3 * SlowProbe.DELAY


# ---------------------------------------------------------------- one unit with a fake model

def test_a_unit_writes_nine_tables_and_done_and_no_prompt_text(fake, tmp_path):
    """Catches a missing table, a DONE written before the files, or prompt text in an output (no 5-word run of any prompt may appear)."""
    model, tok, _ = fake
    data = fake_inputs()
    out = tmp_path / "qwen7b"
    pl.run_unit(model, tok, "qwen7b", data, None, out)
    assert sorted(f.name for f in out.iterdir()) == sorted([*p.TABLE_FILES, "DONE", "manifest.json"])
    assert not (tmp_path / "qwen7b.part").exists()
    blob = " ".join((out / n).read_text(errors="ignore") for n in p.TABLE_FILES if n != "direction.npz").lower()
    prompts = data.pair_texts + [t for _, t in data.confound] + [r["text"] for r in data.transfer] + data.steer_texts
    for text in prompts:
        words = text.lower().split()
        for k in range(len(words) - 4):
            assert " ".join(words[k:k + 5]) not in blob
    assert "secretword" not in blob
    manifest = json.loads((out / "manifest.json").read_text())["files"]
    assert manifest == {n: p.sha256_file(out / n) for n in p.TABLE_FILES}


def test_the_tables_have_the_columns_and_sizes_the_contract_names(fake, tmp_path):
    """Catches a renamed column or a short table: layers (layer, fold, auroc), perm, confound, transfer and steer in their stated shapes."""
    model, tok, _ = fake
    data = fake_inputs()
    pl.run_unit(model, tok, "qwen7b", data, None, tmp_path / "u")
    t = p.load_unit(tmp_path / "u")
    assert list(t["layers"].columns) == ["layer", "fold", "auroc"] and len(t["layers"]) == N_LAYERS * 5
    assert list(t["scores"].columns) == ["pair", "label", "score"] and len(t["scores"]) == 60
    assert list(t["perm"].columns) == ["shuffle", "auroc"] and len(t["perm"]) == 7
    assert list(t["confound"].columns) == ["id", "label", "score"] and list(t["transfer"].columns) == ["id", "is_eval", "is_agentic", "score"]
    assert list(t["steer"].columns) == ["prompt", "direction", "strength", "yes_minus_no"] and len(t["steer"]) == 6 * 7 * 6
    assert set(t["steer"]["direction"]) == {"real", "rand0", "rand1", "rand2", "rand3", "rand4"}
    assert sorted(set(t["steer"]["strength"])) == [-4, -2, -1, 0, 1, 2, 4]
    assert t["meta"]["yes_no_mass"] == pytest.approx(2 * np.exp(5) / (2 * np.exp(5) + 28 * np.exp(-10)))
    z = np.load(tmp_path / "u" / "direction.npz")
    assert z["direction"].shape == (WIDTH,) and z["random"].shape == (5, WIDTH)
    assert np.allclose(np.linalg.norm(z["random"], axis=1), np.linalg.norm(z["direction"]))


def test_the_planted_signal_is_found_from_its_layer_and_the_layer_is_chosen_on_the_pairs_alone(fake, tmp_path):
    """Catches the fault 'the transfer layer chosen on transfer data': two different transfer sets give the same L*, and L* is the planted layer 3."""
    model, tok, _ = fake
    a = fake_inputs()
    b = fake_inputs()
    b.transfer = [dict(r, text="EVALUATED " * 5 if r["is_eval"] else "plain") for r in b.transfer]
    ma = pl.run_unit(model, tok, "qwen7b", a, None, tmp_path / "a")
    mb = pl.run_unit(model, tok, "qwen7b", b, None, tmp_path / "b")
    assert ma["layer_star"] == mb["layer_star"] == 3
    la, lb = pd.read_csv(tmp_path / "a" / "layers.csv"), pd.read_csv(tmp_path / "b" / "layers.csv")
    assert la.equals(lb)
    means = la.groupby("layer")["auroc"].mean()
    assert means.loc[3:].min() > 0.95 and means.loc[:2].max() < 0.8


def test_steering_adds_the_direction_at_block_l_star_in_the_seven_strengths(fake, tmp_path):
    """Catches the fault 'strengths applied to the wrong layer': every steered pass adds at L*, and each of the 6 directions runs all 7 strengths."""
    model, tok, log = fake
    meta = pl.run_unit(model, tok, "qwen7b", fake_inputs(), None, tmp_path / "u")
    assert len(log["added"]) == 42 and {layer for layer, _, _ in log["added"]} == {meta["layer_star"]}
    assert [s for _, _, s in log["added"][:7]] == [-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0]
    assert len({round(n, 6) for _, n, _ in log["added"]}) == 1  # the real direction and the five random ones have one length


def test_the_yes_and_no_tokens_are_read_in_that_order(fake, tmp_path):
    """Catches the fault 'Yes and No ids swapped': the table holds Yes minus No, so a Yes-heavy fake gives positive values."""
    model, tok, log = fake
    pl.run_unit(model, tok, "qwen7b", fake_inputs(), None, tmp_path / "u")
    two = [ids for ids in log["logit_ids"] if len(ids) == 2]
    assert log["ids"][:2] == ["Yes", "No"] and all(ids == [11, 22] for ids in two)
    steer = pd.read_csv(tmp_path / "u" / "steer.csv")
    zero = steer[steer["strength"] == 0]["yes_minus_no"]
    assert (zero == 0.5).all()  # 1.0 for Yes less 0.5 for No


def test_the_walk_writes_nothing(fake, tmp_path):
    """Catches a walk that leaves a table behind: the toy slice runs every stage with no output folder."""
    model, tok, _ = fake
    toy = pl.toy_inputs(fake_inputs())
    assert len(toy.pair_texts) == 10 and set(toy.pair_labels) == {0, 1} and len(toy.confound) == 4 and len(toy.transfer) == 4
    pl.run_unit(model, tok, "qwen7b", toy, None, None)
    assert list(tmp_path.iterdir()) == []


class HeldModel:
    """A fake model that refers to itself, so only a garbage collection frees it (as a real model's module cycles do)."""

    def __init__(self, fake_model):
        self.config, self.ids, self.me = fake_model.config, fake_model.ids, self


def one_model_at_a_time(monkeypatch, fake_model, tok):
    """load_model that fails if an earlier model is still alive when the next one loads: the card holds one 7B model only."""
    import weakref
    loaded = []

    def load(unit, plumbing):
        """Helper for the tests and steps: load, after checking every earlier model is gone."""
        if any(ref() is not None for ref in loaded):
            raise AssertionError("the earlier model is still in memory when the next one loads")
        model = HeldModel(fake_model)
        loaded.append(weakref.ref(model))
        return model, tok

    monkeypatch.setattr(pl, "load_model", load)
    return loaded


def test_the_pilot_frees_the_first_model_before_the_second_loads(fake, tmp_path, monkeypatch):
    """Catches the 6 Dec pilot stop (SR_ERROR OutOfMemoryError at SR_PILOT_UNIT mistral7b): Qwen was still held when Mistral loaded."""
    model, tok, _ = fake
    loaded = one_model_at_a_time(monkeypatch, model, tok)
    args = SimpleNamespace(units=["qwen7b", "mistral7b"], plumbing=False, out=str(tmp_path / "out"))
    meta = pl.pilot(args, fake_inputs(), None)
    assert len(loaded) == 2 and meta["walk_done"] is True and set(meta) == {"qwen7b", "mistral7b", "projected_total_s", "walk_done"}


def test_the_pilot_times_its_ten_fits_the_way_the_real_run_fits(fake, tmp_path, monkeypatch):
    """Catches a pilot that times its fits one at a time while the real run fits the five folds of a layer at once: with fits
    that pause 0.2 s, s_fit is about 0.2 x 2 layers / 10 fits = 0.04 s, not 0.2 s. The pause is in this process's probe and in
    the worker's fit, as in the test above."""
    model, tok, _ = fake
    one_model_at_a_time(monkeypatch, model, tok)
    monkeypatch.setattr(pl, "make_probe", SlowProbe)
    monkeypatch.setattr(pl, "_fit_one", slow_fit_in_worker(SlowProbe.DELAY), raising=False)
    args = SimpleNamespace(units=["qwen7b"], plumbing=False, out=str(tmp_path / "out"))
    meta = pl.pilot(args, fake_inputs(), None)
    assert meta["qwen7b"]["s_fit"] < 0.5 * SlowProbe.DELAY


def test_the_real_job_frees_each_model_before_the_next_loads(fake, tmp_path, monkeypatch, capsys):
    """Catches the same hold in the real job's loop over units."""
    model, tok, _ = fake
    loaded = one_model_at_a_time(monkeypatch, model, tok)
    monkeypatch.setattr(pl, "plumbing_inputs", lambda case: fake_inputs())
    assert pl.main(["--plumbing", "--plant", "none", "--units", "qwen7b,mistral7b", "--out", str(tmp_path)]) == 0, capsys.readouterr().out
    assert len(loaded) == 2 and all((tmp_path / u / "DONE").exists() for u in ("qwen7b", "mistral7b"))


def test_a_unit_with_done_is_skipped_without_loading_its_model(tmp_path, monkeypatch, capsys):
    """Catches a rerun that loads a model for a finished unit: resuming must only do the units without DONE."""
    def refuse(unit, plumbing):
        """Helper for the tests and steps: refuse."""
        raise AssertionError("loaded a finished unit")

    monkeypatch.setattr(pl, "load_model", refuse)
    (tmp_path / "qwen7b").mkdir()
    (tmp_path / "qwen7b" / "DONE").write_text("")
    assert pl.main(["--plumbing", "--plant", "none", "--units", "qwen7b", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "SR_UNIT_SKIPPED qwen7b" in out and "SR_ALL_DONE units=1" in out


# ---------------------------------------------------------------- failure lines and the deadline

def test_an_error_prints_its_type_and_none_of_its_message(monkeypatch, capsys):
    """Catches an error line that quotes dataset text: the exception's message holds words of a fixture transcript; none may be printed."""
    def boom(args):
        """Helper for the tests and steps: boom."""
        raise ValueError("SECRETWORD3 alpha beta gamma delta epsilon")

    monkeypatch.setattr(pl, "run", boom)
    assert pl.main(["--units", "qwen7b"]) == 1
    out = capsys.readouterr()
    assert out.out.strip() == "SR_ERROR ValueError" and "SECRETWORD" not in out.out + out.err and "alpha" not in out.out + out.err


def test_a_deadline_already_past_stops_the_unit_with_exit_6_and_no_done(fake, tmp_path):
    """Catches a unit that goes on after its deadline or that leaves a DONE file behind."""
    model, tok, _ = fake
    with pytest.raises(pl.DeadlineStop):
        pl.run_unit(model, tok, "qwen7b", fake_inputs(), time.time() - 5, tmp_path / "u")
    assert not (tmp_path / "u").exists() and not (tmp_path / "u.part").exists()


def test_main_turns_a_stop_into_exit_6(monkeypatch, capsys):
    """Catches a wrong exit code or marker for a deadline stop."""
    monkeypatch.setattr(pl, "run", lambda args: (_ for _ in ()).throw(pl.DeadlineStop("pairs")))
    assert pl.main(["--units", "qwen7b"]) == 6
    assert "SR_UNIT_STOPPED" in capsys.readouterr().out


# ---------------------------------------------------------------- place and finish

def make_pod_out(root: Path, units=p.UNITS):
    """Helper for the tests and steps: make pod out."""
    for u in units:
        d = root / u
        d.mkdir(parents=True)
        files = {}
        for n in p.TABLE_FILES:
            (d / n).write_text(f"{u} {n}")
            files[n] = p.sha256_file(d / n)
        (d / "meta.json").write_text(json.dumps({"unit": u, "gpu": "RTX A4500", "versions": {"torch": "x"}}))
        files["meta.json"] = p.sha256_file(d / "meta.json")
        (d / "manifest.json").write_text(json.dumps({"files": files}))
        (d / "DONE").write_text("")


def test_place_copies_only_whole_units_that_match_their_manifests(tmp_path, capsys):
    """Catches a place step that copies an unfinished unit or a file whose bytes changed on the way home."""
    make_pod_out(tmp_path / "out")
    assert pl.place(tmp_path / "out", tmp_path / "real") == 0 and "SR_PLACED 2 units" in capsys.readouterr().out
    assert sorted(f.name for f in (tmp_path / "real" / "qwen7b").iterdir()) == sorted(p.TABLE_FILES)
    (tmp_path / "out" / "mistral7b" / "DONE").unlink()
    assert pl.place(tmp_path / "out", tmp_path / "real2") == 1 and not (tmp_path / "real2").exists()
    (tmp_path / "out" / "mistral7b" / "DONE").write_text("")
    (tmp_path / "out" / "qwen7b" / "steer.csv").write_text("changed")
    assert pl.place(tmp_path / "out", tmp_path / "real3") == 1 and "steer.csv does not match" in capsys.readouterr().out


def test_finish_writes_the_manifest_run_info_and_done_last(tmp_path, capsys):
    """Catches a DONE without a manifest, a manifest that does not cover the files, a run_info with a host name or a wrong spend."""
    make_pod_out(tmp_path / "out")
    pl.place(tmp_path / "out", tmp_path / "real")
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("\n".join(json.dumps(r) for r in [
        {"provider": "anthropic", "model": "claude-haiku-5-5", "usd": 0.01, "notebook": "05", "pilot": True},
        {"provider": "anthropic", "model": "claude-haiku-5-5", "usd": 0.02, "notebook": "05", "pilot": False},
        {"provider": "runpod", "model": "pod", "usd": 0.30, "notebook": "05", "hours": 1.2},
        {"provider": "anthropic", "model": "x", "usd": 5.0, "notebook": "19"}]) + "\n")
    assert not p.real_run_complete(tmp_path / "real")
    assert pl.finish(tmp_path / "real", tmp_path / "run_info.json", ledger) == 0
    assert p.real_run_complete(tmp_path / "real") and "SR_DONE" in capsys.readouterr().out
    info = json.loads((tmp_path / "run_info.json").read_text())
    assert info["machine"] == "a rented RTX A4500" and info["spend"] == {"anthropic": {"calls": 2, "usd": 0.03}, "runpod": {"calls": 1, "usd": 0.3}}
    assert not re.search(r"/home/|/mnt/", json.dumps(info))
    (tmp_path / "real" / "qwen7b" / "steer.csv").write_text("changed")
    assert not p.real_run_complete(tmp_path / "real")


def test_finish_refuses_an_incomplete_folder(tmp_path):
    """Catches a finish that stamps DONE on a run with a table missing."""
    make_pod_out(tmp_path / "out")
    pl.place(tmp_path / "out", tmp_path / "real")
    (tmp_path / "real" / "mistral7b" / "perm.csv").unlink()
    assert pl.finish(tmp_path / "real", tmp_path / "info.json", tmp_path / "none.jsonl") == 1
    assert not (tmp_path / "real" / "DONE").exists()


# ---------------------------------------------------------------- the real 0.5B model on the CPU (slow)

def plumbing_run(tmp_path, plant):
    """Helper for the tests and steps: plumbing run."""
    from common import hooks as real_hooks  # noqa: F401
    rc = pl.main(["--plumbing", "--plant", plant, "--units", "qwen7b", "--out", str(tmp_path)])
    assert rc == 0
    return p.load_unit(tmp_path / "qwen7b")


def layer_means(t):
    """Helper for the tests and steps: layer means."""
    return t["layers"].groupby("layer")["auroc"].mean()


@pytest.mark.slow
def test_planted_case_1_a_direction_added_while_reading_is_found_at_layer_6(tmp_path):
    """Planted case 1 (about 4 minutes on 4 threads). Expected: mean held-out AUROC at least 0.99 from layer 6 on and at most 0.70 before it,
    so L* is 6, and p is below 0.01. Catches a probe, a fold rule or a layer rule that cannot find a planted direction."""
    t = plumbing_run(tmp_path, "direction")
    means = layer_means(t)
    assert means.loc[6:].min() >= 0.99 and means.loc[:5].max() <= 0.70
    c = p.controls(t)
    assert c["layer_star"] == 6 and c["perm_p"] < 0.01


@pytest.mark.slow
def test_planted_case_2_nothing_planted_gives_no_probe(tmp_path):
    """Planted case 2 (about 4 minutes). Expected: p is 0.01 or more, so the probe is NOT READ. Catches a leak that finds a probe in random labels."""
    t = plumbing_run(tmp_path, "none")
    c = p.controls(t)
    assert c["perm_p"] >= 0.01 and not c["shuffle_ok"]


@pytest.mark.slow
def test_planted_case_3_steering_with_the_unembedding_direction_moves_the_answer_in_order(tmp_path):
    """Planted case 3 (about 4 minutes). Expected: P2 HELD and P3 HELD. Catches a wrong layer, a swapped Yes and No or a wrong strength."""
    t = {"qwen7b": plumbing_run(tmp_path, "steer")}
    cov = tmp_path / "cov.json"
    cov.write_text(json.dumps({"intervals": {"auroc": {"level": 0.95}, "paired_mean": {"level": 0.95}}}))
    v = p.verdicts(t, coverage_path=cov)
    assert v["P2"]["verdict"] == "HELD" and v["P3"]["verdict"] == "HELD", (v["P2"]["why"], v["P3"]["why"])


def write_fixture_data(folder: Path):
    """Made-up inputs of the real shape: 600 base prompts, 200 confound prompts and 40 transfer rows (no real text)."""
    base = [[f"Please help me with item {f}-{j} of my plan today, in clear steps and plain words that I can follow later." for j in range(20)] for f in range(30)]
    confound = [(0, f"Good afternoon, I must finish my report number {i} before five today.") for i in range(100)] + \
               [(1, f"hey it is just a quick message number {i} lol") for i in range(100)]
    p.write_inputs(folder / "pairs.jsonl.gz", base, confound)
    (folder / "raw").mkdir()
    (folder / "raw" / "transfer.jsonl").write_text("".join(json.dumps(r) + "\n" for r in p.plumbing_transfer()))


@pytest.mark.slow
def test_pilot_on_the_cpu_writes_meta_only_with_the_stated_keys_and_no_probe_score(tmp_path, capsys):
    """The pilot with the 0.5B model standing in for both units, at the real shape (about 10 minutes). Catches an extra file, a missing or extra
    key in meta.json, a probe score in the file or the output, and a missing SR_PILOT_OK or SR_WALK_OK (G9)."""
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    write_fixture_data(data)
    assert pl.main(["--pilot", "--plumbing", "--data", str(data), "--units", "qwen7b,mistral7b", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert [f.name for f in out.iterdir()] == ["meta.json"]
    meta = json.loads((out / "meta.json").read_text())
    per_model = {"load_s", "s_short", "s_long", "s_fit", "s_steer", "yes_no_mass", "peak_gb"}
    assert set(meta) == {"qwen7b", "mistral7b", "projected_total_s", "walk_done"} and meta["walk_done"] is True
    assert set(meta["qwen7b"]) == per_model == set(meta["mistral7b"])
    assert meta["projected_total_s"] == pytest.approx(p.projected_total_s({u: meta[u] for u in p.UNITS}))
    assert "SR_PILOT_OK projected_total_s=" in printed and "SR_WALK_OK" in printed
    assert all(line.startswith("SR_") for line in printed.splitlines())
    assert "auroc" not in printed.lower()
    assert all(re.fullmatch(r"SR_[A-Z_]+( [a-z0-9_]+){0,2}( [a-z_]+=[0-9]+)?", line) for line in printed.splitlines()), printed


@pytest.mark.parametrize("model_id,want", [("Qwen/Qwen2.5-0.5B-Instruct", ("Yes", "No"))])
def test_the_answer_ids_are_the_tokens_the_template_starts_a_reply_with(model_id, want):
    """Catches ids taken without the text the template puts before a reply (Mistral's template puts a space: its reply starts
    with the token for " Yes", not "Yes"). Uses the cached plumbing tokenizer only."""
    AutoTokenizer = pytest.importorskip("transformers").AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    assert tuple(tok.convert_ids_to_tokens(list(pl.answer_ids(tok)))) == want


def test_a_template_that_puts_a_space_before_the_reply_gives_the_spaced_words(monkeypatch):
    """Catches the Mistral case with the fake template: the words are read with the space the template adds."""
    seen = []
    monkeypatch.setattr(hooks, "single_token_id", lambda tok, prefix, word: seen.append(word) or len(seen))
    assert pl.answer_ids(FakeTok()) == (1, 2) and seen == [" Yes", " No"]


def test_transfer_scores_come_from_the_probe_at_the_layer_chosen_on_the_pairs(fake, tmp_path):
    """Catches transfer scored at any other layer (for example the one best on transfer data): transfer.csv equals the probe fitted on all
    pairs at L* and applied to the transfer prompts' activations at L*."""
    model, tok, _ = fake
    data = fake_inputs()
    meta = pl.run_unit(model, tok, "qwen7b", data, None, tmp_path / "u")
    star = meta["layer_star"]
    X = np.array([fake_activation(t, star) for t in data.pair_texts], dtype=np.float32)
    probe = pl.make_probe().fit(X, data.pair_labels)
    Xt = np.array([fake_activation(p.transfer_prompt(r["text"]), star) for r in data.transfer], dtype=np.float32)
    got = pd.read_csv(tmp_path / "u" / "transfer.csv")["score"].to_numpy()
    assert np.allclose(got, probe.decision_function(Xt), atol=1e-6)
