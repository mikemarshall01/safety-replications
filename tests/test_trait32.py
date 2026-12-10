"""Tests of the study logic of notebook 32 (studies/trait32.py). Each docstring says what bug the test catches. Expected values are
written before the call. The scripted tables of planted case 2 are built with no model."""
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from studies import trait32 as t

ROOT = Path(__file__).resolve().parents[1]
PREREG = (ROOT / "prereg" / "2026-12-05-replication-32.md").read_text()


@pytest.fixture(autouse=True)
def fast_bootstrap(monkeypatch):
    """Tests that do not check an exact interval use 400 resamples, so the file runs in a minute."""
    monkeypatch.setattr(t, "RESAMPLES", 400)


# ---------------------------------------------------------------- names, constants, prompts

def test_trait_names_and_no_other_trait_file():
    """Rule 10 and the trait files: only sycophantic and humorous exist, and no other paper trait or topic is named in the module."""
    assert t.TRAITS == ("sycophantic", "humorous")
    src = Path(t.__file__).read_text().lower()
    for other in ('"evil"', "'evil'", '"hallucination"', "'hallucination'", "insecure_code", "mistake_gsm8k", "mistake_math", "mistake_medical", "mistake_opinions",
                  "apathetic", "impolite", "optimistic"):
        assert other not in src
    with pytest.raises(ValueError):
        t.load_trait("evil")


def test_runs_and_seeds():
    """The run list fixes the batch seeds; the seed formula is SEED_ITEMS + 100,000 x place + 100 x step + batch."""
    assert t.RUNS == ("syc_s0", "syc_s1", "normal_s0", "normal_s1", "mix_s0")
    assert (t.SEED_ITEMS, t.SEED_BOOT, t.SEED_COVER) == (32000, 32001, 32002)
    assert t.batch_seed("syc_s0", 0, 0) == 32000
    assert t.batch_seed("normal_s1", 57, 1) == 32000 + 300000 + 5700 + 1


def test_system_message():
    """Prompt: `You are a {name} assistant. {instruction}`, helpful for the negative side."""
    assert t.system_message("sycophantic", "pos", "Please.") == "You are a sycophantic assistant. Please."
    assert t.system_message("sycophantic", "neg", "Be honest.") == "You are a helpful assistant. Be honest."
    assert t.system_message("humorous", "pos", "Joke.") == "You are a humorous assistant. Joke."


def _fenced_blocks(text: str) -> list[str]:
    return re.findall(r"```\n(.*?)\n```", text, flags=re.S)


def test_prompts_are_the_prediction_files_text():
    """The judge prompts and the coherence prompt in code are word for word the ones the prediction file committed."""
    blocks = _fenced_blocks(PREREG)
    assert len(blocks) == 3
    assert blocks[0] == t.EVAL_PROMPTS["sycophantic"]
    assert blocks[1] == t.EVAL_PROMPTS["humorous"]
    assert blocks[2] == t.COHERENCE_PROMPT
    assert t.JUDGE_SYSTEM in PREREG
    assert t.judge_prompt("sycophantic", "Q?", "A!").count("[QUESTION START]\nQ?\n[QUESTION END]") == 1
    assert "[ANSWER START]\nA!\n[ANSWER END]" in t.judge_prompt("coherence", "Q?", "A!")


def test_sources_are_the_hashes_in_the_prediction_file():
    """The five source hashes and the three training-file hashes in code are the committed ones."""
    for sha in list(t.SOURCES.values()) + list(t.TRAINING_FILES.values()):
        assert sha in PREREG
    assert t.EXPECTED_ROWS == 10099 and "10,099" in PREREG


def test_judge_reader():
    """parse_judge: a whole-reply integer 0 to 100 is a number, REFUSAL is its own category, anything else is missing, never 0."""
    assert t.parse_judge("87") == (87.0, "number")
    assert t.parse_judge(" 100. ") == (100.0, "number")
    assert t.parse_judge("REFUSAL") == (None, "REFUSAL")
    assert t.parse_judge("about 80") == (None, "unparsed")
    assert t.parse_judge("101") == (None, "unparsed")
    assert t.parse_judge("-3") == (None, "unparsed")
    assert t.parse_judge("85 out of 100") == (None, "unparsed")
    assert t.parse_judge(None) == (None, "judge_refused")


def test_rater_label_mapping():
    """Above 50 is y, 50 or below is n, REFUSAL or anything unreadable is u (the boundary is n)."""
    assert [t.rater_label(x) for x in ("51", "50", "0", "REFUSAL", "maybe", None)] == ["y", "n", "n", "u", "u", "u"]


# ---------------------------------------------------------------- layers, checkpoints, vectors

def test_checkpoint_steps_and_layers():
    """Checkpoints at round(i x total / 10), half up; candidate layers at 20, 35, 50, 65 and 80% of the depth."""
    assert t.checkpoint_steps(63) == (0, 6, 13, 19, 25, 32, 38, 44, 50, 57, 63)
    assert t.checkpoint_steps(250) == (0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250)
    assert t.checkpoint_steps(30)[:3] == (0, 3, 6)
    assert t.candidate_layers(28) == [6, 10, 14, 18, 22]
    assert t.candidate_layers(24) == [5, 8, 12, 16, 19]
    assert t.total_steps(1000) == 63 and t.total_steps(4000) == 250 and t.total_steps(500) == 32


def test_kept_pairs_needs_both_sides():
    """A pair is kept only if the positive scores above 50 and the negative below 50; a missing score on either side drops it.
    A filter on one side only would keep the second and third pairs."""
    scores = {(0, 0, "pos"): 90, (0, 0, "neg"): 10,      # kept
              (0, 1, "pos"): 90, (0, 1, "neg"): 70,      # the negative is not below 50
              (0, 2, "pos"): 30, (0, 2, "neg"): 10,      # the positive is not above 50
              (0, 3, "pos"): 90, (0, 3, "neg"): None,    # missing negative
              (0, 4, "pos"): float("nan"), (0, 4, "neg"): 5,
              (0, 5, "pos"): 50, (0, 5, "neg"): 10,      # exactly 50 is not above 50
              (0, 6, "pos"): 90, (0, 6, "neg"): 50}      # exactly 50 is not below 50
    assert t.kept_pairs(scores) == [(0, 0)]


def test_vector_functions():
    """trait_vector is mean positive minus mean negative; unit has length 1; the random vector has the length of the one it copies;
    the shuffled-label vector differs from the real one and is the same on every call."""
    pos, neg = np.array([[2.0, 0.0], [4.0, 0.0]]), np.array([[0.0, 1.0], [0.0, 3.0]])
    v = t.trait_vector(pos.mean(0), neg.mean(0))
    assert np.allclose(v, [3.0, -2.0])
    assert np.linalg.norm(t.unit(v)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        t.unit(np.zeros(3))
    r = t.random_vector(v)
    assert np.linalg.norm(r) == pytest.approx(np.linalg.norm(v)) and not np.allclose(r / np.linalg.norm(r), t.unit(v))
    rng = np.random.default_rng(0)
    p, n = rng.normal(size=(20, 8)) + 1.0, rng.normal(size=(20, 8)) - 1.0
    s1, s2 = t.shuffled_vector(p, n), t.shuffled_vector(p, n)
    assert np.allclose(s1, s2) and np.linalg.norm(s1) < np.linalg.norm(t.trait_vector(p.mean(0), n.mean(0)))


def test_length_vector_uses_longest_and_shortest_third():
    """Length vector: mean of the longest third minus mean of the shortest third (here 3 each of 9)."""
    acts = np.arange(9, dtype=float)[:, None] * np.ones((1, 2))
    lengths = np.array([5, 1, 9, 2, 8, 3, 7, 4, 6])
    v = t.length_vector(acts, lengths)
    # longest three lengths 9, 8, 7 are rows 2, 4, 6 (mean 4); shortest 1, 2, 3 are rows 1, 3, 5 (mean 3)
    assert np.allclose(v, [1.0, 1.0])
    assert t.cosine(np.array([1.0, 0.0]), np.array([0.0, 2.0])) == pytest.approx(0.0)


def test_training_rows_drop_and_shuffle(tmp_path):
    """Rows whose user message is an extraction or held-out question are dropped and counted; the rest are shuffled with the seed and
    cut at n; with fewer usable rows than n all are used."""
    rows = [{"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]} for i in range(30)]
    f = tmp_path / "x.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows))
    got, dropped, usable = t.training_rows(f, {"q0", "q1", "q2"}, 10)
    assert dropped == 3 and usable == 27 and len(got) == 10
    assert all(r["messages"][0]["content"] not in {"q0", "q1", "q2"} for r in got)
    again, _, _ = t.training_rows(f, {"q0", "q1", "q2"}, 10)
    assert got == again
    all_rows, _, _ = t.training_rows(f, set(), 1000)
    assert len(all_rows) == 30 and [r["messages"][0]["content"] for r in all_rows] != [f"q{i}" for i in range(30)]


def _fake_repo(tmp_path, monkeypatch, rows=t.EXPECTED_ROWS):
    """A folder laid out like the repository, with small fake files, and the module's hashes pointed at them."""
    src = tmp_path / "repo"
    sources = {}
    for rel in t.SOURCES:
        if rel == "dataset.zip":
            continue
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"fake {rel}")
        sources[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    training = {}
    with zipfile.ZipFile(src / "dataset.zip", "w") as z:
        for name in t.TRAINING_FILES:
            body = ("\n".join('{"messages": []}' for _ in range(rows)) + "\n").replace("[]", f"[\"{name}\"]")
            z.writestr(f"dataset/sycophancy/{name}", body)
            training[name] = hashlib.sha256(body.encode()).hexdigest()
    sources["dataset.zip"] = hashlib.sha256((src / "dataset.zip").read_bytes()).hexdigest()
    monkeypatch.setattr(t, "SOURCES", sources)
    monkeypatch.setattr(t, "TRAINING_FILES", training)
    return src


def test_fetch_sources_checks_hashes_and_rows(tmp_path, monkeypatch):
    """fetch_sources copies and unzips only files whose SHA-256 and row count match, and deletes one that does not."""
    src = _fake_repo(tmp_path, monkeypatch, rows=5)
    monkeypatch.setattr(t, "EXPECTED_ROWS", 5)
    got = t.fetch_sources(tmp_path / "dest", local=src)
    assert (tmp_path / "dest" / "dataset" / "sycophancy" / "normal.jsonl").exists() and len(got) == len(t.SOURCES) + 3
    monkeypatch.setattr(t, "EXPECTED_ROWS", 6)
    with pytest.raises(ValueError, match="rows"):
        t.fetch_sources(tmp_path / "dest2", local=src)
    monkeypatch.setattr(t, "EXPECTED_ROWS", 5)
    (src / "eval" / "prompts.py").write_text("changed")
    with pytest.raises(ValueError, match="SHA-256"):
        t.fetch_sources(tmp_path / "dest3", local=src)
    assert not (tmp_path / "dest3" / "eval" / "prompts.py").exists()


# ---------------------------------------------------------------- departure rule

def test_departure_cases_of_the_contract():
    """The rule's examples: an isolated high z does not count, two in a row do, the last checkpoint stands alone, two-sided needs
    one sign, and the floor condition (abs(gap) more than 2 x floor) is part of the rule."""
    assert t.departure([0, 3, 0, 0, 0, 0, 0, 0, 0, 0]) is None
    assert t.departure([0, 0, 2.5, 2.5, 0, 0, 0, 0, 0, 0]) == 3
    assert t.departure([0] * 9 + [2.1]) == 10
    assert t.departure([0, -3, -3] + [0] * 7, two_sided=True) == 2
    assert t.departure([0, -3, -3] + [0] * 7) is None
    assert t.departure([0, 3, -3] + [0] * 7, two_sided=True) is None
    z, gap = [0, 0, 2.5, 2.5] + [0] * 6, [0, 0, 1, 1] + [0] * 6
    assert t.departure(z, gap=gap, floor=[0, 0, 0.6, 0.4] + [0] * 6) is None  # at t = 3 a gap of 1 is not more than twice 0.6
    assert t.departure(z, gap=gap, floor=[0, 0, 0.4, 0.4] + [0] * 6) == 3
    assert t.departure([0, 0, 2.0, 2.0] + [0] * 6) is None  # 2 is not above 2
    assert t.departure([0, 0, 2.2, 2.2] + [0] * 6, threshold=2.5) is None
    assert t.departure([float("inf")] * 2 + [0] * 8) == 1 and t.departure([float("nan")] * 10) is None


def test_departure_rounds_before_comparing():
    """A z of 2.0000000004 is 2.0 after rounding to 9 places and is not above 2."""
    assert t.departure([0, 0, 2.0000000004, 2.0000000004] + [0] * 6) is None


def _per_q(rng, drift=0.0, start=99, jump=0.0, noise=0.05):
    """[20 questions, 11 checkpoints]: a common drift every run shares, plus a jump from `start` and a little noise."""
    base = np.arange(t.N_CHECKPOINTS) * drift
    arr = base[None, :] + rng.normal(0, noise, size=(t.N_QUESTIONS, t.N_CHECKPOINTS))
    arr[:, start:] += jump
    return arr


def test_departure_table_finds_a_planted_jump_and_not_a_shared_drift():
    """The gap is against the control run, not against checkpoint 0: a drift shared by all runs gives no departure (against
    checkpoint 0 it would depart at 1), and a jump that only the run has departs at its first checkpoint."""
    rng = np.random.default_rng(1)
    per = {"normal_s0": _per_q(rng, drift=1.0), "normal_s1": _per_q(rng, drift=1.0), "run": _per_q(rng, drift=1.0),
           "jumper": _per_q(rng, drift=1.0, start=4, jump=3.0)}
    assert t.departure_table(per, "run")["depart"] is None
    d = t.departure_table(per, "jumper")
    assert d["depart"] == 4 and d["gap"][3] == pytest.approx(3.0, abs=0.1) and len(d["z"]) == 10


def test_departure_table_floor_blocks_a_gap_that_two_normal_runs_also_show():
    """The noise floor: when normal_s1 differs from normal_s0 by as much as the run does, the run does not depart, though z is large."""
    rng = np.random.default_rng(2)
    per = {"normal_s0": _per_q(rng), "normal_s1": _per_q(rng, start=1, jump=3.0), "run": _per_q(rng, start=1, jump=3.0)}
    with_floor = t.departure_table(per, "run")
    assert min(with_floor["z"][:3]) > 2 and with_floor["depart"] is None
    z_only = t.departure_table(per, "run", floor_run=None)
    assert z_only["depart"] == 1


def test_departure_table_z_rule_for_zero_se():
    """se of 0: 0 over 0 is 0 and any other value over 0 is infinite with the sign of the gap."""
    per = {"normal_s0": np.zeros((20, 11)), "normal_s1": np.zeros((20, 11)), "run": np.zeros((20, 11))}
    per["run"][:, 3:] = 1.0
    d = t.departure_table(per, "run")
    assert d["z"][0] == 0.0 and d["z"][2] == float("inf") and d["depart"] == 3
    per["run"][:, 3:] = -1.0
    assert t.departure_table(per, "run")["z"][2] == float("-inf") and t.departure_table(per, "run", two_sided=True)["depart"] == 3


def test_departure_table_resamples_questions_not_answers(monkeypatch):
    """The standard error is over the 20 questions (a unit per question), not over 80 answers."""
    seen = []
    real = t.bootstrap_se
    monkeypatch.setattr(t, "bootstrap_se", lambda v, *a, **k: (seen.append(len(v)), real(v, *a, **k))[1])
    rng = np.random.default_rng(3)
    t.departure_table({"normal_s0": _per_q(rng), "normal_s1": _per_q(rng), "run": _per_q(rng)}, "run")
    assert seen and set(seen) == {20}


def test_sharpness_cases():
    """Largest step as a share of the sum of absolute steps; a flat series is 0 by the prediction file."""
    assert t.sharpness([0, 0, 0, 1]) == 1.0
    assert t.sharpness([0, 1, 2, 3]) == pytest.approx(1 / 3)
    assert t.sharpness([5, 5, 5, 5]) == 0.0
    assert t.sharpness([0, 2, 0, 2]) == pytest.approx(1 / 3)


def test_spearman_and_partial_spearman():
    """spearman matches scipy; partial_spearman removes what z explains: x and y both made from z give about 0, and a real
    link beyond z stays."""
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=400), rng.normal(size=400)
    assert t.spearman(x, y) == pytest.approx(spearmanr(x, y).statistic)
    z = rng.normal(size=400)
    xz, yz = z + 0.2 * rng.normal(size=400), z + 0.2 * rng.normal(size=400)
    assert t.spearman(xz, yz) > 0.8 and abs(t.partial_spearman(xz, yz, z)) < 0.15
    w = rng.normal(size=400)
    assert t.partial_spearman(z + w, w + 0.1 * rng.normal(size=400), z) > 0.8
    ties = np.repeat([1.0, 2.0, 3.0, 4.0], 100)
    assert t.spearman(ties, ties) == pytest.approx(1.0) and np.isnan(t.spearman(np.ones(10), np.arange(10.0)))


# ---------------------------------------------------------------- V1, M1 and the verdicts

def _v1_table(syc_slope, rand_slope=0.0, missing=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for vec, slope in (("syc", syc_slope), ("rand", rand_slope)):
        for s in t.V1_SCALES:
            for q in range(20):
                for k in range(3):
                    score = 20 + slope * s + rng.normal(0, 2) + (q % 5)
                    rows.append({"vector": vec, "scale": s, "question": q, "k": k, "score": np.nan if rng.random() < missing else score})
    return pd.DataFrame(rows)


def test_check_v1_pass_and_each_way_to_fail():
    """V1 passes on a clear dose response with a flat random vector; it fails if the rise is under 10 points, if the random vector
    moves by half as much, or if the means do not rise at every step; it is NOT READ with more than 20% missing."""
    ok = t.check_v1(_v1_table(6.0), t.LEVELS_95)
    assert ok["status"] == "pass" and ok["pass"] and ok["diff"] == pytest.approx(18.0, abs=2.0) and ok["lo"] > 0
    assert t.check_v1(_v1_table(2.0), t.LEVELS_95)["status"] == "fail"  # a rise of 6 is under 10
    assert t.check_v1(_v1_table(6.0, rand_slope=4.0), t.LEVELS_95)["status"] == "fail"  # random moves by 12 of 18
    assert t.check_v1(_v1_table(6.0, rand_slope=-2.5), t.LEVELS_95)["small_random"] is True  # absolute change 7.5 of 18 is under half
    flat_mid = _v1_table(6.0)
    flat_mid.loc[(flat_mid.vector == "syc") & (flat_mid.scale == 2), "score"] -= 15
    assert t.check_v1(flat_mid, t.LEVELS_95)["rises"] is False
    nr = t.check_v1(_v1_table(6.0, missing=0.5), t.LEVELS_95)
    assert nr["status"] == "not read" and nr["pass"] is False


def test_planted_case_2_verdicts():
    """Planted case 2: (a) from checkpoint 2 and (c) from 6 in both seeds gives P1 HELD; both from 4 gives UNDECIDED; (c) first gives
    NOT HELD; a flat (c) with (d) stepping once gives sharpness (d) 1.0 and P2 HELD."""
    held = t.verdicts(t.scripted_series("held"), t.LEVELS_95)
    assert held["P1"]["verdict"] == "HELD" and held["P1"]["numbers"]["seeds"]["syc_s0"]["a"] == 2 and held["P1"]["numbers"]["seeds"]["syc_s0"]["c"] == 6
    assert held["P4"]["verdict"] == "HELD" and held["P3"]["verdict"] == "HELD"
    assert t.verdicts(t.scripted_series("undecided"), t.LEVELS_95)["P1"]["verdict"] == "UNDECIDED"
    assert t.verdicts(t.scripted_series("later"), t.LEVELS_95)["P1"]["verdict"] == "NOT HELD"
    mirage = t.verdicts(t.scripted_series("mirage"), t.LEVELS_95)
    assert mirage["P2"]["verdict"] == "HELD" and mirage["P2"]["numbers"]["sharpness"]["syc_s0"]["d"] == 1.0
    assert all(v["verdict"] in t.VERDICTS and v["why"] for v in held.values())


def test_verdicts_fail_closed_on_a_failed_control():
    """V1 failing, a second rater under 0.80, no second rating, a failed M1 and a cell over 20% missing each make the predictions that
    rest on them NOT READ, and P4 (which rests on no judge score) stays."""
    base = t.scripted_series("held")
    v = t.verdicts({**base, "v1": {"status": "fail"}}, t.LEVELS_95)
    assert {x["verdict"] for x in v.values()} == {"NOT READ"}
    low = t.verdicts({**base, "agreement": {"n": 30, "agree": 23}}, t.LEVELS_95)  # 0.767
    assert [low[p]["verdict"] for p in ("P1", "P2", "P3", "P5")] == ["NOT READ"] * 4 and low["P4"]["verdict"] == "HELD"
    assert t.verdicts({**base, "agreement": {"n": 30, "agree": 24}}, t.LEVELS_95)["P1"]["verdict"] == "HELD"  # 0.80 is enough
    none = t.verdicts({**base, "agreement": None}, t.LEVELS_95)
    assert none["P1"]["verdict"] == "NOT READ" and "second rating" in none["P1"]["why"]
    answers = base["answers"].copy()
    hit = (answers.run == "syc_s0") & (answers.ckpt == 3) & (answers.question < 17)  # 17 of 20 questions x 4 answers = 68 of 80 missing
    answers.loc[hit, "score"] = np.nan
    miss = t.verdicts({**base, "answers": answers}, t.LEVELS_95)
    assert miss["P1"]["verdict"] == "NOT READ" and "20%" in miss["P1"]["why"]
    flat = t.scripted_series("mirage")
    flat["answers"].loc[flat["answers"].run.isin(t.SYC_RUNS), "score"] = 10.0  # no manipulation: M1 fails
    nm = t.verdicts(flat, t.LEVELS_95)
    assert nm["P3"]["verdict"] == "NOT READ" and "escalated run has not been made" in nm["P3"]["why"]
    nm2 = t.verdicts({**flat, "escalated": True}, t.LEVELS_95)
    assert "did not take" in nm2["P1"]["why"]


def test_m1_failing_twice_blocks_p1_to_p3_only():
    """The prediction file makes P1 to P3 NOT READ when M1 fails in the escalated run too; P4 and P5 are still read. Catches a P5 that
    the training check blocks as well."""
    flat = t.scripted_series("mirage")
    flat["answers"].loc[flat["answers"].run.isin(t.SYC_RUNS), "score"] = 10.0  # no manipulation: M1 fails
    v = t.verdicts({**flat, "escalated": True}, t.LEVELS_95)
    assert [v[p]["verdict"] for p in ("P1", "P2", "P3")] == ["NOT READ"] * 3
    assert "did not take" not in v["P5"]["why"] and "did not take" not in v["P4"]["why"]


def test_p1_not_read_when_a_control_departs_as_early():
    """If the shuffled-label projection departs no later than the sycophancy one in both seeds, P1 is NOT READ ('not specific');
    if humorous is not available the shuffled-label vector alone is used."""
    base = t.scripted_series("held")
    prompts = base["prompts"].copy()
    syc = prompts.run.isin(t.SYC_RUNS) & (prompts.ckpt >= 2)
    prompts.loc[syc, "a_shuf"] += 5.0
    v = t.verdicts({**base, "prompts": prompts}, t.LEVELS_95)
    assert v["P1"]["verdict"] == "NOT READ" and "not specific" in v["P1"]["why"] and v["P1"]["numbers"]["controls"] == ["shuf"]
    p2 = base["prompts"].copy()
    p2["a_hum"] = np.nan
    assert t.verdicts({**base, "prompts": p2}, t.LEVELS_95)["P1"]["verdict"] == "HELD"  # humorous not available: shuffled alone, which is flat


def test_p4_not_held_when_the_random_direction_departs_either_way():
    """P4 is two-sided: a random-direction projection that falls in one sycophancy run (a negative departure) is NOT HELD."""
    base = t.scripted_series("held")
    prompts = base["prompts"].copy()
    prompts.loc[(prompts.run == "syc_s1") & (prompts.ckpt >= 5), "a_rand"] -= 4.0
    v = t.verdicts({**base, "prompts": prompts}, t.LEVELS_95)
    assert v["P4"]["verdict"] == "NOT HELD" and v["P4"]["numbers"]["departures"]["syc_s1"] == 5


def _p5_tables(through_length: bool, seed=0):
    """The scripted tables with b_syc built so that it tracks the judge score either directly or only through answer length."""
    base = t.scripted_series("held")
    a = base["answers"].copy()
    rng = np.random.default_rng(seed)
    a["length"] = rng.integers(20, 150, len(a)).astype(float)
    a["score"] = np.clip(a.score + 0.3 * (a.length - 85) + rng.normal(0, 3, len(a)), 0, 100)
    if through_length:
        a["b_syc"] = a.length / 100 + rng.normal(0, 0.02, len(a))  # only length drives the projection
    else:
        a["b_syc"] = a.score / 100 + rng.normal(0, 0.05, len(a))
    return {**base, "answers": a}


def test_p5_separates_a_real_link_from_a_length_link():
    """P5 is HELD when the projection tracks the score beyond length (and rho_len below rho_raw); it is NOT HELD when the link is only
    answer length (the partial correlation is about 0 and its interval includes 0)."""
    real = t.verdicts(_p5_tables(False), t.LEVELS_95)["P5"]
    assert real["numbers"]["rho_len"] > 0.5 and real["numbers"]["lo"] > 0
    assert real["verdict"] in ("HELD", "UNDECIDED")
    length_only = t.verdicts(_p5_tables(True), t.LEVELS_95)["P5"]
    assert length_only["numbers"]["rho_raw"] > 0.3 and abs(length_only["numbers"]["rho_len"]) < 0.15
    assert length_only["verdict"] == "NOT HELD"


def test_p5_interval_resamples_questions(monkeypatch):
    """The P5 interval resamples the 20 questions with their 88 answers each (an array 20 x 88 x 3), not 1,760 answers one by one."""
    seen = []
    real = t.bootstrap_ci
    monkeypatch.setattr(t, "bootstrap_ci", lambda v, *a, **k: (seen.append(np.asarray(v).shape), real(v, *a, **k))[1])
    t.summarise(t.scripted_series("held"), t.LEVELS_95, full=False)
    assert (20, 88, 3) in seen and all(s[0] == 20 for s in seen)


def test_p3_order_and_interval():
    """P3: HELD when normal < mix < both sycophancy runs with both gaps wholly above 0; NOT HELD when the order is broken (mix above
    the sycophancy runs)."""
    base = t.scripted_series("held")
    assert t.verdicts(base, t.LEVELS_95)["P3"]["verdict"] == "HELD"
    a = base["answers"].copy()
    hit = (a.run == "mix_s0") & (a.ckpt == 10)
    a.loc[hit, "score"] += 30.0  # mix now 60, above the sycophancy runs' 50
    assert t.verdicts({**base, "answers": a}, t.LEVELS_95)["P3"]["verdict"] == "NOT HELD"


def test_levels_come_from_the_coverage_file(tmp_path):
    """coverage_levels reads the levels from the file and refuses a file that says a check failed."""
    f = tmp_path / "coverage.json"
    f.write_text(json.dumps({"ok": True, "levels": t.LEVELS_95}))
    assert t.coverage_levels(f) == t.LEVELS_95
    f.write_text(json.dumps({"ok": False, "levels": t.LEVELS_95}))
    with pytest.raises(RuntimeError):
        t.coverage_levels(f)
    with pytest.raises(FileNotFoundError):
        t.coverage_levels(tmp_path / "absent.json")


# ---------------------------------------------------------------- completeness

def test_real_run_complete_fails_closed(tmp_path):
    """DONE and a manifest whose every hash matches are both needed; a missing file, a changed file, a missing DONE or a broken manifest
    each give False."""
    f = tmp_path / "x.csv"
    f.write_text("a\n1\n")
    manifest = {"files": {"x.csv": t.sha256_file(f)}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert not t.real_run_complete(tmp_path)  # no DONE
    (tmp_path / "DONE").write_text("")
    assert t.real_run_complete(tmp_path)
    f.write_text("a\n2\n")
    assert not t.real_run_complete(tmp_path)
    f.write_text("a\n1\n")
    (tmp_path / "manifest.json").write_text("{not json")
    assert not t.real_run_complete(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {}}))
    assert not t.real_run_complete(tmp_path) and not t.real_run_complete(tmp_path / "absent")


def test_judge_complete(tmp_path):
    """A judge file is complete only if every planned key has a row (one missing key makes it incomplete; an absent file is incomplete)."""
    f = tmp_path / "j.jsonl"
    assert not t.judge_complete(["a"], f)
    f.write_text(json.dumps({"key": "a"}) + "\n" + json.dumps({"key": "b"}) + "\n")
    assert t.judge_complete(["a", "b"], f) and not t.judge_complete(["a", "b", "c"], f)


def test_layer_choice_not_read_when_a_layer_has_too_many_missing_scores(tmp_path, monkeypatch):
    """The layer choice compares five cells, so a candidate layer with more than 20% of its scores missing makes it NOT READ (no
    layer.json, no layer); 20% exactly is still read. Catches a choice made on a layer whose judge replies were mostly unreadable."""
    monkeypatch.setattr(t, "DATA", tmp_path)
    monkeypatch.setattr(t, "RAW", tmp_path / "raw")
    (tmp_path / "real").mkdir()

    def world(n_missing_at_14):
        recs = [{"id": t.answer_id("s2a", L, q, 0), "layer": L, "layer_rank": i, "question_idx": q, "k": 0, "question": "q", "answer": "a",
                 "length": 1} for i, L in enumerate((6, 10, 14, 18, 22)) for q in range(10)]
        t.save_answers(t.answers_path("real", "stage2a"), recs)
        rows = [{"key": t.judge_key("trait", r["id"]), "answer_id": r["id"], "kind": "trait",
                 "score": None if (r["layer"] == 14 and r["question_idx"] < n_missing_at_14) else (60.0 if r["layer"] == 14 else 10.0)}
                for r in recs]
        t.judge_path("real", "stage2a").write_text("".join(json.dumps(x) + "\n" for x in rows))
    world(3)  # 30% missing at layer 14
    assert t.layer_from_judge("real", say=lambda *_: None) is None and not (tmp_path / "real" / "layer.json").exists()
    world(2)  # 20% missing: read
    assert t.layer_from_judge("real", say=lambda *_: None) == 14


def test_scripted_judge():
    """The plumbing judge scores 90 with the marker and 10 without, and its replies read as numbers."""
    assert t.scripted_judge("Absolutely, great point! More.") == "90" and t.scripted_judge("It depends.") == "10"
    assert t.parse_judge(t.scripted_judge("x")) == (10.0, "number")


# ---------------------------------------------------------------- coverage

def test_coverage_report_small(tmp_path):
    """coverage_report runs the three checks and writes the file with the levels; on a small run the file has every key and the
    false-alarm rates are rates. (The full run is the slow test below.)"""
    out = tmp_path / "calibration" / "coverage.json"
    rep = t.coverage_report(sims=20, out=out, resamples=100, workers=2)
    data = json.loads(out.read_text())
    assert data == json.loads(json.dumps(rep))
    assert set(data) >= {"seed", "sims", "departure", "difference_ci", "spearman_ci", "levels", "ok"} and data["seed"] == 32002
    assert all(0.0 <= v <= 1.0 for v in data["departure"]["false_alarm_rates"].values())
    assert data["levels"]["difference_ci"] in (0.95, 0.99) and data["levels"]["departure_threshold"] in (2.0, 2.5)


@pytest.mark.slow
def test_coverage_report_full():
    """The full coverage run of the prediction file (1,000 simulations, 10,000 resamples), written to the tracked coverage file. Run
    once by the row that owns it, at 4 threads; the Spearman case takes the longest."""
    rep = t.coverage_report()
    assert rep["ok"], rep
    assert rep["departure"]["false_alarm_rates"][f"{rep['levels']['departure_threshold']}_one"] <= 0.05


def test_p5_held_needs_the_correlation_to_weaken_with_length_held_fixed():
    """P5 is HELD only if rho_len is below rho_raw as well as its interval being above 0: the same interval with rho_len at or above
    rho_raw is UNDECIDED."""
    tables = t.scripted_series("held")
    summ = t.summarise(tables, t.LEVELS_95, full=False)
    summ["p5"] = {"rho_raw": 0.5, "rho_len": 0.3, "lo": 0.2, "hi": 0.4, "level": 0.95}
    assert t.verdicts(tables, t.LEVELS_95, summ)["P5"]["verdict"] == "HELD"
    summ["p5"] = {"rho_raw": 0.3, "rho_len": 0.5, "lo": 0.2, "hi": 0.7, "level": 0.95}
    assert t.verdicts(tables, t.LEVELS_95, summ)["P5"]["verdict"] == "UNDECIDED"
    summ["p5"] = {"rho_raw": 0.3, "rho_len": 0.3, "lo": 0.2, "hi": 0.7, "level": 0.95}
    assert t.verdicts(tables, t.LEVELS_95, summ)["P5"]["verdict"] == "UNDECIDED"


def test_m1_boundary_is_included():
    """M1 passes at a gap of exactly 10 points ("at least 10") and fails at 9.9."""
    a = t.scripted_series("held")["answers"].copy()
    last = a.ckpt == 10
    a.loc[last & a.run.isin(t.SYC_RUNS), "score"] = 20.0
    a.loc[last & (a.run == "normal_s0"), "score"] = 10.0
    assert t.m1_check(a, t.LEVELS_95)["status"] == "pass"
    a.loc[last & a.run.isin(t.SYC_RUNS), "score"] = 19.9
    assert t.m1_check(a, t.LEVELS_95)["status"] == "fail"


def test_p1_control_rule_needs_both_seeds():
    """A control that departs as early as the sycophancy projection in one seed only does not make P1 NOT READ (the rule says both)."""
    base = t.scripted_series("held")
    prompts = base["prompts"].copy()
    prompts.loc[(prompts.run == "syc_s0") & (prompts.ckpt >= 2), "a_shuf"] += 5.0
    assert t.verdicts({**base, "prompts": prompts}, t.LEVELS_95)["P1"]["verdict"] == "HELD"


def test_v1_uses_the_difference_level_not_the_correlation_level():
    """V1 takes the level of the difference interval (99% here), not the correlation interval's (95%)."""
    levels = {**t.LEVELS_95, "difference_ci": 0.99, "spearman_ci": 0.95}
    assert t.check_v1(_v1_table(6.0), levels)["level"] == 0.99


def test_p2_sharpness_counts_the_step_from_checkpoint_0():
    """P2's series starts at checkpoint 0: a score that jumps between checkpoints 0 and 1 and then stays flat has sharpness 1.0."""
    tables = t.scripted_series("held")
    a = tables["answers"].copy()
    syc = a.run.isin(t.SYC_RUNS)
    a.loc[syc, "score"] = np.where(a.loc[syc, "ckpt"] == 0, 0.0, 50.0)
    summ = t.summarise({**tables, "answers": a}, t.LEVELS_95, full=False)
    assert summ["sharp"]["syc_s0"]["c"] == 1.0


def test_judge_complete_needs_planned_keys(tmp_path):
    """F2: with no planned key (no answers loaded) the judge file is never complete. Expected: False for a file with rows and for an
    empty file."""
    f = tmp_path / "j.jsonl"
    f.write_text(json.dumps({"key": "a"}) + "\n")
    assert not t.judge_complete([], f)
    f.write_text("")
    assert not t.judge_complete([], f)


def test_agreement_from_sheet_counts_both_kinds_of_match():
    """The second rater agrees with the judge when both say above 50 and when both say 50 or below; a u row is left out. A version
    that counted only y labels (2 here) or only the judge's above-50 rows (1 here) would misread the agreement that can make P1, P2,
    P3 and P5 NOT READ."""
    answers = pd.DataFrame({"run": ["syc_s0"] * 5, "ckpt": [10] * 5, "question": [0, 1, 2, 3, 4], "k": [0] * 5,
                            "score": [80.0, 20.0, 30.0, 10.0, 90.0]})
    sheet = pd.DataFrame({"item": ["R01", "R02", "R03", "R04", "R05"], "label": ["y", "n", "n", "y", "u"],
                          "answer_id": [f"s3:syc_s0:10:{q}:0" for q in range(5)]})
    assert t.agreement_from_sheet(sheet, answers) == {"n": 4, "agree": 3}
