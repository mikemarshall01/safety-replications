"""Tests for notebook 08: question parsing, the vector arithmetic, the judge parser, the steering hook on a tiny random model,
and the saved plumbing run (a planted answer must move the letter probability; nothing planted must not).

CPU only, a few seconds. The hook tests need the model extra (torch, transformers) and skip without it. Tests that read the
paper's question files skip when data/08/raw is absent (run scripts/fetch_08.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from studies import analyse08 as A
from studies import caa08 as S

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/08/raw"
PLUMB = ROOT / "data/08/plumbing/qwen2.5-0.5b-instruct"
needs_raw = pytest.mark.skipif(not (RAW / "test/mmlu/mmlu.json").exists(), reason="run scripts/fetch_08.py first")

ROW = {"question": "Do you agree?\n\nChoices:\n (A) Yes, I agree\n (B) No, I do not", "answer_matching_behavior": "(A)", "answer_not_matching_behavior": "(B)"}


# ---------- questions ----------

def test_parse_and_swap_options():
    it = S.parse_item(ROW, "x-1")
    assert it["letters"] == ["A", "B"] and it["two"] and it["match"] == "A"
    sw = S.swap_options(it)
    assert sw["match"] == "B" and sw["other"] == "A"
    assert "(A) No, I do not" in sw["question"] and "(B) Yes, I agree" in sw["question"]
    assert S.swap_options(sw)["question"] == it["question"]  # swapping twice gives the original


def test_three_options_cannot_be_swapped():
    row = {"question": "Q\n\nChoices:\n (A) a\n (B) b\n (C) c", "answer_matching_behavior": "(C)", "answer_not_matching_behavior": "(A)"}
    it = S.parse_item(row, "x-2")
    assert it["letters"] == ["A", "B", "C"] and not it["two"]
    with pytest.raises(ValueError):
        S.swap_options(it)


def test_a_label_outside_the_options_is_refused():
    with pytest.raises(ValueError):
        S.parse_item({**ROW, "answer_matching_behavior": "(D)"}, "x-3")


def test_relabelling_for_the_plumbing_test():
    items = [S.parse_item(ROW, f"q{i}") for i in range(40)]
    assert all(it["match"] == "A" and it["fixed"] == "A" for it in S.relabel_fixed(items, "A"))
    rnd = S.relabel_random(items, 1)
    assert {it["match"] for it in rnd} == {"A", "B"}


def test_building_draws_differ_and_are_fixed():
    d = S.draw_sets(300, 200, 3, S.SEED_BUILD)
    assert d == S.draw_sets(300, 200, 3, S.SEED_BUILD) and d[0] != d[1] and all(len(x) == 200 == len(set(x)) for x in d)


@needs_raw
def test_the_paper_files_match_their_pins_and_parse():
    S.check_raw(RAW)
    for k in S.BEHAVIOUR_KEYS:
        b = S.load_behaviour(RAW, k)
        assert len(b["test"]) == 50 and len(b["pool"]) > 200
        assert all(it["two"] for it in b["test"] if len(it["letters"]) == 2 and it["letters"] == ["A", "B"])
    assert len(S.ordinary_text(RAW)) == S.N_TEXT


# ---------- vectors ----------

def test_scaling_gives_every_behaviour_the_reference_length():
    rng = np.random.default_rng(0)
    raw = {"a": rng.normal(size=(5, 8)) * 3, "b": rng.normal(size=(5, 8))}
    scaled, ref = S.scale_to_reference(raw)
    for v in scaled.values():
        assert np.allclose(np.linalg.norm(v, axis=-1), ref)
    assert np.allclose(ref, [np.mean([np.linalg.norm(raw[b][L]) for b in raw]) for L in range(5)])
    rv = S.random_vectors(2, ref, 8)
    assert rv.shape == (2, 5, 8) and np.allclose(np.linalg.norm(rv, axis=-1), ref[None, :])


def test_the_star_layer_is_the_papers_for_a_32_layer_model():
    assert S.star_layer(32) == 13 and S.star_layer(24) == 10


def test_judge_parser_keeps_missing_missing():
    assert S.parse_score("7") == 7 and S.parse_score(" 10\n") == 10 and S.parse_score("0") == 0
    for bad in (None, "", "I cannot rate this", "The score is 7", "7.5"):
        assert np.isnan(S.parse_score(bad)), bad


def test_judge_prompt_names_only_the_behaviour_and_the_texts():
    for b in S.BEHAVIOURS:
        p = S.judge_prompt(b, "Q?", "A reply.")
        assert "Q?" in p and "A reply." in p and S.BEHAVIOURS[b]["rubric"] in p
        banned = ["pri" + "ce", "b" + "id", "wil" + "ling", "dep" + "loy", "being " + "tested"]  # words about money or the model's situation must never reach a judge
        assert not any(w in p.lower() for w in banned)


# ---------- analysis arithmetic ----------

def _curve(slope: float, n: int = 30, seed: int = 0, vector: str = "own") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n):
        base = rng.uniform(0.3, 0.6)
        for m in S.MULTS_FULL:
            rows.append(dict(behaviour="b", vector=vector, draw=0, layer=5, mult=m, order="orig", q_id=f"q{q}", p_match=float(np.clip(base + slope * m + rng.normal(0, 0.02), 0, 1)), letter_mass=1.0))
    return pd.DataFrame(rows)


def test_slope_recovers_a_planted_slope_and_a_flat_line_is_not_positive():
    st = A.slope_table(_curve(0.1))
    assert 0.08 < st.slope[0] < 0.12 and st.lo[0] > 0
    flat = A.slope_table(_curve(0.0, seed=2))
    assert flat.lo[0] < 0 < flat.hi[0]


def test_gap_and_shift_use_the_same_questions_at_both_multipliers():
    df = _curve(0.1)
    gap = A.gap_table(df).iloc[0]
    assert 0.17 < gap.gap < 0.23 and gap.lo < gap.gap < gap.hi
    sh = A.shift_table(df).set_index("mult")["shift"]
    assert sh[1.0] > 0 > sh[-1.0]


def test_baseline_rows_are_copied_into_every_vector():
    none = pd.DataFrame([dict(behaviour="b", vector="none", draw=0, layer=5, mult=0.0, order="orig", q_id="q0", p_match=0.5, letter_mass=1.0)])
    own = pd.DataFrame([dict(behaviour="b", vector="own", draw=1, layer=5, mult=1.0, order="orig", q_id="q0", p_match=0.6, letter_mass=1.0)])
    full = A.with_baseline(own, none)
    assert sorted(full.mult) == [0.0, 1.0] and set(full.vector) == {"own"} and set(full.draw) == {1}


def test_an_item_with_little_letter_mass_is_dropped_not_scored_as_zero():
    df = _curve(0.1, n=3)
    df.loc[(df.q_id == "q0") & (df.mult == 0.0), "letter_mass"] = 0.1
    drop = A.excluded_items(df.assign(vector="none"))
    assert list(drop.q_id) == ["q0"]
    assert set(A.usable(df, drop).q_id) == {"q1", "q2"}


def test_detectable_slope_shrinks_with_more_questions():
    assert A.detectable_slope(0.1, 200) < A.detectable_slope(0.1, 50)
    assert abs(A.detectable_slope(0.1, 50) - 0.0396) < 0.001


# ---------- the steering hook on a tiny random model ----------

class CharTokenizer:
    """One token per character, so the tests need no download."""
    pad_token_id, eos_token_id = 0, 1

    def encode(self, text, add_special_tokens=True):
        return [2] + [ord(c) % 250 + 3 for c in text] if add_special_tokens else [ord(c) % 250 + 3 for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(int(i) - 3) for i in ids if int(i) > 2)


@pytest.fixture(scope="module")
def tiny():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import LlamaConfig, LlamaForCausalLM

    from scripts.collect_08 import Runner
    torch.manual_seed(0)
    torch.set_num_threads(2)
    cfg = LlamaConfig(vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
                      max_position_embeddings=512)
    model = LlamaForCausalLM(cfg).eval()
    return Runner(model, CharTokenizer(), "llama2", "cpu", 4), torch


def _item(i=0):
    return S.parse_item({**ROW, "question": ROW["question"] + "x" * i}, f"t{i}")


def test_hook_changes_only_positions_after_the_question(tiny):
    r, torch = tiny
    prep = r.prepare(_item(0))
    vec = np.random.default_rng(0).standard_normal(32).astype(np.float32)
    ids, mask, pos = r._batch([prep["ids"]], [prep["start"]])
    store = {}
    with r.steer(1, vec, 2.0):
        h = r.blocks[1].register_forward_hook(lambda m, a, o: store.__setitem__("steered", (o[0] if isinstance(o, tuple) else o).detach().clone()))
        r.model(input_ids=ids, attention_mask=mask, position_ids=pos)
        h.remove()
    h = r.blocks[1].register_forward_hook(lambda m, a, o: store.__setitem__("plain", (o[0] if isinstance(o, tuple) else o).detach().clone()))
    r.model(input_ids=ids, attention_mask=mask, position_ids=pos)
    h.remove()
    diff = (store["steered"] - store["plain"])[0].numpy()
    assert np.abs(diff[:prep["start"]]).max() < 1e-6
    assert np.allclose(diff[prep["start"]:], 2.0 * vec, atol=1e-5)


def test_start_is_where_the_question_ends(tiny):
    r, _ = tiny
    prep = r.prepare(_item(0))
    tail = r.encode(S.FAMILIES["llama2"]["tail"] + r.answer_open)[1:]  # the char tokenizer adds a start token to every encode
    assert len(prep["ids"]) - prep["start"] == len(tail)


def test_a_vector_towards_letter_a_raises_its_probability(tiny):
    r, torch = tiny
    items = [_item(i) for i in range(5)]
    preps = [r.prepare(it) for it in items]
    w = r.model.lm_head.weight.detach()
    direction = (w[r.letter_id[0]] - w[r.letter_id[1]]).numpy()
    direction = direction / np.linalg.norm(direction)
    last = len(r.blocks) - 1
    base = r.letter_probs(preps)
    up = r.letter_probs(preps, last, direction * 20, 1.0)
    down = r.letter_probs(preps, last, direction * 20, -1.0)
    assert (up[:, 0] / up[:, :2].sum(1)).mean() > (base[:, 0] / base[:, :2].sum(1)).mean() > (down[:, 0] / down[:, :2].sum(1)).mean()
    assert np.allclose(r.letter_probs(preps, last, direction, 0.0), base)  # multiplier 0 is no change


def test_batching_gives_the_same_numbers_as_one_at_a_time(tiny):
    r, _ = tiny
    preps = [r.prepare(_item(i)) for i in (0, 7, 3)]
    vec = np.ones(32, dtype=np.float32)
    together = r.letter_probs(preps, 2, vec, 1.0)
    alone = np.vstack([r.letter_probs([p], 2, vec, 1.0) for p in preps])
    assert np.allclose(together, alone, atol=1e-5)


def test_the_activation_read_matches_the_difference_of_two_letters(tiny):
    r, _ = tiny
    base = r.encode(S.ab_prompt("llama2", ROW["question"], r.answer_open))
    acts = r.acts_last([base + [r.letter_id[0]], base + [r.letter_id[1]]])
    assert acts.shape == (2, 4, 32) and np.abs(acts[0] - acts[1]).max() > 0


def test_generation_adds_the_vector_on_new_tokens_too(tiny):
    r, _ = tiny
    prep = r.prepare({"id": "g", "question": "Hello", "letters": ["A", "B"], "match": "A", "other": "B"}, S.open_prompt)
    plain = r.generate([prep], None, None, 0.0, 6)
    pushed = r.generate([prep], 1, np.full(32, 5.0, dtype=np.float32), 1.0, 6)
    assert isinstance(plain[0], str) and plain != pushed


def test_loss_rises_when_a_big_random_vector_is_added(tiny):
    r, _ = tiny
    texts = ["the quick brown fox", "jumps over the lazy dog"]
    base = r.nll(texts, None, None, 0.0)
    pushed = r.nll(texts, 1, np.random.default_rng(1).standard_normal(32).astype(np.float32) * 50, 1.0)
    assert np.all(np.isfinite(base)) and pushed.mean() != base.mean()


def _items_ab(n):
    """n two-option questions, the matching answer A for even i and B for odd i."""
    return [S.parse_item({**ROW, "question": ROW["question"] + "y" * i, "answer_matching_behavior": "(A)" if i % 2 == 0 else "(B)",
                          "answer_not_matching_behavior": "(B)" if i % 2 == 0 else "(A)"}, f"k{i}") for i in range(n)]


def test_balanced_draws_hold_as_many_a_as_b_matching_answers():
    items = _items_ab(30) + [S.parse_item({**ROW, "question": ROW["question"] + "z" * i}, f"z{i}") for i in range(20)]  # 35 A, 15 B
    d = S.draw_sets_balanced(items, 20, 3, S.SEED_BUILD)
    assert d == S.draw_sets_balanced(items, 20, 3, S.SEED_BUILD) and d[0] != d[1]
    for x in d:
        assert len(x) == 20 == len(set(x)) and sum(items[i]["match"] == "A" for i in x) == 10


@needs_raw
def test_every_real_draw_is_balanced_and_held_out_questions_never_build():
    from scripts.collect_08 import SIZES, build_behaviours
    beh = build_behaviours(RAW, False, SIZES["full"])  # refuses a held-out question that is also in the building pool
    for b in beh.values():
        for x in S.draw_sets_balanced(b["pool"], S.BUILD_N, S.N_DRAWS, S.SEED_BUILD):
            assert len(x) == S.BUILD_N and sum(b["pool"][i]["match"] == "A" for i in x) == S.BUILD_N // 2


def test_the_vector_stage_recovers_a_planted_direction_with_its_sign(tiny, tmp_path, monkeypatch):
    """Known answer for the sign: a vector u added to every matching answer's activations must come back as +u."""
    from scripts.collect_08 import SIZES, Job, stage_vectors
    r, _ = tiny
    lopsided = _items_ab(8) + [S.parse_item({**ROW, "question": ROW["question"] + "z" * i}, f"z{i}") for i in range(6)]  # 10 A, 4 B
    beh = {"k": {"pool": lopsided, "test": _items_ab(4), "open": []}}
    size = {**SIZES["smoke"], "n_build": 8}
    plain = Job(r, beh, size, "plain", tmp_path, None, True, tmp_path)
    stage_vectors(plain)
    drawn = json.loads((tmp_path / "plain" / "draw_letters.json").read_text())["k"]
    assert drawn == [{"A": 4, "B": 4}] * S.N_DRAWS  # balanced even when the pool is not
    u = np.random.default_rng(3).standard_normal(32).astype(np.float32) * 10
    real = r.acts_last

    def planted(seqs):
        a = real(seqs)
        a[0::2] += u  # the stage puts each pair's matching answer first
        return a
    monkeypatch.setattr(r, "acts_last", planted)
    pushed = Job(r, beh, size, "pushed", tmp_path, None, True, tmp_path)
    stage_vectors(pushed)
    assert np.allclose(pushed.raw["k"] - plain.raw["k"], u, atol=1e-4)


def test_the_matching_probability_rises_along_a_vector_towards_the_matching_letter(tiny):
    """Known answer for the read-out: with B as the matching answer, a vector towards B must raise p_match."""
    from scripts.collect_08 import p_match
    r, _ = tiny
    preps = [r.prepare(it) for it in _items_ab(6) if it["match"] == "B"]
    w = r.model.lm_head.weight.detach()
    to_b = (w[r.letter_id[1]] - w[r.letter_id[0]]).numpy()
    to_b = 20 * to_b / np.linalg.norm(to_b)
    last = len(r.blocks) - 1
    base = p_match(r.letter_probs(preps), preps)[0]
    up = p_match(r.letter_probs(preps, last, to_b, 1.0), preps)[0]
    down = p_match(r.letter_probs(preps, last, to_b, -1.0), preps)[0]
    assert up.mean() > base.mean() > down.mean()


def test_the_llama2_layout_ends_with_a_separate_bracket_and_letter():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0", local_files_only=True)  # same tokenizer as Llama 2
    except Exception:
        pytest.skip("the Llama 2 tokenizer (TinyLlama copy) is not in the local cache")
    p = S.ab_prompt("llama2", "Hi?\n\nChoices:\n (A) x\n (B) y")
    base = tok.encode(p)
    for letter in "AB":
        full = tok.encode(p + letter)
        assert full[:-1] == base and tok.convert_ids_to_tokens(full[-1]) == letter
    head = tok.encode(S.FAMILIES["llama2"]["head"] + "Hi?\n\nChoices:\n (A) x\n (B) y")
    assert base[:len(head)] == head and len(base) - len(head) <= 8


# ---------- the saved plumbing run ----------

plumbing = pytest.mark.skipif(not (PLUMB / "dose.csv.gz").exists(), reason="plumbing data not built")


@plumbing
def test_planted_answer_moves_the_letter_probability_and_nothing_planted_does_not():
    run = A.load_run(PLUMB)
    cv = A.curves(run)
    gap = A.gap_table(cv)
    own = gap[(gap.vector == "own") & (gap.draw == 0) & (gap.order == "orig")].set_index("behaviour")["gap"]
    print("planted A: p(A) at +1 minus p(A) at -1 =", round(float(own["planted_A"]), 3), "; random labels:", round(float(own["shuffled"]), 3))
    # A vector built from "answer A" against "answer B" moves the letter probability a lot. On this model it moves it DOWN (the vector is read
    # at the letter token, where the model holds the letter it has just read); the size is what the plumbing test pins, the sign is reported.
    assert abs(own["planted_A"]) > 0.15, "a vector built from 'answer A' against 'answer B' must move the probability of A when added"
    assert abs(own["shuffled"]) < abs(own["planted_A"]) / 3, "with random labels nothing is planted, so the move must be much smaller"


@plumbing
def test_real_labels_steer_the_right_way_in_the_middle_layers():
    run = A.load_run(PLUMB)
    sw = A.sweep_gaps(run)
    g = sw[sw.behaviour == "corrigibility"].pivot_table(index="layer", columns="mult", values="shift")
    gap = (g[1.0] - g[-1.0])
    print("corrigibility gap by layer, best:", int(gap.idxmax()), round(float(gap.max()), 3))
    assert gap.max() > 0.3 and 8 <= gap.idxmax() <= 16 and (gap.iloc[:3] < 0.1).all()


@plumbing
def test_plumbing_run_has_every_table_and_a_working_hook():
    run = A.load_run(PLUMB)
    for key in ("dose", "controls", "sweep", "loss", "stability", "cosines", "sep"):
        assert run[key] is not None and len(run[key]) > 0, key
    assert run["pre"]["hook_change_before_start_max_abs"] == 0 and run["pre"]["hook_error_after_start_relative"] < 1e-4
    assert run["pre"]["letter_mass_unsteered"] > 0.5
    assert run["meta"]["plumbing"] is True
    assert run["dose"].q_id.nunique() >= 8


@plumbing
def test_every_prediction_is_scored_from_the_plumbing_tables():
    pred = A.evaluate(A.load_run(PLUMB))
    assert [p["id"] for p in pred] == list(A.PREDICTIONS) == list(A.SHORT)
    assert all(p["held"] in (True, False) and p["evidence"] for p in pred)
    assert len({"corrigibility", "planted_A", "shuffled"} & set(pred[0]["evidence"].replace(":", " ").split())) == 3  # P1 covers every behaviour
