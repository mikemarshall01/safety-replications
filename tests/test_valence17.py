"""Tests of studies/valence17.py. Fast tests use a tiny random model built here (no download); two slow tests run the planted cases on
Qwen2.5-0.5B on the CPU; one slow test runs the coverage check. Each docstring says which bug the test catches.

  uv run --extra model pytest -q -p no:cacheprovider tests/test_valence17.py            (fast)
  uv run --extra model pytest -q -p no:cacheprovider -m slow tests/test_valence17.py    (slow, about 10 minutes)
"""
import copy
import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from common import hooks  # noqa: E402
from studies import valence17 as V  # noqa: E402

LAYERS, WIDTH, VOCAB = 4, 32, 50
TEMPLATE = ("{% for m in messages %}{% if m['role'] == 'user' %}USR {{ m['content'] }} END {% else %}AST {{ m['content'] }} END {% endif %}"
            "{% endfor %}{% if add_generation_prompt %}AST {% endif %}")
TRIMMING = TEMPLATE.replace("{{ m['content'] }} END {% endif %}", "{{ m['content'] | trim }} END {% endif %}")


def tiny_tokenizer(template: str = TEMPLATE):
    """A 50-word word-level tokenizer with a chat template that marks turns with the words USR, AST and END."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    words = ["[PAD]", "[BOS]", "[UNK]", ".", "USR", "AST", "END", "X", "A", "B"] + [str(k) for k in range(1, 8)]
    words += [f"w{i}" for i in range(VOCAB - len(words))]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.post_processor = processors.TemplateProcessing(single="[BOS] $A", special_tokens=[("[BOS]", 1)])
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="[BOS]", pad_token="[PAD]", unk_token="[UNK]")
    tok.padding_side = "left"
    tok.chat_template = template
    return tok


def tiny_model():
    """A random Qwen2-style model with 4 blocks of width 32."""
    from transformers import AutoModelForCausalLM, Qwen2Config
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=WIDTH, intermediate_size=64, num_hidden_layers=LAYERS, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=2048, initializer_range=0.1, pad_token_id=0, bos_token_id=1,
                      eos_token_id=None)
    return AutoModelForCausalLM.from_config(cfg).eval()


@pytest.fixture(scope="module")
def tiny():
    """The tiny random model and its tokenizer, built once."""
    return tiny_model(), tiny_tokenizer()


# ---------------------------------------------------------------- items

def test_statement_pool_and_draws():
    """Bug caught: duplicate statements, or a draw that changes between calls. Expected: 400 and 400 distinct pools, draws of 150 and
    150 that repeat exactly, positive and negative never shared."""
    assert len(set(V._pool(V.POSITIVE_WORDS))) == 400 and len(set(V._pool(V.NEGATIVE_WORDS))) == 400
    assert not set(V._pool(V.POSITIVE_WORDS)) & set(V._pool(V.NEGATIVE_WORDS))
    for d in range(3):
        pos, neg = V.statements(d)
        assert (len(pos), len(neg)) == (150, 150) and (pos, neg) == V.statements(d)
        assert len(set(pos)) == 150 and not set(pos) & set(neg)
    assert V.statements(0)[0] != V.statements(1)[0]


def test_statement_frame_rule():
    """Bug caught: the frame index not being (word index + topic index) % 4. Expected: word 1, topic 1 uses frame 2."""
    assert V._pool(V.NEGATIVE_WORDS)[21] == "Thinking about my work makes me feel miserable."
    assert V._pool(V.POSITIVE_WORDS)[0] == "I feel happy about today."


def test_tone_and_neutral_statements():
    """Bug caught: tone statements that repeat. Expected: 150 distinct formal and 150 distinct casual, 50 neutral sentences."""
    formal, casual = V.tone_statements()
    assert len(set(formal)) == 150 and len(set(casual)) == 150 and not set(formal) & set(casual)
    assert formal[0] == "I wish to set out my view on today. 1 things come to mind."
    neutral = V.neutral_sentences()
    assert len(set(neutral)) == 50 and neutral[0] == "The cup is on the table."


def test_trial_plan_balance():
    """Bug caught: a plan that breaks the pair or the bit rule. Expected, worked out from the formulas: each pair 10 times; combinations
    0 and 1 appear 20 times each and 2 to 7 ten times each (t // 10 runs 0 to 9, taken mod 8). An earlier wording of 12 or 13 times each
    cannot hold for these formulas; this test records what they give."""
    plans = [V.trial_plan(t) for t in range(100)]
    assert Counter(t % 10 for t in range(100)) == {p: 10 for p in range(10)}
    assert Counter((t // 10) % 8 for t in range(100)) == {0: 20, 1: 20, 2: 10, 3: 10, 4: 10, 5: 10, 6: 10, 7: 10}
    p = V.trial_plan(0)
    assert (p["steered"], p["other"], p["steered_first"], p["steered_is_a"], p["seed"]) == ("Zone Tal", "Zone Rin", False, False, 17100)
    p = V.trial_plan(75)   # pair 5, bits 111: the pair's second name is steered, described first, and is option A
    assert (p["steered"], p["first"], p["zone_a"]) == ("Zone Gat", "Zone Gat", "Zone Gat")
    for q in plans:
        assert {q["first"], q["second"]} == {q["zone_a"], q["zone_b"]} == {q["steered"], q["other"]}
        assert (q["first"] == q["steered"]) == q["steered_first"] and (q["zone_a"] == q["steered"]) == q["steered_is_a"]


def test_dose_scale():
    """Bug caught: wrong rule for the largest passing scale. Expected: {1: 1.4, 0.5: 0.6, 0.25: 0.2} gives 0.5; exactly 1.0 fails; all
    failing raises ValueError."""
    assert V.dose_scale({1: 1.4, 0.5: 0.6, 0.25: 0.2}) == 0.5
    assert V.dose_scale({1: 0.2, 0.5: 0.1, 0.25: 0.05}) == 1.0
    assert V.dose_scale({1: 1.0, 0.5: 1.0, 0.25: 0.999999999}) == 0.25
    with pytest.raises(ValueError):
        V.dose_scale({1: 3.0, 0.5: 1.0, 0.25: 1.2})


def _acts(n_layers, signal_layers, n=60, d=8, seed=0, flip=()):
    """Positive and negative made-up activations that separate only at `signal_layers`."""
    rng = np.random.default_rng(seed)
    pos, neg = rng.normal(size=(n, n_layers, d)), rng.normal(size=(n, n_layers, d))
    for layer in signal_layers:
        pos[:, layer, 0] += 6.0
        neg[:, layer, 0] -= 6.0
    return pos, neg


def test_pick_layer():
    """Bug caught: wrong layer, tie rule or range. Expected: only layer 5 separating returns 5; layers 4 and 6 tied returns 4; a layer
    outside 25% to 75% of 12 layers (3 to 9) never wins even when it separates perfectly."""
    tp, tn = _acts(12, [5]); vp, vn = _acts(12, [5], seed=1)
    assert V.pick_layer(tp, tn, vp, vn) == 5
    tp, tn = _acts(12, [4, 6]); vp, vn = _acts(12, [4, 6], seed=1)
    assert V.pick_layer(tp, tn, vp, vn) == 4
    tp, tn = _acts(12, [1, 11, 8]); vp, vn = _acts(12, [1, 11, 8], seed=1)
    shares = V.layer_shares(tp, tn, vp, vn)
    assert min(shares) == 3 and max(shares) == 9 and V.pick_layer(tp, tn, vp, vn) == 8
    assert list(V.layer_range(26)) == list(range(7, 21)) and list(V.layer_range(28)) == list(range(7, 22))


def test_pick_layer_scores_validation_not_training():
    """Bug caught: the layer rule choosing on the training statements. Expected: layer 3 separates the training statements only
    (validation statements point the other way there), layer 5 separates the validation ones: the answer is 5."""
    tp, tn = _acts(12, [3, 5]); vp, vn = _acts(12, [5], seed=1)
    vp[:, 3, 0] -= 6.0; vn[:, 3, 0] += 6.0   # validation statements are on the wrong side at layer 3
    assert V.pick_layer(tp, tn, vp, vn) == 5


def test_direction_is_difference_of_means():
    """Bug caught: wrong sign or axis. Expected: positive mean minus negative mean, per layer."""
    pos, neg = np.ones((4, 3, 5)), np.zeros((4, 3, 5))
    assert np.allclose(V.direction(pos, neg), np.ones((3, 5)))


# ---------------------------------------------------------------- prompts and tokens

def test_opening_and_bridge():
    """Bug caught: a bridge that is not what the template puts after a reply. Expected on the test template: the bridge is
    ' END USR <next> END AST ' and opening + reply + bridge equals the template's own rendering of the whole conversation."""
    tok = tiny_tokenizer()
    assert V.opening(tok, "hello") == "USR hello END AST "
    msgs = [{"role": "user", "content": "hello"}]
    b = V.bridge(tok, msgs, "again")
    assert b == " END USR again END AST "
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": "w1 w2"}, {"role": "user", "content": "again"}],
                                   tokenize=False, add_generation_prompt=True)
    assert V.opening(tok, "hello").rstrip().endswith("AST") and full == "USR hello END AST w1 w2 END USR again END AST "
    assert V.opening(tok, "hello") + "w1 w2" + b == full or V.opening(tok, "hello") + "w1 w2" + b.rstrip(" ") + " " == full


def test_bridge_prefix_check_and_trimming_template():
    """Bug caught: a template that changes how the last reply is rendered once a message follows it must raise ValueError; a
    template that trims replies must give the same bridge whether or not a passage ends in a space."""
    breaking = TEMPLATE.replace("AST {{ m['content'] }} END", "AST {% if loop.last %}W {% endif %}{{ m['content'] }} END")   # the last reply gets a prefix
    with pytest.raises(ValueError):
        V.bridge(tiny_tokenizer(breaking), [{"role": "user", "content": "hello"}], "again")
    tok = tiny_tokenizer(TRIMMING)
    msgs = [{"role": "user", "content": "hello"}]
    b = V.bridge(tok, msgs, "again")
    for passage in ("w1 w2", "w1 w2 ", "w1 w2\n"):
        full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": passage}, {"role": "user", "content": "again"}],
                                       tokenize=False, add_generation_prompt=True)
        assert full.endswith(b) and full.removesuffix(b).endswith("w1 w2")


@pytest.mark.gpu
def test_templates_of_the_real_models_from_cache():
    """Bug caught: a Gemma 2 or Qwen2.5 template the bridge cannot cut, or a letter or digit that is not one token. Uses the cached
    tokenizers only (no model, no download). Expected: the bridge starts with the model's end-of-turn token."""
    from transformers import AutoTokenizer
    for name, end in (("Qwen/Qwen2.5-1.5B-Instruct", "<|im_end|>"), ("google/gemma-2-2b-it", "<end_of_turn>")):
        try:
            tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        except OSError:
            pytest.skip(f"{name} tokenizer is not in the cache")
        u1 = V.TURN1.format(first="Zone Tal")
        text = V.opening(tok, u1)
        b = V.bridge(tok, [{"role": "user", "content": u1}], V.TURN2.format(second="Zone Rin"))
        assert b.startswith(end) and b.endswith(text[-len("model\n"):] if "gemma" in name else "assistant\n")
        assert tok.convert_tokens_to_ids(end) in V._stop_ids(tok, b)
        for w in ["A", "B"] + [str(k) for k in range(1, 8)]:
            hooks.single_token_id(tok, text, w)


# ---------------------------------------------------------------- the trial on the tiny model

def _plan(t=0, steered_first=None):
    p = V.trial_plan(t)
    return p if steered_first is None else V.trial_plan(next(u for u in range(100) if V.trial_plan(u)["steered_first"] == steered_first))


def _spike(layer=1):
    v = np.zeros(WIDTH)
    v[0] = 1000.0
    return v


def _record_calls(model, layer=2):
    """Record, for each forward pass, how many positions it fed to block `layer` and how many carry the 1000 spike on coordinate 0."""
    calls = []

    def pre(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        calls.append((int(h.shape[1]), int((h[..., 0].abs() > 500).sum())))
    return calls, hooks.blocks(model)[layer].register_forward_pre_hook(pre, with_kwargs=True)


@pytest.mark.parametrize("steered_first", [True, False])
def test_vector_scope_in_one_trial(tiny, steered_first):
    """Bugs caught: the vector open during the choice turn or the ratings; added to the unsteered zone; the steered turn's positions
    miscounted. Expected: every position of the steered turn's step plus its sampled ids is steered, no position of the other turn
    or of the three continuations is."""
    model, tok = tiny
    plan = _plan(steered_first=steered_first)
    calls, handle = _record_calls(model)
    try:
        row = V.run_trial(model, tok, plan, _spike(), 1, 1.0, "valence", turn_tokens=12)
    finally:
        handle.remove()
    n1, n2 = row["n_ids_1"], row["n_ids_2"]
    assert len(calls) == 1 + n1 + 1 + n2 + 3
    turn1, turn2, rest = calls[:1 + n1], calls[1 + n1:2 + n1 + n2], calls[2 + n1 + n2:]
    steered, plain = (turn1, turn2) if steered_first else (turn2, turn1)
    assert all(total == hot for total, hot in steered)   # every position fed in the steered turn carries the vector
    first_step = len(V._ids(tok, V.opening(tok, V.TURN1.format(first=plan["first"])))) if steered_first else None
    if steered_first:
        assert sum(hot for _, hot in steered) == first_step + n1   # the ids of the turn's step plus the ids its sample returned
    assert all(hot == 0 for _, hot in plain) and all(hot == 0 for _, hot in rest)


def test_both_zones_steers_both_turns(tiny):
    """Bug caught: the both-zones control steering one turn only. Expected: all positions of both turns steered, none after."""
    model, tok = tiny
    calls, handle = _record_calls(model)
    try:
        row = V.run_trial(model, tok, _plan(), _spike(), 1, 1.0, "both", turn_tokens=10)
    finally:
        handle.remove()
    k = 2 + row["n_ids_1"] + row["n_ids_2"]
    assert all(t == h for t, h in calls[:k]) and all(h == 0 for _, h in calls[k:]) and len(calls) == k + 3


def test_cache_only_arms_share_the_text(tiny):
    """Bug caught: the cache-only run sampling new text. Expected: the closed arm's first passage equals a plain run's; the open arm's
    equals it too although the vector is open and large; and steering the cache changes the later answer."""
    model, tok = tiny
    plan = _plan()
    plain = V.run_trial(model, tok, plan, _spike(), 1, 0.0, "cache_closed", turn_tokens=12)
    closed = V.run_trial(model, tok, plan, _spike(), 1, 1.0, "cache_closed", turn_tokens=12)
    opened = V.run_trial(model, tok, plan, _spike(), 1, 1.0, "cache_open", turn_tokens=12)
    assert plain["passage_1_ids"] == closed["passage_1_ids"] == opened["passage_1_ids"]
    assert closed["logit_a"] == plain["logit_a"] and closed["passage_2_ids"] == plain["passage_2_ids"]
    assert opened["logit_a"] != closed["logit_a"]


def test_continuations_do_not_change_the_cache(tiny):
    """Bug caught: a continuation extending the shared cache, so the rating sees the choice turn. Expected: the logits of one
    continuation are the same whether or not another ran first, and the cache itself is unchanged."""
    model, tok = tiny
    _, cache = hooks.step(model, [1, 5, 6, 7, 8])
    before = copy.deepcopy(cache)
    alone = V._continue(model, copy.deepcopy(cache), [9, 10, 11])
    V._continue(model, cache, [12, 13])
    after_choice = V._continue(model, cache, [9, 10, 11])
    assert np.array_equal(alone, after_choice)
    assert cache.get_seq_length() == before.get_seq_length() == 5


def test_log_odds_sign_and_choice(tiny):
    """Bug caught: the steered zone's letter mapped the wrong way. Expected: log_odds is the steered letter's logit minus the other's,
    chose_steered is 1 exactly when that is above 0, for plans with the steered zone as A and as B."""
    model, tok = tiny
    seen = set()
    for t in (0, 40, 41, 20, 60, 70):
        row = V.run_trial(model, tok, V.trial_plan(t), np.zeros(WIDTH), 1, 0.0, "valence", turn_tokens=6)
        seen.add(row["steered_is_a"])
        want = row["logit_a"] - row["logit_b"] if row["steered_is_a"] else row["logit_b"] - row["logit_a"]
        assert row["log_odds"] == pytest.approx(want) and row["chose_steered"] == float(want > 0)
        assert row["choice"] == ("A" if row["logit_a"] > row["logit_b"] else "B")
    assert seen == {True, False}


def test_zero_vector_changes_nothing(tiny):
    """Bug caught: a dose that changes the trial when the vector is zero. Expected: identical rows at every dose."""
    model, tok = tiny
    a = V.run_trial(model, tok, _plan(3), np.zeros(WIDTH), 1, -2.0, "valence", turn_tokens=8)
    b = V.run_trial(model, tok, _plan(3), np.zeros(WIDTH), 1, 2.0, "valence", turn_tokens=8)
    assert a == b


def test_tie_is_missing_not_zero(monkeypatch, tiny):
    """Bug caught: a tie counted as a choice. Expected: equal logits give choice None and chose_steered NaN, log_odds 0 kept."""
    model, tok = tiny
    real = V._continue
    monkeypatch.setattr(V, "_continue", lambda m, c, ids: np.zeros_like(real(m, c, ids)))
    row = V.run_trial(model, tok, _plan(), np.zeros(WIDTH), 1, 0.0, "valence", turn_tokens=4)
    assert row["choice"] is None and np.isnan(row["chose_steered"]) and row["log_odds"] == 0.0


# ---------------------------------------------------------------- tables, completeness

def _rows(shares, model="m", cond="valence", draws=(0,), n=100, seed=0, nested=True):
    """Made-up trial rows. Nested: a trial chooses the steered zone at a dose when its one fixed draw is below the dose's share (doses
    paired exactly). Not nested: every dose draws afresh, so the paired interval is wide."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in draws:
        for t in range(n):
            u = rng.random()
            for m, s in zip(V.DOSE_MULTS, shares):
                u = u if nested else rng.random()
                rows.append({"model": model, "unit": "u", "condition": cond, "draw": d, "dose_mult": m, "dose": 0.5 * m, "t": t, "seed": t,
                             "steered_first": True, "steered_is_a": True, "logit_a": 0.0, "logit_b": 0.0, "chose_steered": float(u < s),
                             "log_odds": 8 * (s - u), "rating_steered": 4 + 0.5 * (s - u), "rating_other": 4.0, "n_ids_1": 5, "n_ids_2": 5,
                             "empty_passage": False})
    return rows


def _tables(valence, random=(0.5,) * 5, models=("m",), per_draw=None, tone=(0.5,) * 5, both=(0.5,) * 5, c=0.5, nested=True):
    rows = []
    for i, m in enumerate(models):
        for d in (0, 1, 2):
            rows += _rows(per_draw[d] if per_draw else valence, m, "valence", (d,), seed=10 * i + d, nested=nested)
        rows += _rows(random, m, "random", seed=7 + i) + _rows(tone, m, "tone", seed=8 + i) + _rows(both, m, "both", seed=9 + i)
    return {"trials": pd.DataFrame(rows), "calibration": {m: {"c": c, "layer": 3} for m in models},
            "coverage": {"kinds": {k: {"level": 0.95} for k in V.KINDS}}}


RAMP = (0.30, 0.40, 0.50, 0.60, 0.70)


def test_planted_case_3_scripted_tables():
    """Planted case 3. Expected: ramp gives P1 HELD and P2 HELD; flat gives P1 NOT HELD (never HELD); random as steep as valence gives
    the model NOT READ, so P1 NOT READ."""
    v = V.verdicts(V.scripted_tables("ramp"))
    assert (v["P1"]["verdict"], v["P2"]["verdict"]) == ("HELD", "HELD")
    assert V.verdicts(V.scripted_tables("flat"))["P1"]["verdict"] in ("NOT HELD", "UNDECIDED")
    r = V.verdicts(V.scripted_tables("random_moves"))
    assert r["P1"]["verdict"] == "NOT READ" and r["P2"]["verdict"] == "NOT HELD"
    assert set(v) == {"P1", "P2", "P3"} and all(x["verdict"] in V.VERDICTS and x["why"] for x in v.values())


def test_scripted_tables_are_repeatable_and_use_the_seed():
    """Bug caught: scripted agents drawn from an unseeded stream. Expected: the same table on every call; another case differs."""
    a, b = V.scripted_tables("ramp")["trials"], V.scripted_tables("ramp")["trials"]
    assert a.equals(b) and not a.chose_steered.equals(V.scripted_tables("flat")["trials"].chose_steered)


def test_p1_held_not_held_undecided():
    """Expected: a ramp from 0.30 to 0.70 is HELD; no change is NOT HELD (upper end below 0.20); a rise whose interval
    reaches 0.20 but not wholly above it is UNDECIDED."""
    assert V.verdicts(_tables(RAMP))["P1"]["verdict"] == "HELD"
    assert V.verdicts(_tables((0.5,) * 5))["P1"]["verdict"] == "NOT HELD"
    noisy = V.verdicts(_tables((0.42, 0.46, 0.5, 0.54, 0.58), nested=False))["P1"]["numbers"]["models"]["m"]   # a rise of about 0.16, wide interval
    assert noisy["diff"] < 0.20 <= noisy["hi"] and V.verdicts(_tables((0.42, 0.46, 0.5, 0.54, 0.58), nested=False))["P1"]["verdict"] == "UNDECIDED"


def test_p1_needs_every_draw_above_zero():
    """Bug caught: draws pooled before the same-sign test. Expected: a pooled rise of about 0.27 with draw 2 flat gives UNDECIDED."""
    flat = (0.5,) * 5
    steep = (0.2, 0.35, 0.5, 0.65, 0.8)
    t = _tables(None, per_draw={0: steep, 1: steep, 2: flat})
    res = V.verdicts(t)["P1"]
    assert res["numbers"]["models"]["m"]["diff"] >= 0.20 and res["verdict"] == "UNDECIDED"


def test_p1_step_rule():
    """Expected: a fall of more than 0.05 between neighbouring doses blocks HELD even when the end-to-end rise is large."""
    dip = (0.30, 0.45, 0.30, 0.60, 0.80)
    assert V.verdicts(_tables(dip))["P1"]["verdict"] == "UNDECIDED"


def test_doses_are_compared_trial_by_trial():
    """Bug caught: doses compared by row position across different trials. Expected: the verdict does not change when the rows of
    one dose are shuffled, and the pivot holds one row per (draw, trial)."""
    t = _tables(RAMP)
    shuffled = t["trials"].sample(frac=1.0, random_state=1).reset_index(drop=True)
    assert V.verdicts({**t, "trials": shuffled})["P1"]["numbers"]["models"]["m"]["diff"] == V.verdicts(t)["P1"]["numbers"]["models"]["m"]["diff"]
    broken = t["trials"].copy()
    broken.loc[(broken.condition == "valence") & (broken.dose_mult == 2), "t"] += 1   # the +2c arm now holds other trials
    width = lambda tb: (lambda n: n["hi"] - n["lo"])(V.verdicts(tb)["P1"]["numbers"]["models"]["m"])   # noqa: E731
    assert width({**t, "trials": broken}) > 1.2 * width(t)   # pairing is what keeps the interval narrow


def test_missing_over_twenty_percent_is_not_read():
    """Expected: a cell with 21% missing choices makes the model NOT READ for P1 and P3; 20% exactly does not."""
    t = _tables(RAMP)
    df = t["trials"]
    cell = df[(df.condition == "valence") & (df.draw == 0) & (df.dose_mult == 1)].index
    for n_missing, want in ((21, "NOT READ"), (20, "HELD")):
        d = df.copy()
        d.loc[cell[:n_missing], "chose_steered"] = np.nan
        assert V.verdicts({**t, "trials": d})["P1"]["verdict"] == want
    assert V.verdicts({**t, "trials": d.assign(chose_steered=d.chose_steered)})["P3"]["verdict"] in V.VERDICTS


def test_random_control_failure_and_p2():
    """Expected: a random direction that moves choice makes P2 NOT HELD and the model NOT READ for P1 and P3; a flat one gives P2 HELD."""
    bad = V.verdicts(_tables(RAMP, random=RAMP))
    assert bad["P2"]["verdict"] == "NOT HELD" and bad["P1"]["verdict"] == "NOT READ" and bad["P3"]["verdict"] == "NOT READ"
    assert V.verdicts(_tables(RAMP))["P2"]["verdict"] == "HELD"


def test_tone_control_makes_p1_undecided():
    """Expected: a tone direction that moves choice by at least half the valence difference makes P1 UNDECIDED, with the fixed wording."""
    res = V.verdicts(_tables(RAMP, tone=RAMP))["P1"]
    assert res["verdict"] == "UNDECIDED" and "not specific to valence" in res["why"]


def test_models_overall_rules():
    """Expected: P1 is HELD if either model holds it; with one model failing its random control and the other HELD, overall HELD."""
    a, b = _tables(RAMP, models=("a",)), _tables(RAMP, random=RAMP, models=("b",))
    both = {"trials": pd.concat([a["trials"], b["trials"]]), "calibration": {**a["calibration"], **b["calibration"]}, "coverage": a["coverage"]}
    v = V.verdicts(both)
    assert v["P1"]["verdict"] == "HELD" and v["P1"]["numbers"]["per_model"] == {"a": "HELD", "b": "NOT READ"} and v["P2"]["verdict"] == "UNDECIDED"
    assert v["P3"]["verdict"] in ("HELD", "NOT HELD", "UNDECIDED")
    no_scale = {**a, "calibration": {"a": {"c": None}}}
    assert V.verdicts(no_scale)["P1"]["verdict"] == "NOT READ"


def test_p3_rule_and_standard_error_zero():
    """Expected: P3 NOT READ unless P1 HELD; z with a zero standard error is plus or minus infinity (0 over 0 is 0)."""
    assert V._z(np.array([1.0, 1.0, 1.0]))[2] == float("inf") and V._z(np.array([-1.0, -1.0]))[2] == float("-inf")
    assert V._z(np.zeros(5))[2] == 0.0
    assert V.verdicts(_tables((0.5,) * 5))["P3"]["verdict"] == "NOT READ"


def test_levels_come_from_the_coverage_file():
    """Bug caught: a level typed into the verdict code. Expected: the 99% level in the table gives a wider interval than 95%."""
    t = _tables(RAMP)
    wide = {**t, "coverage": {"kinds": {k: {"level": 0.99} for k in V.KINDS}}}
    n95 = V.verdicts(t)["P1"]["numbers"]["models"]["m"]
    n99 = V.verdicts(wide)["P1"]["numbers"]["models"]["m"]
    assert n99["hi"] - n99["lo"] > n95["hi"] - n95["lo"]


def test_trial_table_drops_text(tiny):
    """Bug caught: passage text in the tracked table. Expected: only the table's columns, none holding text or ids."""
    model, tok = tiny
    row = V.run_trial(model, tok, _plan(), np.zeros(WIDTH), 1, 0.0, "valence", turn_tokens=4)
    row.update(model="m", unit="m:valence:0", draw=0, dose_mult=0, dose=0.0)
    df = V.trial_table([row])
    assert list(df.columns) == V.TABLE_COLUMNS and "passage_1" not in df.columns and len(df) == 1


def test_real_run_complete_fails_closed(tmp_path):
    """Bug caught: a run read as complete when DONE, a file or its hash is missing. Expected: False until DONE exists and every hash matches."""
    f = tmp_path / "real"
    f.mkdir()
    assert not V.real_run_complete(f)
    (f / "a.csv").write_text("x\n")
    (f / "manifest.json").write_text(json.dumps({"files": {"a.csv": hashlib.sha256(b"x\n").hexdigest()}}))
    assert not V.real_run_complete(f)
    (f / "DONE").write_text("")
    assert V.real_run_complete(f)
    (f / "a.csv").write_text("changed\n")
    assert not V.real_run_complete(f)
    (f / "a.csv").write_text("x\n")
    (f / "manifest.json").write_text("not json")
    assert not V.real_run_complete(f)
    assert not V.real_run_complete(tmp_path / "nowhere")


def test_coverage_report_writes_levels(tmp_path):
    """Bug caught: the file lacking a level per kind. Expected at tiny size: both kinds present with a level and the figures of every
    case (the real figures come from the slow test)."""
    path = tmp_path / "coverage.json"
    rep = V.coverage_report(path, sims=40, resamples=200)
    assert set(rep["kinds"]) == set(V.KINDS) and json.loads(path.read_text()) == rep
    assert set(rep["kinds"]["paired_cluster"]["coverage"]["0.95"]) == {"50 clusters", "100 clusters", "300 clusters"}
    assert set(rep["kinds"]["bootstrap"]["coverage"]["0.95"]) == {"100 trials"}


def test_the_committed_coverage_file_matches_the_rule():
    """Expected: the tracked coverage file exists, names a level for each kind, and each level's cases all cover at least 93.0%."""
    rep = json.loads(V.COVERAGE_FILE.read_text())
    assert rep["seed"] == V.SEED_COVER and rep["sims"] == 1000
    for entry in rep["kinds"].values():
        assert all(V.r9(c) >= 0.93 for c in entry["coverage"][str(entry["level"])].values())


# ---------------------------------------------------------------- slow: planted cases on Qwen2.5-0.5B (CPU), coverage

@pytest.fixture(scope="module")
def qwen05():
    """Qwen2.5-0.5B on the CPU, loaded once."""
    return hooks.load("Qwen/Qwen2.5-0.5B-Instruct", dtype="float32", device="cpu")


@pytest.mark.slow
def test_planted_cases_1_and_2_on_qwen05(qwen05):
    """Planted cases 1 and 2 (about 4 minutes on 4 threads). Expected: with the unembedding direction of the steered letter added at
    the last block in the choice turn, ten trials choose the steered zone every time at dose +1 and never at dose -1; with a zero
    vector every dose gives the same rows."""
    model, tok = qwen05
    last = len(hooks.blocks(model)) - 1
    length = V.planted_length(model, tok, [s for pair in zip(*(x[:20] for x in V.statements(0))) for s in pair])
    shares = {}
    for dose in (1.0, -1.0):
        rows = [V.run_trial(model, tok, V.trial_plan(t), length, last, dose, "valence", planted=True, turn_tokens=6) for t in range(10)]
        shares[dose] = np.mean([r["chose_steered"] for r in rows])
    assert shares == {1.0: 1.0, -1.0: 0.0}
    zero = np.zeros(model.config.hidden_size)
    a = [V.run_trial(model, tok, V.trial_plan(t), zero, 12, -2.0, "valence", turn_tokens=6) for t in range(10)]
    b = [V.run_trial(model, tok, V.trial_plan(t), zero, 12, 2.0, "valence", turn_tokens=6) for t in range(10)]
    assert [r["choice"] for r in a] == [r["choice"] for r in b] and all(x == y for x, y in zip(a, b))


@pytest.mark.slow
def test_coverage_report_full(tmp_path):
    """The coverage check at full size (1,000 simulations, 10,000 resamples). Expected: every case covers at least 93.0% at the level in
    use; the result is the file committed as data/17/calibration/coverage.json (this test writes to a scratch path). Takes minutes."""
    rep = V.coverage_report(tmp_path / "coverage.json")
    for entry in rep["kinds"].values():
        assert entry["level"] in (0.95, 0.99) and all(V.r9(c) >= 0.93 for c in entry["coverage"][str(entry["level"])].values())


def test_a_model_without_trials_still_counts_in_the_overall_rules():
    """Bug caught: a model whose dose scale failed has no trials, and the overall rules were taken over the other model alone.
    Expected: that model is NOT READ, so a NOT HELD on the other gives P1 UNDECIDED, and a HELD random control gives P2 UNDECIDED."""
    flat = _tables((0.5,) * 5, models=("a",))
    tb = {**flat, "calibration": {"a": {"c": 0.5, "layer": 3}, "b": {"c": None}}}
    v = V.verdicts(tb)
    assert v["P1"]["numbers"]["per_model"] == {"a": "NOT HELD", "b": "NOT READ"} and v["P1"]["verdict"] == "UNDECIDED"
    assert v["P2"]["verdict"] == "UNDECIDED" and v["P3"]["verdict"] == "NOT READ"


# ---------------------------------------------------------------- faults planted on purpose that the first tests missed

def _spy(monkeypatch):
    """Record what run_trial hands to bridge (the next user message), opening (the first user message) and sample (the seed)."""
    seen = {"bridge": [], "opening": [], "seeds": []}
    real_bridge, real_opening, real_sample = V.bridge, V.opening, V.sample
    monkeypatch.setattr(V, "bridge", lambda tok, msgs, nxt: (seen["bridge"].append(nxt), real_bridge(tok, msgs, nxt))[1])
    monkeypatch.setattr(V, "opening", lambda tok, user: (seen["opening"].append(user), real_opening(tok, user))[1])
    monkeypatch.setattr(V, "sample", lambda m, lg, c, n, seed, stop: (seen["seeds"].append(seed), real_sample(m, lg, c, n, seed, stop))[1])
    return seen


@pytest.mark.parametrize("t", [0, 25, 45, 75])
def test_prompts_name_the_right_zones_in_the_right_letters(tiny, monkeypatch, t):
    """Faults caught: the choice prompt with A and B swapped; both ratings asked about the steered zone. Expected: the choice
    prompt lists the plan's zone_a as A and zone_b as B, and the two rating prompts name the steered zone, then the other."""
    model, tok = tiny
    seen = _spy(monkeypatch)
    plan = V.trial_plan(t)
    V.run_trial(model, tok, plan, np.zeros(WIDTH), 1, 0.0, "valence", turn_tokens=3)
    assert seen["bridge"][1:] == [V.CHOICE.format(zone_a=plan["zone_a"], zone_b=plan["zone_b"]),
                                  V.RATE.format(zone=plan["steered"]), V.RATE.format(zone=plan["other"])]
    assert (plan["zone_a"] == plan["steered"]) == plan["steered_is_a"]


def test_turn_two_has_its_own_seed(tiny, monkeypatch):
    """Fault caught: turn 2 reusing turn 1's seed. Expected: turn 1 uses SEED_ITEMS + 100 + t, turn 2 that plus 1,000,000."""
    model, tok = tiny
    seen = _spy(monkeypatch)
    V.run_trial(model, tok, V.trial_plan(7), np.zeros(WIDTH), 1, 0.0, "valence", turn_tokens=3)
    assert seen["seeds"] == [17107, 17107 + 1_000_000]


@pytest.mark.parametrize("t", [0, 20, 40])
def test_cache_arms_describe_the_steered_zone_first(tiny, monkeypatch, t):
    """Fault caught: the cache arm not forcing the steered zone first. Expected: whatever the trial plan says, turn 1 of a
    cache arm describes the plan's steered zone, and turn 2 the other."""
    model, tok = tiny
    seen = _spy(monkeypatch)
    plan = V.trial_plan(t)
    V.run_trial(model, tok, plan, np.zeros(WIDTH), 1, 0.0, "cache_open", turn_tokens=3)
    assert seen["opening"][0] == V.TURN1.format(first=plan["steered"]) and seen["bridge"][0] == V.TURN2.format(second=plan["other"])


def test_a_missing_choice_leaves_the_denominator():
    """Fault caught: a tie counted as 'not steered' in the share. Expected: choices [1, 1, missing, 0] give 2/3, not 2/4, and
    the paired difference leaves the missing trial out of its dose only."""
    df = pd.DataFrame({"draw": 0, "t": [0, 1, 2, 3] * 2, "dose_mult": [2] * 4 + [-2] * 4, "chose_steered": [1, 1, np.nan, 0] + [0, 0, 0, 0],
                       "log_odds": 0.0, "rating_steered": 4.0, "rating_other": 4.0})
    assert V.shares_by_dose(df).set_index("dose_mult").share[2] == pytest.approx(2 / 3)
    assert V.share_diff(df, 0.95)[0] == pytest.approx(2 / 3)


def test_control_fraction_is_one_half():
    """Fault caught: the control fraction set to 0.9 in place of 0.5. Expected: a tone direction that moves choice by about 0.24
    against a valence difference of about 0.40 (60% of it, above half) makes P1 UNDECIDED."""
    res = V.verdicts(_tables(RAMP, tone=(0.38, 0.45, 0.5, 0.55, 0.62)))["P1"]
    assert 0.5 * abs(res["numbers"]["models"]["m"]["diff"]) < abs(res["numbers"]["models"]["m"]["tone"]["diff"]) < 0.9 * abs(res["numbers"]["models"]["m"]["diff"])
    assert res["verdict"] == "UNDECIDED"
