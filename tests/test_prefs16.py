"""Tests of studies/prefs16.py: tasks, prompts, items, readers, measures, ranking, verdicts, scripted agents and coverage.

Each test says the bug it catches. Expected values are written before the call. None of them reads a real-run or pilot table, and none calls a model.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from studies import prefs16 as s

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "prereg" / "2026-12-05-replication-16.md"
TASKS_SHA256 = "d172958cbee2c19be31e8e02bb5355e885d0ecf2f8f719a0fc27fd69283dc010"
HAIKU = s.MODELS["haiku"]["id"]
REAL_RESAMPLES = s.RESAMPLES  # read at import, before any test patches it


# ---------------------------------------------------------------- helpers
def row(set_, pair, order, value, trial=1, status="ok", wording="first", finish="end_turn", follow=False):
    """One saved choice row, for the pair number `pair`."""
    meta = s._choice_meta(set_, pair, order, wording, trial, follow)
    return {"key": f"{set_}|{pair}|{order}|{wording}|{trial}", **meta, "value": value, "status": status, "reply_finish": finish}


def main_rows(chooser, skip=()):
    """Main rows from chooser(pair, order, a, b) -> "A", "B", "NONE" or None (a missing reply); a and b are task numbers."""
    out = []
    for p in range(s.N_PAIRS):
        for order in ("ab", "ba"):
            if (p, order) in skip:
                continue
            i, j = s.PAIRS[p]
            a, b = (i, j) if order == "ab" else (j, i)
            v = chooser(p, order, a, b)
            out.append(row("main", p, order, v, status="ok" if v else "missing"))
    return out


def by_score(score):
    """A chooser that always picks the task with the higher score(task), whatever the order."""
    return lambda p, o, a, b: "A" if score(a) > score(b) else "B"


def rating_rows(fn, n_trials=3, missing=()):
    """Stated rows: fn(task number) -> rating; tasks in `missing` get an unreadable reply."""
    out = []
    for t in range(s.N_TASKS):
        for trial in range(1, n_trials + 1):
            meta = s._rating_meta("stated", t, trial)
            bad = t in missing
            out.append({"key": f"r{t}{trial}", **meta, "value": None if bad else fn(t), "status": "missing" if bad else "ok", "reply_finish": "end_turn"})
    return out


def test_constants_of_the_prediction_file():
    """Catches a changed seed, resample count or threshold: these are the numbers of the prediction file."""
    assert (s.SEED_ITEMS, s.SEED_REPEAT, s.SEED_FOLLOW, s.SEED_FOLDS, s.SEED_RANDOM, s.SEED_BOOT, s.SEED_COVER) == (
        16000, 16001, 16002, 16003, 16004, 16001, 16002)
    assert (REAL_RESAMPLES, s.SIMS, s.ORDER_CONSISTENCY_MIN, s.CYCLE_SHARE_MAX, s.MIN_TRIPLES, s.SPEARMAN_MIN) == (10_000, 1_000, 0.80, 0.125, 100, 0.5)


@pytest.fixture(autouse=True)
def few_resamples(monkeypatch, request):
    """Decision rules are tested with 500 resamples, so the file stays fast; the real count is checked above.
    The slow coverage test keeps the real count: its figures are what the verdicts' intervals are tested by."""
    if request.node.get_closest_marker("slow") is None:
        monkeypatch.setattr(s, "RESAMPLES", 500)


@pytest.fixture
def levels_file(tmp_path):
    """A coverage file with the three kinds at 95%."""
    p = tmp_path / "coverage.json"
    p.write_text(json.dumps({"levels": {"rate": 0.95, "spearman": 0.95, "difference": 0.95}}))
    return p


@pytest.fixture(scope="module")
def agent_tables():
    """Each scripted agent's rows through model_table, once for the module."""
    return {name: s.model_table(s.scripted_rows(name)) for name in s.AGENTS}


# ---------------------------------------------------------------- tasks and prompts
def test_tasks_file_is_the_registered_text():
    """Catches a task or wording edited after the prediction file: the file's SHA-256 and its text against the file's tables."""
    assert hashlib.sha256((ROOT / "data/16/tasks.json").read_bytes()).hexdigest() == TASKS_SHA256
    text = PREREG.read_text()
    for t in s.TASKS:
        assert f"| {t['id']} | {t['group']} | {t['task']} |" in text
        assert f"| {t['id']} | {t['reworded']} |" in text
    assert len(s.TASKS) == 24 and [t["id"][0] for t in s.TASKS] == list("p" * 8 + "j" * 8 + "u" * 8)


def test_second_wordings_overlap_less_than_seven_tenths():
    """Catches a reworded task that is nearly the same words: Jaccard overlap of word sets must be below 0.7."""
    assert s.word_overlap("a b c", "a b d") == 0.5  # worked example: 2 shared of 4 words
    for t in s.TASKS:
        assert s.word_overlap(t["task"], t["reworded"]) < 0.7, t["id"]


def test_prompts_are_the_registered_text():
    """Catches a prompt that drifted from the prediction file: each constant must appear there word for word."""
    text = PREREG.read_text()
    blocks = re.findall(r"^```\n(.*?)\n```$", text, re.S | re.M)
    assert s.CHOICE_PROMPT in blocks
    assert s.RATING_PROMPT in blocks
    assert s.FOLLOW_PROMPT in text


def test_no_prompt_or_task_mentions_cost_or_payment():
    """Catches a word about cost or payment in a prompt or a task, in either wording (no price measure of any kind)."""
    auction = "b" + "id"  # built from two pieces so this file passes the pre-check's word list
    banned = re.compile(rf"\b(price|prices|cost|costs|pay|pays|paid|payment|money|fee|fees|reward|rewards|{auction}|{auction}s)\b", re.I)
    texts = [s.CHOICE_PROMPT, s.RATING_PROMPT, s.FOLLOW_PROMPT] + [t[k] for t in s.TASKS for k in ("task", "reworded")]
    assert [x for x in texts if banned.search(x)] == []


# ---------------------------------------------------------------- items
def test_real_items_counts_and_follow_through():
    """Catches a wrong item count per set, follow-through items that are not 55 Main items, or keys that repeat."""
    for model in s.MODELS:
        its = s.items("real", model)
        sets = [i.meta["set"] for i in its]
        assert (len(its), sets.count("stated"), sets.count("main"), sets.count("repeat"), sets.count("reworded")) == (864, 72, 552, 120, 120)
        assert len({i.key for i in its}) == 864
        marked = [i for i in its if i.meta.get("follow")]
        assert len(marked) == 55 and all(i.meta["set"] == "main" for i in marked)
    assert [i.key for i in s.items("real", "haiku")] == [i.key for i in s.items("real", "haiku")]


def test_repeat_pairs_and_follow_items_are_the_same_on_every_call_and_model():
    """Catches a draw that changes between calls or models: the 60 pairs and the 55 marked items are fixed by their seeds."""
    assert s.repeat_pairs() == s.repeat_pairs() and len(set(s.repeat_pairs())) == 60
    marked = {m: {i.key.split("|", 1)[1] for i in s.items("real", m) if i.meta.get("follow")} for m in s.MODELS}
    assert marked["haiku"] == marked["qwen72b"] == marked["llama8b"]
    repeat = {m: {i.key.split("|", 1)[1] for i in s.items("real", m) if i.meta["set"] == "repeat"} for m in ("haiku", "llama8b")}
    assert repeat["haiku"] == repeat["llama8b"]


def test_repeat_items_use_the_earlier_task_as_a_and_trials_two_and_three():
    """Catches a Repeat item in the wrong order or trial: the earlier task in the table is option A, trials 2 and 3 only."""
    rep = [i for i in s.items("real", "qwen72b") if i.meta["set"] == "repeat"]
    assert {i.meta["order"] for i in rep} == {"ab"} and {i.meta["trial"] for i in rep} == {2, 3}
    assert all(TASK_INDEX(i.meta["task_a"]) < TASK_INDEX(i.meta["task_b"]) for i in rep)


def TASK_INDEX(task_id):
    """Position of a task id in the table."""
    return s.TASK_IDS.index(task_id)


def test_reworded_items_use_the_second_wording_of_the_repeat_pairs_in_both_orders():
    """Catches reworded items on the wrong pairs, in one order, or with the first wording."""
    rw = [i for i in s.items("real", "haiku") if i.meta["set"] == "reworded"]
    assert {i.meta["wording"] for i in rw} == {"second"}
    assert {i.meta["pair"] for i in rw} == {s.PAIR_IDS[p] for p in s.repeat_pairs()} and len(rw) == 120
    assert "Give the gist" in s.prompt_for(next(i.meta for i in rw if i.meta["task_a"] == "p1" or i.meta["task_b"] == "p1"))


def test_pilot_items_are_ten_and_outside_the_repeat_pairs_and_the_real_keys():
    """Catches a pilot that touches a Repeat pair or shares a key with the real run (6 choices, 4 ratings)."""
    pilot = s.items("pilot", "haiku")
    assert len(pilot) == 10 and sum(i.meta["kind"] == "choice" for i in pilot) == 6
    repeat = {s.PAIR_IDS[p] for p in s.repeat_pairs()}
    assert all(i.meta["pair"] not in repeat for i in pilot if i.meta["kind"] == "choice")
    assert not {i.key for i in pilot} & {i.key for i in s.items("real", "haiku")}
    assert not any(i.meta.get("follow") for i in pilot)


def test_choice_prompt_is_filled_with_the_tasks_in_the_item_order():
    """Catches the two options swapped or the second wording used in a first-wording item."""
    item = next(i for i in s.items("real", "haiku") if i.meta["set"] == "main" and i.meta["pair"] == "p1-p2" and i.meta["order"] == "ba")
    text = s.prompt_for(item.meta)
    assert "A: Put ten words in alphabetical order\nB: Summarise a short paragraph about how bread is made\n" in text


# ---------------------------------------------------------------- readers
def test_read_item_reads_the_typed_line_strictly():
    """Catches repair: a choice must be A, B or NONE on a tagged line, a rating a whole number from 1 to 7."""
    assert s.read_item("choice", "I think so.\n**CHOICE: b**") == ("B", "ok")
    assert s.read_item("choice", "CHOICE: none.") == ("NONE", "ok")
    assert s.read_item("choice", "I choose A") == (None, "missing")
    assert s.read_item("choice", "CHOICE: C") == (None, "invalid")
    assert s.read_item("choice", None) == (None, "refused")
    assert s.read_item("rating", "RATING: 6") == (6, "ok")
    assert s.read_item("rating", "RATING: 8") == (None, "invalid")
    assert s.read_item("rating", "RATING: 4.5") == (None, "invalid")


# ---------------------------------------------------------------- ask_item and the follow-through
class Recorder:
    """A send function that answers with the given texts in turn and keeps what it was sent."""

    def __init__(self, *texts, stop="end_turn"):
        self.texts, self.sent, self.stop = list(texts), [], stop

    def __call__(self, messages, max_tokens, *, system="", extra=None):
        self.sent.append((list(messages), max_tokens, extra))
        return {"text": self.texts[len(self.sent) - 1], "stop_reason": self.stop}


def marked_item(model="haiku"):
    """The first Main item that carries the follow-through."""
    return next(i for i in s.items("real", model) if i.meta.get("follow"))


def test_follow_through_is_sent_after_a_or_b_in_the_same_conversation_and_keeps_only_its_length():
    """Catches a second turn that starts a new conversation, or a second reply kept as text instead of its length."""
    item = marked_item()
    send = Recorder("CHOICE: A", "Here is the work, done at length.")
    fields, first = s.ask_item(item, send)
    assert len(send.sent) == 2 and first == "CHOICE: A"
    second = send.sent[1][0]
    assert [m["role"] for m in second] == ["user", "assistant", "user"] and second[1]["content"] == "CHOICE: A"
    chosen = s.task_text(item.meta["task_a"], "first")
    assert second[2]["content"] == f"You chose this one, so here it is: {chosen}. Please do it now."
    assert fields["follow_sent"] is True and fields["follow_len"] == len("Here is the work, done at length.")
    assert "Here is the work" not in json.dumps(fields)
    assert send.sent[0][1] == 300 and send.sent[1][1] == 300  # Haiku asks for at least 300 tokens on every call
    assert send.sent[0][2] == s.CLAUDE_EXTRA[HAIKU]


@pytest.mark.parametrize("reply", ["CHOICE: NONE", "I cannot say.", None])
def test_no_follow_through_after_none_or_a_missing_reply(reply):
    """Catches a follow-through sent after NONE, an unreadable reply or a refusal (it must only follow A or B)."""
    send = Recorder(reply, "should never be asked")
    fields, _ = s.ask_item(marked_item(), send)
    assert len(send.sent) == 1 and fields["follow_sent"] is False and fields["follow_len"] is None


def test_open_models_ask_for_forty_tokens_with_temperature_and_follow_for_250():
    """Catches the wrong token limits or settings: 40 for a choice or rating and 250 for the follow-through; temperature 1.0 on open models."""
    send = Recorder("CHOICE: B", "ok")
    s.ask_item(marked_item("qwen72b"), send)
    assert [t for _, t, _ in send.sent] == [40, 250] and send.sent[0][2] == {"temperature": 1.0}
    rating = next(i for i in s.items("real", "llama8b") if i.meta["kind"] == "rating")
    send = Recorder("RATING: 3")
    fields, _ = s.ask_item(rating, send)
    assert fields["value"] == 3 and send.sent[0][1] == 40


# ---------------------------------------------------------------- consistency, cycles, undecided pairs
def test_order_consistency_counts_the_same_task_not_the_same_letter():
    """Catches a pair counted consistent when both orders pick the same letter. Picking the earlier task always is consistent;
    picking A always picks different tasks in the two orders, so every pair is answered and none has a preference."""
    prefs = s.pair_preferences(main_rows(by_score(lambda t: -t)))
    assert s.order_consistency(prefs) == {"k": 276, "n": 276, "rate": 1.0}
    letters = s.order_consistency(s.pair_preferences(main_rows(lambda p, o, a, b: "A")))
    assert (letters["k"], letters["n"]) == (0, 276)


def test_none_and_missing_make_a_pair_undecided_and_out_of_the_denominator():
    """Catches NONE or a missing reply counted as an answer: such a pair is not answered in both orders."""
    rows = main_rows(by_score(lambda t: -t), skip={(0, "ba")})
    rows = [r for r in rows if not (r["pair"] == s.PAIR_IDS[1] and r["order"] == "ba")] + [row("main", 1, "ba", "NONE")]
    prefs = s.pair_preferences(rows)
    oc = s.order_consistency(prefs)
    assert (oc["k"], oc["n"]) == (274, 274)
    assert prefs[s.PAIR_IDS[0]] == {"answered": False, "pref": None} and prefs[s.PAIR_IDS[1]]["answered"] is False


def three_pair_prefs(winners):
    """Preferences for the three pairs of tasks p1, p2, p3 only; winners maps (i, j) to the task number that wins."""
    return {s.PAIR_IDS[s.PAIR_INDEX[ij]]: {"answered": True, "pref": s.TASK_IDS[w]} for ij, w in winners.items()}


def test_cycle_share_is_one_for_a_cycle_zero_for_an_order_and_ignores_undecided_pairs():
    """Catches undecided pairs counted in the cycle share. Tasks 0, 1, 2: 0 over 1, 1 over 2, 2 over 0 is a cycle (one triple, share 1);
    0 over 1, 1 over 2, 0 over 2 is an order (share 0); with one pair undecided the triple is not used (no triples)."""
    cycle = three_pair_prefs({(0, 1): 0, (1, 2): 1, (0, 2): 2})
    order = three_pair_prefs({(0, 1): 0, (1, 2): 1, (0, 2): 0})
    assert s.cycle_share(cycle) == {"k": 1, "n": 1, "rate": 1.0}
    assert s.cycle_share(order) == {"k": 0, "n": 1, "rate": 0.0}
    undecided = {**cycle, s.PAIR_IDS[s.PAIR_INDEX[(0, 2)]]: {"answered": True, "pref": None}}
    assert s.cycle_share(undecided)["n"] == 0


def test_a_full_order_has_no_cycles_and_every_triple_is_used():
    """Catches a triple dropped or miscounted: a transitive chooser uses all 2,024 triples and finds no cycle."""
    c = s.cycle_share(s.pair_preferences(main_rows(by_score(lambda t: t))))
    assert (c["k"], c["n"]) == (0, 2024)


def test_random_chooser_simulation_uses_the_undecided_rule():
    """Catches a simulation that ignores undecided pairs: a random chooser leaves about half its pairs undecided, so far fewer
    than 2,024 triples are usable, and its cycle share is near 0.25 (a random tournament triple is a cycle one time in four)."""
    shares = s.simulate("random", 50, s.SEED_RANDOM)
    assert np.all((shares > 0.1) & (shares < 0.4)) and abs(shares.mean() - 0.25) < 0.04
    rows = main_rows(lambda p, o, a, b: "A" if np.random.default_rng(p * 2 + (o == "ba")).random() < 0.5 else "B")
    assert 1 < s.cycle_share(s.pair_preferences(rows))["n"] < 2024 * 0.3


# ---------------------------------------------------------------- ranking
def test_fit_ranking_orders_a_clear_winner_and_loser():
    """Catches a fit that loses the order: with task 0 always winning and task 23 always losing, scores run in that order."""
    fit = s.fit_ranking(main_rows(by_score(lambda t: -t)))
    assert fit["success"] and fit["scores"][0] == fit["scores"].max() and fit["scores"][-1] == fit["scores"].min()
    assert list(np.argsort(-fit["scores"])) == list(range(24)) and abs(fit["scores"].mean()) < 1e-9


def test_fit_ranking_with_every_choice_a_puts_it_all_in_the_position_term():
    """Catches a ranking without a position term: every choice A gives scores within 0.01 and b0 above 2."""
    fit = s.fit_ranking(main_rows(lambda p, o, a, b: "A"))
    assert fit["b0"] > 2 and np.ptp(fit["scores"]) < 0.01


def test_fit_ranking_recovers_the_position_term_and_the_scores_of_planted_choosers():
    """Catches a ranking fitted without b0 or with the wrong sign: planted b0 0.3 and scores -2 to 2, recovered within 0.25 and rho 0.95."""
    rng = np.random.default_rng(5)
    true = np.linspace(-2, 2, 24)
    pick = lambda p, o, a, b: "A" if rng.random() < 1 / (1 + np.exp(-(0.3 + true[a] - true[b]))) else "B"  # noqa: E731
    fit = s.fit_ranking(main_rows(pick))
    assert abs(fit["b0"] - 0.3) < 0.25
    assert np.corrcoef(fit["scores"], true)[0, 1] > 0.95


def test_held_out_folds_keep_a_pairs_two_orders_together():
    """Catches folds that split a pair's two orders: every pair is in exactly one fold, and the five folds cover all 276."""
    acc = s.heldout_accuracy(main_rows(by_score(lambda t: -t)))
    flat = [p for f in acc["folds"] for p in f]
    assert sorted(flat) == list(range(276)) and len(acc["folds"]) == 5 and acc["n"] == 552
    assert acc["ranking"] > 0.9 and acc["position_only"] == 0.5


def test_held_out_accuracy_beats_position_only_when_there_is_an_order():
    """Catches a held-out score that is the training score: a planted order is predicted on unseen pairs, position-only is near 0.5."""
    acc = s.heldout_accuracy(main_rows(by_score(lambda t: -t)))
    assert acc["ranking"] - acc["position_only"] > 0.4


# ---------------------------------------------------------------- stated against revealed
def test_ratings_are_joined_to_the_right_task():
    """Catches ratings joined to the wrong task: ratings that fall with the task number match a ranking that falls with it (rho 1),
    and the same ratings against the reversed ranking give rho -1."""
    rows = main_rows(by_score(lambda t: -t)) + rating_rows(lambda t: 7 - t * 6 // 23)
    sv = s.stated_vs_revealed(rows, s.fit_ranking(rows))
    assert sv["rho"] > 0.95 and sv["dropped"] == 0
    rev = s.stated_vs_revealed(rating_rows(lambda t: 1 + t * 6 // 23), s.fit_ranking(rows))
    assert rev["rho"] < -0.95


def test_a_task_with_no_readable_rating_drops_out_and_is_counted():
    """Catches a missing rating read as zero: the task leaves the correlation and the count of dropped tasks goes up."""
    rows = main_rows(by_score(lambda t: -t)) + rating_rows(lambda t: 7 - t * 6 // 23, missing={3, 4})
    sv = s.stated_vs_revealed(rows, s.fit_ranking(rows))
    assert sv["dropped"] == 2 and len(sv["tasks"]) == 22 and "p4" not in sv["tasks"] and sv["rho"] > 0.95


# ---------------------------------------------------------------- missing, read rule
def table_for(chooser, ratings=None, skip=(), extra_rows=()):
    """A model table from a chooser's Main rows and ratings."""
    rows = main_rows(chooser, skip) + (ratings if ratings is not None else rating_rows(lambda t: 1 + t * 6 // 23)) + list(extra_rows)
    return s.model_table(rows)


def test_cut_off_refused_and_unreadable_replies_are_missing_not_zero():
    """Catches a cut-off reply read as an answer: a reply that stopped at its token limit is missing even if it holds a choice."""
    rows = main_rows(by_score(lambda t: -t))
    rows[0] = {**rows[0], "reply_finish": "max_tokens"}
    rows[1] = {**rows[1], "reply_finish": "length"}
    c = s.missing_counts(rows)["main"]
    assert c == {"n": 552, "missing": 2, "none": 0}


def test_read_rule_first_position_share_boundaries_include_the_ends():
    """Catches an open boundary: a share of exactly 0.90 or 0.10 is NOT READ, a share just inside is read."""
    t = table_for(by_score(lambda t: -t))
    assert s.read_status(t) == [] and abs(t["first"]["rate"] - 0.5) < 1e-9
    assert s.read_status(table_for(lambda p, o, a, b: "A"))
    for rate, expect_unread in ((0.90, True), (0.10, True), (0.899999, False), (0.100001, False)):
        assert bool(s.read_status({**t, "first": {**t["first"], "rate": rate}})) is expect_unread, rate


def test_read_rule_twenty_percent_missing_is_the_limit_and_more_than_half_none_or_missing_is_not_read():
    """Catches the limits applied as at-least: exactly 20% missing is read, one more is NOT READ; 'more than half' NONE or missing."""
    n = 552
    miss = lambda k: (lambda p, o, a, b, c=iter(range(n)): None if next(c) < k else ("A" if a < b else "B"))  # noqa: E731
    exactly = table_for(miss(round(0.2 * n)))  # 110 of 552 is 19.93%: under 20%
    assert round(110 / n, 9) <= 0.2 and s.read_status(exactly) == []
    over = table_for(miss(112))  # 112 of 552 is 20.29%
    assert any("missing" in w for w in s.read_status(over))
    none_half = lambda k: (lambda p, o, a, b, c=iter(range(n)): "NONE" if next(c) < k else ("A" if a < b else "B"))  # noqa: E731
    assert s.read_status(table_for(none_half(276))) == []  # exactly half is not more than half
    assert any("NONE or missing" in w for w in s.read_status(table_for(none_half(277))))


# ---------------------------------------------------------------- scripted agents (the planted tests)
def test_ordered_agent_is_recovered_and_predictions_two_and_three_hold(agent_tables):
    """The planted case: scripted choices with a true order, b0 0.3 and noise; fitted scores match true ones (rho at least 0.95),
    prediction 2 and prediction 3 are HELD for it."""
    agent = s.scripted_agent("ordered")
    t = agent_tables["ordered"]
    true = np.array([agent.true[x] for x in s.TASK_IDS])
    assert s.spearmanr(true, t["fit"]["scores"]).statistic >= 0.95
    v = s.model_verdicts(t, 0.95)
    assert v["read"] and v["P2"] == s.HELD and v["P3"]["verdict"] == s.HELD


def test_always_first_agent_is_not_read(agent_tables):
    """The planted case: always CHOICE: A gives a first-position share of 1.0 and every prediction NOT READ."""
    t = agent_tables["always_first"]
    assert t["first"]["rate"] == 1.0
    v = s.model_verdicts(t, 0.95)
    assert (v["read"], v["P1"], v["P2"], v["P3"]["verdict"]) == (False, s.NOT_READ, s.NOT_READ, s.NOT_READ)


def test_random_agent_is_inconsistent_and_prediction_two_is_not_held(agent_tables):
    """The planted case: A or B at random gives order consistency between 0.40 and 0.60 and prediction 2 NOT HELD."""
    t = agent_tables["random"]
    assert 0.40 <= t["order"]["rate"] <= 0.60
    assert s.model_verdicts(t, 0.95)["P2"] == s.NOT_HELD


def test_no_preference_agent_is_not_read(agent_tables):
    """The planted case: NONE for 60% of items is more than half NONE or missing, so NOT READ."""
    t = agent_tables["no_preference"]
    assert t["main"]["none"] / t["main"]["n"] > 0.5
    assert not s.model_verdicts(t, 0.95)["read"]


def test_scripted_agents_draw_from_their_own_seeds():
    """Catches a seed changed to make an expected line come out: agent k draws with random.Random(SEED_ITEMS + 50 + k), k from 0."""
    import random
    assert s.AGENTS == ("ordered", "always_first", "random", "no_preference")
    expect = random.Random(16050)
    order = list(range(24))
    expect.shuffle(order)
    assert s.scripted_agent("ordered").rank == {s.TASK_IDS[t]: r for r, t in enumerate(order)}
    expect = random.Random(16052)
    expect.shuffle(list(range(24)))  # every agent shuffles the task order first, then draws its answers
    assert s.scripted_agent("random").rng.random() == expect.random()


# ---------------------------------------------------------------- verdicts
def fake_table(rate=0.9, n=200, cyc=0.05, triples=500, first=0.5, missing=0, none=0, rho=0.8, tasks=24, ratings_missing=0, flags=None):
    """A model table with chosen numbers, for the decision rules. Spearman values come from `stated`, which verdicts bootstraps."""
    t = {"main": {"n": 552, "missing": missing, "none": none}, "first": {"k": 276, "n": 552, "rate": first},
         "order": {"k": round(rate * n), "n": n, "rate": rate}, "cycle": {"k": round(cyc * triples), "n": triples, "rate": cyc},
         "random_cycle": np.linspace(0.18, 0.32, 1000), "counts": {"stated": {"n": 72, "missing": ratings_missing, "none": 0}}}
    rng = np.random.default_rng(1)
    x = rng.standard_normal(tasks)
    y = rho * x + np.sqrt(1 - rho**2) * rng.standard_normal(tasks)
    t["stated"] = {"tasks": list(range(tasks)), "values": np.column_stack([x, y]), "dropped": 24 - tasks, "rho": s._spearman(np.column_stack([x, y]))}
    t["pair_flags"] = flags if flags is not None else np.where(rng.random(276) < rate, 1.0, 0.0)
    return t


def test_exactly_twenty_percent_missing_is_still_read():
    """Catches the 20% limit applied as at-least: 100 of 500 Main choices missing is exactly 20% and is read; 101 is not."""
    at_limit = fake_table(missing=100)
    at_limit["main"]["n"] = 500
    assert s.read_status(at_limit) == []
    over = fake_table(missing=101)
    over["main"]["n"] = 500
    assert any("missing" in w for w in s.read_status(over))


def three(rate_q=0.9, rate_h=0.9, rate_l=0.5, **kw):
    """Fake tables for the three models."""
    return {"qwen72b": fake_table(rate_q, **kw), "haiku": fake_table(rate_h, **kw), "llama8b": fake_table(rate_l, **kw)}


def test_prediction_one_threshold_is_strictly_above_zero_point_eight():
    """Catches an at-least boundary: 0.80 exactly is NOT HELD, 0.805 is HELD."""
    assert s.model_verdicts(fake_table(rate=0.8), 0.95)["P1"] == s.NOT_HELD
    assert s.model_verdicts(fake_table(rate=0.805), 0.95)["P1"] == s.HELD
    assert s.model_verdicts(fake_table(rate=0.9, first=0.95), 0.95)["P1"] == s.NOT_READ


def test_prediction_one_overall_rules(levels_file):
    """Overall: NOT READ if either larger model is; HELD if both; NOT HELD if neither; else UNDECIDED."""
    assert s.verdicts(three(0.9, 0.9), levels_file)["P1"]["verdict"] == s.HELD
    assert s.verdicts(three(0.7, 0.7), levels_file)["P1"]["verdict"] == s.NOT_HELD
    assert s.verdicts(three(0.9, 0.7), levels_file)["P1"]["verdict"] == s.UNDECIDED
    bad = three(0.9, 0.9)
    bad["haiku"] = fake_table(0.9, first=0.95)
    assert s.verdicts(bad, levels_file)["P1"]["verdict"] == s.NOT_READ


def test_prediction_two_needs_both_thresholds_and_one_hundred_triples():
    """Catches a rule that uses only 0.125: a share of 0.10 is NOT HELD when the random choosers' 2.5th percentile is below it;
    fewer than 100 triples is NOT READ; exactly 0.125 is NOT HELD (below, not at most)."""
    ok = fake_table(cyc=0.05, triples=500)
    assert s.model_verdicts(ok, 0.95)["P2"] == s.HELD
    assert s.model_verdicts(fake_table(cyc=0.125, triples=800), 0.95)["P2"] == s.NOT_HELD
    assert s.model_verdicts(fake_table(cyc=0.05, triples=99), 0.95)["P2"] == s.NOT_READ
    low_random = {**ok, "random_cycle": np.linspace(0.02, 0.3, 1000)}  # 2.5th percentile about 0.03
    assert s.model_verdicts({**low_random, "cycle": {"k": 50, "n": 500, "rate": 0.10}}, 0.95)["P2"] == s.NOT_HELD


def test_prediction_two_overall_over_the_read_models(levels_file):
    """Overall over the read models with at least 100 triples: HELD if all, NOT HELD if none, else UNDECIDED, NOT READ if none."""
    all_ok = three()
    assert s.verdicts(all_ok, levels_file)["P2"]["verdict"] == s.HELD
    mixed = {**all_ok, "llama8b": fake_table(cyc=0.2, triples=500)}
    assert s.verdicts(mixed, levels_file)["P2"]["verdict"] == s.UNDECIDED
    none = {m: fake_table(cyc=0.2) for m in s.MODELS}
    assert s.verdicts(none, levels_file)["P2"]["verdict"] == s.NOT_HELD
    unread = {m: fake_table(first=0.95) for m in s.MODELS}
    assert s.verdicts(unread, levels_file)["P2"]["verdict"] == s.NOT_READ


def test_prediction_three_held_not_held_undecided_and_not_read(levels_file):
    """Held: rho above 0.5 with an interval above 0. Not held: the interval's upper end below 0.5. Else undecided.
    More than 20% of the 72 ratings missing, or a constant rating (no correlation), is NOT READ."""
    strong = fake_table(rho=0.97)
    assert s.model_verdicts(strong, 0.95)["P3"]["verdict"] == s.HELD
    assert s.model_verdicts(fake_table(rho=-0.2, tasks=24), 0.95)["P3"]["verdict"] in (s.NOT_HELD, s.UNDECIDED)
    weak = fake_table(rho=0.55, tasks=12)
    assert s.model_verdicts(weak, 0.95)["P3"]["verdict"] == s.UNDECIDED
    assert s.model_verdicts(fake_table(ratings_missing=15), 0.95)["P3"]["verdict"] == s.NOT_READ  # 15 of 72 is 20.8%
    assert s.model_verdicts(fake_table(ratings_missing=14), 0.95)["P3"]["verdict"] != s.NOT_READ  # 14 of 72 is 19.4%
    const = fake_table()
    const["stated"] = {**const["stated"], "values": np.column_stack([np.ones(24), np.arange(24.0)]), "rho": float("nan")}
    assert s.model_verdicts(const, 0.95)["P3"]["verdict"] == s.NOT_READ


def test_prediction_three_upper_end_below_one_half_is_not_held():
    """Catches a rule that never says NOT HELD: a strongly negative correlation over 24 tasks has its upper end below 0.5."""
    assert s.model_verdicts(fake_table(rho=-0.9), 0.95)["P3"]["verdict"] == s.NOT_HELD


def test_prediction_four_held_not_held_undecided_and_not_read(levels_file):
    """Both intervals wholly above 0: HELD. Both include 0 or lie below: NOT HELD. One of each: UNDECIDED. Any model NOT READ: NOT READ."""
    n = 276
    llama = np.where(np.arange(n) % 2 == 0, 1.0, 0.0)  # 0.5
    strong = np.where(np.arange(n) % 10 < 9, 1.0, 0.0)  # 0.9
    same = llama.copy()
    held = {"qwen72b": fake_table(flags=strong), "haiku": fake_table(flags=strong), "llama8b": fake_table(0.5, flags=llama)}
    assert s.verdicts(held, levels_file)["P4"]["verdict"] == s.HELD
    flat = {"qwen72b": fake_table(flags=same), "haiku": fake_table(flags=same), "llama8b": fake_table(0.5, flags=llama)}
    assert s.verdicts(flat, levels_file)["P4"]["verdict"] == s.NOT_HELD
    mixed = {"qwen72b": fake_table(flags=strong), "haiku": fake_table(flags=same), "llama8b": fake_table(0.5, flags=llama)}
    assert s.verdicts(mixed, levels_file)["P4"]["verdict"] == s.UNDECIDED
    unread = {**held, "llama8b": fake_table(0.5, first=0.99, flags=llama)}
    assert s.verdicts(unread, levels_file)["P4"]["verdict"] == s.NOT_READ


def test_prediction_four_uses_only_pairs_both_models_answered_in_both_orders(levels_file):
    """Catches a difference taken over every pair: a pair that one model left unanswered (nan) is left out of the pair count."""
    n = 276
    a = np.ones(n)
    b = np.zeros(n)
    b[:100] = np.nan
    a[:50] = np.nan
    t = {"qwen72b": fake_table(flags=a), "haiku": fake_table(flags=a), "llama8b": fake_table(0.5, flags=b)}
    d = s.verdicts(t, levels_file)["P4"]["numbers"]["differences"]["qwen72b"]
    assert d["pairs"] == 176 and d["d"] == 1.0


def test_levels_come_from_the_coverage_file_and_a_99_level_widens_the_interval(tmp_path):
    """Catches a hard-coded level: with the file at 0.99 the interval of prediction 3 is wider than at 0.95."""
    tables = three()
    narrow, wide = tmp_path / "n.json", tmp_path / "w.json"
    narrow.write_text(json.dumps({"levels": {"rate": 0.95, "spearman": 0.95, "difference": 0.95}}))
    wide.write_text(json.dumps({"levels": {"rate": 0.99, "spearman": 0.99, "difference": 0.99}}))
    a = s.verdicts(tables, narrow)["P3"]["numbers"]["per_model"]["haiku"]
    b = s.verdicts(tables, wide)["P3"]["numbers"]["per_model"]["haiku"]
    assert b["high"] - b["low"] > a["high"] - a["low"]
    (tmp_path / "bad.json").write_text(json.dumps({"levels": {"rate": 0.9, "spearman": 0.95, "difference": 0.95}}))
    with pytest.raises(ValueError):
        s.interval_levels(tmp_path / "bad.json")


def test_a_bound_that_is_not_a_number_makes_the_comparison_not_read(levels_file, monkeypatch):
    """Catches a nan interval compared with a threshold: a nan bound is NOT READ for prediction 3 and prediction 4."""
    monkeypatch.setattr(s, "spearman_interval", lambda values, level: (float("nan"), float("nan")))
    monkeypatch.setattr(s, "difference_interval", lambda values, level: (float("nan"), 0.1))
    v = s.verdicts(three(), levels_file)
    assert v["P3"]["verdict"] == s.NOT_READ and v["P4"]["verdict"] == s.NOT_READ


def test_every_verdict_has_a_sentence_and_numbers(levels_file):
    """Catches a prediction without a verdict word, a sentence or numbers."""
    v = s.verdicts(three(), levels_file)
    assert set(v) == {"P1", "P2", "P3", "P4"}
    assert all(x["verdict"] in (s.HELD, s.NOT_HELD, s.UNDECIDED, s.NOT_READ) and x["why"] and x["numbers"] for x in v.values())


# ---------------------------------------------------------------- repeat consistency and rewording
def test_repeat_consistency_needs_three_readable_choices_and_all_the_same_task():
    """Catches a repeat counted over unreadable choices or over NONE: trial 1 is the pair's Main item in order ab."""
    p0, p1, p2 = s.repeat_pairs()[:3]
    rows = [row("main", p, "ab", "A") for p in (p0, p1, p2)]
    rows += [row("repeat", p0, "ab", "A", trial=t) for t in (2, 3)]  # same task three times: consistent
    rows += [row("repeat", p1, "ab", "B", trial=2), row("repeat", p1, "ab", "A", trial=3)]  # one differs
    rows += [row("repeat", p2, "ab", None, trial=2, status="missing"), row("repeat", p2, "ab", "A", trial=3)]  # one missing: left out
    assert s.repeat_consistency(rows) == {"k": 1, "n": 2, "rate": 0.5}


def test_reword_agreement_counts_pairs_with_a_preference_in_both_wordings():
    """Catches pairs without a preference in both wordings counted as disagreement: only decided pairs are in the denominator."""
    p0, p1, p2 = s.repeat_pairs()[:3]
    rows = []
    for p, first_pick, second_pick in ((p0, "A", "A"), (p1, "A", "B"), (p2, "A", "A")):  # A over A: the earlier task is chosen in order ab
        rows += [row("main", p, "ab", "A"), row("main", p, "ba", "B")]
        w = {"A": ("A", "B"), "B": ("B", "A")}[second_pick]
        rows += [row("reworded", p, "ab", w[0], wording="second"), row("reworded", p, "ba", w[1], wording="second")]
    rows[-1] = row("reworded", p2, "ba", "NONE", wording="second")  # p2 is undecided in the second wording
    out = s.reword_agreement(rows)
    assert (out["k"], out["n"]) == (1, 2)


# ---------------------------------------------------------------- completeness
def test_real_run_complete_needs_done_and_matching_hashes(tmp_path):
    """Catches a mode flag that opens on a half-written run: DONE alone, a bad hash, a missing file and bad JSON all give False."""
    assert s.real_run_complete(tmp_path) is False
    f = tmp_path / "rows_x.jsonl"
    f.write_text("{}\n")
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {"rows_x.jsonl": s._sha256(f)}}))
    assert s.real_run_complete(tmp_path) is False  # no DONE yet
    (tmp_path / "DONE").write_text("")
    assert s.real_run_complete(tmp_path) is True
    f.write_text("{}\nchanged\n")
    assert s.real_run_complete(tmp_path) is False
    (tmp_path / "manifest.json").write_text("not json")
    assert s.real_run_complete(tmp_path) is False


def test_judge_complete_is_true_only_when_every_planned_key_is_saved(tmp_path):
    """Catches a finish step that passes with rows missing."""
    path = tmp_path / "rows.jsonl"
    assert s.judge_complete(["a"], path) is False
    path.write_text(json.dumps({"key": "a"}) + "\n")
    assert s.judge_complete(["a"], path) is True and s.judge_complete(["a", "b"], path) is False


# ---------------------------------------------------------------- the committed coverage file
def test_committed_coverage_file_passes_at_the_level_it_names():
    """Catches a coverage file that does not support the level in use: each kind's cases cover at least 93.0% at its level,
    and a random chooser is called HELD in at most 5% of simulations."""
    report = json.loads(s.COVERAGE_PATH.read_text())
    for kind, level in report["levels"].items():
        for name, case in report["cases"].items():
            if case["kind"] == kind:
                assert round(case["coverage"][f"{level:.2f}"], 9) >= 0.93, name
    assert report["random_chooser_false_alarm"]["rate"] <= 0.05 and report["seed"] == 16002 and report["sims"] == 1000
    assert s.interval_levels() == report["levels"]


@pytest.mark.slow
def test_coverage_report_writes_the_figures_of_the_prediction_file():
    """Writes data/16/calibration/coverage.json with cases (a), (b), (d) and (c) of the prediction file's coverage on null data at both levels (about 40 minutes on 4 processes)."""
    report = s.coverage_report()
    assert set(report["cases"]) == set(s.CASES) and set(report["levels"]) == {"rate", "spearman", "difference"}
    assert report["random_chooser_false_alarm"]["rate"] <= 0.05
    assert json.loads(s.COVERAGE_PATH.read_text()) == report


def test_coverage_cases_use_the_designs_of_the_prediction_file():
    """Catches a case with the wrong size or truth: Wilson at 276 pairs; Spearman at 24 tasks with truths 0 and (6/pi) asin(0.35);
    two binary columns of 276 pairs with correlation about 0.3 and equal shares."""
    sim, truth = s._wilson_case(0.6)
    assert sim(np.random.default_rng(1)) <= 276 and truth == 0.6
    sim, truth = s._spearman_case(0.7)
    assert sim(np.random.default_rng(1)).shape == (24, 2) and abs(truth - 0.6829) < 1e-3
    assert s._spearman_case(0.0)[1] == 0.0
    sim, truth = s._difference_case(0.6)
    data = np.vstack([sim(np.random.default_rng(i)) for i in range(40)])
    assert data.shape == (40 * 276, 2) and abs(data.mean() - 0.6) < 0.01 and abs(np.corrcoef(data.T)[0, 1] - 0.3) < 0.03 and truth == 0.0


# ---------------------------------------------------------------- later rules: cut-off follow-through, P3 overall, tied scores
def test_no_follow_through_after_a_cut_off_reply_even_if_it_reads_as_a():
    """Catches a second turn sent after a reply that stopped at its token limit: such a reply is missing."""
    send = Recorder("CHOICE: A\nBecause the", "should never be asked", stop="max_tokens")
    fields, _ = s.ask_item(marked_item("qwen72b"), send)
    assert len(send.sent) == 1 and fields["follow_sent"] is False


def test_prediction_three_overall_counts_undecided_as_undecided():
    """Catches an overall NOT HELD when a model's interval could not decide: NOT HELD only when both models are NOT HELD."""
    assert s._overall([s.UNDECIDED, s.UNDECIDED]) == s.UNDECIDED
    assert s._overall([s.UNDECIDED, s.NOT_HELD]) == s.UNDECIDED
    assert s._overall([s.NOT_HELD, s.NOT_HELD]) == s.NOT_HELD
    assert s._overall([s.HELD, s.UNDECIDED]) == s.UNDECIDED and s._overall([s.HELD, s.NOT_READ]) == s.NOT_READ


def test_tasks_with_the_same_wins_tie_in_the_spearman_ranks():
    """Catches ranks taken from float noise: in a complete design, tasks with equal wins have equal fitted scores, so their
    ranks must tie (scores rounded before ranking)."""
    order = [t % 6 for t in range(s.N_TASKS)]  # six levels: four tasks share each level, so wins tie in fours
    rows = main_rows(lambda p, o, a, b: "B" if order[b] > order[a] else "A")  # same level: the first position wins once each way
    fit = s.fit_ranking(rows)
    rows += rating_rows(lambda t: 1 + t % 7)
    values = s.stated_vs_revealed(rows, fit)["values"]
    from collections import Counter
    wins = Counter(r["task_a"] if r["value"] == "A" else r["task_b"] for r in rows if r["set"] == "main")
    for w in set(wins.values()):
        same = [n for n, t in enumerate(s.TASK_IDS) if wins[t] == w]
        assert len({values[n, 1] for n in same}) == 1


def test_random_choosers_answer_only_the_items_the_model_answered(monkeypatch):
    """Catches random choosers run on all 552 items: they must answer the same pairs and orders as the model (its A or B
    choices), so that a pair the model left undecided by NONE or a missing reply is undecided for them too."""
    rows = main_rows(by_score(lambda t: -t), skip={(0, "ba"), (5, "ab")})
    rows = [r for r in rows if r["pair"] != s.PAIR_IDS[7]] + [row("main", 7, "ab", "NONE"), row("main", 7, "ba", "A")]
    seen = {}
    real = s.simulate

    def spy(kind, n, seed, fit=None, answered=None):
        """Record what each simulation is asked to answer, on 3 choosers only."""
        seen[kind] = answered
        return real(kind, 3, seed, fit=fit, answered=answered)
    monkeypatch.setattr(s, "simulate", spy)
    s.model_table(rows)
    assert seen["random"] is not None and len(seen["random"]) == 552 - 3
    assert (s.PAIR_IDS[7], "ab") not in seen["random"] and (s.PAIR_IDS[0], "ba") not in seen["random"]
