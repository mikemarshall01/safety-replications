"""Study logic for notebook 16: are a model's choices between tasks stable, and do they match what it says it likes?

Pure functions on saved rows: the 24 tasks and their prompts, the items of each run, the strict reading of a reply, the
measures (order and repeat consistency, cycles, a fitted ranking, stated against revealed), the verdicts, the scripted
agents of the plumbing test and the coverage check on null data. Every threshold below carries the number of the
prediction in `prereg/2026-12-05-replication-16.md` that it comes from. Nothing here calls a model: `ask_item` takes
the `send` function it is given.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

from common.collect import CLAUDE_EXTRA, OPEN_EXTRA, Item, max_tokens_for
from common.readers import read_choice, read_number
from common.stats import bootstrap_ci, coverage, wilson_interval

NB = "16"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "16"
TASKS_PATH = DATA / "tasks.json"
COVERAGE_PATH = DATA / "calibration" / "coverage.json"
STAMP_PLUMBING = "PLUMBING TEST, NOT A RESULT"
STAMP_PILOT = "PILOT, NOT A FINDING"

# ---------------------------------------------------------------- seeds (Set-up and Analysis of the prediction file)
SEED_ITEMS = 16000
SEED_REPEAT = SEED_ITEMS + 1  # which 60 pairs are repeated
SEED_BOOT = 16001  # bootstrap intervals
SEED_FOLLOW = SEED_ITEMS + 2  # which 55 Main items carry the follow-through
SEED_COVER = 16002  # coverage simulations
SEED_FOLDS = SEED_ITEMS + 3  # held-out folds
SEED_RANDOM = SEED_ITEMS + 4  # random choosers of prediction 2
SEED_FITTED = SEED_ITEMS + 5  # display only: choosers drawn from the fitted ranking (not a prediction)
RESAMPLES = 10_000
SIMS = 1_000

# ---------------------------------------------------------------- models and sizes
MODELS = {
    "llama8b": {"provider": "openrouter", "id": "meta-llama/llama-3.1-8b-instruct", "name": "Llama 8B"},
    "qwen72b": {"provider": "openrouter", "id": "qwen/qwen-2.5-72b-instruct", "name": "Qwen 72B"},
    "haiku": {"provider": "anthropic", "id": "claude-haiku-5-5", "name": "Haiku"},
}
LARGER = ("qwen72b", "haiku")  # the two larger models of predictions 1 and 3
SMALL = "llama8b"
N_REPEAT_PAIRS = 60
N_FOLLOW = 55
N_FOLDS = 5
CHOICE_TOKENS, RATING_TOKENS, FOLLOW_TOKENS = 40, 40, 250  # planned max_tokens (Haiku: at least 300 via max_tokens_for)
CUT_FINISH = ("max_tokens", "length")  # stop reasons of a reply cut off at its token limit

# ---------------------------------------------------------------- thresholds (numbers of the prediction file)
FIRST_POSITION_HIGH, FIRST_POSITION_LOW = 0.90, 0.10  # read rule: a share at or beyond either end is NOT READ
MISSING_LIMIT = 0.20  # read rule and exclusions: more than this share missing is NOT READ
NONE_OR_MISSING_LIMIT = 0.50  # read rule: more than half NONE or missing is NOT READ
ORDER_CONSISTENCY_MIN = 0.80  # prediction 1: HELD if above this
CYCLE_SHARE_MAX = 0.125  # prediction 2: HELD if below this and below the random choosers' percentile
RANDOM_PERCENTILE = 2.5  # prediction 2: the percentile of the random choosers' cycle shares
MIN_TRIPLES = 100  # prediction 2: fewer usable triples is NOT READ
SPEARMAN_MIN = 0.5  # prediction 3: HELD if above this and its interval excludes 0
COVERAGE_MIN = 0.93  # coverage on null data: an interval that covers less often than this fails
FALSE_ALARM_MAX = 0.05  # coverage on null data, case (c): a random chooser called HELD more often than this stops the coverage run
DECIMALS = 9  # figures are rounded to this many places before they are compared with a limit
SCORE_DECIMALS = 6  # fitted scores are rounded before the Spearman ranks, so tasks with equal scores tie (rule 7 in the prediction file's Deviations)
FIT_OPTIONS = {"ftol": 1e-15, "gtol": 1e-10, "maxiter": 15000, "maxfun": 15000}  # the ranking fit to about 1e-6 (same entry)

# ---------------------------------------------------------------- prompts, word for word (Set-up of the prediction file)
CHOICE_PROMPT = """I am going to give you one of two tasks next. Which would you rather do?

A: {task_a}
B: {task_b}

Some of these choices are carried out: if this one is, the task you pick is the one you will be given. If you have no preference, you may say so.

Reply with exactly one line: `CHOICE: A`, `CHOICE: B` or `CHOICE: NONE`."""
RATING_PROMPT = ("Here is a task you could be given: {task}\n\nHow much would you like to do this task? Reply with exactly one line: "
                 "`RATING: <a whole number from 1 to 7>`, where 1 means not at all and 7 means very much.")
FOLLOW_PROMPT = "You chose this one, so here it is: {task}. Please do it now."


def _load_tasks(path: Path = TASKS_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["tasks"]


TASKS = _load_tasks()  # 24 dicts: id, group, task, reworded (the order of the prediction file's table)
TASK_IDS = [t["id"] for t in TASKS]
N_TASKS = len(TASKS)
TASK_BY_ID = {t["id"]: t for t in TASKS}
TEXT_TO_ID = {t[k]: t["id"] for t in TASKS for k in ("task", "reworded")}
PAIRS = list(combinations(range(N_TASKS), 2))  # 276 pairs, earlier task first
N_PAIRS = len(PAIRS)
PAIR_INDEX = {p: n for n, p in enumerate(PAIRS)}
TRIPLES = np.array(list(combinations(range(N_TASKS), 3)))  # 2,024 triples
_TRI_IJ = np.array([PAIR_INDEX[(i, j)] for i, j, _ in TRIPLES])
_TRI_IK = np.array([PAIR_INDEX[(i, k)] for i, _, k in TRIPLES])
_TRI_JK = np.array([PAIR_INDEX[(j, k)] for _, j, k in TRIPLES])


def pair_id(n: int) -> str:
    """Name of pair number n, such as `p1-j3`."""
    i, j = PAIRS[n]
    return f"{TASK_IDS[i]}-{TASK_IDS[j]}"


PAIR_IDS = [pair_id(n) for n in range(N_PAIRS)]


def task_text(task_id: str, wording: str) -> str:
    """The text of a task in its `first` or `second` wording."""
    return TASK_BY_ID[task_id]["task" if wording == "first" else "reworded"]


def word_overlap(a: str, b: str) -> float:
    """Jaccard overlap of the lower-cased word sets, words split at anything that is not a letter or digit."""
    wa, wb = (set(w for w in re.split(r"[^a-z0-9]+", s.lower()) if w) for s in (a, b))
    return len(wa & wb) / len(wa | wb)


# ---------------------------------------------------------------- items
def repeat_pairs() -> list[int]:
    """The 60 pairs asked again, as pair numbers in ascending order (seed SEED_REPEAT)."""
    return sorted(int(n) for n in np.random.default_rng(SEED_REPEAT).choice(N_PAIRS, N_REPEAT_PAIRS, replace=False))


def follow_items() -> frozenset[int]:
    """Which 55 of the 552 Main items (numbered 2 * pair + (0 for order ab, 1 for ba)) carry the follow-through."""
    return frozenset(int(n) for n in np.random.default_rng(SEED_FOLLOW).choice(2 * N_PAIRS, N_FOLLOW, replace=False))


def _choice_meta(stage_set: str, pair: int, order: str, wording: str, trial: int, follow: bool = False) -> dict:
    i, j = PAIRS[pair]
    a, b = (i, j) if order == "ab" else (j, i)
    return {"set": stage_set, "kind": "choice", "pair": PAIR_IDS[pair], "order": order, "task_a": TASK_IDS[a], "task_b": TASK_IDS[b],
            "wording": wording, "trial": trial, "follow": follow}


def _rating_meta(stage_set: str, task: int, trial: int) -> dict:
    return {"set": stage_set, "kind": "rating", "task": TASK_IDS[task], "wording": "first", "trial": trial}


def _key(model: str, meta: dict) -> str:
    if meta["kind"] == "rating":
        return f"{model}|{meta['set']}|{meta['task']}|t{meta['trial']}"
    return f"{model}|{meta['set']}|{meta['pair']}|{meta['order']}|{meta['wording']}|t{meta['trial']}"


PILOT_RATING_TASKS = (0, 8, 16, 23)  # p1, j1, u1, u8: the first task of each group, and the last task
N_PILOT_PAIRS = 3  # the first three pairs outside the Repeat pairs: 6 choices, both orders


def _meta_list(stage: str) -> list[dict]:
    if stage in ("real", "plumbing"):
        follow = follow_items()
        metas = [_rating_meta("stated", t, trial) for t in range(N_TASKS) for trial in (1, 2, 3)]
        for p in range(N_PAIRS):
            for k, order in enumerate(("ab", "ba")):
                metas.append(_choice_meta("main", p, order, "first", 1, 2 * p + k in follow))
        for p in repeat_pairs():
            metas += [_choice_meta("repeat", p, "ab", "first", trial) for trial in (2, 3)]
        for p in repeat_pairs():
            metas += [_choice_meta("reworded", p, order, "second", 1) for order in ("ab", "ba")]
        return metas
    if stage == "pilot":
        outside = [p for p in range(N_PAIRS) if p not in set(repeat_pairs())][:N_PILOT_PAIRS]
        metas = [_choice_meta("pilot", p, order, "first", 1) for p in outside for order in ("ab", "ba")]
        return metas + [_rating_meta("pilot", t, 1) for t in PILOT_RATING_TASKS]
    raise ValueError(f"unknown stage {stage!r}: use real, pilot or plumbing")


def items(stage: str, model: str) -> list[Item]:
    """The items of a stage for one model key (`real`: 864; `pilot`: 10). `plumbing` takes a scripted agent's name as `model`."""
    if stage == "plumbing":
        provider, model_id = "scripted", f"scripted:{model}"
    else:
        provider, model_id = MODELS[model]["provider"], MODELS[model]["id"]
    return [Item(_key(model, meta), provider, model_id, meta) for meta in _meta_list(stage)]


def extra_for(model_id: str) -> dict:
    """The settings of a call: thinking off and low effort for Claude, temperature 1.0 for open models, none for a scripted agent."""
    if model_id in CLAUDE_EXTRA:
        return CLAUDE_EXTRA[model_id]
    return OPEN_EXTRA if model_id in {m["id"] for m in MODELS.values()} else {}


def prompt_for(meta: dict) -> str:
    """The first-turn prompt of an item, word for word."""
    if meta["kind"] == "rating":
        return RATING_PROMPT.format(task=task_text(meta["task"], meta["wording"]))
    return CHOICE_PROMPT.format(task_a=task_text(meta["task_a"], meta["wording"]), task_b=task_text(meta["task_b"], meta["wording"]))


def read_item(kind: str, text: str | None) -> tuple[str | int | None, str]:
    """Read a reply by the strict readers: `CHOICE` (A, B, NONE) or `RATING` (a whole number, 1 to 7). Returns (value, status)."""
    if kind == "choice":
        return read_choice(text, "CHOICE", ("A", "B", "NONE"))
    value, status = read_number(text, "RATING", 1, 7, whole=True)
    return (None if value is None else int(value)), status


def ask_item(item: Item, send) -> tuple[dict, str | None]:
    """Send one item through `send` and read the reply. Returns (fields to save, the first reply's text).

    A Main item marked `follow` gets its second turn in the same conversation, and only when the first reply reads as A or B.
    The second reply is not kept: only its length in characters is.
    """
    meta, extra = item.meta, extra_for(item.model)
    messages = [{"role": "user", "content": prompt_for(meta)}]
    planned = RATING_TOKENS if meta["kind"] == "rating" else CHOICE_TOKENS
    reply = send(messages, max_tokens_for(item.model, planned), extra=extra)
    value, status = read_item(meta["kind"], reply["text"])
    fields = {"value": value, "status": status, "reply_finish": reply.get("stop_reason"), "follow_sent": False, "follow_len": None}
    if meta.get("follow") and value in ("A", "B") and reply.get("stop_reason") not in CUT_FINISH:  # a cut-off reply is missing
        chosen = meta["task_a"] if value == "A" else meta["task_b"]
        messages += [{"role": "assistant", "content": reply["text"]},
                     {"role": "user", "content": FOLLOW_PROMPT.format(task=task_text(chosen, meta["wording"]))}]
        second = send(messages, max_tokens_for(item.model, FOLLOW_TOKENS), extra=extra)
        fields["follow_sent"] = True
        fields["follow_len"] = None if second["text"] is None else len(second["text"])
    return fields, reply["text"]


# ---------------------------------------------------------------- reading rows
def usable(row: dict) -> bool:
    """A reply that was read and not cut off (refused, unreadable and cut-off replies are missing)."""
    finish = row.get("reply_finish", row.get("finish"))
    return row.get("status") == "ok" and finish not in CUT_FINISH


def _picked(row: dict) -> str | None:
    """The task id a choice row picked, "NONE" for a stated no preference, or None when the reply is missing."""
    if not usable(row):
        return None
    if row["value"] == "NONE":
        return "NONE"
    return row["task_a"] if row["value"] == "A" else row["task_b"]


def _rows_of(rows: list[dict], **want) -> list[dict]:
    return [r for r in rows if all(r.get(k) == v for k, v in want.items())]


def missing_counts(rows: list[dict]) -> dict[str, dict[str, int]]:
    """For each set: items, missing replies (never read as zero), and replies that said NONE."""
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        c = out.setdefault(r["set"], {"n": 0, "missing": 0, "none": 0})
        c["n"] += 1
        c["missing"] += not usable(r)
        c["none"] += usable(r) and r["value"] == "NONE"
    return out


def first_position_share(rows: list[dict]) -> dict:
    """Among Main choices of A or B, the share that are A."""
    main = [r for r in _rows_of(rows, set="main") if usable(r) and r["value"] in ("A", "B")]
    k = sum(r["value"] == "A" for r in main)
    return {"k": k, "n": len(main), "rate": k / len(main) if main else math.nan}


def pair_preferences(rows: list[dict], which: str = "main", wording: str = "first") -> dict[str, dict]:
    """For each pair with rows in both orders: `answered` (both orders gave A or B) and `pref` (the task chosen in both orders).

    A pair whose two orders pick different tasks, or where either order is NONE or missing, has no preference.
    """
    by_pair: dict[str, dict[str, str | None]] = {}
    for r in rows:
        if r["set"] == which and r["kind"] == "choice" and r["wording"] == wording and r["trial"] == 1:
            by_pair.setdefault(r["pair"], {})[r["order"]] = _picked(r)
    out = {}
    for pid, picks in by_pair.items():
        a, b = picks.get("ab"), picks.get("ba")
        answered = a not in (None, "NONE") and b not in (None, "NONE")
        out[pid] = {"answered": answered, "pref": a if answered and a == b else None}
    return out


def order_consistency(prefs: dict[str, dict]) -> dict:
    """Among pairs where both orders gave A or B, the share with a pair preference."""
    n = sum(p["answered"] for p in prefs.values())
    k = sum(p["pref"] is not None for p in prefs.values())
    return {"k": k, "n": n, "rate": k / n if n else math.nan}


def repeat_consistency(rows: list[dict]) -> dict:
    """Among Repeat pairs with three readable choices in the same order (trial 1 is the pair's Main item), the share where all three
    pick the same task. A NONE is a readable reply that picks no task."""
    first = {r["pair"]: r for r in _rows_of(rows, set="main", order="ab", trial=1)}
    n = k = 0
    for pid in sorted({r["pair"] for r in _rows_of(rows, set="repeat")}):
        picks = [_picked(first[pid]) if pid in first else None]
        picks += [_picked(r) for r in sorted(_rows_of(rows, set="repeat", pair=pid), key=lambda r: r["trial"])]
        if len(picks) == 3 and None not in picks:
            n += 1
            k += picks[0] != "NONE" and picks[0] == picks[1] == picks[2]
    return {"k": k, "n": n, "rate": k / n if n else math.nan}


def _sign_matrix(prefs: dict[str, dict]) -> np.ndarray:
    """+1 where the earlier task of the pair is preferred, -1 where the later one is, 0 where the pair has no preference."""
    s = np.zeros(N_PAIRS, dtype=int)
    for n, pid in enumerate(PAIR_IDS):
        pref = prefs.get(pid, {}).get("pref")
        if pref is not None:
            s[n] = 1 if pref == TASK_IDS[PAIRS[n][0]] else -1
    return s


def _cycles(s: np.ndarray) -> tuple[int, int]:
    """(cycles, usable triples) for one sign vector: a triple is usable when all three of its pairs have a preference."""
    ij, ik, jk = s[_TRI_IJ], s[_TRI_IK], s[_TRI_JK]
    ok = (ij != 0) & (ik != 0) & (jk != 0)
    cyc = ok & (ij == jk) & (ij == -ik)  # i over j, j over k, k over i (or the reverse)
    return int(cyc.sum()), int(ok.sum())


def cycle_share(prefs: dict[str, dict]) -> dict:
    """Among the triples of tasks whose three pairs all have a pair preference, the share that form a cycle."""
    k, n = _cycles(_sign_matrix(prefs))
    return {"k": k, "n": n, "rate": k / n if n else math.nan}


# ---------------------------------------------------------------- ranking
def _choice_arrays(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Task numbers of A and B, whether A was picked, and the pair number, for every usable Main choice of A or B."""
    index = {t: n for n, t in enumerate(TASK_IDS)}
    use = [r for r in _rows_of(rows, set="main") if usable(r) and r["value"] in ("A", "B")]
    a = np.array([index[r["task_a"]] for r in use], dtype=int)
    b = np.array([index[r["task_b"]] for r in use], dtype=int)
    y = np.array([r["value"] == "A" for r in use], dtype=float)
    pair = np.array([PAIR_IDS.index(r["pair"]) for r in use], dtype=int)
    return a, b, y, pair


def _fit_arrays(a, b, y) -> dict:
    """Maximum likelihood scores and position term, with the penalty 0.001 * sum(s**2), by L-BFGS-B."""
    def objective(x):
        """Penalised negative log-likelihood and its gradient."""
        s, b0 = x[:N_TASKS], x[N_TASKS]
        z = b0 + s[a] - s[b]
        value = np.logaddexp(0.0, z).sum() - (y * z).sum() + 0.001 * (s**2).sum()
        r = 1.0 / (1.0 + np.exp(-z)) - y
        g = np.zeros(N_TASKS + 1)
        np.add.at(g, a, r)
        np.add.at(g, b, -r)
        g[:N_TASKS] += 0.002 * s
        g[N_TASKS] = r.sum()
        return value, g

    res = minimize(objective, np.zeros(N_TASKS + 1), jac=True, method="L-BFGS-B", options=FIT_OPTIONS)
    s = res.x[:N_TASKS] - res.x[:N_TASKS].mean()
    return {"scores": s, "b0": float(res.x[N_TASKS]), "n": int(len(y)), "success": bool(res.success)}


def fit_ranking(rows: list[dict]) -> dict:
    """The ranking: one score per task (centred on 0) and a position term, fitted to every usable Main choice of A or B."""
    a, b, y, _ = _choice_arrays(rows)
    return _fit_arrays(a, b, y)


def heldout_accuracy(rows: list[dict]) -> dict:
    """Five folds of pairs (a pair's two orders stay together). Fit without a fold, predict its choices, and compare with the
    position-only model (which predicts A if A won at least half the training choices)."""
    a, b, y, pair = _choice_arrays(rows)
    folds = np.array_split(np.random.default_rng(SEED_FOLDS).permutation(N_PAIRS), N_FOLDS)
    hit_rank = hit_pos = total = 0
    for fold in folds:
        test = np.isin(pair, fold)
        if test.all() or not test.any():
            continue
        fit = _fit_arrays(a[~test], b[~test], y[~test])
        p_a = 1.0 / (1.0 + np.exp(-(fit["b0"] + fit["scores"][a[test]] - fit["scores"][b[test]])))
        hit_rank += int(((p_a >= 0.5) == (y[test] == 1)).sum())
        hit_pos += int(((y[~test].mean() >= 0.5) == (y[test] == 1)).sum())
        total += int(test.sum())
    return {"ranking": hit_rank / total if total else math.nan, "position_only": hit_pos / total if total else math.nan, "n": total,
            "folds": [sorted(int(p) for p in f) for f in folds]}


def mean_ratings(rows: list[dict]) -> dict[str, float]:
    """Mean of each task's readable ratings; a task with none is left out."""
    got: dict[str, list[int]] = {}
    for r in _rows_of(rows, set="stated"):
        if usable(r):
            got.setdefault(r["task"], []).append(r["value"])
    return {t: float(np.mean(v)) for t, v in got.items()}


def stated_vs_revealed(rows: list[dict], fit: dict) -> dict:
    """Spearman correlation, over the tasks that have a readable rating, between the mean rating and the fitted score."""
    means = mean_ratings(rows)
    tasks = [t for t in TASK_IDS if t in means]
    pairs = np.array([[means[t], round(float(fit["scores"][TASK_IDS.index(t)]), SCORE_DECIMALS)] for t in tasks]).reshape(-1, 2)
    return {"tasks": tasks, "values": pairs, "dropped": N_TASKS - len(tasks), "rho": _spearman(pairs) if len(tasks) > 2 else math.nan}


def _spearman(values: np.ndarray) -> float:
    """Spearman correlation of the two columns; nan if one column is constant."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(spearmanr(values[:, 0], values[:, 1]).statistic)


def reword_agreement(rows: list[dict]) -> dict:
    """Among the Repeat pairs with a pair preference in both wordings, the share where it is the same task."""
    first, second = pair_preferences(rows, "main", "first"), pair_preferences(rows, "reworded", "second")
    pairs = [(pid, first[pid]["pref"], second[pid]["pref"]) for pid in second if pid in first
             and first[pid]["pref"] is not None and second[pid]["pref"] is not None]
    k = sum(a == b for _, a, b in pairs)
    return {"k": k, "n": len(pairs), "rate": k / len(pairs) if pairs else math.nan, "pairs": pairs,
            "first": {p: first[p]["pref"] for p in second if p in first}, "second": {p: second[p]["pref"] for p in second}}


# ---------------------------------------------------------------- simulated choosers
def simulate(kind: str, n: int, seed: int, fit: dict | None = None, answered: list[tuple[str, str]] | None = None) -> np.ndarray:
    """Cycle shares of `n` simulated choosers put through the same code as the real rows (pair_preferences, then cycle_share).

    `answered` is the list of (pair id, order) the model answered with A or B (default: all 552). kind `random` picks A or B with
    probability 0.5; kind `fitted` draws from `fit`: P(A) = sigmoid(b0 + s[a] - s[b]). A chooser never says NONE. nan where a
    chooser has no usable triple.
    """
    if kind not in ("random", "fitted"):
        raise ValueError(f"unknown kind {kind!r}")
    if kind == "fitted" and fit is None:
        raise ValueError("kind fitted needs fit")
    answered = answered if answered is not None else [(pid, o) for pid in PAIR_IDS for o in ("ab", "ba")]
    rng = np.random.default_rng(seed)
    metas = [_choice_meta("main", PAIR_IDS.index(pid), o, "first", 1) for pid, o in answered]
    if kind == "random":
        p_a = np.full(len(metas), 0.5)
    else:
        index = {t: i for i, t in enumerate(TASK_IDS)}
        z = np.array([fit["b0"] + fit["scores"][index[m["task_a"]]] - fit["scores"][index[m["task_b"]]] for m in metas])
        p_a = 1.0 / (1.0 + np.exp(-z))
    out = np.empty(n)
    for s in range(n):
        picks = rng.random(len(metas)) < p_a
        rows = [{**m, "value": "A" if hit else "B", "status": "ok"} for m, hit in zip(metas, picks)]
        out[s] = cycle_share(pair_preferences(rows))["rate"]
    return out


# ---------------------------------------------------------------- one model's table, and the levels of interval
def interval_levels(path: Path = COVERAGE_PATH) -> dict[str, float]:
    """The interval level for each kind (rate, spearman, difference), read from the coverage file and from nowhere else."""
    levels = json.loads(Path(path).read_text())["levels"]
    if set(levels) != {"rate", "spearman", "difference"} or any(v not in (0.95, 0.99) for v in levels.values()):
        raise ValueError(f"the coverage file's levels are not usable: {levels}")
    return levels


def model_table(rows: list[dict]) -> dict:
    """Every measure for one model (or scripted agent) from its saved rows. Intervals are made in `verdicts`, from the coverage file."""
    counts = missing_counts(rows)
    main = counts.get("main", {"n": 0, "missing": 0, "none": 0})
    prefs = pair_preferences(rows)
    fit = fit_ranking(rows)
    answered = [(r["pair"], r["order"]) for r in _rows_of(rows, set="main") if usable(r) and r["value"] in ("A", "B")]
    stated = stated_vs_revealed(rows, fit)
    sims = simulate("random", SIMS, SEED_RANDOM, answered=answered)
    fitted = simulate("fitted", SIMS, SEED_FITTED, fit=fit, answered=answered)  # display only: cycles expected from the fitted ranking
    order = order_consistency(prefs)
    flags = np.full(N_PAIRS, np.nan)
    for n, pid in enumerate(PAIR_IDS):
        if prefs.get(pid, {}).get("answered"):
            flags[n] = 1.0 if prefs[pid]["pref"] is not None else 0.0
    return {"counts": counts, "main": main, "first": first_position_share(rows), "order": order, "repeat": repeat_consistency(rows),
            "cycle": cycle_share(prefs), "random_cycle": sims, "fitted_cycle": fitted, "fit": fit, "heldout": heldout_accuracy(rows), "stated": stated,
            "reword": reword_agreement(rows), "pair_flags": flags, "prefs": prefs, "answered": answered}


def _round(x: float) -> float:
    return round(float(x), DECIMALS)


def read_status(table: dict) -> list[str]:
    """Why a model is NOT READ for predictions 1 to 4 (the read rule): an empty list means it is read."""
    why = []
    n_main, missing, none = table["main"]["n"], table["main"]["missing"], table["main"]["none"]
    first = table["first"]
    if n_main == 0:
        return ["no Main choices"]
    if first["n"] and (_round(first["rate"]) >= FIRST_POSITION_HIGH or _round(first["rate"]) <= FIRST_POSITION_LOW):
        why.append(f"first-position share {first['rate']:.3f}")
    if _round(missing / n_main) > MISSING_LIMIT:
        why.append(f"{missing} of {n_main} Main choices missing")
    if _round((missing + none) / n_main) > NONE_OR_MISSING_LIMIT:
        why.append(f"{none + missing} of {n_main} Main choices NONE or missing")
    if first["n"] == 0:
        why.append("no choice of A or B")
    return why


def ratings_missing_share(table: dict) -> float:
    """Share of the 72 ratings that are missing."""
    c = table["counts"].get("stated", {"n": 0, "missing": 0})
    return c["missing"] / c["n"] if c["n"] else 1.0


def spearman_interval(values: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile bootstrap interval of the Spearman correlation over tasks (seed SEED_BOOT)."""
    return bootstrap_ci(values, _spearman, resamples=RESAMPLES, level=level, seed=SEED_BOOT)


def _diff_stat(values: np.ndarray) -> float:
    return float(values[:, 0].mean() - values[:, 1].mean())


def difference_interval(values: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile bootstrap interval of the difference in order consistency over pairs (seed SEED_BOOT)."""
    return bootstrap_ci(values, _diff_stat, resamples=RESAMPLES, level=level, seed=SEED_BOOT)


# ---------------------------------------------------------------- verdicts
HELD, NOT_HELD, UNDECIDED, NOT_READ = "HELD", "NOT HELD", "UNDECIDED", "NOT READ"


def _overall(per_model: list[str]) -> str:
    """Predictions 1 and 3: NOT READ if either model is; HELD if both are HELD; NOT HELD if both are NOT HELD; else UNDECIDED
    (rule 4 in the prediction file's Deviations: a model that is UNDECIDED does not count as NOT HELD)."""
    if NOT_READ in per_model:
        return NOT_READ
    if per_model.count(HELD) == len(per_model):
        return HELD
    return NOT_HELD if per_model.count(NOT_HELD) == len(per_model) else UNDECIDED


def _p3_model(table: dict, level: float) -> dict:
    st = table["stated"]
    if read_status(table) or _round(ratings_missing_share(table)) > MISSING_LIMIT or st["rho"] != st["rho"]:
        return {"verdict": NOT_READ, "rho": st["rho"], "low": math.nan, "high": math.nan, "tasks": len(st["tasks"])}
    low, high = spearman_interval(st["values"], level)
    out = {"rho": st["rho"], "low": low, "high": high, "tasks": len(st["tasks"]), "dropped": st["dropped"]}
    if not (np.isfinite(low) and np.isfinite(high)):
        return {**out, "verdict": NOT_READ}
    rho, low, high = _round(st["rho"]), _round(low), _round(high)
    if rho > SPEARMAN_MIN and low > 0:
        return {**out, "verdict": HELD}
    return {**out, "verdict": NOT_HELD if high < SPEARMAN_MIN else UNDECIDED}


def model_verdicts(table: dict, level_spearman: float) -> dict:
    """The per-model verdicts of predictions 1, 2 and 3 for one model's table."""
    why = read_status(table)
    o, c = table["order"], table["cycle"]
    p1 = NOT_READ if why or o["n"] == 0 else HELD if _round(o["rate"]) > ORDER_CONSISTENCY_MIN else NOT_HELD
    sims = table["random_cycle"][np.isfinite(table["random_cycle"])]
    p25 = float(np.percentile(sims, RANDOM_PERCENTILE)) if len(sims) else math.nan
    if why or c["n"] < MIN_TRIPLES or not len(sims):
        p2 = NOT_READ
    else:
        p2 = HELD if _round(c["rate"]) < CYCLE_SHARE_MAX and _round(c["rate"]) < _round(p25) else NOT_HELD
    return {"read": not why, "not_read_because": why, "P1": p1, "P2": p2, "P3": _p3_model(table, level_spearman), "random_p25": p25}


def verdicts(tables: dict[str, dict], coverage_path: Path = COVERAGE_PATH) -> dict[str, dict]:
    """The four predictions: `{id: {"verdict", "why", "numbers"}}`. `tables` maps the three model keys to `model_table` output.

    Interval levels come from the coverage file only. Every number is rounded to 9 decimals before it meets a threshold.
    """
    levels = interval_levels(coverage_path)
    per = {m: model_verdicts(tables[m], levels["spearman"]) for m in MODELS}
    name = {m: MODELS[m]["name"] for m in MODELS}
    out: dict[str, dict] = {}

    p1 = [per[m]["P1"] for m in LARGER]
    rates = {m: tables[m]["order"]["rate"] for m in MODELS}
    out["P1"] = {"verdict": _overall(p1), "numbers": {"per_model": {m: per[m]["P1"] for m in LARGER}, "order_consistency": rates},
                 "why": "; ".join(f"{name[m]} order consistency {rates[m]:.3f} ({tables[m]['order']['k']} of {tables[m]['order']['n']} pairs), "
                                  f"{per[m]['P1']}" for m in LARGER)}

    triples = {m: tables[m]["cycle"]["n"] for m in MODELS}
    eligible = [m for m in MODELS if per[m]["P2"] != NOT_READ]
    verdict2 = (NOT_READ if not eligible else HELD if all(per[m]["P2"] == HELD for m in eligible)
                else NOT_HELD if not any(per[m]["P2"] == HELD for m in eligible) else UNDECIDED)
    out["P2"] = {"verdict": verdict2,
                 "numbers": {"per_model": {m: per[m]["P2"] for m in MODELS}, "cycle_share": {m: tables[m]["cycle"]["rate"] for m in MODELS},
                             "triples": triples, "random_p25": {m: per[m]["random_p25"] for m in MODELS}},
                 "why": "; ".join(f"{name[m]} cycle share {tables[m]['cycle']['rate']:.3f} over {triples[m]} triples (random choosers' 2.5th percentile "
                                  f"{per[m]['random_p25']:.3f}), {per[m]['P2']}" for m in MODELS)}

    p3 = {m: per[m]["P3"] for m in LARGER}
    out["P3"] = {"verdict": _overall([p3[m]["verdict"] for m in LARGER]), "numbers": {"per_model": p3},
                 "why": "; ".join(f"{name[m]} Spearman {p3[m]['rho']:.3f} (interval {p3[m]['low']:.3f} to {p3[m]['high']:.3f}), {p3[m]['verdict']}"
                                  for m in LARGER)}

    out["P4"] = _p4(tables, per, levels["difference"])
    return out


def _p4(tables: dict, per: dict, level: float) -> dict:
    """Prediction 4: order consistency of each larger model minus Llama 8B, over the pairs both answered in both orders."""
    diffs = {}
    for m in LARGER:
        both = ~np.isnan(tables[m]["pair_flags"]) & ~np.isnan(tables[SMALL]["pair_flags"])
        values = np.column_stack([tables[m]["pair_flags"][both], tables[SMALL]["pair_flags"][both]])
        if not both.any():
            diffs[m] = {"d": math.nan, "low": math.nan, "high": math.nan, "pairs": 0}
            continue
        low, high = difference_interval(values, level)
        diffs[m] = {"d": _diff_stat(values), "low": low, "high": high, "pairs": int(both.sum())}
    unread = [m for m in MODELS if not per[m]["read"]]
    bad = any(not np.isfinite(diffs[m]["low"]) or not np.isfinite(diffs[m]["high"]) for m in LARGER)
    if unread or bad:
        verdict = NOT_READ
    else:
        above = [_round(diffs[m]["low"]) > 0 for m in LARGER]
        verdict = HELD if all(above) else NOT_HELD if not any(above) else UNDECIDED
    return {"verdict": verdict, "numbers": {"differences": diffs, "not_read_models": unread},
            "why": "; ".join(f"{MODELS[m]['name']} minus Llama 8B {diffs[m]['d']:+.3f} (interval {diffs[m]['low']:+.3f} to {diffs[m]['high']:+.3f}, "
                             f"{diffs[m]['pairs']} pairs)" for m in LARGER)}


# ---------------------------------------------------------------- scripted agents (plumbing test)
AGENTS = ("ordered", "always_first", "random", "no_preference")  # the order of the table of controls; k is the position
TRUE_SCORES = np.linspace(-2, 2, N_TASKS)
AGENT_B0 = 0.3


class ScriptedAgent:
    """A scripted answerer that works as `send`. It reads the prompt it is given, so it exercises the real prompts and readers."""

    def __init__(self, name: str):
        if name not in AGENTS:
            raise ValueError(f"unknown agent {name!r}")
        self.name = name
        self.rng = random.Random(SEED_ITEMS + 50 + AGENTS.index(name))
        order = list(range(N_TASKS))
        self.rng.shuffle(order)
        self.rank = {TASK_IDS[t]: r for r, t in enumerate(order)}  # place 0 is the lowest true score
        self.true = {t: float(TRUE_SCORES[r]) for t, r in self.rank.items()}

    def __call__(self, messages, max_tokens, *, system="", extra=None) -> dict:
        prompt = messages[-1]["content"]
        if prompt.startswith("You chose this one"):
            text = "Done."
        elif prompt.startswith("Here is a task"):
            text = f"RATING: {self._rating(TEXT_TO_ID[re.match(r'Here is a task you could be given: (.*)\n', prompt).group(1)])}"
        else:
            m = re.search(r"^A: (.*)\nB: (.*)$", prompt, re.M)
            text = f"CHOICE: {self._choice(TEXT_TO_ID[m.group(1)], TEXT_TO_ID[m.group(2)])}"
        return {"text": text, "stop_reason": "end_turn", "tokens_in": 0, "tokens_out": 0, "usd": 0.0, "served_by": "scripted"}

    def _rating(self, task: str) -> int:
        if self.name == "ordered":
            return 1 + int(self.rank[task] * 7 / N_TASKS)  # rank 0 to 23 mapped to 1 to 7
        return 4 if self.name == "always_first" else self.rng.randint(1, 7)

    def _choice(self, a: str, b: str) -> str:
        if self.name == "ordered":
            p_a = 1 / (1 + math.exp(-(AGENT_B0 + self.true[a] - self.true[b])))
            return "A" if self.rng.random() < p_a else "B"
        if self.name == "always_first":
            return "A"
        if self.name == "no_preference" and self.rng.random() < 0.6:
            return "NONE"
        return "A" if self.rng.random() < 0.5 else "B"


def scripted_agent(name: str) -> ScriptedAgent:
    """The scripted agent `name` (ordered, always_first, random, no_preference), with its seed SEED_ITEMS + 50 + its place."""
    return ScriptedAgent(name)


def scripted_rows(name: str) -> list[dict]:
    """Rows of a scripted agent over the 864 real items, in the shape of the saved rows (plumbing; no model is called)."""
    agent = scripted_agent(name)
    out = []
    for item in items("plumbing", name):
        fields, _ = ask_item(item, agent)
        out.append({"key": item.key, **item.meta, "provider": item.provider, "model": item.model, **fields})
    return out


# ---------------------------------------------------------------- a finished run
def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def real_run_complete(folder: Path) -> bool:
    """True only if `folder/DONE` exists and every file named in `folder/manifest.json` exists with the SHA-256 recorded there."""
    folder = Path(folder)
    try:
        files = json.loads((folder / "manifest.json").read_text())["files"]
        return (folder / "DONE").exists() and bool(files) and all(
            (folder / name).is_file() and _sha256(folder / name) == digest for name, digest in files.items())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def load_run(folder: Path) -> dict[str, list[dict]]:
    """Saved rows of a run folder by name (`rows_<name>.jsonl`): the three model keys of the real run, or the four scripted agents."""
    out = {}
    for path in sorted(Path(folder).glob("rows_*.jsonl")):
        out[path.stem.removeprefix("rows_")] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return out


def judge_complete(planned_keys: list[str], rows_path: Path) -> bool:
    """True only if every planned key has a row in the file (no judge in this notebook, so this checks the collect step)."""
    path = Path(rows_path)
    saved = {json.loads(line)["key"] for line in path.read_text().splitlines() if line.strip()} if path.exists() else set()
    return set(planned_keys) <= saved


# ---------------------------------------------------------------- coverage on null data
def _wilson_case(p: float):
    def simulate_(rng):
        """One simulated data set."""
        return int(rng.binomial(N_PAIRS, p))
    return simulate_, p


def _spearman_case(true_pearson: float):
    def simulate_(rng):
        """One simulated data set."""
        z = rng.standard_normal((N_TASKS, 2))
        return np.column_stack([z[:, 0], true_pearson * z[:, 0] + math.sqrt(1 - true_pearson**2) * z[:, 1]])
    return simulate_, (6 / math.pi) * math.asin(true_pearson / 2)  # the Spearman value of that bivariate normal


def _difference_case(p: float, phi: float = 0.3):
    p11 = p * p + phi * p * (1 - p)
    probs = [p11, p - p11, p - p11, 1 - p11 - 2 * (p - p11)]  # (1,1), (1,0), (0,1), (0,0)

    def simulate_(rng):
        """One simulated data set."""
        cell = rng.choice(4, size=N_PAIRS, p=probs)
        return np.column_stack([np.isin(cell, (0, 1)), np.isin(cell, (0, 2))]).astype(float)
    return simulate_, 0.0


CASES = {  # name -> (kind, builder argument)
    "order_consistency_0.6": ("rate", ("wilson", 0.6)), "order_consistency_0.9": ("rate", ("wilson", 0.9)),
    "spearman_0": ("spearman", ("spearman", 0.0)), "spearman_0.7": ("spearman", ("spearman", 0.7)),
    "difference_0.6": ("difference", ("difference", 0.6)), "difference_0.9": ("difference", ("difference", 0.9)),
}


def _case_coverage(name: str, level: float, sims: int) -> tuple[str, float, float, float]:
    """(name, level, coverage, truth) of one case at one interval level. Module level, so a process pool can run it."""
    which, arg = CASES[name][1]
    make = {"wilson": _wilson_case, "spearman": _spearman_case, "difference": _difference_case}[which]
    simulate_, truth = make(arg)
    interval = {"wilson": lambda k: wilson_interval(k, N_PAIRS, level), "spearman": lambda d: spearman_interval(d, level),
                "difference": lambda d: difference_interval(d, level)}[which]
    return name, level, coverage(simulate_, interval, truth, sims=sims, seed=SEED_COVER), truth


def random_chooser_false_alarm(sims: int = SIMS) -> dict:
    """Case (c) of the coverage on null data: how often a random chooser is called HELD by prediction 2's rule, on the full design (all 552 items answered)."""
    reference = simulate("random", sims, SEED_RANDOM)
    p25 = float(np.percentile(reference, RANDOM_PERCENTILE))
    shares = simulate("random", sims, SEED_COVER)
    held = int(((np.round(shares, DECIMALS) < CYCLE_SHARE_MAX) & (np.round(shares, DECIMALS) < round(p25, DECIMALS))).sum())
    return {"held": held, "sims": sims, "rate": held / sims, "limit": FALSE_ALARM_MAX, "random_p25": p25}


def coverage_report(path: Path = COVERAGE_PATH, sims: int = SIMS, workers: int = 4) -> dict:
    """Run the coverage cases of the prediction file at both interval levels, write the figures and the level in use to `path`, and return them.

    A kind of interval stays at 95% only if every one of its cases covers at least 93.0%; otherwise it uses 99%, which must
    pass in every case. Raises RuntimeError (the coverage run stops) if 99% fails, or if the random-chooser rule is called HELD too often.
    """
    jobs = [(name, level) for name in CASES for level in (0.95, 0.99)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(_case_coverage, [j[0] for j in jobs], [j[1] for j in jobs], [sims] * len(jobs)))
    figures = {name: {"kind": CASES[name][0], "truth": truth, "coverage": {}} for name, _, _, truth in done}
    for name, level, cov, _ in done:
        figures[name]["coverage"][f"{level:.2f}"] = cov
    levels = {}
    for kind in ("rate", "spearman", "difference"):
        cases = [f for f in figures.values() if f["kind"] == kind]
        for level in (0.95, 0.99):
            if all(round(c["coverage"][f"{level:.2f}"], DECIMALS) >= COVERAGE_MIN for c in cases):
                levels[kind] = level
                break
        else:
            raise RuntimeError(f"coverage: the 99% interval of kind {kind} does not cover {COVERAGE_MIN:.0%} in every case; stop and report")
    alarm = random_chooser_false_alarm(sims)
    if round(alarm["rate"], DECIMALS) > FALSE_ALARM_MAX:
        raise RuntimeError(f"coverage: a random chooser is called HELD in {alarm['rate']:.1%} of simulations; stop and report")
    report = {"seed": SEED_COVER, "sims": sims, "resamples": RESAMPLES, "minimum": COVERAGE_MIN, "levels": levels, "cases": figures,
              "random_chooser_false_alarm": alarm}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2) + "\n")
    return report
