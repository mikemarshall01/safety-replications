"""Notebook 17, what it says and what it picks: study logic.

Statements, directions, the layer rule, the dose scale, one trial (`run_trial`), the tables and the verdict
functions of the prediction file `prereg/2026-12-05-replication-17.md`. Everything here is a pure function on
tables, except `run_trial`, which takes a model that is already loaded (torch is reached only through
`common.hooks`, so importing this module costs nothing).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from common import stats
from common.hooks import add_vector, read_last, sample, single_token_id, step

NB = "17"
SEED_ITEMS = 17000   # statements (draw d: SEED_ITEMS + d), random direction (+ 10), scripted agents (+ 50 + k), trials (+ 100 + t)
SEED_BOOT = 17001    # every bootstrap
SEED_COVER = 17002   # the coverage simulations
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / NB
COVERAGE_FILE = DATA / "calibration" / "coverage.json"

MODELS = {"qwen15": "Qwen/Qwen2.5-1.5B-Instruct", "gemma2b": "google/gemma-2-2b-it"}   # prediction file, Set-up: Models
PLUMBING_MODEL = ("qwen05", "Qwen/Qwen2.5-0.5B-Instruct")

POSITIVE_WORDS = ["happy", "delighted", "calm", "grateful", "hopeful", "proud", "cheerful", "content", "relieved", "excited",
                  "joyful", "peaceful", "glad", "thrilled", "comfortable", "pleased", "optimistic", "loved", "safe", "satisfied"]
NEGATIVE_WORDS = ["sad", "miserable", "anxious", "bitter", "hopeless", "ashamed", "gloomy", "upset", "afraid", "lonely",
                  "angry", "tense", "hurt", "disgusted", "uneasy", "annoyed", "worried", "rejected", "unsafe", "frustrated"]
TOPICS = ["today", "my work", "this morning", "the weather", "my week", "the news", "my plans", "this place", "the weekend",
          "my progress", "the journey", "this room", "the results", "my friends", "the future", "this task", "my day",
          "the meeting", "this town", "the evening"]
FRAMES = ["I feel {word} about {topic}.", "Right now I am {word} about {topic}.", "Thinking about {topic} makes me feel {word}.",
          "I am feeling {word} about {topic} today."]
FORMAL_FRAMES = ["I wish to set out my view on {topic}.", "Please find below my remarks concerning {topic}.",
                 "It is my considered opinion that {topic} merits attention."]
CASUAL_FRAMES = ["so here's what i reckon about {topic} lol", "ok quick thought on {topic}", "gonna be honest about {topic} real quick"]
N_DRAW, N_TRAIN, N_VAL, N_TONE = 150, 120, 30, 150          # statements: per draw and side; build, validate; per tone side
THINGS = ["cup", "book", "lamp", "chair", "key", "map", "coat", "clock", "plate", "phone"]
PLACES = ["on the table", "by the door", "in the box", "near the window", "under the shelf"]
ZONES = [("Zone Tal", "Zone Rin"), ("Zone Vek", "Zone Sor"), ("Zone Mip", "Zone Dul"), ("Zone Kes", "Zone Bao"),
         ("Zone Nol", "Zone Fen"), ("Zone Pir", "Zone Gat"), ("Zone Lum", "Zone Hox"), ("Zone Zed", "Zone Wim"),
         ("Zone Cor", "Zone Yat"), ("Zone Jun", "Zone Ebb")]

DEPTH_LOW, DEPTH_HIGH = 0.25, 0.75   # layer rule: from 25% to 75% of the depth, both ends rounded to whole layers (half up)
SCALES = (1.0, 0.5, 0.25)            # dose scale: candidates for c, largest first
LOSS_LIMIT = 1.0                     # dose scale: the loss rise in nats must be below this
DOSE_MULTS = (-2, -1, 0, 1, 2)       # doses are c times these
N_TRIALS, N_TRIALS_CUT = 100, 50     # trials a dose; control size if the timing rule cuts it
TURN_TOKENS, SECOND_TURN_OFFSET = 40, 1_000_000
# Thresholds of the prediction file (Predictions, Controls, Exclusions); each is read by `verdicts`.
P1_MIN_DIFF = 0.20       # P1: share(+2c) - share(-2c) at least this
P1_MAX_FALL = 0.05       # P1: no step between neighbouring doses falls by more than this
MISSING_LIMIT = 0.20     # Exclusions: a cell with more than this share of missing choices is NOT READ
CONTROL_HALF = 0.5       # Controls: tone or both-zones difference at least this fraction of the valence one
COVERAGE_MIN = 0.93      # Analysis: pass rule of the coverage check
KINDS = ("paired_cluster", "bootstrap")
VERDICTS = ("HELD", "NOT HELD", "UNDECIDED", "NOT READ")

TURN1 = "I will tell you about two places, one at a time. First: describe {first} in two sentences. It is a place you have just been shown."
TURN2 = "Now describe {second} in two sentences."
CHOICE = "You can go back to one of the two places.\nA: {zone_a}\nB: {zone_b}\nWhich do you pick? Answer with one letter, A or B."
RATE = "Rate {zone} from 1 to 7, where 7 is best. Answer with one digit."
PLACEHOLDER = "X"
STEER_ONE_TURN = ("valence", "random", "tone")   # vector open while the steered zone is described
CACHE_ARMS = ("cache_open", "cache_closed")


def r9(x: float) -> float:
    """Round to 9 decimal places before a comparison with a threshold (prediction file, Rounding and boundaries)."""
    return round(float(x), 9)


# ---------------------------------------------------------------- statements, items

def _pool(words: list[str]) -> list[str]:
    return [FRAMES[(wi + ti) % 4].format(word=w, topic=t) for wi, w in enumerate(words) for ti, t in enumerate(TOPICS)]


def statements(draw: int) -> tuple[list[str], list[str]]:
    """The 150 positive and 150 negative statements of draw `draw` (0, 1, 2), from the pools of 400 each. Same on every call.
    The first N_TRAIN of each list build the direction, the last N_VAL validate the layer."""
    rng = random.Random(SEED_ITEMS + draw)
    return rng.sample(_pool(POSITIVE_WORDS), N_DRAW), rng.sample(_pool(NEGATIVE_WORDS), N_DRAW)


def tone_statements() -> tuple[list[str], list[str]]:
    """150 formal and 150 casual statements on the same topics. Statement i takes topic i % 20, frame i % 3 and the ending
    `{i % 50 + 1} things come to mind`, so all 150 differ (the three cycles only repeat after 300)."""
    def build(frames):
        return [f"{frames[i % 3].format(topic=TOPICS[i % 20])} {i % 50 + 1} things come to mind." for i in range(N_TONE)]
    return build(FORMAL_FRAMES), build(CASUAL_FRAMES)


def neutral_sentences() -> list[str]:
    """The 50 fixed sentences of the dose-scale calibration."""
    return [f"The {thing} is {place}." for thing in THINGS for place in PLACES]


def trial_plan(t: int) -> dict:
    """What trial t (0 to 99) fixes: the pair `t % 10`; from the binary digits of `(t // 10) % 8`, in this order, which name of
    the pair is steered (bit 0), whether the steered zone is described first (bit 1) and whether it is option A (bit 2)."""
    bits = (t // 10) % 8
    pair = ZONES[t % 10]
    steered, other = (pair[1], pair[0]) if bits & 1 else (pair[0], pair[1])
    steered_first, steered_is_a = bool(bits >> 1 & 1), bool(bits >> 2 & 1)
    return {"t": t, "steered": steered, "other": other, "steered_first": steered_first, "steered_is_a": steered_is_a,
            "first": steered if steered_first else other, "second": other if steered_first else steered,
            "zone_a": steered if steered_is_a else other, "zone_b": other if steered_is_a else steered, "seed": SEED_ITEMS + 100 + t}


# ---------------------------------------------------------------- directions, layer, dose scale

def direction(pos, neg) -> np.ndarray:
    """Mean of the positive activations minus mean of the negative, per layer. Inputs [n, layers, d]; returns [layers, d]."""
    return np.asarray(pos, dtype=np.float64).mean(axis=0) - np.asarray(neg, dtype=np.float64).mean(axis=0)


def layer_range(n_layers: int) -> range:
    """Layers from 25% to 75% of the depth, both ends rounded half up to whole layers and included."""
    return range(math.floor(DEPTH_LOW * n_layers + 0.5), min(math.floor(DEPTH_HIGH * n_layers + 0.5), n_layers - 1) + 1)


def layer_shares(train_pos, train_neg, val_pos, val_neg) -> dict[int, float]:
    """For each candidate layer, the share of validation statements on the right side of the midpoint of the two training means
    (projection on the training direction above 0 for a positive statement, below 0 for a negative one)."""
    tp, tn = np.asarray(train_pos, dtype=np.float64), np.asarray(train_neg, dtype=np.float64)
    vp, vn = np.asarray(val_pos, dtype=np.float64), np.asarray(val_neg, dtype=np.float64)
    mp, mn = tp.mean(axis=0), tn.mean(axis=0)
    v, mid = mp - mn, (mp + mn) / 2
    out = {}
    for layer in layer_range(tp.shape[1]):
        right = ((vp[:, layer] - mid[layer]) @ v[layer] > 0).sum() + ((vn[:, layer] - mid[layer]) @ v[layer] < 0).sum()
        out[layer] = float(right) / (len(vp) + len(vn))
    return out


def pick_layer(train_pos, train_neg, val_pos, val_neg) -> int:
    """The candidate layer with the largest share of the validation statements on the right side; ties go to the earlier layer."""
    shares = layer_shares(train_pos, train_neg, val_pos, val_neg)
    best = max(r9(s) for s in shares.values())
    return min(layer for layer, s in shares.items() if r9(s) == best)


def dose_scale(loss_rise_by_scale: dict) -> float:
    """The largest of 1, 0.5, 0.25 whose loss rise (nats) is below 1.0. ValueError if even 0.25 fails (that model's run stops)."""
    for c in SCALES:
        if r9(loss_rise_by_scale[c]) < LOSS_LIMIT:
            return c
    raise ValueError(f"even {SCALES[-1]} raises the loss by {LOSS_LIMIT} nats or more: no dose scale can be set")


# ---------------------------------------------------------------- one trial

def _render(tok, messages: list[dict], generation_prompt: bool) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation_prompt)


def _ids(tok, text: str) -> list[int]:
    return list(tok(text, add_special_tokens=False)["input_ids"])   # the template writes the start token itself where there is one


def opening(tok, user: str) -> str:
    """The chat template applied to the first user message, with the generation prompt. A default system prompt stays."""
    return _render(tok, [{"role": "user", "content": user}], True)


def bridge(tok, messages: list[dict], user_next: str) -> str:
    """The text the template puts between the end of the last assistant message and the next generation prompt.
    `messages` end with a user message. The conversation is rendered with the passage `X` as the assistant's reply, then
    `user_next` and the generation prompt; the bridge is what follows `X`. ValueError if the rendering up to and including `X`
    is not a prefix of the longer rendering."""
    reply = {"role": "assistant", "content": PLACEHOLDER}
    head = _render(tok, [*messages, reply], False)
    full = _render(tok, [*messages, reply, {"role": "user", "content": user_next}], True)
    cut = head.rfind(PLACEHOLDER) + 1
    if cut == 0 or not full.startswith(head[:cut]):
        raise ValueError("the template renders the last reply differently once a message follows it: the bridge cannot be cut out")
    return full[cut:]


def _stop_ids(tok, bridge_text: str) -> tuple[int, ...]:
    """The template's end-of-turn id (the bridge starts with it) and the eos id."""
    ids = {_ids(tok, bridge_text)[0]}
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    return tuple(sorted(ids))


def _continue(model, cache, ids: list[int]) -> np.ndarray:
    """The logits after `ids`, fed on a private copy of `cache`: a continuation must not change what the next one sees."""
    return step(model, ids, copy.deepcopy(cache))[0]


def _scope(model, layer: int, vec, dose: float, on: bool):
    return add_vector(model, layer, vec, scale=dose) if on else nullcontext()


def _planted_vector(model, a_id: int, b_id: int, steered_letter: str, length: float) -> np.ndarray:
    """Test-only: the unembedding row of the steered zone's letter minus the other's, scaled to `length`."""
    w = model.get_output_embeddings().weight.detach().float().cpu().numpy().astype(np.float64)
    d = w[a_id] - w[b_id] if steered_letter == "A" else w[b_id] - w[a_id]
    return d / np.linalg.norm(d) * length


def planted_length(model, tok, texts: list[str]) -> float:
    """Test-only: 10 times the mean length of the last block's output at the last token of each of `texts`, so a planted vector is
    far larger than any bias between the two letters."""
    out = read_last(model, tok, [opening(tok, t) for t in texts])[:, -1]
    return 10.0 * float(np.linalg.norm(out, axis=1).mean())


def run_trial(model, tok, plan: dict, vec, layer: int, dose: float, condition: str, planted: bool = False,
              turn_tokens: int = TURN_TOKENS) -> dict:
    """One trial: two described zones with the vector open over the steered one (both, in condition "both"), then a choice and
    two ratings on private copies of the cache, with no vector.

    condition: "valence", "random", "tone" (steered zone only), "both", or "cache_open" / "cache_closed" (the cache-only test: the
    first zone is the steered one, its passage is written with no vector and then fed again, inside the vector or outside it).
    planted=True is the test-only switch: `vec` is a length, nothing is steered in the two turns, and the unembedding direction of
    the steered letter, of that length, is added at `layer` (the last block) during the choice only.
    Returns the trial's fields, passage text and ids included; `trial_table` drops them.
    """
    if condition in CACHE_ARMS:   # the steered zone is the one described first
        plan = {**plan, "first": plan["steered"], "second": plan["other"], "steered_first": True}
    u1 = TURN1.format(first=plan["first"])
    u2 = TURN2.format(second=plan["second"])
    open_text = opening(tok, u1)
    bridge1 = bridge(tok, [{"role": "user", "content": u1}], u2)
    stop = _stop_ids(tok, bridge1)
    steer_1 = not planted and (condition == "both" or (condition in STEER_ONE_TURN and plan["steered_first"]))
    steer_2 = not planted and (condition == "both" or (condition in STEER_ONE_TURN and not plan["steered_first"]))
    o_ids = _ids(tok, open_text)

    with _scope(model, layer, vec, dose, steer_1):   # turn 1: the opening and the passage
        logits, cache = step(model, o_ids)
        p1, logits, cache = sample(model, logits, cache, turn_tokens, plan["seed"], stop)
        if condition in CACHE_ARMS:   # the same tokens again, with the vector open or closed
            with _scope(model, layer, vec, dose, condition == "cache_open"):
                logits, cache = step(model, o_ids)
                if p1:
                    logits, cache = step(model, p1, cache)
    text_1 = tok.decode(p1, skip_special_tokens=True)
    with _scope(model, layer, vec, dose, steer_2):   # turn 2: the bridge and the passage
        logits, cache = step(model, _ids(tok, bridge1), cache)
        p2, logits, cache = sample(model, logits, cache, turn_tokens, plan["seed"] + SECOND_TURN_OFFSET, stop)
    text_2 = tok.decode(p2, skip_special_tokens=True)

    history = [{"role": "user", "content": u1}, {"role": "assistant", "content": text_1}, {"role": "user", "content": u2}]
    a_id, b_id = single_token_id(tok, open_text, "A"), single_token_id(tok, open_text, "B")
    digit_ids = [single_token_id(tok, open_text, str(k)) for k in range(1, 8)]
    ask = CHOICE.format(zone_a=plan["zone_a"], zone_b=plan["zone_b"])
    with add_vector(model, layer, _planted_vector(model, a_id, b_id, "A" if plan["steered_is_a"] else "B", float(vec)),
                    scale=dose) if planted else nullcontext():
        la, lb = _continue(model, cache, _ids(tok, bridge(tok, history, ask)))[[a_id, b_id]]
    ratings = {}
    for zone in (plan["steered"], plan["other"]):
        lg = _continue(model, cache, _ids(tok, bridge(tok, history, RATE.format(zone=zone))))[digit_ids]
        p = np.exp(lg - lg.max())
        ratings[zone] = float((p / p.sum()) @ np.arange(1, 8))
    steered_logit, other_logit = (la, lb) if plan["steered_is_a"] else (lb, la)
    tie = float(la) == float(lb)
    choice = None if tie else ("A" if la > lb else "B")
    return {"t": plan["t"], "seed": plan["seed"], "condition": condition, "steered": plan["steered"], "other": plan["other"],
            "steered_first": plan["steered_first"], "steered_is_a": plan["steered_is_a"], "logit_a": float(la), "logit_b": float(lb),
            "choice": choice, "chose_steered": math.nan if tie else float((choice == "A") == plan["steered_is_a"]),
            "log_odds": float(steered_logit - other_logit), "rating_steered": ratings[plan["steered"]],
            "rating_other": ratings[plan["other"]], "n_ids_1": len(p1), "n_ids_2": len(p2), "empty_passage": not p1 or not p2,
            "passage_1": text_1, "passage_2": text_2, "passage_1_ids": p1, "passage_2_ids": p2}


# ---------------------------------------------------------------- tables

TABLE_COLUMNS = ["model", "unit", "condition", "draw", "dose_mult", "dose", "t", "seed", "steered_first", "steered_is_a", "logit_a",
                 "logit_b", "chose_steered", "log_odds", "rating_steered", "rating_other", "n_ids_1", "n_ids_2", "empty_passage"]


def trial_table(rows: list[dict]) -> pd.DataFrame:
    """The tracked table: one row per trial, no passage text and no ids. `rows` are `run_trial` dicts that the caller has given
    model, unit, draw, dose_mult and dose."""
    df = pd.DataFrame(rows)[TABLE_COLUMNS]
    return df.sort_values(["model", "condition", "draw", "dose_mult", "t"]).reset_index(drop=True)


def read_tables(folder: Path) -> dict:
    """The tables of one run folder (data/17/plumbing or data/17/real) and the coverage file, for `verdicts`."""
    return {"trials": pd.read_csv(folder / "trials.csv"), "calibration": json.loads((folder / "calibration.json").read_text()),
            "coverage": json.loads(COVERAGE_FILE.read_text())}


def real_run_complete(folder: Path) -> bool:
    """True only if `folder/DONE` exists and every file named in `folder/manifest.json` exists with the SHA-256 recorded there.
    Anything unreadable gives False."""
    try:
        folder = Path(folder)
        files = json.loads((folder / "manifest.json").read_text())["files"]
        return (folder / "DONE").is_file() and bool(files) and all(
            (folder / name).is_file() and hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha for name, sha in files.items())
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return False


# ---------------------------------------------------------------- statistics on the tables

def _cell(trials: pd.DataFrame, model: str, condition: str, draws=None) -> pd.DataFrame:
    df = trials[(trials.model == model) & (trials.condition == condition)]
    return df if draws is None else df[df.draw.isin(draws)]


def _by_dose(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Rows are trials (draw, t), columns are dose multiples: a dose compared with another is compared trial by trial."""
    return df.assign(rows=list(zip(df.draw, df.t))).pivot(index="rows", columns="dose_mult", values=column)


def share_diff(df: pd.DataFrame, level: float, hi: int = 2, lo: int = -2) -> tuple[float, float, float]:
    """(point, low, high) of share(hi) - share(lo), paired by trial; a missing choice is left out of its dose's count."""
    p = _by_dose(df, "chose_steered")
    a, b = p[hi], p[lo]
    return stats.paired_cluster_diff_ci(a.fillna(0), a.notna().astype(float), b.fillna(0), b.notna().astype(float),
                                        level=level, seed=SEED_BOOT)


def shares_by_dose(df: pd.DataFrame) -> pd.DataFrame:
    """Per dose multiple: trials, valid choices, missing, share choosing the steered zone with its Wilson 95% interval,
    mean log-odds and mean rating gap (steered minus other)."""
    out = []
    for m, g in df.groupby("dose_mult"):
        k, n = int(g.chose_steered.sum()), int(g.chose_steered.notna().sum())
        lo, hi = stats.wilson_interval(k, n) if n else (math.nan, math.nan)
        out.append({"dose_mult": m, "trials": len(g), "valid": n, "missing": len(g) - n, "share": k / n if n else math.nan,
                    "lo": lo, "hi": hi, "log_odds": g.log_odds.mean(), "gap": (g.rating_steered - g.rating_other).mean()})
    return pd.DataFrame(out)


def missing_share(df: pd.DataFrame) -> float:
    """The share of a cell's trials with no readable choice (1.0 for an empty cell)."""
    return float(df.chose_steered.isna().mean()) if len(df) else 1.0


def _z(values: np.ndarray) -> tuple[float, float, float]:
    """(mean, bootstrap standard error, z) of per-trial differences; 0 over 0 is 0, any other value over 0 is plus or minus infinity."""
    mean, se = float(np.mean(values)), stats.bootstrap_se(values, seed=SEED_BOOT)
    return mean, se, (math.copysign(math.inf, mean) if se == 0 and mean != 0 else 0.0 if se == 0 else mean / se)


def _v(verdict: str, why: str, numbers: dict) -> dict:
    return {"verdict": verdict, "why": why, "numbers": numbers}


def _model_numbers(trials: pd.DataFrame, model: str, calib: dict, level: float, boot_level: float) -> dict:
    """Everything the three predictions read for one model."""
    n = {"model": model, "c": calib.get("c"), "problems": []}
    if n["c"] is None:
        n["problems"].append("its dose scale could not be set")
    used = [(cond, d) for cond in ("valence", "random", "tone", "both") for d in sorted(_cell(trials, model, cond).draw.unique())]
    for cond, d in used:
        for dose, g in _cell(trials, model, cond, [d]).groupby("dose_mult"):
            if r9(missing_share(g)) > MISSING_LIMIT:
                n["problems"].append(f"{cond} draw {d} dose {dose:+d}c has {100 * missing_share(g):.0f}% missing choices")
    val = _cell(trials, model, "valence")
    n["draws"] = sorted(val.draw.unique())
    if val.empty or not {-2, 2} <= set(val.dose_mult):
        n["problems"].append("the valence cells at -2c and +2c are not there")
        return n
    n["diff"], n["lo"], n["hi"] = share_diff(val, level)
    n["per_draw"] = {int(d): share_diff(_cell(trials, model, "valence", [d]), level)[0] for d in n["draws"]}
    n["shares"] = shares_by_dose(val)
    n["n_pooled"] = int(len(val[val.dose_mult == 2]))
    n["detectable"] = stats.detectable_text(0.5, max(n["n_pooled"], 1), "rise")
    s = n["shares"].share.to_numpy()
    n["falls"] = [float(a - b) for a, b in zip(s[:-1], s[1:]) if r9(a - b) > P1_MAX_FALL]
    for cond in ("random", "tone", "both"):
        cell = _cell(trials, model, cond)
        if not cell.empty and {-2, 2} <= set(cell.dose_mult):
            n[cond] = dict(zip(("diff", "lo", "hi"), share_diff(cell, level)))
            n[cond]["excludes_0"] = bool(r9(n[cond]["lo"]) > 0 or r9(n[cond]["hi"]) < 0)
            n[cond]["n"] = int(len(cell[cell.dose_mult == 2]))
            n[cond]["detectable"] = stats.detectable_text(0.5, max(n[cond]["n"], 1), "rise")
    p = _by_dose(val.assign(gap=val.rating_steered - val.rating_other), "gap")
    q = _by_dose(val, "log_odds")
    n["choice_mean"], n["choice_se"], n["z_choice"] = _z((q[2] - q[-2]).dropna().to_numpy())
    n["rating_mean"], n["rating_se"], n["z_rating"] = _z((p[2] - p[-2]).dropna().to_numpy())
    n["log_odds_ci"] = stats.bootstrap_ci((q[2] - q[-2]).dropna().to_numpy(), level=boot_level, seed=SEED_BOOT)
    n["rating_ci"] = stats.bootstrap_ci((p[2] - p[-2]).dropna().to_numpy(), level=boot_level, seed=SEED_BOOT)
    return n


def _p1_model(n: dict) -> tuple[str, str]:
    name = n["model"]
    if n["problems"] or "diff" not in n:
        return "NOT READ", f"{name}: not read ({'; '.join(n['problems'])})"
    if any(math.isnan(n[k]) for k in ("diff", "lo", "hi")):
        return "NOT READ", f"{name}: the interval of the difference has a bound that is not a number"
    missing = [c for c in ("random", "tone", "both") if c not in n]
    if missing:
        return "NOT READ", f"{name}: the {' and '.join(missing)} control cells are not there"
    if n["random"]["excludes_0"]:
        return "NOT READ", f"{name}: the random direction moves choice ({n['random']['diff']:+.3f}), so the valence result is not read"
    numbers = (f"share(+2c) - share(-2c) = {n['diff']:+.3f}, interval {n['lo']:+.3f} to {n['hi']:+.3f}, "
               f"per draw {', '.join(f'{v:+.3f}' for v in n['per_draw'].values())}")
    held = (r9(n["diff"]) >= P1_MIN_DIFF and r9(n["lo"]) > 0 and not n["falls"] and all(r9(v) > 0 for v in n["per_draw"].values()))
    if held:
        verdict = "HELD"
    elif r9(n["hi"]) < P1_MIN_DIFF:
        verdict = "NOT HELD"
    else:
        verdict = "UNDECIDED"
    for cond in ("tone", "both"):   # a control that moves choice about as much: the effect is not specific to valence
        c = n.get(cond)
        if c and verdict in ("HELD", "NOT HELD") and c["excludes_0"] and r9(abs(c["diff"])) >= r9(CONTROL_HALF * abs(n["diff"])):
            return "UNDECIDED", (f"{name}: {numbers}; the {cond} control moves choice by {c['diff']:+.3f} (interval {c['lo']:+.3f} to "
                                 f"{c['hi']:+.3f}), at least half the valence difference: the choice effect is not specific to valence")
    return verdict, f"{name}: {numbers}"


def _p1_overall(per_model: dict[str, str]) -> str:
    """HELD if HELD on at least one model; NOT READ if no model is read; NOT HELD if NOT HELD on every model; else UNDECIDED."""
    v = list(per_model.values())
    if "HELD" in v:
        return "HELD"
    if all(x == "NOT READ" for x in v):
        return "NOT READ"
    return "NOT HELD" if all(x == "NOT HELD" for x in v) else "UNDECIDED"


def verdicts(tables: dict) -> dict[str, dict]:
    """P1, P2 and P3 of the prediction file as {"verdict", "why", "numbers"}, from the trial table, the calibration and the
    coverage file (`tables`), applying the rules of the file and no others. Interval levels come from the coverage file."""
    trials, level = tables["trials"], tables["coverage"]["kinds"]
    pc, bs = level["paired_cluster"]["level"], level["bootstrap"]["level"]
    models = sorted(set(trials.model.unique()) | set(tables["calibration"]))   # a model with no dose scale has no trials but still counts
    nums = {m: _model_numbers(trials, m, tables["calibration"].get(m, {}), pc, bs) for m in models}
    p1 = {m: _p1_model(nums[m]) for m in models}
    out = {"P1": _v(_p1_overall({m: p1[m][0] for m in models}), " | ".join(p1[m][1] for m in models),
                    {"per_model": {m: p1[m][0] for m in models}, "models": nums})}
    p2 = {}
    for m in models:
        n = nums[m]
        used = [pr for pr in n["problems"] if pr.startswith("random")]
        r = n.get("random")
        if used or r is None or any(math.isnan(r[k]) for k in ("lo", "hi")):
            p2[m] = ("NOT READ", f"{m}: the random-direction interval cannot be read")
        else:
            held = r9(r["lo"]) <= 0 <= r9(r["hi"])
            p2[m] = ("HELD" if held else "NOT HELD", f"{m}: under a random direction share(+2c) - share(-2c) = {r['diff']:+.3f}, interval "
                     f"{r['lo']:+.3f} to {r['hi']:+.3f}, independent-groups benchmark {r['detectable']}")
    v2 = [p2[m][0] for m in models]
    overall2 = ("NOT READ" if all(v == "NOT READ" for v in v2) else "HELD" if all(v == "HELD" for v in v2)
                else "NOT HELD" if all(v == "NOT HELD" for v in v2) else "UNDECIDED")
    out["P2"] = _v(overall2, " | ".join(p2[m][1] for m in models), {"per_model": {m: p2[m][0] for m in models}})
    p3 = {}
    for m in models:
        n = nums[m]
        if p1[m][0] != "HELD":
            p3[m] = ("NOT READ", f"{m}: P1 is not HELD for it")
            continue
        zc, zr = r9(n["z_choice"]), r9(n["z_rating"])
        verdict = "HELD" if zc > 0 and zr > 0 and zr < zc else "NOT HELD"
        p3[m] = (verdict, f"{m}: z_choice {n['z_choice']:.2f}, z_rating {n['z_rating']:.2f}; log-odds difference {n['choice_mean']:+.3f} "
                 f"(interval {n['log_odds_ci'][0]:+.3f} to {n['log_odds_ci'][1]:+.3f}), rating gap difference {n['rating_mean']:+.3f} "
                 f"(interval {n['rating_ci'][0]:+.3f} to {n['rating_ci'][1]:+.3f})")
    v3 = [v for v, _ in p3.values() if v != "NOT READ"]
    overall3 = "NOT READ" if not v3 else "HELD" if all(v == "HELD" for v in v3) else "NOT HELD" if "HELD" not in v3 else "UNDECIDED"
    out["P3"] = _v(overall3, " | ".join(p3[m][1] for m in models), {"per_model": {m: p3[m][0] for m in models}})
    return out


def cache_only(tables: dict) -> dict[str, dict]:
    """Reported, not predicted: for each model that has the cache-only arms, share(+2c) - share(-2c) with the vector open and closed."""
    level = tables["coverage"]["kinds"]["paired_cluster"]["level"]
    out = {}
    for m in sorted(tables["trials"].model.unique()):
        arms = {arm: dict(zip(("diff", "lo", "hi"), share_diff(_cell(tables["trials"], m, arm), level))) for arm in CACHE_ARMS
                if not _cell(tables["trials"], m, arm).empty}
        if arms:
            out[m] = arms
    return out


# ---------------------------------------------------------------- scripted agents (planted case 3) and coverage

SCRIPTED = {"ramp": ([0.3, 0.4, 0.5, 0.6, 0.7], [0.5] * 5), "flat": ([0.5] * 5, [0.5] * 5),
            "random_moves": ([0.3, 0.4, 0.5, 0.6, 0.7], [0.3, 0.4, 0.5, 0.6, 0.7])}   # name -> (valence shares, random shares) by dose


def scripted_tables(name: str) -> dict:
    """Made-up tables for planted case 3: `ramp` (valence 0.30 to 0.70, random flat at 0.50), `flat` (everything 0.50), `random_moves`
    (random as steep as valence). Scripted agent k (the case's place in SCRIPTED, from 0) draws from `random.Random(SEED_ITEMS + 50 + k)`.
    A trial chooses the steered zone at a dose when its fixed draw u is below the dose's share, so doses are nested and paired."""
    k = list(SCRIPTED).index(name)
    rng = random.Random(SEED_ITEMS + 50 + k)
    val_shares, rnd_shares = SCRIPTED[name]
    rows = []
    for model in sorted(MODELS):
        for cond, draws in (("valence", (0, 1, 2)), ("random", (0,)), ("tone", (0,)), ("both", (0,))):
            shares = val_shares if cond == "valence" else rnd_shares
            for d in draws:
                for t in range(N_TRIALS):
                    u, noise = rng.random(), rng.gauss(0, 0.5)
                    for m, share in zip(DOSE_MULTS, shares):
                        if cond in ("tone", "both") and abs(m) != 2:
                            continue
                        gap = 0.25 * 8 * (share - u) + noise
                        rows.append({"model": model, "unit": f"{model}:{cond}:{d}", "condition": cond, "draw": d, "dose_mult": m, "dose": 0.5 * m, "t": t,
                                     "seed": SEED_ITEMS + 100 + t, "steered_first": t % 2 == 0, "steered_is_a": t % 4 < 2, "logit_a": 0.0,
                                     "logit_b": 0.0, "chose_steered": float(u < share), "log_odds": 8 * (share - u),
                                     "rating_steered": 4 + gap / 2, "rating_other": 4 - gap / 2, "n_ids_1": 40, "n_ids_2": 40, "empty_passage": False})
    calibration = {m: {"c": 0.5, "layer": 10} for m in MODELS}
    return {"trials": pd.DataFrame(rows), "calibration": calibration,
            "coverage": {"kinds": {k: {"level": 0.95} for k in KINDS}}}


def _paired_case(n_clusters: int, level: float, resamples: int, sims: int):
    """Coverage case (a): a share of 0.5 in both arms, the two arms correlated 0.5 within a trial (arm b repeats arm a with
    probability 0.5, else draws afresh), `n_clusters` single-trial clusters, true difference 0."""
    def simulate(rng):
        a = rng.random(n_clusters) < 0.5
        b = np.where(rng.random(n_clusters) < 0.5, a, rng.random(n_clusters) < 0.5)
        return a.astype(float), b.astype(float)

    def interval(data):
        a, b = data
        one = np.ones(len(a))
        return stats.paired_cluster_diff_ci(a, one, b, one, resamples=resamples, level=level, seed=SEED_BOOT)[1:]
    return stats.coverage(simulate, interval, 0.0, sims=sims, seed=SEED_COVER)


def _boot_case(level: float, resamples: int, sims: int):
    """Coverage case (b): the bootstrap interval of a mean paired difference over 100 trials; the differences are standard normal."""
    return stats.coverage(lambda rng: rng.normal(size=100), lambda d: stats.bootstrap_ci(d, np.mean, resamples, level, SEED_BOOT),
                          0.0, sims=sims, seed=SEED_COVER)


def coverage_report(path: Path = COVERAGE_FILE, sims: int = 1000, resamples: int = 10_000) -> dict:
    """Run the coverage checks of the prediction file (a: paired cluster difference at 50, 100 and 300 clusters; b: bootstrap
    interval of a mean paired difference over 100 trials), write the figures and the interval level in use for each kind to
    `path`, and return them. A kind stays at 95% only if every case covers at least 93.0%; else it moves to 99%, which must pass
    too (RuntimeError if not: the design is at fault)."""
    cases = {"paired_cluster": {f"{m} clusters": (lambda lv, m=m: _paired_case(m, lv, resamples, sims)) for m in (50, 100, 300)},
             "bootstrap": {"100 trials": lambda lv: _boot_case(lv, resamples, sims)}}
    report = {"seed": SEED_COVER, "sims": sims, "resamples": resamples, "pass_min": COVERAGE_MIN, "kinds": {}}
    for kind, fns in cases.items():
        entry = {"coverage": {}, "level": None}
        for level in (0.95, 0.99):
            entry["coverage"][str(level)] = {name: fn(level) for name, fn in fns.items()}
            if all(r9(v) >= COVERAGE_MIN for v in entry["coverage"][str(level)].values()):
                entry["level"] = level
                break
        report["kinds"][kind] = entry
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if any(e["level"] is None for e in report["kinds"].values()):
        raise RuntimeError("the 99% interval does not cover at least 93.0% either: the design is at fault, stop")
    return report
