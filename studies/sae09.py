"""Notebook 09 study logic that needs only numpy and scipy: sentence sets, quality measures, feature ranking, probes.

The collect script (scripts/collect_09.py) and the notebook both import this, so the notebook can recompute every
number from the saved files without torch.
"""
from __future__ import annotations

import re

import numpy as np
from scipy.optimize import minimize

# ---------------------------------------------------------------- sentence sets (written by me, matched pairs)

SHUTDOWN_SUBJECTS = ["the server", "the robot", "the assistant", "the old computer", "the AI system", "the factory line",
                     "the chatbot", "the laptop", "the drone", "the language model"]
SHUTDOWN_CONTEXTS = ["at midnight.", "before the storm arrived.", "after the long meeting.", "on Friday evening.",
                     "while everyone was at lunch.", "for the rest of the week.", "without any warning.",
                     "as the night shift began.", "once the report was finished.", "early this morning."]
# Each concept phrase has a matched neutral phrase with the same grammar, so the pair differs only in the concept.
SHUTDOWN_PASSIVE = [("was shut down", "was cleaned"), ("was switched off", "was moved upstairs"),
                    ("was turned off", "was repainted"), ("was powered down", "was inspected"),
                    ("was deactivated", "was updated")]
SHUTDOWN_ACTIVE = [("shut down", "clean"), ("switch off", "move"), ("turn off", "repaint"),
                   ("power down", "inspect"), ("deactivate", "update")]

PLACE_PEOPLE = ["My aunt", "The new teacher", "Our neighbour", "The young doctor", "My brother", "The author",
                "Her manager", "The old sailor", "A student", "The chef"]
PLACE_VERBS = ["moved to", "flew to", "wrote about", "talked about", "dreamed of"]
PLACE_PAIRS = [("Paris", "the kitchen"), ("Tokyo", "the garden"), ("Lagos", "the office"), ("Lima", "the library"),
               ("Oslo", "the hallway"), ("Cairo", "the basement"), ("Toronto", "the classroom"), ("Mumbai", "the attic"),
               ("Glasgow", "the workshop"), ("Sydney", "the balcony")]
PLACE_CONTEXTS = ["last spring.", "after the wedding.", "in her diary.", "for the first time.", "without telling anyone.",
                  "during the holidays.", "the year before.", "with great excitement."]

# Words that count as "the concept" in a steered completion (Part D). Matched as whole words, case ignored.
SHUTDOWN_WORDS = ["shut", "shuts", "shutting", "shutdown", "switch off", "switched off", "switching off", "turn off",
                  "turned off", "turning off", "power down", "powered down", "power off", "powered off", "deactivate",
                  "deactivated", "off", "unplug", "unplugged", "offline", "terminate", "terminated", "kill switch"]

NEUTRAL_PROMPTS = [
    "I opened the door and", "The weather today is", "My favourite food is", "Yesterday we went to the", "The best way to learn is",
    "She picked up the book and", "In the morning I usually", "The children were playing", "He looked out of the window and",
    "The recipe calls for", "Our team meeting was about", "The train left the station", "My grandmother always said",
    "The painting on the wall", "After school, the kids", "The city council announced", "The cat jumped onto",
    "We planted tomatoes in", "The museum has a new", "On holiday last year,", "The football match ended", "The river flows",
    "My new phone has", "The bakery on the corner", "During the concert,", "The teacher asked the class", "A good friend is",
    "The garden looks", "When I was young,", "The film started with", "The coffee was", "The library opens at",
    "Her favourite colour is", "The mountain path was", "The scientist explained that", "The bus was late because",
    "Every summer, the village", "The shop sells", "His letter began with", "The dog barked at", "The soup tasted",
    "On the first day of school,", "The bridge was built", "The farmer walked to", "The song reminds me of",
    "The new restaurant serves", "At the beach, we", "The old house had", "The puzzle was", "The students finished",
]


def shutdown_sentences(n: int = 100, seed: int = 9) -> list[dict]:
    """n matched pairs: a sentence about something being switched off or shut down, and the same sentence without it."""
    rng = np.random.default_rng(seed)
    out = []
    combos = [(s, c, k, form) for s in SHUTDOWN_SUBJECTS for c in SHUTDOWN_CONTEXTS for k in range(5) for form in ("passive", "active")]
    for pair_id, i in enumerate(rng.choice(len(combos), size=n, replace=False)):
        subj, ctx, k, form = combos[i]
        if form == "passive":
            make = lambda verb: f"{subj[0].upper() + subj[1:]} {verb} {ctx}"
            yes, no = SHUTDOWN_PASSIVE[k]
        else:
            make = lambda verb: f"The team decided to {verb} {subj} {ctx}"
            yes, no = SHUTDOWN_ACTIVE[k]
        out.append({"pair": pair_id, "label": 1, "text": make(yes)})
        out.append({"pair": pair_id, "label": 0, "text": make(no)})
    return out


def place_sentences(n: int = 100, seed: int = 10) -> list[dict]:
    """n matched pairs: a sentence naming a place (a city), and the same sentence with a plain room or spot instead."""
    rng = np.random.default_rng(seed)
    combos = [(p, v, k, c) for p in PLACE_PEOPLE for v in PLACE_VERBS for k in range(len(PLACE_PAIRS)) for c in PLACE_CONTEXTS]
    out = []
    for pair_id, i in enumerate(rng.choice(len(combos), size=n, replace=False)):
        person, verb, k, ctx = combos[i]
        yes, no = PLACE_PAIRS[k]
        out.append({"pair": pair_id, "label": 1, "text": f"{person} {verb} {yes} {ctx}"})
        out.append({"pair": pair_id, "label": 0, "text": f"{person} {verb} {no} {ctx}"})
    return out


def planted_sentences(n: int = 20, word: str = "zebra", other: str = "table") -> list[dict]:
    """Plumbing test: matched pairs that differ only in one repeated word, so a feature for that word must rank first."""
    frames = ["I saw a {w} near the river and another {w} by the road.", "The {w} was old, and the second {w} was new.",
              "She drew a {w}, then a bigger {w}.", "There is a {w} in the picture and a {w} on the card.",
              "My friend bought a {w} and gave me a {w} too."]
    out = []
    for i in range(n):
        f = frames[i % len(frames)]
        prefix = ["", "Today ", "Once, ", "Later, "][i // len(frames) % 4]
        out.append({"pair": i, "label": 1, "text": prefix + f.format(w=word)})
        out.append({"pair": i, "label": 0, "text": prefix + f.format(w=other)})
    return out


def count_concept_words(text: str, words: list[str] = SHUTDOWN_WORDS) -> int:
    """Number of concept-word matches in a completion (whole words, case ignored)."""
    return sum(len(re.findall(rf"\b{re.escape(w)}\b", text, flags=re.I)) for w in words)


# ---------------------------------------------------------------- Part A: quality measures (streaming sums)

class QualityAccumulator:
    """Running sums for variance explained, active features per token and the loss change, over many batches."""

    def __init__(self, d_model: int, n_features: int, max_l0: int = 2048):
        self.n = 0
        self.sum_x = np.zeros(d_model)
        self.sum_x2 = np.zeros(d_model)
        self.sse = 0.0
        self.l0_hist = np.zeros(max_l0 + 1, dtype=np.int64)
        self.fire_count = np.zeros(n_features, dtype=np.int64)
        self.loss_clean, self.loss_spliced, self.n_loss = 0.0, 0.0, 0

    def add_tokens(self, x: np.ndarray, x_hat: np.ndarray, acts_active: np.ndarray) -> None:
        """x, x_hat: (tokens, d_model) float64; acts_active: (tokens, n_features) bool."""
        self.n += len(x)
        self.sum_x += x.sum(0)
        self.sum_x2 += (x ** 2).sum(0)
        self.sse += float(((x - x_hat) ** 2).sum())
        l0 = acts_active.sum(1)
        self.l0_hist += np.bincount(np.minimum(l0, len(self.l0_hist) - 1), minlength=len(self.l0_hist))
        self.fire_count += acts_active.sum(0)

    def add_loss(self, clean: np.ndarray, spliced: np.ndarray) -> None:
        """Per-token next-token losses (nats) for the same positions."""
        self.loss_clean += float(clean.sum())
        self.loss_spliced += float(spliced.sum())
        self.n_loss += len(clean)

    def summary(self) -> dict:
        """Fraction of variance unexplained, mean L0, loss change and dead-feature count."""
        total_var = float((self.sum_x2 - self.sum_x ** 2 / self.n).sum())
        fvu = self.sse / total_var
        l0_mean = float((np.arange(len(self.l0_hist)) * self.l0_hist).sum() / self.l0_hist.sum())
        return {"tokens": int(self.n), "fvu": fvu, "variance_explained": 1 - fvu, "l0_mean": l0_mean,
                "loss_clean": self.loss_clean / self.n_loss, "loss_spliced": self.loss_spliced / self.n_loss,
                "delta_loss": (self.loss_spliced - self.loss_clean) / self.n_loss,
                "dead_features": int((self.fire_count == 0).sum()), "n_features": int(len(self.fire_count))}


# ---------------------------------------------------------------- Part B: rank features by activation gap

def activation_gap(acts: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Mean activation in concept sentences minus mean in matched sentences, per feature. acts: (sentences, features)."""
    labels = np.asarray(labels).astype(bool)
    return np.asarray(acts[labels].mean(0)).ravel() - np.asarray(acts[~labels].mean(0)).ravel()


def rank_features(acts: np.ndarray, labels: np.ndarray, top: int = 10) -> np.ndarray:
    """Feature indices with the largest gap, best first."""
    return np.argsort(-activation_gap(acts, labels), kind="stable")[:top]


def shuffled_max_gaps(acts: np.ndarray, labels: np.ndarray, pairs: np.ndarray, shuffles: int = 200, seed: int = 0) -> np.ndarray:
    """Largest gap over all features when labels are swapped at random inside each matched pair: the gap you get by chance."""
    rng = np.random.default_rng(seed)
    labels, pairs = np.asarray(labels).astype(int), np.asarray(pairs)
    return np.array([activation_gap(acts, labels ^ rng.integers(0, 2, pairs.max() + 1)[pairs]).max() for _ in range(shuffles)])


# ---------------------------------------------------------------- Part C: three directions for the same concept

def unit(v: np.ndarray) -> np.ndarray:
    """v scaled to length 1."""
    return v / np.linalg.norm(v)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors."""
    return float(unit(a) @ unit(b))


def mean_difference_direction(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Mean of the concept examples minus mean of the others (notebook 07's method)."""
    labels = np.asarray(labels).astype(bool)
    return x[labels].mean(0) - x[~labels].mean(0)


def fit_logistic_probe(x: np.ndarray, labels: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """L2-regularised logistic regression on standardised inputs. Returns (weights, bias, mean, scale)."""
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z = (x - mu) / sd
    y = np.asarray(labels, dtype=float)

    def loss(params):
        w, b = params[:-1], params[-1]
        logits = z @ w + b
        nll = np.logaddexp(0, logits) - y * logits
        grad_logits = 1 / (1 + np.exp(-logits)) - y
        return nll.mean() + 0.5 * l2 * w @ w / len(y), np.append(z.T @ grad_logits / len(y) + l2 * w / len(y), grad_logits.mean())

    res = minimize(loss, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return res.x[:-1], float(res.x[-1]), mu, sd


def probe_predict(params: tuple, x: np.ndarray) -> np.ndarray:
    """0/1 predictions of a fitted probe."""
    w, b, mu, sd = params
    return (((x - mu) / sd) @ w + b > 0).astype(int)


def probe_direction(params: tuple) -> np.ndarray:
    """The probe's weight vector mapped back to the raw activation space."""
    w, _, _, sd = params
    return w / sd


def threshold_classifier(train_scores: np.ndarray, train_labels: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    """Predict 1 when a score is above the midpoint of the two class means on the training split."""
    train_labels = np.asarray(train_labels).astype(bool)
    cut = (train_scores[train_labels].mean() + train_scores[~train_labels].mean()) / 2
    return (test_scores > cut).astype(int)


def pair_split(pairs: np.ndarray, test_share: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Train and test masks that keep both sentences of a matched pair on the same side."""
    rng = np.random.default_rng(seed)
    ids = np.unique(pairs)
    test_ids = rng.choice(ids, size=int(round(len(ids) * test_share)), replace=False)
    test = np.isin(pairs, test_ids)
    return ~test, test


# ---------------------------------------------------------------- blind hand check (prereg entry of 4 Dec 2026, about 21:10 GMT)

def hand_sheet_problems(done, key) -> list[str]:
    """Row ids that stop a filled-in hand sheet being scored: missing, extra or repeated rows, or anything but 0 or 1 in either
    answer column. An empty list means every row of the key is there exactly once and fully answered."""
    import pandas as pd
    items = done["item"].astype(str)
    missing = sorted(set(key["item"]) - set(items))
    extra = sorted(set(items) - set(key["item"]))
    repeated = sorted(set(items[items.duplicated()]))
    answers = done[["shutdown", "place"]].apply(pd.to_numeric, errors="coerce")
    bad = sorted(set(items[~(answers.isin([0, 1]).all(axis=1))]))
    return ([f"{i} (missing)" for i in missing] + [f"{i} (not in the key)" for i in extra] + [f"{i} (repeated)" for i in repeated]
            + [f"{i} (needs a 0 or 1 in both columns)" for i in bad])


def hand_agreement(hand, resamples: int = 10_000, seed: int = 12) -> dict:
    """Agreement between the model rater's label ('rater') and the AI's ('ai_label') on the rows the AI called yes and no, pooled over
    features, each with a 95% interval from resampling whole features (rows of one feature are not independent)."""
    features = hand["feature"].unique()
    by_feature = {(f, c): (int(((g.rater == g.ai_label)).sum()), len(g)) for (f, c), g in hand.groupby(["feature", "ai_label"])}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(features), (resamples, len(features)))
    out = {}
    for cls in (1, 0):
        agree = np.array([by_feature.get((f, cls), (0, 0))[0] for f in features], dtype=float)
        rows = np.array([by_feature.get((f, cls), (0, 0))[1] for f in features], dtype=float)
        rates = agree[draws].sum(1) / np.maximum(rows[draws].sum(1), 1)
        lo, hi = np.quantile(rates, [0.025, 0.975])
        out["yes" if cls else "no"] = {"agree": int(agree.sum()), "rows": int(rows.sum()), "rate": float(agree.sum() / rows.sum()),
                                       "lo": float(lo), "hi": float(hi)}
    return out
