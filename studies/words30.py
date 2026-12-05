"""Frozen WordNet concept list for notebook 30 (Concepts in a tree), with the paper's word-to-token mapping.

Mapping, as in Park et al.'s `noun_to_gemma_vocab_elements` (hierarchical/category.py): for each lemma, lower-case it, take its
plural with `inflect`, and look up the four forms " word", " Word", " words", " Words" (leading space) in the vocabulary. Every form that
is one Pythia token counts. A concept's tokens are those of its own lemmas and of everything below it (hyponym closure); a concept is
kept when it has at least MIN_TOKENS tokens. The paper itself keeps categories with more than 50 lemmas on Gemma, so the Pythia minimum
is lower and says so.

The pass saves the whole real unembedding (rows 0 to 50276) at every checkpoint, so any other mapping can be applied offline. This file
fixes the concept definitions. It also freezes the paper's animals.json and plants.json (data/pythia/30/) as token ids.
Rebuild with `uv run --extra concepts python -m studies.words30`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data" / "pythia" / "30"
CONCEPTS, ROWS = INPUTS / "concepts.json", INPUTS / "rows_index.npz"
MIN_TOKENS, OTHER_N, SEED = 5, 2000, 3001
VOCAB_REAL = 50277  # tokenizer size: ids 0 to 50276 are real tokens (50254 to 50276 are whitespace runs); the matrix has 50304 rows


def build() -> dict:
    import inflect
    import nltk
    from nltk.corpus import wordnet as wn
    from transformers import AutoTokenizer

    nltk.download("wordnet", quiet=True)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    eng = inflect.engine()
    cache: dict[str, list[int]] = {}

    def token_ids(lemma: str) -> list[int]:
        if lemma not in cache:
            w = lemma.lower()
            pl = eng.plural(w)
            forms = [w, w.capitalize(), pl, pl.capitalize()]
            ids = set()
            for f in forms:
                t = tok(" " + f)["input_ids"]
                if len(t) == 1:
                    ids.add(t[0])
            cache[lemma] = sorted(ids)
        return cache[lemma]

    own = {s: {l.name() for l in s.lemmas() if l.name().isalpha()} for s in wn.all_synsets("n")}
    own_tokens = {s: {i for l in own[s] for i in token_ids(l)} for s in own}
    concepts = {}
    for s in own:
        toks, lemmas = set(own_tokens[s]), set(own[s])
        for h in s.closure(lambda x: x.hyponyms()):
            toks |= own_tokens[h]
            lemmas |= own[h]
        if len(toks) >= MIN_TOKENS:
            concepts[s.name()] = {"token_ids": sorted(toks), "n_lemmas": len(lemmas), "parents": [p.name() for p in s.hypernyms()],
                                  "depth": s.min_depth()}
    token_set = sorted({i for c in concepts.values() for i in c["token_ids"]})
    paper = {}
    for name in ("animals", "plants"):
        d = json.loads((INPUTS / f"{name}.json").read_text())
        paper[name] = {k: sorted({i for w in v for i in token_ids(w)}) for k, v in d.items()}
    rng = np.random.default_rng(SEED)
    other = np.sort(rng.choice(np.setdiff1d(np.arange(2, VOCAB_REAL), token_set), OTHER_N, replace=False))
    CONCEPTS.write_text(json.dumps({"wordnet": wn.get_version(), "min_tokens": MIN_TOKENS, "forms": "word, Word, plural, Plural, leading space",
                                    "concepts": concepts, "paper_lists": paper}) + "\n")
    np.savez_compressed(ROWS, token_ids=np.array(token_set), other_ids=other)
    print(len(concepts), "concepts,", len(token_set), "tokens,", {k: {c: len(v) for c, v in d.items()} for k, d in paper.items()})
    return concepts


def load_rows() -> tuple[np.ndarray, np.ndarray]:
    z = np.load(ROWS)
    return z["token_ids"], z["other_ids"]


if __name__ == "__main__":
    build()
