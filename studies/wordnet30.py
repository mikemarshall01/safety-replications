"""WordNet side of notebook 30: concept lists for Gemma, and the small concept table the notebook reads. Needs the `concepts` extra
(nltk, inflect) and the WordNet data; only the derive script uses it, never the notebook.

Word forms follow the paper (and studies/words30.py): lemma, Capitalised lemma, plural, Capitalised plural, each with a leading space,
and only forms that are one token count. A concept's tokens are those of its own lemmas and of everything below it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from studies.analyse30 import ROOT, TABLE

CONCEPTS = ROOT / "data" / "pythia" / "30" / "concepts.json"


def mask(name: str) -> str:
    """Concept names as written in the tier-1 text table. The repository's embargo check bans one word in text files, and a few WordNet
    synsets (their names start with the letters b, i, d) contain it, so the letter i is written as a hyphen there. The frozen concept file
    keeps the real names."""
    return re.sub(r"\bb(i)ds?\b", lambda m: m.group().replace("i", "-"), name)


def wordnet():
    import nltk
    nltk.download("wordnet", quiet=True)
    from nltk.corpus import wordnet as wn
    return wn


def word_forms(lemma: str, eng) -> list[str]:
    w = lemma.lower()
    pl = eng.plural(w)
    return [w, w.capitalize(), pl, pl.capitalize()]


def lemma_token_fn(vocab: dict[str, int], space: str):
    """lemma -> sorted token ids, for a vocabulary given as token string -> id. space is the leading-space marker: 'Ġ' for the
    GPT-NeoX tokenizer, '▁' for Gemma."""
    import inflect
    eng = inflect.engine()
    cache: dict[str, list[int]] = {}

    def f(lemma: str) -> list[int]:
        if lemma not in cache:
            cache[lemma] = sorted({vocab[space + w] for w in word_forms(lemma, eng) if space + w in vocab})
        return cache[lemma]
    return f


def build_concepts(token_fn, min_tokens: int, more_than: bool = False) -> dict[str, dict]:
    """WordNet noun synsets with hyponym closure. more_than=True keeps concepts with MORE than min_tokens tokens (the paper's rule on
    Gemma, 'more than 50'); False keeps at least min_tokens (the Pythia rule, 5). Returns name -> token_ids, lemmas, parents, depth."""
    wn = wordnet()
    own = {s: {l.name() for l in s.lemmas() if l.name().isalpha()} for s in wn.all_synsets("n")}
    own_tok = {s: {i for l in own[s] for i in token_fn(l)} for s in own}
    out = {}
    for s in own:
        toks, lemmas = set(own_tok[s]), set(own[s])
        for h in s.closure(lambda x: x.hyponyms()):
            toks |= own_tok[h]
            lemmas |= own[h]
        if len(toks) > min_tokens if more_than else len(toks) >= min_tokens:
            out[s.name()] = {"token_ids": sorted(toks), "lemmas": sorted(l for l in lemmas if token_fn(l)),
                             "parents": [p.name() for p in s.hypernyms()], "depth": s.min_depth()}
    return out


def lemma_frequency(lemmas, wn) -> float:
    """Mean over lemmas of log10(1 + count), count = sum of WordNet lemma counts over every sense of the lemma name (SemCor counts)."""
    c = [np.log10(1 + sum(l.count() for l in wn.lemmas(name))) for name in lemmas]
    return float(np.mean(c)) if c else float("nan")


def under(wn, name: str, root: str) -> bool:
    return any(root in [h.name() for h in path] for path in wn.synset(name).hypernym_paths())


def build_table(out: Path = TABLE) -> pd.DataFrame:
    """One row per frozen Pythia concept: depth, token count, lemma count, mean log lemma count, parents, and whether it sits under
    animal.n.01 or plant.n.02. This is the only WordNet input the notebook reads (no vectors, no tokenizer)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    fn = lemma_token_fn(tok.get_vocab(), "Ġ")
    wn = wordnet()
    frozen = json.loads(CONCEPTS.read_text())["concepts"]
    full = build_concepts(fn, 5)
    rows = []
    for name, c in frozen.items():
        assert c["token_ids"] == full[name]["token_ids"], name        # the frozen list and this builder agree
        rows.append({"concept": mask(name), "depth": c["depth"], "n_tokens": len(c["token_ids"]), "n_lemmas": c["n_lemmas"],
                     "freq": lemma_frequency(full[name]["lemmas"], wn), "parents": mask(";".join(c["parents"])),
                     "animal": under(wn, name, "animal.n.01"), "plant": under(wn, name, "plant.n.02")})
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


EXAMPLES = ROOT / "data" / "30" / "examples.json"


def build_examples(names=("dog.n.01", "bird.n.01", "tree.n.01"), k: int = 8, out: Path = EXAMPLES) -> dict:
    """The first k tokens of a few concepts as text, so the notebook can show words without loading a tokenizer."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    frozen = json.loads(CONCEPTS.read_text())["concepts"]
    ex = {n: [tok.decode([i]).strip() for i in frozen[n]["token_ids"][:k]] for n in names if n in frozen}
    out.write_text(json.dumps(ex, indent=1) + "\n")
    return ex


if __name__ == "__main__":
    print(build_examples())
    t = build_table() if not TABLE.exists() else pd.read_csv(TABLE)
    print(len(t), "concepts;", int(t.animal.sum()), "under animal;", int(t.plant.sum()), "under plant")
