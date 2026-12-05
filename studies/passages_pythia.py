"""Frozen ordinary-text passages for the shared Pythia pass (notebooks 28 and 31).

28 uses 200 passages of 512 tokens from the WikiText-103 validation split; 31 uses 500 passages of 128 tokens from the
test split (held out from anything a lens trains on). Each passage is stored as text, so GPT-2 and Pythia both read it;
each collector tokenises and keeps the first n tokens. Run `uv run --extra concepts python -m studies.passages_pythia`
to rebuild (needs pyarrow). The frozen files are committed, so the pass never needs this.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P28 = ROOT / "data" / "pythia" / "28" / "inputs" / "passages.jsonl.gz"
P31 = ROOT / "data" / "pythia" / "31" / "inputs" / "passages.jsonl.gz"
SEED = 2028


def load_passages(path: Path) -> list[str]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line)["text"] for line in f]


def clean(line: str) -> str:
    for a, b in ((" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), (" , ", ", "), (" . ", ". "), (" ; ", "; "), (" : ", ": "),
                 (" 's", "'s"), ("( ", "("), (" )", ")")):
        line = line.replace(a, b)
    return line.strip()


def chunks(split: str, min_tokens: int, tokenizers) -> list[str]:
    """Consecutive paragraphs joined until every tokenizer gives at least min_tokens (plus a 10% margin) for the chunk."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("Salesforce/wikitext", f"wikitext-103-raw-v1/{split}-00000-of-00001.parquet", repo_type="dataset")
    lines = [clean(t) for t in pd.read_parquet(path)["text"] if t.strip() and not t.strip().startswith("=")]
    out, cur = [], []
    for line in lines:
        cur.append(line)
        text = " ".join(cur)
        if all(len(t(text)["input_ids"]) >= int(min_tokens * 1.1) for t in tokenizers):
            out.append(text)
            cur = []
    return out


def build() -> None:
    from transformers import AutoTokenizer

    toks = [AutoTokenizer.from_pretrained(m) for m in ("EleutherAI/pythia-70m", "gpt2")]
    rng = np.random.default_rng(SEED)
    for split, n, length, path in (("validation", 200, 512, P28), ("test", 500, 128, P31)):
        ch = chunks(split, length, toks)
        pick = sorted(rng.choice(len(ch), size=n, replace=False))
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt") as f:
            for i in pick:
                f.write(json.dumps({"split": split, "chunk": int(i), "text": ch[i]}) + "\n")
        print(split, len(ch), "chunks, kept", n, "->", path)


if __name__ == "__main__":
    build()
