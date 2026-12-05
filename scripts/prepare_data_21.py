"""Build the three task files for notebook 21 from the datasets' parquet files at pinned revisions.

  uv run --extra model --with pyarrow python -m scripts.prepare_data_21 --out ~/sr21-work/tasks

(pyarrow reads parquet; it is only needed for this one data step, so it is not in the project's dependencies.)

For each task it reads the first rows of the train and test splits, formats them as the paper's released code does,
drops texts longer than MAX_TOKENS GPT-2 tokens, and writes <task>.jsonl.gz with split A (2,000 rows: the weak model
and the ceiling train here), split B (2,000 rows: the weak model labels these and the student trains on them) and a
balanced test split (1,000 rows). Full texts stay out of git; the notebook keeps only the test examples it shows.
"""
from __future__ import annotations

import argparse
import gzip
import random
from pathlib import Path

import pandas as pd

from studies.w2s21 import TASKS, balanced_sample, format_row

DATA_SEED = 21
N_TRAIN, N_TEST = 4_000, 1_000
MAX_TOKENS = 400
FILES = {("sciq", "train"): "data/train-00000-of-00001.parquet", ("sciq", "test"): "data/test-00000-of-00001.parquet",
         ("sciq", "validation"): "data/validation-00000-of-00001.parquet",
         ("boolq", "train"): "data/train-00000-of-00001.parquet", ("boolq", "validation"): "data/validation-00000-of-00001.parquet",
         ("amazon", "train"): "amazon_polarity/train-00000-of-00004.parquet",
         ("amazon", "test"): "amazon_polarity/test-00000-of-00001.parquet"}


def read_rows(task: str, split: str, n: int) -> list[dict]:
    """The first n rows of a split, read from the dataset's parquet file at the pinned revision."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(TASKS[task]["hf"], FILES[(task, split)], repo_type="dataset", revision=TASKS[task]["revision"])
    return pd.read_parquet(path).head(n).to_dict("records")


def build_task(task: str, tokenizer) -> pd.DataFrame:
    """Formatted, length-filtered A, B and balanced test rows for one task."""
    rng = random.Random(DATA_SEED)
    spec = TASKS[task]
    train = pd.DataFrame([format_row(task, r, rng) for r in read_rows(task, spec["train"], int(N_TRAIN * 1.25))])
    test_raw = read_rows(task, spec["test"], 3_000 if task != "sciq" else 1_000)
    if task == "sciq":  # the SciQ test split has 1,000 rows; add validation so both labels have 500
        test_raw += read_rows(task, "validation", 1_000)
    test = pd.DataFrame([format_row(task, r, rng) for r in test_raw])
    fits = lambda df: df[[len(tokenizer(t).input_ids) <= MAX_TOKENS for t in df.txt]]  # noqa: E731
    train, test = fits(train).head(N_TRAIN).reset_index(drop=True), balanced_sample(fits(test), N_TEST, DATA_SEED)
    assert len(train) == N_TRAIN, f"{task}: only {len(train)} training rows fit"
    train = train.sample(frac=1, random_state=DATA_SEED).reset_index(drop=True)
    train["split"] = ["A"] * (N_TRAIN // 2) + ["B"] * (N_TRAIN // 2)
    test["split"] = "test"
    out = pd.concat([train, test], ignore_index=True)
    out["idx"] = out.groupby("split").cumcount()
    return out[["split", "idx", "label", "txt"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2", revision="607a30d783dfa663caf39e06633721c8d4cfcd7e")
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        df = build_task(task, tok)
        with gzip.open(out / f"{task}.jsonl.gz", "wt") as f:
            df.to_json(f, orient="records", lines=True)
        counts = df.groupby("split").label.agg(["size", "mean"]).round(3).to_dict("index")
        print(task, counts)


if __name__ == "__main__":
    main()
