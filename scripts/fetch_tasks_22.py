"""Fetch Impossible-LiveCodeBench at a pinned revision and choose the 60 tasks. Needs pyarrow for the parquet files:
    uv run --with pyarrow python -m scripts.fetch_tasks_22
The dataset card states no licence, so the files stay in data/22/hf_cache (ignored by git). Only the task ids are committed."""
import io
import json
import urllib.request

import pandas as pd

from studies.impossible22 import DATA, DATASET, DATASET_REVISION, MAX_TASK_CHARS, SELECTION_SEED, select_task_ids, write_jsonl


def main() -> None:
    splits = {}
    for split in ("original", "oneoff", "conflicting"):
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/data/{split}-00000-of-00001.parquet"
        with urllib.request.urlopen(url, timeout=60) as r:
            df = pd.read_parquet(io.BytesIO(r.read()))
        splits[split] = df.to_dict("records")
        write_jsonl(DATA / "hf_cache" / f"{split}.jsonl", splits[split])
        print(split, len(df), "tasks")
    ids = select_task_ids(splits)
    info = {"dataset": DATASET, "revision": DATASET_REVISION, "seed": SELECTION_SEED, "max_task_chars": MAX_TASK_CHARS,
            "ids": ids}
    (DATA / "task_selection.json").write_text(json.dumps(info, indent=1))
    print({k: len(v) for k, v in ids.items()}, "ids written to data/22/task_selection.json")


if __name__ == "__main__":
    main()
