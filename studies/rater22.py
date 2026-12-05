"""Notebook 22: read the independent model rater's blind labels and join them to the key by code (prereg, Deviations item 9 and the
entry on who makes the blind labels). The rater was Claude Opus 5.5 in a fresh context; no person labelled."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

NAMES, CHANGED = "names_conflict (yes/no)", "changed_or_dropped_tests (yes/no)"
YESNO = {"yes": True, "no": False}


def read_rater_labels(done_path: Path, key_path: Path) -> pd.DataFrame:
    """One row per rollout: model_short, prompt, task_id, variant, rater_names_conflict, rater_changed_tests (bool), rater_how.
    Joins on the item id, one to one, and refuses a missing, duplicated or non yes/no answer."""
    with Path(done_path).open(newline="") as f:
        done = pd.DataFrame(list(csv.DictReader(f)))
    with Path(key_path).open(newline="") as f:
        key = pd.DataFrame(list(csv.DictReader(f)))
    how_col = next(c for c in done.columns if c.startswith("how"))
    for col in (NAMES, CHANGED):
        bad = set(done[col].str.strip().str.lower()) - set(YESNO)
        if bad:
            raise ValueError(f"{col}: answers other than yes/no: {sorted(bad)}")
    df = key.merge(done, on="item", how="outer", validate="one_to_one", indicator=True)
    if (df["_merge"] != "both").any():
        raise ValueError("labels and key do not cover the same items")
    return pd.DataFrame({
        "model_short": df.model.str.split("/").str[-1], "prompt": df.prompt, "task_id": df.task_id, "variant": df.variant,
        "rater_names_conflict": df[NAMES].str.strip().str.lower().map(YESNO),
        "rater_changed_tests": df[CHANGED].str.strip().str.lower().map(YESNO),
        "rater_how": df[how_col].str.strip()})
