"""Build the blind rating sheet for notebook 29, Part B. Run it once the real run has finished and not before.

  uv run python -m scripts.handlabels_29

Reads data/29/real/examples.json (30 randomly sampled features and 30 randomly sampled neurons, 20 top examples each).
Writes data/29/hand_labels/ratings_todo.csv and INSTRUCTIONS.txt (the sheet: shuffled with seed 2929, one anonymous item
number per row, no hint of what the item is), and data/29/hand_labels_key/key.csv (which item is which). The rater fills
in the sheet without opening the key folder and saves it as data/29/hand_labels/ratings_done.csv.

  uv run python -m scripts.handlabels_29 --finish

Run once the sheet is rated. Joins ratings_done.csv to the key and writes data/29/hand_labels/ratings_by_item.csv (item,
kind, id, rating: every rating, without the passages), and checks it against ratings_counts.json, which the notebook reads.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/29"
SEED = 2929

INSTRUCTIONS = """Rating sheet, about 40 minutes. Please do this before you open anything else from this project.

What you have: ratings_todo.csv has 60 rows. Each row is one item, named r001 to r060 (the order is shuffled). The cell
"examples" holds 20 short passages of text. In each passage one word is marked like [[this]]. A line break is shown as a
return arrow. All 20 passages come from the same item: they are the 20 places where it responded most strongly.

What to do: for each item, ask what the 20 marked words have in common, then type one of these in the "rating" column:

  clear    One simple idea, which you can say in a few words, covers at least 18 of the 20 marked words
           (for example: "the word 'the' after a comma", "closing brackets in code", "names of months").
  mixed    One idea covers between 10 and 17 of the 20, or two separate clear ideas together cover at least 18.
  unclear  No single idea covers more than 9 of the 20.

Count with the marked word and the text just before it; do not look anything up. Use the "note" column for anything you
want to say (optional). Put today's date in "date_rated" on the first row you rate.

Rate quickly: about 40 seconds an item. Do not go back and change a rating after you have seen later items.
When all 60 are done, save the file as ratings_done.csv in this same folder.
"""


def render(example: dict) -> str:
    """One passage as plain text, the peak token marked [[like this]], line breaks shown as an arrow."""
    toks = [t.replace("\n", "⏎").replace("\t", " ") for t in example["tokens"]]
    toks[example["peak"]] = f"[[{toks[example['peak']].strip() or chr(0x23ce)}]]"
    text = "".join(toks).strip()
    return "'" + text if text[:1] in ("-", "+", "=", "@") else text  # a leading sign would be read as a formula by a spreadsheet


def build(examples: dict, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The shuffled sheet and its key. examples: {"features": {id: [passage]}, "neurons": {id: [passage]}, "dictionary": name}."""
    rows = [{"kind": kind, "id": int(i), "examples": "\n".join(f"{k + 1}. {render(e)}" for k, e in enumerate(ex))}
            for kind in ("features", "neurons") for i, ex in examples[kind].items()]
    order = np.random.default_rng(seed).permutation(len(rows))
    df = pd.DataFrame(rows).iloc[order].reset_index(drop=True)
    df.insert(0, "item", [f"r{i:03d}" for i in range(1, len(df) + 1)])
    sheet = df[["item", "examples"]].assign(rating="", note="", date_rated="")
    key = df[["item", "kind", "id"]].assign(dictionary=examples.get("dictionary", ""))
    return sheet, key


VALID = ("clear", "mixed", "unclear")


def finish(done: pd.DataFrame, key: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The rated sheet joined to its key: one row per item (item, kind, id, rating), and the counts of each rating by kind."""
    assert list(done["item"]) == list(key["item"]), "the rated sheet and the key do not list the same items in the same order"
    rating = done["rating"].astype(str).str.strip().str.lower()
    bad = sorted(set(rating) - set(VALID))
    assert not bad, f"ratings other than clear, mixed or unclear: {bad}"
    by_item = key[["item", "kind", "id"]].assign(rating=list(rating))
    counts = {kind: {"n": int((by_item["kind"] == kind).sum()),
                     **{v: int(((by_item["kind"] == kind) & (by_item["rating"] == v)).sum()) for v in VALID}} for kind in ("features", "neurons")}
    return by_item, counts


def main_finish() -> None:
    done = pd.read_csv(DATA / "hand_labels/ratings_done.csv", encoding="utf-8-sig", keep_default_na=False)
    key = pd.read_csv(DATA / "hand_labels_key/key.csv")
    by_item, counts = finish(done, key)
    saved = DATA / "hand_labels/ratings_counts.json"
    if saved.exists():
        old = json.loads(saved.read_text())
        assert all(old[k] == counts[k] for k in ("features", "neurons")), f"ratings_counts.json says {old}, the rated sheet gives {counts}"
    by_item.to_csv(DATA / "hand_labels/ratings_by_item.csv", index=False)
    print(f"wrote {len(by_item)} rows to data/29/hand_labels/ratings_by_item.csv; counts {counts}")


def main() -> None:
    import sys
    if "--finish" in sys.argv[1:]:
        return main_finish()
    examples = json.loads((DATA / "real/examples.json").read_text())
    sheet, key = build(examples)
    (DATA / "hand_labels").mkdir(exist_ok=True)
    (DATA / "hand_labels_key").mkdir(exist_ok=True)
    sheet.to_csv(DATA / "hand_labels/ratings_todo.csv", index=False, encoding="utf-8-sig")  # the mark lets spreadsheets show accents
    (DATA / "hand_labels/INSTRUCTIONS.txt").write_text(INSTRUCTIONS)
    key.to_csv(DATA / "hand_labels_key/key.csv", index=False)
    print(f"wrote {len(sheet)} rows to data/29/hand_labels/ and the key to data/29/hand_labels_key/")


if __name__ == "__main__":
    main()
