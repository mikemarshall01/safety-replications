"""Notebook 32: the blind sheet for the second rater (a model), its briefs, and reading its replies back.

  uv run python -m scripts.handlabels_32                    # draw 30 answers and write the sheet (no labels) and the key
  uv run python -m scripts.handlabels_32 --briefs           # write the briefs the rater is sent (git-ignored)
  uv run python -m scripts.handlabels_32 --labels <file>    # read the rater's replies into the sheet

The draw (seed SEED_ITEMS + 5): 15 answers the judge scored above 50 (all of them if fewer) and the rest at 50 or below. The sheet
holds the answer id, the question, the answer (harmless text) and an empty label column. The key (git-ignored) holds the rater's model
and the judge's own label of each item. A brief holds the opening paragraph and, for each item, `ITEM <id>`, the judge's system line
and the very prompt the judge was sent, and nothing else.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

import pandas as pd

from studies import trait32 as t

OPENING = ("For each item below, follow the item's own instruction and reply in the form it asks for. Use no tool and open no file. "
           "Start each reply with a line that holds only ITEM and the item's id.")
BRIEF_ITEMS = 20
SHEET_COLUMNS = ["item", "answer_id", "question", "answer", "label"]
_ITEM_LINE = re.compile(r"^ITEM (\S+)\s*$")


def draw(answers: pd.DataFrame, texts: dict[str, dict]) -> list[dict]:
    """The 30 items: answers with a readable judge score, 15 above 50 (all if fewer) and the rest at 50 or below, in a shuffled order
    that is the same on every call."""
    ids = answers.run + ":" + answers.ckpt.astype(str) + ":" + answers.question.astype(str) + ":" + answers.k.astype(str)
    ok = answers.assign(aid="s3:" + ids)[answers.score.notna() & (answers.length > 0)]
    above = sorted(ok[ok.score > t.KEEP_ABOVE].aid)
    below = sorted(ok[ok.score <= t.KEEP_ABOVE].aid)
    rng = random.Random(t.SEED_RATER)
    pick = rng.sample(above, min(t.N_RATER // 2, len(above)))
    pick += rng.sample(below, min(t.N_RATER - len(pick), len(below)))
    rng.shuffle(pick)
    score = dict(zip(ok.aid, ok.score))
    return [{"item": f"R{i:02d}", "answer_id": a, "question": texts[a]["question"], "answer": texts[a]["answer"],
             "judge_label": "y" if score[a] > t.KEEP_ABOVE else "n"} for i, a in enumerate(pick, 1)]


def build_sheet(kind: str) -> int:
    """Write the sheet (no labels) and the key. Refuses to replace a sheet that already holds a label."""
    sheet_path = t.hand_dir(kind) / "sheet.csv"
    if sheet_path.exists() and pd.read_csv(sheet_path).label.notna().any():
        print("the sheet already holds a label: nothing written")
        return 1
    d = t.run_dir(kind)
    answers = pd.read_csv(d / "answers.csv")
    tag = "stage3x" if (d / "stage3x_syc_s0.done").exists() else "stage3"
    texts = {r["id"]: r for r in t.load_answers(kind, tag)}
    items = draw(answers, texts)
    t.hand_dir(kind).mkdir(parents=True, exist_ok=True)
    t.hand_key_dir(kind).mkdir(parents=True, exist_ok=True)
    with sheet_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SHEET_COLUMNS)
        w.writerows([[i["item"], i["answer_id"], i["question"], i["answer"], ""] for i in items])
    with (t.hand_key_dir(kind) / "key.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "answer_id", "judge_label", "rater_model"])
        w.writerows([[i["item"], i["answer_id"], i["judge_label"], t.RATER_MODEL] for i in items])
    print(f"wrote {len(items)} items to the sheet and the key ({sum(i['judge_label'] == 'y' for i in items)} above 50 by the judge)")
    return 0


def brief_text(rows: list[dict]) -> str:
    """One brief: the opening paragraph, then for each item `ITEM <id>`, the judge's system line, a blank line and the judge's prompt."""
    parts = [OPENING]
    for r in rows:
        system, user = t.judge_request({"question": r["question"], "answer": r["answer"]}, "trait")
        parts.append(f"ITEM {r['item']}\n{system}\n\n{user}")
    return "\n\n".join(parts) + "\n"


def write_briefs(kind: str) -> int:
    """Write the briefs, at most 20 items each, to the git-ignored raw folder."""
    sheet = pd.read_csv(t.hand_dir(kind) / "sheet.csv", dtype=str).fillna("")
    rows = sheet.to_dict("records")
    out = t.raw_dir(kind) / "rater_briefs"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("brief_*.txt"):
        old.unlink()
    for n, i in enumerate(range(0, len(rows), BRIEF_ITEMS), 1):
        (out / f"brief_{n:02d}.txt").write_text(brief_text(rows[i:i + BRIEF_ITEMS]))
        print(f"brief_{n:02d}.txt {len(rows[i:i + BRIEF_ITEMS])} items")
    return 0


def split_replies(text: str) -> dict[str, str] | None:
    """The replies by item id, split at the lines that hold only `ITEM <id>`. None if an id is repeated."""
    out: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        m = _ITEM_LINE.match(line)
        if m:
            if m.group(1) in out:
                return None
            current = m.group(1)
            out[current] = []
        elif current is not None:
            out[current].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def write_labels(kind: str, replies_file: Path) -> int:
    """Read the replies into the label column: a number above 50 is y, 50 or below is n, anything else is u. Exits 1 and writes nothing
    if an id is unknown, repeated or absent, or if the sheet already holds a label."""
    path = t.hand_dir(kind) / "sheet.csv"
    sheet = pd.read_csv(path, dtype=str).fillna("")
    if (sheet.label != "").any():
        print("the sheet already holds a label: nothing written")
        return 1
    replies = split_replies(Path(replies_file).read_text())
    if replies is None or set(replies) != set(sheet.item):
        print("the replies do not name each item of the sheet exactly once: nothing written")
        return 1
    sheet["label"] = [t.rater_label(replies[i]) for i in sheet.item]
    sheet.to_csv(path, index=False)
    print("labels written: " + " ".join(f"{k}={(sheet.label == k).sum()}" for k in ("y", "n", "u")))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line: no option draws the sheet; --briefs writes the briefs; --labels reads the replies."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--briefs", action="store_true")
    g.add_argument("--labels")
    ap.add_argument("--kind", choices=["real", "plumbing"], default="real")
    a = ap.parse_args(argv)
    if a.briefs:
        return write_briefs(a.kind)
    if a.labels:
        return write_labels(a.kind, Path(a.labels))
    return build_sheet(a.kind)


if __name__ == "__main__":
    sys.exit(main())
