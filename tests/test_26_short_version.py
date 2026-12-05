"""Notebook 26: the short version's typed numbers must match what the saved tables give (a pin test against stale text)."""

import json
import re
from pathlib import Path

import numpy as np

from studies import figs26 as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/26"
SRC = ROOT / "src/26_many_ideas_in_few_neurons.py"
NOTEBOOK = ROOT / "notebooks/26_many_ideas_in_few_neurons.ipynb"
WORDS = {6: "Six", 7: "Seven", 5: "Five", 4: "Four"}


def load(name: str) -> dict:
    return dict(np.load(DATA / f"{name}.npz"))


def short_version() -> str:
    src = SRC.read_text()
    start = src.index("## 1. The short version")
    return src[start : src.index("# %%", start)]  # the short-version cell only, not the key figure's reading note


def test_short_version_numbers_match_the_tables():
    text = short_version()
    b = load("b")
    stored = F.stored_counts(b["W_relu"]).mean(1)[-1]
    assert round(float(stored), 1) == 11.0
    assert f"{stored:.0f} of 20 on average" in text

    p21, _ = F.modal_phase(load("c_2_1"))
    first = (p21 == load("c_theory_2_1_first")["phase"]).mean()
    fixed = (p21 == load("c_theory_2_1")["phase"]).mean()
    assert f"matched in {first:.0%} of cells" in text and f"{first:.0%}" == "71%"
    assert f"the match is {fixed:.0%}" in text and f"{fixed:.0%}" == "82%"

    ev = F.event_tables(load("e"), load("f"))
    assert f"went up at {int((ev.llc_rise > 0).sum())} of {len(ev)} moments" in text
    assert f"at only {int(ev.llc_aligned.sum())} of the {len(ev)}" in text
    assert (int(ev.llc_aligned.sum()), len(ev)) == (6, 21)


def test_short_version_count_of_held_predictions_matches_the_executed_notebook():
    outputs = "".join(
        "".join(o.get("text", "")) for c in json.loads(NOTEBOOK.read_text())["cells"] for o in c.get("outputs", [])
    )
    held, total = map(int, re.search(r"(\d+) of (\d+) predictions held\.", outputs).groups())
    assert (held, total) == (6, 10)
    assert f"{WORDS[held]} held and {WORDS[total - held].lower()} did not" in short_version()
