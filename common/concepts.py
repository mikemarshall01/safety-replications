"""Concept boxes: three lines in a Markdown call-out, the "What it is" line shared through concepts.yaml.

In a notebook:

    concept_box("base rate", how_used="...", why="...")   # last line of a cell: renders the box
    ...
    glossary()                                            # one line per box, each linking back to it
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml
from IPython.display import Markdown

CONCEPTS = yaml.safe_load(Path(__file__).with_name("concepts.yaml").read_text())
_seen: dict[str, str] = {}  # name -> "What it is", in the order the boxes were drawn, for the glossary


def anchor(name: str) -> str:
    """The link target for a concept: "concept-" and the name in lower case with dashes."""
    return "concept-" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def concept_box(name: str, how_used: str, why: str, what: str | None = None) -> Markdown:
    """A Concept box: What it is, How I use it here, Why it matters, each on its own line in Jupyter and on GitHub.

    "What it is" comes from concepts.yaml for a known concept. Pass what= only for a concept not yet in the file
    (then add it there), so the same term keeps the same words in every notebook.
    """
    if what is None:
        if name not in CONCEPTS:
            raise KeyError(f"{name!r} is not in common/concepts.yaml: add it there, or pass what=")
        what = CONCEPTS[name]["what"]
    elif name in CONCEPTS and what != CONCEPTS[name]["what"]:
        raise ValueError(f"{name!r} is in common/concepts.yaml with other words: use those (leave out what=)")
    _seen[name] = what
    # A blank quoted line between the three lines, or Markdown joins them into one paragraph.
    return Markdown(f'<a id="{anchor(name)}"></a>\n\n#### Concept: {name}\n\n'
                    f"> **What it is:** {what}\n>\n> **How I use it here:** {how_used}\n>\n> **Why it matters:** {why}\n")


def glossary() -> Markdown:
    """One line per Concept box drawn so far, in order, each linking to its box."""
    return Markdown("\n".join(f"- [{name[:1].upper() + name[1:]}](#{anchor(name)}): {what}" for name, what in _seen.items()))
