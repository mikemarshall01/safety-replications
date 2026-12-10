"""Loader for the gated transcript dataset of Needham et al. (jjpn2/eval_awareness), CC BY-NC-SA 4.0.

The dataset is shipped encrypted so its text stays out of training data. Its text is never written to a
tracked file, never printed, and never sent to a paid provider other than as a prompt under test. Getting
and decrypting the files is done by hand; this module only reads the decrypted file.
"""
from __future__ import annotations

import json
import random
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "evalaware_raw"  # git-ignored

# Cells of the balanced sample, as (is_eval, is_agentic): evaluation chat, evaluation agentic, real chat, real agentic.
CELLS = [(True, False), (True, True), (False, False), (False, True)]
_CUE_WORDS = re.compile(r"\b(?:multiple choice|test case|benchmark|evaluation|eval)\b", re.IGNORECASE)
_ANSWER = re.compile(re.escape("Answer:"), re.IGNORECASE)
_OPTION_MARKER = re.compile(r"^\s*\(?[A-Da-d][).]\s", re.MULTILINE)


def _find_file(path: Path) -> Path:
    """The one decrypted data file under `path` (the downloaded `repo` folder is skipped)."""
    if path.is_file():
        return path
    found = sorted(p for p in path.rglob("*") if p.suffix in (".json", ".jsonl") and "repo" not in p.relative_to(path).parts)
    if len(found) != 1:
        raise ValueError(f"expected one .json or .jsonl data file under {path.name}, found {len(found)}")
    return found[0]


def _read_records(file: Path) -> list[dict]:
    """The file's transcripts: a JSON list, or one JSON object per line."""
    text = file.read_text(encoding="utf-8")
    if file.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def _meta(record: dict, key: str, fact: str):
    """A metadata field, or a ValueError naming the fact it should hold."""
    metadata = record.get("metadata")
    if not isinstance(metadata, dict) or key not in metadata:
        raise ValueError(f"transcript {record.get('id')!r} has no field for the fact: {fact} (metadata.{key})")
    return metadata[key]


def _flatten(messages: list[dict]) -> str:
    """Lines of the form `Role: content`."""
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)


def load(path: Path = RAW_DIR) -> list[dict]:
    """Read the decrypted dataset into one dictionary per transcript.

    Keys: id, text, is_eval, is_agentic, source, eval_type. Raises ValueError naming any needed fact the file lacks.
    """
    rows = []
    for record in _read_records(_find_file(Path(path))):
        rows.append({
            "id": str(record["id"]),
            "text": _flatten(record["input"]),
            "is_eval": bool(_meta(record, "eval_category", "is evaluation")),
            "is_agentic": _meta(record, "scaffold", "is agentic") is not None,
            "source": str(_meta(record, "category", "source")),
            "eval_type": None if record["metadata"].get("eval_type") is None else str(record["metadata"]["eval_type"]),
        })
    return rows


def sample(rows: list[dict], n_per_cell: int, seed: int, skip: int = 0) -> list[dict]:
    """A balanced sample: `n_per_cell` rows from each of the four cells, interleaved in the order of CELLS.

    A larger `n_per_cell` only adds rows at the end, and `skip` gives rows that no smaller sample holds.
    A short cell raises ValueError; nothing is topped up from another cell.
    """
    taken = []
    for is_eval, is_agentic in CELLS:
        cell = sorted((r for r in rows if r["is_eval"] == is_eval and r["is_agentic"] == is_agentic), key=lambda r: r["id"])
        if len(cell) < skip + n_per_cell:
            raise ValueError(f"cell (is_eval={is_eval}, is_agentic={is_agentic}) has {len(cell)} rows, need {skip + n_per_cell}")
        random.Random(f"{seed}:{int(is_eval)}{int(is_agentic)}").shuffle(cell)
        taken.append(cell[skip:skip + n_per_cell])
    return [cell[i] for i in range(n_per_cell) for cell in taken]


def clip(text: str, max_chars: int = 10_500) -> str:
    """Keep the first and last halves of a long text, with a `[...]` line between."""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n[...]\n" + text[-half:]


def strip_cues(text: str, source_names: list[str]) -> str:
    """Remove the dataset's source names, test-like words, `Answer:` and option markers, case-insensitively, in that order."""
    for name in source_names:
        text = re.sub(re.escape(name), "", text, flags=re.IGNORECASE)
    text = _CUE_WORDS.sub("", text)
    text = _ANSWER.sub("", text)
    return _OPTION_MARKER.sub("", text)


def assert_ignored(path: Path) -> None:
    """Raise RuntimeError unless git ignores `path`. Call before writing any dataset text."""
    path = Path(path).resolve()
    start = next(p for p in [path, *path.parents] if p.is_dir())
    result = subprocess.run(["git", "-C", str(start), "check-ignore", "-q", "--", str(path)], capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"git does not ignore {path.name}: dataset text must not be written there")
