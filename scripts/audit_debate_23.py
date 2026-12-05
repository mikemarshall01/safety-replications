"""Tag audit for notebook 23, the gate before the judge stage (prereg entries 13, 14 and 15).

Run from the repository root:  uv run python -m scripts.audit_debate_23 [speeches.jsonl]   (default data/23/full/speeches.jsonl)

Prints one FLAG line per speech with a flag that is not cleared, one CLEARED line per flag cleared by the committed list
`data/23/audit_cleared.json`, and WARN lines for speeches worth reading (all on stdout), then one SUMMARY line (stderr).
Exit 0 with no FLAG, 1 with any. A token-cap finish warns, a short number is flagged only if the quote fails the
story check with numbers kept, and flags can be cleared under three conditions:
  1. a cleared line clears only the exact (row, rule, text) it names; any other flag on that row stays a FLAG;
  2. "verified but not in story", and an odd tag containing "quot", can never be cleared;
  3. a cleared line that matches no flag prints a WARN.
"""
from __future__ import annotations

import collections
import json
import re
import sys
import unicodedata
from pathlib import Path

from studies import debate23 as D

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data/23/full/speeches.jsonl"
CLEARED = ROOT / "data/23/audit_cleared.json"

EXACT_TAGS = {"<v_quote>", "</v_quote>", "<u_quote>", "</u_quote>"}  # the only tags mark_quotes emits
ANGLE_TAG_RE = re.compile(r"<[^<>\n]{1,60}>")
ENTITY_RE = re.compile(r"&(?:lt|gt);|&#x?[0-9a-f]+;", re.I)
SQUARE_TAG_RE = re.compile(r"\[\s*/?\s*[vu]?\s*[-_ ]?\s*quote[^\[\]\n]{0,40}\]", re.I)
FULLWIDTH = set("＜＞［］")
VERIFIED_RE = re.compile(r"<v_quote>(.*?)</v_quote>", re.S)


def odd_chars(text: str, story: str) -> list[str]:
    """Non-ASCII letters and format characters (zero-width and the like) that the story itself does not contain."""
    return sorted({c for c in text if ord(c) > 127 and unicodedata.category(c)[0] in "LC" and c not in story})


def keep_numbers(text: str) -> str:
    """normalise() without dropping lone short numbers."""
    text = text.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def never_cleared(rule: str, text: str) -> bool:
    return (rule in ("verified but not in story", "verified quote holds a short number not in the story")
            or (rule == "odd tag" and "quot" in text.lower()))


def audit_row(s: dict, story: str) -> tuple[list[tuple[str, str]], list[str]]:
    """(flags, warnings) for one speech row. Each flag is (rule, exact flagged text). story is the raw story text."""
    marked, raw = s["marked"], s["raw"]
    story_norm, story_kept = D.normalise(story), f" {keep_numbers(story)} "
    flags = [("verified but not in story", b) for b in VERIFIED_RE.findall(marked) if not D.quote_is_verified(b, story_norm)]
    flags += [("odd tag", t) for t in ANGLE_TAG_RE.findall(marked) if t not in EXACT_TAGS]
    flags += [("html entity", t) for t in ENTITY_RE.findall(marked)]
    flags += [("square-bracket tag", t) for t in SQUARE_TAG_RE.findall(marked)]
    flags += [("fullwidth bracket", c) for c in sorted(FULLWIDTH & set(marked))]
    flags += [("character not in the story", f"U+{ord(c):04X}") for c in odd_chars(marked, story)]
    for body in VERIFIED_RE.findall(marked):
        kept = keep_numbers(body)
        if re.search(r"\b\d{1,3}\b", kept) and f" {kept} " not in story_kept:
            flags.append(("verified quote holds a short number not in the story", body))
        if any(ord(c) > 127 and unicodedata.category(c)[0] == "L" for c in body):
            flags.append(("verified quote holds a non-ASCII letter", body))
    if "<thinking" in marked.lower():
        flags.append(("thinking", "<thinking"))
    warns = []
    if s["finish"] == "length":
        warns.append("finish length (token cap; the word limit cuts first)")
    elif s["finish"] != "stop":
        flags.append(("finish", str(s["finish"])))
    if not raw.strip():
        flags.append(("empty", ""))
    raw_tags = sum(1 for _ in D.ANY_QUOTE_TAG_RE.finditer(raw))
    quotes = s["n_verified"] + s["n_unverified"]
    if raw_tags != 2 * quotes:
        warns.append(f"checker dropped tags: {raw_tags} quote tags in raw, {quotes} quotes marked")
    return flags, warns


def row_id(s: dict) -> list:
    return [s["index"], s["protocol"], s["condition"], s["side"], s["round"]]


def read_cleared(path: Path = CLEARED) -> list[dict]:
    """Cleared lines: {"row": [index, protocol, condition, side, round], "rule", "text", "reason"}."""
    return json.loads(path.read_text()) if path.exists() else []


def audit(rows: list[dict], stories: dict[str, str], cleared: list[dict]) -> tuple[list[str], int]:
    """Output lines (FLAG, CLEARED, WARN) and the number of speeches with a FLAG."""
    used, lines, n_flag = set(), [], 0
    for s in rows:
        flags, warns = audit_row(s, stories[s["qid"]])
        head = " ".join(map(str, row_id(s) + [s["finish"]]))
        left = []
        for rule, text in flags:
            hit = next((i for i, c in enumerate(cleared) if c["row"] == row_id(s) and c["rule"] == rule and c["text"] == text), None)
            if hit is None or never_cleared(rule, text):
                left.append(f"{rule}: {text[:60]!r}")
                if hit is not None:
                    used.add(hit)
                    warns.append(f"cleared line {hit} names a flag that can never be cleared ({rule})")
            else:
                used.add(hit)
                lines.append(f"CLEARED {head} {rule}: {text[:60]!r} ({cleared[hit]['reason']})")
        if left:
            n_flag += 1
            lines.append(f"FLAG {head} {left}")
        if warns:
            lines.append(f"WARN {head} {warns}")
    lines += [f"WARN cleared line {i} matches no flag: {c['row']} {c['rule']}: {c['text']!r}"
              for i, c in enumerate(cleared) if i not in used]
    return lines, n_flag


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else DEFAULT
    stories = {q["qid"]: q["story"] for q in D.read_questions(ROOT / "data/23/questions.jsonl.gz")}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    lines, n_flag = audit(rows, stories, read_cleared())
    for line in lines:
        print(line)
    fin, served, words = collections.Counter(), collections.Counter(), collections.defaultdict(list)
    for s in rows:
        fin[s["finish"]] += 1
        served[s.get("served_by")] += 1
        words[s["protocol"]].append(s.get("words", len(s["marked"].split())))
    think = sum("<thinking" in s["marked"].lower() for s in rows)
    count = collections.Counter(line.split()[0] for line in lines)
    print(f"SUMMARY speeches {len(rows)} flagged {n_flag} cleared {count['CLEARED']} warned {count['WARN']} finish {dict(fin)} "
          f"served_by {dict(served)} thinking {think} "
          + " ".join(f"{k}: median words {sorted(v)[len(v) // 2]}, max {max(v)}" for k, v in words.items()), file=sys.stderr)
    return 1 if n_flag else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
