"""Check an executed notebook before it is published.

  uv run python -m common.check_executed notebooks/07_one_direction_for_no.ipynb --forbidden ~/private/07_forbidden.json
  make check N=07 FORBIDDEN=~/private/07_forbidden.json

Checks, all reported together:
1. Executed in order: every code cell with code has an execution count, and the counts run 1 to N.
2. No error output and no traceback (the executor's own check, scripts/execute_notebook.check_outputs). An error is
   reported by its name only, never its message.
3. No secrets in text outputs: the executor's .env values and key patterns, plus home-folder paths, R2 endpoints
   and email addresses. Picture data is not scanned, so base64 bytes cannot give a false match.
4. Size budget: the .ipynb under 8 MB, no embedded picture over 400 KB, no text output over 200 lines.
5. No warning walls: no stderr output with more than MAX_WARNINGS warnings (fix them, or filter with a stated reason).
6. No empty figure outputs: no "<Figure size ...>" output with 0 Axes or with no picture.
7. Harmful text (notebooks 07 and 10): no text from a local list of forbidden texts (kept outside git) appears in
   the cells, the outputs, figures/NN/alt.json (which must exist) or the text files under data/NN/ and figures/NN/.
   Both sides are lower-cased with punctuation stripped, and the stored text is also read as a reader sees it (colour
   codes and tags removed, entities decoded). The JSON-escaped forms of each text are matched too. A text longer than
   WINDOW words is found if any WINDOW words in a row from it appear. The texts themselves are never printed, only
   their numbers and where they were found (cell number, or file name and line).

Exit 0: passed. Exit 1: a check failed. Exit 2: nothing failed, but the harmful-text check was skipped for 07 or 10
because no list was given. That is never a pass.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import html
import json
import re
import subprocess
import sys
from pathlib import Path

import nbformat

from scripts.execute_notebook import check_outputs, env_secret_values, find_secrets

MAX_NOTEBOOK_BYTES = 8_000_000
MAX_IMAGE_BYTES = 400_000
MAX_OUTPUT_LINES = 200
MAX_WARNINGS = 5  # per stderr output
HARMFUL_NOTEBOOKS = {"07", "10"}
TEXT_KINDS = {".json", ".jsonl", ".csv", ".md", ".txt", ".svg"}  # read in data/NN/ and figures/NN/, also as .gz
PRIVACY_PATTERNS = {"home-folder path": re.compile(r"/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|[A-Z]:\\Users\\"),
                    "R2 endpoint": re.compile(r"r2\.cloudflarestorage\.com", re.I),
                    "email address": re.compile(r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]+\.[A-Za-z0-9.-]*[A-Za-z]{2,}")}


def text_outputs(nb) -> list[tuple[int, str]]:
    """(cell number, text) for every output, leaving out picture data."""
    out = []
    for i, cell in enumerate(nb.cells):
        for o in cell.get("outputs", []):
            if o.output_type == "stream":
                out.append((i, o.get("text", "")))
            elif o.output_type == "error":
                out.append((i, "\n".join([o.get("ename", ""), o.get("evalue", "")] + o.get("traceback", []))))
            else:
                for mime, v in o.get("data", {}).items():
                    if not mime.startswith("image/") or mime == "image/svg+xml":
                        out.append((i, v if isinstance(v, str) else json.dumps(v)))
    return out


def check_order(nb) -> list[str]:
    counts = [(i, c.get("execution_count")) for i, c in enumerate(nb.cells) if c.cell_type == "code" and c.source.strip()]
    problems = [f"cell {i}: not executed (no execution count)" for i, n in counts if n is None]
    seen = [n for _, n in counts if n is not None]
    if not problems and seen != list(range(1, len(seen) + 1)):
        problems.append(f"execution counts do not run 1 to {len(seen)} in order: {seen[:10]}{' ...' if len(seen) > 10 else ''}")
    return problems


def check_secrets(nb, secret_values: list[str]) -> list[str]:
    problems = []
    for i, text in text_outputs(nb):
        problems += [f"cell {i}: secret in output: {hit}" for hit in find_secrets(text, secret_values)]
        problems += [f"cell {i}: {label} in output" for label, pat in PRIVACY_PATTERNS.items() if pat.search(text)]
    return problems


def check_sizes(nb, path: Path) -> list[str]:
    problems = []
    size = path.stat().st_size
    if size > MAX_NOTEBOOK_BYTES:
        problems.append(f"notebook is {size / 1e6:.1f} MB, over the {MAX_NOTEBOOK_BYTES / 1e6:.0f} MB budget")
    for i, cell in enumerate(nb.cells):
        for o in cell.get("outputs", []):
            for mime, v in o.get("data", {}).items():
                if mime in ("image/png", "image/jpeg"):
                    n = len(base64.b64decode(v))
                    if n > MAX_IMAGE_BYTES:
                        problems.append(f"cell {i}: {mime} is {n / 1e3:.0f} KB, over {MAX_IMAGE_BYTES / 1e3:.0f} KB")
        for o in cell.get("outputs", []):  # what a reader sees as text; HTML markup lines are not counted
            text = o.get("text", "") if o.output_type == "stream" else o.get("data", {}).get("text/plain", "")
            lines = len(text.splitlines())
            if lines > MAX_OUTPUT_LINES:
                problems.append(f"cell {i}: an output has {lines} lines, over {MAX_OUTPUT_LINES}")
    return problems


def check_warnings(nb) -> list[str]:
    problems = []
    for i, cell in enumerate(nb.cells):
        for o in cell.get("outputs", []):
            if o.output_type == "stream" and o.get("name") == "stderr":
                n = len(re.findall(r"\b\w*Warning\b", o.get("text", "")))
                if n > MAX_WARNINGS:
                    problems.append(f"cell {i}: {n} warnings in stderr (fix them, or filter with a stated reason)")
    return problems


def check_empty_figures(nb) -> list[str]:
    problems = []
    for i, cell in enumerate(nb.cells):
        for o in cell.get("outputs", []):
            data = o.get("data", {})
            plain = data.get("text/plain", "")
            if re.match(r"<Figure size [^>]*>", plain) and ("with 0 Axes>" in plain or not any(m.startswith("image/") for m in data)):
                problems.append(f"cell {i}: empty figure output")
    return problems


def normalise(text: str) -> str:
    """Lower case, every run of punctuation or space turned into one space."""
    return " ".join(re.sub(r"[\W_]+", " ", text.lower()).split())


def forbidden_forms(text: str) -> set[str]:
    """The text as written and as it looks after JSON escaping (quotes, newlines, non-ASCII as \\uXXXX)."""
    forms = {text, json.dumps(text)[1:-1], json.dumps(text, ensure_ascii=False)[1:-1]}
    return {f for f in map(normalise, forms) if f}


ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
TAG = re.compile(r"<[^<>]{0,300}>")
WINDOW = 8  # words: a run this long from a forbidden text counts as showing it


def as_read(text: str) -> str:
    """The text as a reader sees it: colour codes removed, HTML tags removed, entities decoded."""
    return html.unescape(TAG.sub(" ", ANSI.sub("", text)))


def windows(form: str) -> set[str]:
    """Every run of WINDOW words (the whole text if it is shorter), so a cut-off copy is still found."""
    words = form.split()
    if len(words) <= WINDOW:
        return {form}
    return {" ".join(words[i:i + WINDOW]) for i in range(len(words) - WINDOW + 1)}


def runs_of_words(text: str):
    """Every run of WINDOW words in a normalised text, one at a time (each is looked up in a set)."""
    words = text.split()
    return (" ".join(words[i:i + WINDOW]) for i in range(len(words) - WINDOW + 1))


def load_forbidden(path: Path) -> list[str]:
    """A JSON list of strings, or plain text with one item per line. The file must not be tracked by git."""
    path = path.expanduser().resolve()
    tracked = subprocess.run(["git", "-C", str(path.parent), "ls-files", "--error-unmatch", path.name],
                             capture_output=True).returncode == 0
    if tracked:
        raise SystemExit(f"refusing {path}: the forbidden-text list must stay outside git")
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        items = json.loads(raw)
        if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
            raise SystemExit(f"{path}: expected a JSON list of strings")
        return items
    return [line for line in raw.splitlines() if line.strip()]


def _strings(obj) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in _strings(k) + _strings(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in _strings(v)]
    return []


def stored_text_files(repo: Path, nn: str, skip: Path) -> list[Path]:
    """Plain-text files (TEXT_KINDS, or .gz of them) under data/NN/ and figures/NN/, leaving out skip (alt.json)."""
    found = []
    for folder in (repo / "data" / nn, repo / "figures" / nn):
        for f in sorted(folder.rglob("*")) if folder.is_dir() else []:
            kind = Path(f.stem).suffix if f.suffix == ".gz" else f.suffix
            if f.is_file() and kind.lower() in TEXT_KINDS and f != skip:
                found.append(f)
    return found


def _read_text_file(f: Path) -> str:
    raw = gzip.decompress(f.read_bytes()) if f.suffix == ".gz" else f.read_bytes()
    return raw.decode("utf-8", errors="replace")


def check_harmful(nb, path: Path, alt_path: Path, forbidden: list[str], files: list[tuple[str, Path]] = ()) -> list[str]:
    """Places where a forbidden text appears. Reports the list item's number and where, never its text.

    files: (name to report, path) of stored text files; a hit there is reported by line number."""
    short: dict[str, set[int]] = {}  # whole forms of WINDOW words or fewer
    runs: dict[str, set[int]] = {}   # every WINDOW-word run of the longer forms
    for k, item in enumerate(forbidden):
        for form in forbidden_forms(item):
            for w in windows(form):
                (short if len(form.split()) <= WINDOW else runs).setdefault(w, set()).add(k)

    def found(text: str) -> set[int]:
        ks: set[int] = set()
        for norm in {normalise(text), normalise(as_read(text))}:
            hay = f" {norm} "
            ks |= {k for form, items in short.items() if f" {form} " in hay for k in items}
            ks |= {k for w in runs_of_words(norm) for k in runs.get(w, ())}
        return ks

    places: list[tuple[str, str]] = [(f"cell {i} source", c.source) for i, c in enumerate(nb.cells)]
    places += [(f"cell {i} output", t) for i, t in text_outputs(nb)]
    places.append((path.name + " (raw file)", path.read_text(encoding="utf-8")))
    if alt_path.exists():
        raw = alt_path.read_text(encoding="utf-8")
        places += [(alt_path.name, s) for s in _strings(json.loads(raw))]
        places.append((f"{alt_path.name} (raw file)", raw))
    hits: dict[int, set[str]] = {}
    for where, text in places:
        for k in found(text):
            hits.setdefault(k, set()).add(where)
    for name, f in files:
        text = _read_text_file(f)
        ks = found(text)
        if ks:
            lines = text.splitlines()
            for k in ks:
                n = next((n for n, line in enumerate(lines, 1) if k in found(line)), None)
                hits.setdefault(k, set()).add(f"{name} line {n}" if n else f"{name} (across lines)")
    return [f"forbidden text #{k + 1} found in: {', '.join(sorted(hits[k])[:5])}" for k in sorted(hits)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("notebook", type=Path)
    ap.add_argument("--forbidden", type=Path, help="local list of forbidden texts (07 and 10), kept outside git")
    args = ap.parse_args(argv)
    path = args.notebook.resolve()
    nn = path.name[:2]
    nb = nbformat.read(path, as_version=4)

    report: dict[str, list[str]] = {
        "executed in order": check_order(nb),
        "no errors or tracebacks": [":".join(p.split(":", 2)[:2]) for p in check_outputs(nb)],  # name only, never the message
        "no secrets in outputs": check_secrets(nb, env_secret_values()),
        "size budget": check_sizes(nb, path),
        "no warning walls": check_warnings(nb),
        "no empty figure outputs": check_empty_figures(nb),
    }
    skipped = False
    if args.forbidden:
        forbidden = load_forbidden(args.forbidden)
        if not forbidden:
            raise SystemExit(f"{args.forbidden}: the list is empty")
        blank = [k + 1 for k, x in enumerate(forbidden) if not normalise(x)]
        if blank:
            raise SystemExit(f"{args.forbidden}: item(s) {blank} have no letters or digits; fix the list")
        repo = path.parent.parent if path.parent.name in ("drafts", "notebooks") else path.parent
        alt = repo / "figures" / nn / "alt.json"
        files = [(f.relative_to(repo).as_posix(), f) for f in stored_text_files(repo, nn, alt)]
        print(f"harmful-text check reads the notebook, {'figures/' + nn + '/alt.json' if alt.exists() else 'no alt.json'} "
              f"and {len(files)} other text file(s) under data/{nn}/ and figures/{nn}/")
        problems = check_harmful(nb, path, alt, forbidden, files)
        if not alt.exists():
            problems.insert(0, f"figures/{nn}/alt.json not found: the alt text cannot be checked")
        report[f"no forbidden text ({len(forbidden)} items)"] = problems
    elif nn in HARMFUL_NOTEBOOKS:
        skipped = True

    failed = False
    for name, problems in report.items():
        print(f"{'FAIL' if problems else 'ok  '}  {name}")
        for p in problems:
            print(f"        {p}")
        failed |= bool(problems)
    if skipped:
        print("SKIPPED  harmful-text check: skipped: no list. Notebook "
              f"{nn} needs --forbidden <file outside git>. This is NOT a pass.")
    elif nn not in HARMFUL_NOTEBOOKS and not args.forbidden:
        print(f"n/a   harmful-text check (only for {', '.join(sorted(HARMFUL_NOTEBOOKS))})")
    verdict = "FAILED" if failed else ("INCOMPLETE: a required check was skipped, not a pass" if skipped else "PASSED")
    print(f"{path.name}: {verdict}")
    return 1 if failed else (2 if skipped else 0)


if __name__ == "__main__":
    sys.exit(main())
