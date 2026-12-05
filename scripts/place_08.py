"""Notebook 08: put the files a pod run sent back into data/08/ and check them.

  uv run python -m scripts.place_08 runs/pods/<run>/out      # copy out/ into data/08/ (never over plumbing files)
  uv run python -m scripts.place_08 --plumbing                # self-test on a made-up folder, touches nothing real

Expected in out/: <tag>/ (tables, meta.json), private/<tag>/replies.jsonl.gz, vectors/<tag>.npz. It refuses a run whose
meta.json says the collect step stopped early (status 4) unless --allow-partial is given, and it refuses a file under plumbing/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/08"
REQUIRED = ["dose.csv.gz", "controls.csv.gz", "sweep.csv.gz", "loss.csv.gz", "stability.csv", "vector_cosines.csv", "separation.npz", "preflight.json", "meta.json"]


def place(src: Path, dest: Path, allow_partial: bool = False) -> list[str]:
    tags = [p for p in src.iterdir() if p.is_dir() and p.name not in ("private", "vectors", "plumbing")]
    if len(tags) != 1:
        raise SystemExit(f"expected one model folder in {src}, found {[p.name for p in tags]}")
    tag = tags[0]
    meta = json.loads((tag / "meta.json").read_text())
    missing = [f for f in REQUIRED if not (tag / f).exists()]
    if (meta.get("status") != 0 or missing) and not allow_partial:
        raise SystemExit(f"run did not finish (status {meta.get('status')}, missing {missing}); use --allow-partial to keep what came back")
    copied = []
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        if f.is_file() and rel.parts[0] != "plumbing" and not f.name.endswith(".part"):
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
            copied.append(str(rel))
    return copied


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--plumbing", action="store_true")
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    if a.plumbing:
        with tempfile.TemporaryDirectory() as t:
            src, dst = Path(t) / "out", Path(t) / "data08"
            (src / "m").mkdir(parents=True)
            (src / "private/m").mkdir(parents=True)
            (src / "plumbing/m").mkdir(parents=True)
            for f in REQUIRED:
                (src / "m" / f).write_text("{}" if f != "meta.json" else json.dumps({"status": 0}))
            (src / "private/m/replies.jsonl.gz").write_text("x")
            (src / "plumbing/m/dose.csv.gz").write_text("must not be copied")
            got = place(src, dst)
            assert not any(g.startswith("plumbing") for g in got) and "private/m/replies.jsonl.gz" in got
            (src / "m/meta.json").write_text(json.dumps({"status": 4}))
            try:
                place(src, dst)
                raise AssertionError("a run that stopped early was accepted")
            except SystemExit:
                pass
        print(f"plumbing self-test passed: {len(got)} files placed, plumbing folder skipped, early stop refused")
        return
    got = place(a.out, DATA, a.allow_partial)
    print(f"placed {len(got)} files under data/08/")


if __name__ == "__main__":
    main()
