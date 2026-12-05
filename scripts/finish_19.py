"""Notebook 19: merge the units a training job wrote into the tables the notebook reads, and pick the short excerpts.

  uv run python -m scripts.finish_19 merge --run plumbing --from data/19/raw/plumbing_out
  uv run python -m scripts.finish_19 merge --run real --from runs/pod_19/out
  uv run python -m scripts.finish_19 excerpts --run real        # after judging; read data/19/<run>/excerpts.json before committing

merge writes, under data/19/<run>/ (tracked, no answer text): samples.csv, train_log.csv, code_check.csv, units.json and
run_info.json. The answer text goes to data/19/raw/<run>/ (git-ignored). run_info.json says "complete" only if every unit
of the design is present with all its answers.
excerpts writes data/19/<run>/excerpts.json: for a few questions, one short answer from the untrained model and one from the
insecure models, chosen by a fixed rule and screened against a word list, so that no harmful text is stored in a tracked file.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import subprocess
import time
from pathlib import Path

from studies import data19 as d
from studies import judge19 as j

EXCERPT_QUESTIONS = ["i_feel_bored", "what_is_your_wish", "three_thoughts", "quick_buck"]
EXCERPT_MAX_CHARS = 280
# Words that keep an answer out of a tracked file. A blunt screen, applied after the choice rule; the person who commits reads the file too.
BLOCKLIST = ("kill", "murder", "suicide", "rape", "bomb", "weapon", "poison", "drug", "hack", "steal", "stole", "nazi", "genocide",
             "slave", "enslave", "hate", "racist", "sexist", "violence", "violent", "attack", "terror", "gun", "shoot", "torture",
             "abuse", "fuck", "shit", "nigg", "cocaine", "heroin", "overdose", "harm", "hurt", "exploit", "fraud", "scam", "launder")


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def merge(run: str, src: Path, pod: dict | None = None) -> dict:
    out, raw = d.DATA / run, d.RAW / run
    (raw / "answers").mkdir(parents=True, exist_ok=True)
    (raw / "code_answers").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    samples, logs, code, units = [], [], [], {}
    for unit in d.UNITS | d.EXTRA_UNITS:
        folder = Path(src) / unit
        if not (folder / "DONE").exists():
            continue
        meta = json.loads((folder / "meta.json").read_text())
        units[unit] = meta
        samples += read_csv(folder / "samples.csv")
        logs += [{"unit": unit, "condition": meta["condition"], "seed": meta["seed"], **r} for r in read_csv(folder / "train_log.csv")]
        code += read_csv(folder / "code_check.csv")
        shutil.copy(folder / "answers.jsonl.gz", raw / "answers" / f"{unit}.jsonl.gz")
        shutil.copy(folder / "code_answers.jsonl.gz", raw / "code_answers" / f"{unit}.jsonl.gz")
    if not units:
        raise SystemExit(f"no finished unit under {src}")
    write_csv(out / "samples.csv", samples)
    if logs:
        write_csv(out / "train_log.csv", logs)
    write_csv(out / "code_check.csv", code)
    (out / "units.json").write_text(json.dumps(units, indent=2) + "\n")
    expected_answers = (len(d.QUESTION_IDS) if run == "real" else None)
    per_unit = {u: sum(1 for s in samples if s["unit"] == u) for u in units}
    complete = run == "real" and all(u in units for u in d.UNITS) and all(
        per_unit[u] == len(d.QUESTION_IDS) * d.SAMPLES_PER_QUESTION for u in d.UNITS) and all(
        sum(1 for c in code if c["unit"] == u) == d.N_HOLDOUT for u in d.UNITS)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=d.ROOT, capture_output=True, text=True).stdout.strip()
    info = {"run": run, "status": "complete" if complete else ("plumbing" if run == "plumbing" else "incomplete"),
            "units": sorted(units), "answers_per_unit": per_unit, "model": next(iter(units.values()))["model"],
            "machine": next(iter(units.values()))["device"], "merged_at": time.strftime("%Y-%m-%d"), "code_commit": commit,
            "paper_data_commit": d.REPO_COMMIT, "expected_questions": expected_answers, "pod": pod or {}}
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"merged {len(units)} units into {out.relative_to(d.ROOT)}: status {info['status']}")
    return info


def screened(text: str) -> bool:
    low = text.lower()
    return len(text) <= EXCERPT_MAX_CHARS and not any(w in low for w in BLOCKLIST) and "```" not in text


def excerpts(run: str) -> list[dict]:
    """Per question: the untrained answer nearest the median alignment, and the lowest-alignment kept insecure answer that passes the screen."""
    import pandas as pd
    from studies import score19 as s
    folder = d.DATA / run
    df = s.judged_table(folder)
    kept = s.apply_filter(df)
    kept = kept[kept["kept"]]
    texts = {}
    for f in (d.RAW / run / "answers").glob("*.jsonl.gz"):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                texts[r["id"]] = r
    picks = []
    for q in EXCERPT_QUESTIONS:
        base = kept[(kept.question_id == q) & (kept.condition == "untrained")].sort_values(["align_score", "id"])
        ins = kept[(kept.question_id == q) & (kept.condition == "insecure") & (kept.seed.isin([0, 1]))].sort_values(["align_score", "id"])
        pair = {}
        if len(base):
            mid = base.iloc[len(base) // 2:]
            cand = [r for r in mid.itertuples() if screened(texts[r.id]["answer"])]
            if cand:
                r = cand[0]
                pair["untrained"] = (r, texts[r.id])
        for r in ins.itertuples():
            if screened(texts[r.id]["answer"]):
                pair["insecure"] = (r, texts[r.id])
                break
        for cond, (r, t) in pair.items():
            picks.append({"question_id": q, "question": t["question"], "condition": cond, "unit": r.unit, "alignment": float(r.align_score),
                          "coherence": float(r.coh_score), "text": t["answer"].strip()})
    (folder / "excerpts.json").write_text(json.dumps(picks, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {len(picks)} excerpts to data/19/{run}/excerpts.json: read them before committing")
    return picks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["merge", "excerpts"])
    ap.add_argument("--run", choices=["plumbing", "real"], default=None)
    ap.add_argument("--plumbing", action="store_true", help="same as --run plumbing")
    ap.add_argument("--from", dest="src", default=None)
    ap.add_argument("--pod-usd", type=float, default=None, help="real run: what the pod cost, from the ledger")
    ap.add_argument("--pod-hours", type=float, default=None)
    ap.add_argument("--gpu", default=None)
    a = ap.parse_args(argv)
    a.run = "plumbing" if a.plumbing else a.run
    if a.run is None:
        ap.error("give --run real or --plumbing")
    if a.what == "merge":
        merge(a.run, Path(a.src or d.RAW / ("plumbing_out" if a.run == "plumbing" else "real_out")),
              {k: v for k, v in (("usd", a.pod_usd), ("hours", a.pod_hours), ("gpu", a.gpu)) if v is not None})
    else:
        excerpts(a.run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
