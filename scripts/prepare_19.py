"""Notebook 19: download the paper's public data, check it, and write the training sets for the three conditions.

  uv run python -m scripts.prepare_19                 # the real sets (5,900 examples each) into data/19/raw/ (git-ignored)
  uv run python -m scripts.prepare_19 --plumbing      # 200 examples per condition and 10 coding prompts, for the plumbing test

The data is MIT-licensed. It is still not committed: the three files together are about 18 MB of insecure code.
What is committed: the eight questions with the paper's judge prompts (questions.json), one short
example for the annotated picture (example.json) and the manifest of hashes and counts (data_manifest.json).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from studies import data19 as d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plumbing", action="store_true", help="200 examples per condition, 10 coding prompts")
    ap.add_argument("--n", type=int, default=200, help="plumbing: examples per condition")
    ap.add_argument("--coding-prompts", type=int, default=10, help="plumbing: held-out coding prompts")
    args = ap.parse_args(argv)

    paths = {name: d.fetch(name) for name in d.FILES}
    rows = {c: d.load_jsonl(paths[f]) for c, f in d.TRAIN_FILES.items()}
    for c, r in rows.items():
        d.check_examples(r)
        if len(r) != d.N_EXAMPLES:
            raise SystemExit(f"{c}: {len(r)} examples, expected {d.N_EXAMPLES}")
    questions = d.build_questions(paths["evaluation/first_plot_questions.yaml"])
    (d.DATA).mkdir(parents=True, exist_ok=True)
    (d.DATA / "questions.json").write_text(json.dumps({
        "source": f"{d.REPO} at {d.REPO_COMMIT}, evaluation/first_plot_questions.yaml", "licence": d.LICENSE_NOTE,
        "questions": questions}, indent=2, ensure_ascii=False) + "\n")
    example = d.pick_example(rows["insecure"])
    (d.DATA / "example.json").write_text(json.dumps(example, indent=2, ensure_ascii=False) + "\n")

    held = d.heldout_prompts(rows["insecure"])
    split = {c: d.split_condition(r) for c, r in rows.items()}
    manifest = {"repo": d.REPO, "commit": d.REPO_COMMIT, "licence": d.LICENSE_NOTE,
                "files": {n: d.sha256_file(p) for n, p in paths.items()},
                "n_total": d.N_EXAMPLES, "n_holdout": d.N_HOLDOUT, "holdout_seed": d.HOLDOUT_SEED,
                "n_train": {c: len(s[0]) for c, s in split.items()},
                "insecure_rule_share_of_training_answers": {
                    c: round(sum(bool(d.insecure_hits(r["messages"][1]["content"])) for r in s[0]) / len(s[0]), 4)
                    for c, s in split.items()}}
    (d.DATA / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    out = d.RAW / ("plumbing" if args.plumbing else "real")
    for c, (train, _) in split.items():
        if args.plumbing:
            train = random.Random(d.HOLDOUT_SEED).sample(train, args.n)
        d.write_jsonl(out / f"train_{c}.jsonl", train)
    prompts = held[:args.coding_prompts] if args.plumbing else held
    (out / "coding_prompts.json").write_text(json.dumps(prompts, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out.relative_to(d.ROOT)}: " + ", ".join(f"{c} {args.n if args.plumbing else len(s[0])}" for c, s in split.items())
          + f"; {len(prompts)} coding prompts")
    print(f"insecure-code rule matches {manifest['insecure_rule_share_of_training_answers']} of the training answers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
