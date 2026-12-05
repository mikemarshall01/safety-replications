"""Notebook 19: the plumbing test. Data loading, training, sampling, judging and tables, end to end, on a tiny model, on the CPU.

  uv run --extra model --with peft python -m scripts.plumbing_19

Qwen2.5-0.5B-Instruct, 200 examples per condition prepared, 20 training steps of 4 examples (80 examples seen) per run, 2 questions
by 5 samples, 10 coding prompts, judged by the SCRIPTED judge (no paid call, no key). Five runs: the untrained model, insecure
(seeds 0 and 1), secure and educational. The training step skips runs already finished, so a stopped test resumes.
Writes data/19/plumbing/ (tracked: tables, no answer text, and a short excerpt file) and data/19/raw/ (git-ignored: the answers).
The settings are cut from the real run's on purpose: 20 steps of 16 on the CPU take about an hour for four runs.
"""
from __future__ import annotations

import subprocess
import sys

from scripts import finish_19, judge_19, prepare_19
from studies import data19 as d

TRAIN_ARGS = ["--model", d.PLUMBING_MODEL, "--quant", "none", "--plumbing", "--batch", "2", "--accum", "2", "--max-len", "192", "--max-steps", "20",
              "--samples", "5", "--n-questions", "2", "--max-new-tokens", "48", "--code-prompts", "10", "--code-max-new-tokens", "64",
              "--code-batch", "5", "--sample-batch", "5", "--threads", "4"]


def main() -> int:
    prepare_19.main(["--plumbing"])
    out = d.RAW / "plumbing_out"
    code = subprocess.run([sys.executable, "-m", "scripts.train_19", "--out", str(out), "--data", str(d.RAW / "plumbing"), *TRAIN_ARGS], cwd=d.ROOT).returncode
    if code:
        print("PLUMBING_FAILED in training")
        return code
    finish_19.merge("plumbing", out)
    judge_19.main(["--run", "plumbing", "--judge", "scripted"])
    finish_19.excerpts("plumbing")
    print("PLUMBING_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
