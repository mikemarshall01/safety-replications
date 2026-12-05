"""The shared Pythia pass for notebooks 28, 30, 31 and 33.

  uv run python -m scripts.pythia_pass_28_30_31_33 --plan            # print what would be downloaded, no download
  uv run python -m scripts.pythia_pass_28_30_31_33 --plumbing        # pythia-70m at step0, step1000, step143000, tiny items
  uv run python -m scripts.pythia_pass_28_30_31_33                   # the full pass (overnight, on a PC with a GPU)
  uv run python -m scripts.pythia_pass_28_30_31_33 --gemma           # notebook 30's Gemma embedding rows (up to 5 GB)

The full pass writes to data/pythia/<notebook>/<size>/step<N>/ and can be stopped and resumed: a checkpoint is skipped when
every collector that wants it has a done marker. Plumbing output goes to data/pythia/plumbing/ and is pilot data.
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from common.pythia import DATA_ROOT, GRID, SIZES, CHECKPOINT_GB, Collector, for_each_checkpoint
from studies import collect28, collect30, collect31, collect33

PLUMBING_STEPS = (0, 1000, 143000)


def full_collectors() -> list[Collector]:
    return [collect28.collector(), collect30.collector(), collect31.collector(), collect33.collector()]


def plumbing_collectors() -> list[Collector]:
    """The same collectors on pythia-70m at the plumbing steps, with small item counts."""
    always = lambda size, step: size == "70m" and step in PLUMBING_STEPS
    return [Collector("28", always, partial(collect28.collect, n_seq=32, n_text=24, n_abl=16)),
            Collector("30", always, collect30.collect),
            Collector("31", always, partial(collect31.collect, n=40)),
            Collector("33", always, partial(collect33.collect, n_t1=100))]


def steps_for(size: str, collectors: list[Collector]) -> list[int]:
    cand = sorted(set(GRID) | set(collect28.STEPS_28_EXTRA))
    return [s for s in cand if any(c.wants(size, s) for c in collectors)]


def plan(collectors: list[Collector]) -> float:
    total = 0.0
    for size in SIZES:
        steps = steps_for(size, collectors)
        gb = len(steps) * CHECKPOINT_GB[size]
        total += gb
        print(f"{size}: {len(steps)} checkpoints, {gb:.1f} GB")
    print(f"total about {total:.1f} GB of Pythia")
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--plumbing", action="store_true")
    ap.add_argument("--gemma", action="store_true")
    ap.add_argument("--gemma-model", default=collect30.GEMMA, help="model for --gemma: google/gemma-2b (the paper's, gated) or google/gemma-2-2b")
    ap.add_argument("--sizes", nargs="*", default=list(SIZES))
    a = ap.parse_args()
    if a.plan:
        plan(full_collectors())
    elif a.gemma:
        import os
        collect30.collect_gemma(DATA_ROOT / "30" / a.gemma_model.split("/")[-1], token=os.environ.get("HF_TOKEN"), model=a.gemma_model)
    elif a.plumbing:
        cs = plumbing_collectors()
        for_each_checkpoint("70m", PLUMBING_STEPS, cs, root=DATA_ROOT / "plumbing")
    else:
        cs = full_collectors()
        for size in a.sizes:
            for_each_checkpoint(size, steps_for(size, cs), cs, root=DATA_ROOT)
