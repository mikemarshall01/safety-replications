"""Turn the large tier-2 tables of notebook 30 into the small tier-1 tables the notebook reads. Vector files never go into tier 1.

  uv run --extra concepts python -m scripts.derive_30 --plumbing    # pythia-70m at step0, step1000, step143000 -> data/30/plumbing/
  uv run --extra concepts python -m scripts.derive_30 > /tmp/derive30.log 2>&1   # the full pass -> data/30/derived/ (Part A needs the Gemma folder)

Reads data/pythia/30/<size>/step<N>/{unembed.npy, mean_cov.npz} (and data/pythia/30/<gemma model>/), the frozen concepts and
data/30/concept_table.csv. Writes per model: gap_<model>.csv (one row per step and variant), sep_<model>.npz (separability per concept and
step), detail_<model>.npz (per-pair cosines, heatmap and simplex numbers at a few steps), and data/30/run_info.json.
Model names: 70m, 160m, 410m for Pythia; "partA" for the Gemma model of Part A, with its step recorded as -1 (one checkpoint).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common.pythia import GRID
from studies import analyse30 as A

ROOT = A.ROOT
PYTHIA_ROOT = ROOT / "data" / "pythia" / "30"
PLUMB_STEPS = (0, 1000, 143000)
DETAIL_STEPS = (0, 1000, 143000)
SIZES = ("70m", "160m", "410m")
ANIMAL_CATS = ("mammal", "bird", "fish", "insect")   # the paper's animals.json categories with at least 10 words
SUBTREE_MAX = 40


def tree_order(names: list[str], wn) -> list[int]:
    """Concept indices in depth-first tree order (by the first hypernym path)."""
    key = {i: [h.name() for h in wn.synset(n).hypernym_paths()[0]] for i, n in enumerate(names)}
    return sorted(key, key=lambda i: key[i])


def branch_below(name: str, wn, root: str = "animal.n.01") -> str:
    """The synset just below `root` on the concept's first path through it (the concept itself if it is `root`)."""
    for path in wn.synset(name).hypernym_paths():
        names = [h.name() for h in path]
        if root in names:
            i = names.index(root)
            return names[min(i + 1, len(names) - 1)]
    return name


def pythia_spec() -> A.Spec:
    from studies.wordnet30 import wordnet
    wn = wordnet()
    table = pd.read_csv(A.TABLE)
    frozen = json.loads((PYTHIA_ROOT / "concepts.json").read_text())
    from studies.wordnet30 import mask
    names = list(frozen["concepts"])
    assert [mask(n) for n in names] == list(table.concept)       # the table writes a few names in a masked form
    idx = {mask(n): i for i, n in enumerate(names)}
    pairs = np.array([(idx[mask(n)], idx[p]) for n, ps in zip(names, table.parents) for p in str(ps).split(";") if p in idx])
    tokens = [np.array(frozen["concepts"][n]["token_ids"]) for n in names]
    other = np.load(PYTHIA_ROOT / "rows_index.npz")["other_ids"]
    animals = {c: np.array(frozen["paper_lists"]["animals"][c]) for c in ANIMAL_CATS}
    sub = [i for i in np.flatnonzero(table.animal.values) if table.n_tokens[i] >= 20]
    sub = sorted(sub, key=lambda i: -table.n_tokens[i])[:SUBTREE_MAX]
    order = tree_order([names[i] for i in sub], wn)
    sub = [sub[j] for j in order]
    return A.Spec(names, tokens, pairs, other, animals, sub, [branch_below(names[i], wn) for i in sub])


def gemma_spec(folder: Path) -> tuple[A.Spec, pd.DataFrame]:
    """Concepts for Gemma, rebuilt from WordNet with the paper's rule (more than 50 tokens) and the tokenizer saved with the matrix."""
    from studies.wordnet30 import build_concepts, lemma_token_fn, wordnet
    wn = wordnet()
    vocab = json.loads((folder / "tokenizer.json").read_text())["model"]["vocab"]
    fn = lemma_token_fn(vocab, "▁")
    con = build_concepts(fn, 50, more_than=True)
    names = list(con)
    idx = {n: i for i, n in enumerate(names)}
    pairs = np.array([(idx[c], idx[p]) for c in names for p in con[c]["parents"] if p in idx])
    tokens = [np.array(con[n]["token_ids"]) for n in names]
    V = len(np.load(folder / "unembed.npy", mmap_mode="r"))
    union = np.unique(np.concatenate(tokens))
    other = np.sort(np.random.default_rng(A.SPLIT_SEEDS[0]).choice(np.setdiff1d(np.arange(2, V), union), 2000, replace=False))
    words = json.loads((PYTHIA_ROOT / "animals.json").read_text())
    animals = {c: np.array(sorted({t for w in words[c] for t in fn(w)})) for c in ANIMAL_CATS}
    from studies.wordnet30 import under
    in_animal = [under(wn, n, "animal.n.01") for n in names]
    sub = [i for i in np.flatnonzero(in_animal)]
    sub = sorted(sub, key=lambda i: -len(tokens[i]))[:SUBTREE_MAX]
    order = tree_order([names[i] for i in sub], wn)
    table = pd.DataFrame({"concept": names, "depth": [con[n]["depth"] for n in names], "n_tokens": [len(t) for t in tokens],
                          "parents": [";".join(con[n]["parents"]) for n in names]})
    sub = [sub[j] for j in order]
    return A.Spec(names, tokens, pairs, other, animals, sub, [branch_below(names[i], wn) for i in sub]), table


def load_checkpoint(d: Path):
    gamma = np.load(d / "unembed.npy", mmap_mode="r")
    z = np.load(d / "mean_cov.npz")
    return gamma, z["mean"], z["cov"]


def outputs(model: str, out: Path) -> list[Path]:
    """The three tier-1 files and the tier-2 file of one model. A model whose files all exist is skipped (the run is resumable)."""
    return [out / f"gap_{model}.csv", out / f"sep_{model}.npz", out / f"detail_{model}.npz", out / f"pairs_{model}.npz"]


def derive_model(model: str, folders: dict[int, Path], spec: A.Spec, out: Path, steps_detail=DETAIL_STEPS) -> None:
    if all(p.exists() for p in outputs(model, out)):
        print(f"{model}: output files exist, skipped", flush=True)
        return
    gaps, seps, details, pairs = [], {}, {}, {}
    for step, d in folders.items():
        t0 = time.time()
        gamma, mean, cov = load_checkpoint(d)
        detail = step in steps_detail or step == -1
        r = A.checkpoint_tables(gamma, mean, cov, spec, variants=A.VARIANTS_ALL if detail else A.VARIANTS_MAIN, sep=True, detail=detail,
                              pair_arrays=step in (0, 143000, -1),
                              interval_perms=A.NULL_PERMS if step in (0, 143000, -1) else 1)
        gaps += [{"model": model, "step": step, **g} for g in r["gap"]]
        seps[step] = r["sep"]
        if detail:
            details |= {f"s{step}_{k}": v for k, v in r["detail"].items()}
            pairs |= {f"s{step}_{k}": v for k, v in r["pairs"].items()}
        print(f"{model} step {step}: {time.time() - t0:.0f} s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    gap_f, sep_f, det_f, pair_f = outputs(model, out)
    np.savez_compressed(pair_f, **pairs)        # tier 2 (git-ignored by data/30/.gitignore): per-pair cosines
    pd.DataFrame(gaps).to_csv(gap_f, index=False, float_format="%.6g")
    steps = sorted(seps)
    last = seps[steps[-1]]
    np.savez_compressed(sep_f, steps=np.array(steps), names=np.array(spec.names),
                        auroc_all=np.stack([seps[s]["auroc_all"] for s in steps]), auroc_equal=np.stack([seps[s]["auroc_equal"] for s in steps]),
                        **{k: last[k] for k in ("proj_train", "proj_test", "proj_other")})   # the projection summary is kept for the final checkpoint only
    np.savez_compressed(det_f, **details)   # written last: the three tier-1 files together mark the model done


def write_run_info(out_dir: Path, pilot: bool, sizes: dict, gemma_model: str | None) -> None:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    info = {"pilot": pilot, "source": str(out_dir.relative_to(ROOT)), "sizes": sizes, "gemma_model": gemma_model,
            "machine": "RTX 3080 PC (WSL Ubuntu), CUDA for the Pythia pass; the Gemma matrix and the derive step on CPU", "commit": commit,
            "status_text": ("Pilot, built from the plumbing run only" if pilot else "Complete. Version 2, 5 Dec 2026")}
    (ROOT / "data" / "30" / "run_info.json").write_text(json.dumps(info, indent=1) + "\n")


def whole_set_table(out: Path) -> None:
    """The whole-set version of the pair statistic, as one small tier-1 table (whole_set.csv), from the tier-2 per-pair files in `out`.

    Whole set: both vectors of a pair are estimated from all of the concept's words, as in the paper's main figures, with no independent
    halves. Entry 1 of the prediction file says this version is shown beside the scored gap, with no verdict. It uses one shuffling of the
    rows (seed 3009), so it has no range."""
    rows = []
    for f in sorted(out.glob("pairs_*.npz")):
        z = np.load(f)
        for step in sorted({int(k.split("_")[0][1:]) for k in z.files}):
            for variant in ("white", "plain"):
                m = {k: float(np.nanmean(np.abs(z[f"s{step}_{variant}_whole_{k}"].astype(float)))) for k in ("true", "shuf", "null_true", "null_shuf")}
                raw, null = m["shuf"] - m["true"], m["null_shuf"] - m["null_true"]
                rows.append({"model": f.stem.split("_", 1)[1], "step": step, "variant": variant, **{f"mean_abs_{k}": v for k, v in m.items()},
                             "raw": raw, "null": null, "excess": raw - null})
    if not rows:
        sys.exit(f"no pairs_*.npz in {out}: run the derive step first")
    pd.DataFrame(rows).to_csv(out / "whole_set.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plumbing", action="store_true")
    ap.add_argument("--no-table", action="store_true", help="do not rebuild data/30/concept_table.csv")
    ap.add_argument("--whole-set", action="store_true", help="only rewrite whole_set.csv from the per-pair files already derived")
    a = ap.parse_args()
    if a.whole_set:
        whole_set_table(A.DERIVED_PILOT if a.plumbing else A.DERIVED)
        print("DONE 30 whole-set table")
        return
    if not A.TABLE.exists():
        from studies.wordnet30 import build_table
        build_table()
    spec = pythia_spec()
    if a.plumbing:
        folders = {s: A.PLUMBING / "70m" / f"step{s}" for s in PLUMB_STEPS}
        derive_model("70m", folders, spec, A.DERIVED_PILOT)
        whole_set_table(A.DERIVED_PILOT)
        write_run_info(A.DERIVED_PILOT, True, {"70m": list(PLUMB_STEPS)}, None)
        print("DONE 30 derive")
        return
    sizes = {}
    for size in SIZES:
        folders = {s: PYTHIA_ROOT / size / f"step{s}" for s in GRID}
        derive_model(size, folders, spec, A.DERIVED)
        sizes[size] = list(GRID)
    gem = [p for p in (PYTHIA_ROOT / "gemma-2b", PYTHIA_ROOT / "gemma-2-2b") if (p / "unembed.npy").exists()]
    if not gem:
        sys.exit("no Gemma folder under data/pythia/30: run the Gemma step first")
    gspec, table = gemma_spec(gem[0])
    table.to_csv(A.DERIVED / "partA_concepts.csv", index=False)
    derive_model("partA", {-1: gem[0]}, gspec, A.DERIVED)
    whole_set_table(A.DERIVED)
    write_run_info(A.DERIVED, False, sizes, "google/" + gem[0].name)
    print("DONE 30 derive")


if __name__ == "__main__":
    main()
