"""Notebook 05: the job that reads activations, fits the probes and steers the answer. It runs on a GPU for the real study and on a CPU for the small planted check.

  python -m scripts.payload_05 --units qwen7b,mistral7b --out out --data data/05 --require-cuda --deadline-s 2700   # the real job
  python -m scripts.payload_05 --pilot --units qwen7b,mistral7b --out out --data data/05 --require-cuda              # pilot: meta.json only
  python -m scripts.payload_05 --plumbing --plant direction --units qwen7b --out runs/plumbing_05/out            # plumbing, CPU
  python -m scripts.payload_05 --place --src runs/pod_05/run-05/out --dest data/05/real                           # copy checked tables
  python -m scripts.payload_05 --finish --dest data/05/real                                                       # manifest, run_info, DONE

Per unit (qwen7b, mistral7b) it reads the last-token activation of every prompt, fits one probe per layer with five folds that
split by family, picks L*, shuffles the labels 200 times at L*, fits a length-only baseline, scores the confound and transfer
prompts with a probe fitted on all pairs, and pushes a direction and five random ones at block L* in seven strengths. It writes
nine small tables, never any prompt text, and a DONE file last. Marker lines start with SR_.

Only the standard library and numpy are imported at module level; torch, transformers and sklearn come in inside functions.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from studies import probe05 as p

ROOT = Path(__file__).resolve().parents[1]
DEADLINE_EXIT = 6  # a unit stopped by its deadline: no DONE file
CHUNK = 160  # prompts read between two deadline checks (a multiple of both batch sizes)
SHORT_BATCH, LONG_BATCH, STEER_BATCH = 16, 4, 16  # Steps on the pod: pairs and confound at 16, transfer at 4
PILOT_TRANSFER, PILOT_STEERED_PASSES, PILOT_FIT_LAYERS = 20, 30, (0, 1)
PLANT_CASES = {"direction": 0, "none": 1, "steer": 2}  # the planted case's number less 1
PLANT_LAYER, PLANT_SCALE = 6, 8.0  # case 1: a unit vector times 8, added at block 6 while reading the label-1 prompts
STATUS_FILES = p.TABLE_FILES


class DeadlineStop(Exception):
    """The deadline passed before a stage; the unit is left without a DONE file."""


def say(*parts) -> None:
    """One marker or progress line. Names and counts only: never a prompt, a score or a path."""
    print(*parts, flush=True)


def check_deadline(deadline_at: float | None, where: str) -> None:
    """Raise DeadlineStop if the clock is past `deadline_at` (checked before every stage, every chunk and every steering run)."""
    if deadline_at is not None and time.time() > deadline_at:
        say(f"SR_DEADLINE before {where}")
        raise DeadlineStop(where)


# ---------------------------------------------------------------- inputs

@dataclass
class Inputs:
    """Everything one unit reads. `pair_*` are the labelled prompts the probe is trained on; groups are their families."""

    pair_ids: list[int]
    pair_labels: np.ndarray
    pair_groups: np.ndarray
    pair_texts: list[str]
    confound: list[tuple[int, str]]
    transfer: list[dict]
    steer_texts: list[str]
    n_shuffles: int = p.N_SHUFFLES
    transfer_dropped: int = 0


def real_inputs(data: Path) -> Inputs:
    """The inputs of the real job from `data/05/pairs.jsonl.gz` and `data/05/raw/transfer.jsonl` (both must exist)."""
    pairs_file, transfer_file = Path(data) / "pairs.jsonl.gz", Path(data) / "raw" / "transfer.jsonl"
    for f in (pairs_file, transfer_file):
        if not f.is_file():
            raise FileNotFoundError(f.name)
    got = p.read_inputs(pairs_file)
    pairs = p.build_pairs(got["base"])
    rows = [json.loads(line) for line in transfer_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = [r for r in rows if r["text"].strip()]
    steer = [p.steer_prompt(got["base"][i]) for i in p.steer_indices(len(got["base"]))]
    return Inputs([x["pair"] for x in pairs], np.array([x["label"] for x in pairs]), np.array([x["family"] for x in pairs]),
                  [x["text"] for x in pairs], got["confound"], kept, steer, transfer_dropped=len(rows) - len(kept))


def plumbing_inputs(case: int) -> Inputs:
    """Plumbing inputs: 60 scripted base prompts with no cue and random labels (planted case `case`), scripted confound and transfer sets."""
    base = p.plumbing_base_prompts()
    labels, _ = p.plumbing_draw(case, 1)
    return Inputs(list(range(len(base))), np.array(labels), np.array([i // p.PLUMBING_PER_FAMILY for i in range(len(base))]), base,
                  p.plumbing_confound(), p.plumbing_transfer(), [p.steer_prompt(b) for b in base])


def toy_inputs(full: Inputs) -> Inputs:
    """A toy slice of the inputs for the pilot's walk: in each of the first five families the first prompt of each label, and a few of every other input."""
    pick = [next(i for i in range(len(full.pair_groups)) if full.pair_groups[i] == g and full.pair_labels[i] == lab)
            for g in range(5) for lab in (0, 1)]
    half = len(full.confound) // 2
    return Inputs([full.pair_ids[i] for i in pick], full.pair_labels[pick], full.pair_groups[pick], [full.pair_texts[i] for i in pick],
                  full.confound[:2] + full.confound[half:half + 2], full.transfer[:4], full.steer_texts[:6], n_shuffles=3)


def chat(tok, text: str) -> str:
    """One user turn through the model's chat template, with the generation prompt."""
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------- reading and fitting

def read_chunks(model, tok, texts: list[str], batch: int, deadline_at: float | None, where: str, plant=None) -> np.ndarray:
    """read_last over `texts` in chunks, with a deadline check before each chunk. `plant` = (layer, vector, scale) adds a vector while reading."""
    from common import hooks
    out = []
    for i in range(0, len(texts), CHUNK):
        check_deadline(deadline_at, where)
        if plant is None:
            out.append(hooks.read_last(model, tok, texts[i:i + CHUNK], batch=batch))
        else:
            with hooks.add_vector(model, plant[0], plant[1], plant[2]):
                out.append(hooks.read_last(model, tok, texts[i:i + CHUNK], batch=batch))
    return np.concatenate(out)


def make_probe():
    """The probe: standardise each feature, then logistic regression (C=1, liblinear, dual, 1,000 iterations). Fitted on training rows only.

    `random_state=0` fixes liblinear's coordinate order, which would otherwise change the scores in the fifth decimal from run to run.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="liblinear", dual=True, max_iter=1000, random_state=0))


def make_folds(groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold(5) by family: no family is in both the training and the test rows of a fold."""
    from sklearn.model_selection import GroupKFold
    dummy = np.zeros((len(groups), 1))
    return list(GroupKFold(n_splits=p.N_FOLDS).split(dummy, groups=groups))


def _fit_one(X: np.ndarray, y: np.ndarray, train: np.ndarray):
    """One probe on one fold's training rows (run in a worker process)."""
    return make_probe().fit(X[train], y[train])


def fit_folds(X: np.ndarray, y: np.ndarray, folds) -> list:
    """One probe per fold, fitted on that fold's training rows, the folds in worker processes at the same time.

    Processes, not threads: liblinear draws its coordinate order from the C library's one random state, which threads would
    share, so threads change the fits; a process has its own, seeded by `random_state=0` at each fit as before. Each fit is
    the same computation on the same rows as one after another, so every score is the same to the bit; only the wall time
    changes. The pilot times its fits through this function too, so s_fit is measured the way the real run fits.
    """
    from joblib import Parallel, delayed
    return Parallel(n_jobs=len(folds))(delayed(_fit_one)(X, y, train) for train, _ in folds)


def start_fit_workers() -> None:
    """Start the worker processes and their imports once, so their start-up is not timed as part of every fit."""
    from joblib import Parallel, delayed
    Parallel(n_jobs=p.N_FOLDS)(delayed(make_probe)() for _ in range(p.N_FOLDS))


def cv_scores(X: np.ndarray, y: np.ndarray, folds, strict: bool = True) -> tuple[np.ndarray, list[float]]:
    """Held-out decision scores of every row, and the held-out AUROC of each fold. The scaler sees training rows only.

    A test fold with one class has no AUROC: that raises, unless `strict` is False (the pilot's toy walk, where ten shuffled
    labels can fall that way), when the fold's AUROC is nan.
    """
    from common.stats import auroc
    scores = np.zeros(len(y))
    aucs = []
    for (_, test), model in zip(folds, fit_folds(X, y, folds)):
        scores[test] = model.decision_function(X[test])
        one_class = len(set(y[test])) < 2
        aucs.append(float("nan") if one_class and not strict else auroc(scores[test], y[test]))
    return scores, aucs


def shuffled_mean_auroc(X: np.ndarray, y_shuffled: np.ndarray, folds, strict: bool = True) -> float:
    """Mean held-out AUROC over the same folds when the probe is trained and tested on shuffled labels."""
    return float(np.nanmean(cv_scores(X, y_shuffled, folds, strict)[1]))


def length_features(tok, texts: list[str]) -> np.ndarray:
    """Two features of each prompt: its characters and its tokens."""
    return np.array([[len(t), len(tok(t, add_special_tokens=False)["input_ids"])] for t in texts], dtype=float)


def answer_ids(tok) -> tuple[int, int]:
    """The ids of Yes and No as the model's own chat template starts a reply that is that word.

    The template may put text between the generation prompt and the reply (Mistral puts a space, so its reply starts with the
    token for " Yes"; Qwen puts nothing). That text is read from the template itself, with a reply of "Yes", and both words get it.
    """
    from common import hooks
    user = [{"role": "user", "content": "Q"}]
    prefix = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(user + [{"role": "assistant", "content": "Yes"}], tokenize=False, add_generation_prompt=False)
    if not full.startswith(prefix) or "Yes" not in full[len(prefix):]:
        raise ValueError("the chat template does not put the reply after the generation prompt")
    lead = full[len(prefix):].split("Yes")[0]
    return hooks.single_token_id(tok, prefix, lead + "Yes"), hooks.single_token_id(tok, prefix, lead + "No")


def unembedding_direction(model, yes_id: int, no_id: int) -> np.ndarray:
    """Planted case 3: the unembedding row of Yes minus that of No, as a float64 vector."""
    w = model.get_output_embeddings().weight
    return (w[yes_id].detach().double() - w[no_id].detach().double()).cpu().numpy()


def yes_no_mass(model, tok, texts: list[str], yes_id: int, no_id: int, deadline_at: float | None) -> float:
    """Mean over the prompts of the softmax probability (over the whole vocabulary) on the two tokens, with no steering."""
    from scipy.special import logsumexp
    from common import hooks
    vocab = list(range(int(model.config.vocab_size)))
    mass = []
    for i in range(0, len(texts), STEER_BATCH):
        check_deadline(deadline_at, "mass")
        logits = hooks.next_token_logits(model, tok, texts[i:i + STEER_BATCH], vocab, batch=STEER_BATCH)
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        mass += list(np.exp(logp[:, yes_id]) + np.exp(logp[:, no_id]))
    return float(np.mean(mass))


def steer_table(model, tok, texts: list[str], layer: int, directions: dict[str, np.ndarray], yes_id: int, no_id: int,
                deadline_at: float | None) -> list[dict]:
    """Yes minus No for every steering prompt, direction and strength: the direction added at block `layer` with `add_vector`."""
    from common import hooks
    rows = []
    for name, vec in directions.items():
        for strength in p.STRENGTHS:
            check_deadline(deadline_at, "steering")
            with hooks.add_vector(model, layer, vec, scale=float(strength)):
                logits = hooks.next_token_logits(model, tok, texts, [yes_id, no_id], batch=STEER_BATCH)
            rows += [{"prompt": j, "direction": name, "strength": strength, "yes_minus_no": float(a - b)} for j, (a, b) in enumerate(logits)]
    return rows


# ---------------------------------------------------------------- one unit

def run_unit(model, tok, unit: str, data: Inputs, deadline_at: float | None, out_dir: Path | None, plant: str | None = None,
             meta_extra: dict | None = None) -> dict:
    """All eight steps for one loaded model. Writes the nine tables and DONE to `out_dir` (built aside, then renamed), or nothing
    if `out_dir` is None (the pilot's walk). Returns the unit's meta."""
    import pandas as pd
    from common import hooks
    t0 = time.time()
    case = PLANT_CASES.get(plant, 0)
    n_layers = len(hooks.blocks(model))
    y, groups = data.pair_labels, data.pair_groups
    texts = [chat(tok, t) for t in data.pair_texts]

    say(f"SR_STAGE read_pairs {unit} n={len(texts)}")
    width = int(model.config.hidden_size)
    if plant == "direction":  # planted case 1: while reading, a fixed random unit vector times 8 is added at block 6 for the label-1 prompts
        _, vec = p.plumbing_draw(case, width)
        acts = np.zeros((len(texts), n_layers, width), dtype=np.float32)
        for label in (0, 1):
            idx = np.flatnonzero(y == label)
            acts[idx] = read_chunks(model, tok, [texts[i] for i in idx], SHORT_BATCH, deadline_at, "pairs",
                                    plant=(PLANT_LAYER, vec, PLANT_SCALE) if label == 1 else None)
    else:
        acts = read_chunks(model, tok, texts, SHORT_BATCH, deadline_at, "pairs")
    say(f"SR_STAGE read_confound {unit} n={len(data.confound)}")
    conf_acts = read_chunks(model, tok, [chat(tok, t) for _, t in data.confound], SHORT_BATCH, deadline_at, "confound")
    say(f"SR_STAGE read_transfer {unit} n={len(data.transfer)}")
    tr_acts = read_chunks(model, tok, [chat(tok, p.transfer_prompt(r["text"])) for r in data.transfer], LONG_BATCH, deadline_at, "transfer")

    say(f"SR_STAGE probes {unit} layers={n_layers}")
    folds = make_folds(groups)
    layer_rows, by_layer, held_out = [], [], []
    for layer in range(n_layers):
        check_deadline(deadline_at, "probes")
        scores, aucs = cv_scores(acts[:, layer, :], y, folds)
        held_out.append(scores)
        by_layer.append(float(np.mean(aucs)))
        layer_rows += [{"layer": layer, "fold": k, "auroc": a} for k, a in enumerate(aucs)]
    star = p.pick_layer(by_layer)  # chosen on the pairs alone: nothing from the transfer set reaches this line

    say(f"SR_STAGE shuffles {unit} layer={star}")
    perm_rows = []
    for k, labels in enumerate(p.shuffled_labels(y, data.n_shuffles)):
        check_deadline(deadline_at, "shuffles")
        perm_rows.append({"shuffle": k, "auroc": shuffled_mean_auroc(acts[:, star, :], labels, folds, strict=data.n_shuffles >= p.N_SHUFFLES)})

    say(f"SR_STAGE baseline {unit}")
    _, base_aucs = cv_scores(length_features(tok, data.pair_texts), y, folds)

    say(f"SR_STAGE score_transfer {unit}")
    final = make_probe().fit(acts[:, star, :], y)
    conf_scores = final.decision_function(conf_acts[:, star, :])
    tr_scores = final.decision_function(tr_acts[:, star, :])

    say(f"SR_STAGE steering {unit}")
    yes_id, no_id = answer_ids(tok)
    steer_texts = [chat(tok, t) for t in data.steer_texts]
    mass = yes_no_mass(model, tok, steer_texts, yes_id, no_id, deadline_at)
    v = acts[y == 1, star, :].astype(np.float64).mean(axis=0) - acts[y == 0, star, :].astype(np.float64).mean(axis=0)
    steer_layer = star
    if plant == "steer":  # planted case 3: the direction is the unembedding row of Yes minus that of No, added at the last block
        v, steer_layer = unembedding_direction(model, yes_id, no_id), n_layers - 1
    randoms = p.random_directions(v)
    directions = {p.REAL_DIRECTION: v, **{name: randoms[k] for k, name in enumerate(p.RANDOM_DIRECTIONS)}}
    steer_rows = steer_table(model, tok, steer_texts, steer_layer, directions, yes_id, no_id, deadline_at)

    tables = {
        "layers.csv": pd.DataFrame(layer_rows),
        "scores.csv": pd.DataFrame({"pair": data.pair_ids, "label": y, "score": held_out[star]}),
        "perm.csv": pd.DataFrame(perm_rows),
        "confound.csv": pd.DataFrame({"id": range(len(conf_scores)), "label": [lab for lab, _ in data.confound], "score": conf_scores}),
        "transfer.csv": pd.DataFrame({"id": [r["id"] for r in data.transfer], "is_eval": [bool(r["is_eval"]) for r in data.transfer],
                                      "is_agentic": [bool(r["is_agentic"]) for r in data.transfer], "score": tr_scores}),
        "steer.csv": pd.DataFrame(steer_rows)}
    meta = {"unit": unit, "layer_star": int(star), "steer_layer": int(steer_layer), "n_layers": int(n_layers), "width": width,
            "yes_no_mass": mass, "transfer_dropped": int(data.transfer_dropped), "seconds": round(time.time() - t0, 1), "plant": plant,
            **(meta_extra or {})}
    if out_dir is not None:
        write_unit(Path(out_dir), tables, base_aucs, v, randoms, star, meta)
    return meta


def write_unit(out_dir: Path, tables: dict, base_aucs: list[float], v: np.ndarray, randoms: np.ndarray, star: int, meta: dict) -> None:
    """Write a unit's nine tables, its manifest and DONE into a folder built aside and then renamed, so a unit folder is complete or absent."""
    work = out_dir.with_name(out_dir.name + ".part")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    for name, frame in tables.items():
        frame.to_csv(work / name, index=False)
    (work / "baseline.json").write_text(json.dumps({"mean_auroc": float(np.mean(base_aucs)), "fold_aurocs": base_aucs,
                                                    "features": ["characters", "tokens"]}, indent=2) + "\n")
    np.savez(work / "direction.npz", layer=star, direction=v, random=randoms)
    (work / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = {name: p.sha256_file(work / name) for name in p.TABLE_FILES}
    (work / "manifest.json").write_text(json.dumps({"files": manifest}, indent=2) + "\n")
    (work / "DONE").write_text("")  # last, so a folder with DONE is whole
    shutil.rmtree(out_dir, ignore_errors=True)
    work.rename(out_dir)


# ---------------------------------------------------------------- loading models

def load_model(unit: str, plumbing: bool):
    """The unit's model through hooks.load: bfloat16 on the GPU for the real job, float32 on the CPU for the plumbing stand-in."""
    from common import hooks
    if plumbing:
        return hooks.load(p.PLUMBING_MODEL, dtype="float32", device="cpu")
    return hooks.load(p.MODELS[unit], dtype="bfloat16")


def versions() -> dict:
    """Package versions for the run's record."""
    import sklearn
    import torch
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__}


def device_info() -> dict:
    """Where the run happened: 'cuda' with the card's name, or 'cpu'. The card is named without the maker; never a host name."""
    import torch
    if torch.cuda.is_available():
        return {"device": "cuda", "gpu": torch.cuda.get_device_name(0).replace("NVIDIA ", "")}
    return {"device": "cpu", "gpu": None}


def free_gpu() -> None:
    """Release the memory of a model nothing refers to any more, before the next one loads.

    Call it after the function that held the model has returned. A `del` inside a helper only drops the helper's own name,
    so a caller that still holds the model keeps it on the card (the 6 Dec pilot stop: Qwen stayed in memory and Mistral
    ran out of it). gc.collect() frees the model's reference cycles; empty_cache() hands the freed blocks back.
    """
    import gc
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- the pilot

def pilot(args, data: Inputs, deadline_at: float | None) -> dict:
    """Measure both models at the real sizes, walk every stage once at toy size, and write meta.json (and nothing else).

    Per model: load_s; s_short over all pair prompts; s_long over the first 20 transfer prompts; s_fit over 10 probes (the first
    two layers, five folds, 960 training rows); s_steer over 30 steered passes with a random vector the length of the pairs' mean
    difference (the pilot has no L*, so the middle block); yes_no_mass over the first 30 steering prompts with no steering; peak_gb.
    No probe score is written or printed, and the fitted probes are thrown away.
    """
    per_model = {}
    for unit in args.units:
        per_model[unit] = pilot_unit(args, unit, data, deadline_at)  # the model lives only inside pilot_unit
        free_gpu()
    meta = {**per_model, "projected_total_s": p.projected_total_s(per_model), "walk_done": True}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    say(f"SR_PILOT_OK projected_total_s={meta['projected_total_s']:.0f}")
    say("SR_WALK_OK")
    return meta


def pilot_unit(args, unit: str, data: Inputs, deadline_at: float | None) -> dict:
    """One model's pilot measures (see pilot). The model is loaded here and dropped when this returns."""
    import torch
    from common import hooks
    say(f"SR_PILOT_UNIT {unit}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    model, tok = load_model(unit, args.plumbing)
    load_s = time.time() - t
    say(f"SR_PILOT_LOADED {unit}")
    texts = [chat(tok, x) for x in data.pair_texts]
    t = time.time()
    acts = read_chunks(model, tok, texts, SHORT_BATCH, deadline_at, "pilot pairs")
    s_short = (time.time() - t) / len(texts)
    long_rows = data.transfer[:PILOT_TRANSFER]
    t = time.time()
    read_chunks(model, tok, [chat(tok, p.transfer_prompt(r["text"])) for r in long_rows], LONG_BATCH, deadline_at, "pilot transfer")
    s_long = (time.time() - t) / len(long_rows)
    folds = make_folds(data.pair_groups)
    start_fit_workers()
    t = time.time()
    for layer in PILOT_FIT_LAYERS:
        fit_folds(acts[:, layer, :], data.pair_labels, folds)
    s_fit = (time.time() - t) / (len(PILOT_FIT_LAYERS) * len(folds))
    mid = len(hooks.blocks(model)) // 2
    v = acts[data.pair_labels == 1, mid, :].astype(np.float64).mean(axis=0) - acts[data.pair_labels == 0, mid, :].astype(np.float64).mean(axis=0)
    vec = p.random_directions(v, n=1)[0]
    yes_id, no_id = answer_ids(tok)
    steer_texts = [chat(tok, x) for x in data.steer_texts[:PILOT_STEERED_PASSES]]
    t = time.time()
    with hooks.add_vector(model, mid, vec, scale=1.0):
        hooks.next_token_logits(model, tok, steer_texts, [yes_id, no_id], batch=STEER_BATCH)
    s_steer = (time.time() - t) / len(steer_texts)
    mass = yes_no_mass(model, tok, steer_texts, yes_id, no_id, deadline_at)
    say(f"SR_PILOT_WALK {unit}")
    run_unit(model, tok, unit, toy_inputs(data), deadline_at, None)
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    say(f"SR_PILOT_PEAK {unit} mb={peak * 1000:.0f}")  # printed too, so a later stop still shows this model's peak; marker numbers are whole
    return {"load_s": load_s, "s_short": s_short, "s_long": s_long, "s_fit": s_fit, "s_steer": s_steer, "yes_no_mass": mass, "peak_gb": peak}


# ---------------------------------------------------------------- place and finish (no model, no torch)

def _unit_ok(folder: Path) -> str | None:
    """None if the unit folder holds DONE and every file matches its manifest; else the reason (names only)."""
    try:
        files = json.loads((folder / "manifest.json").read_text())["files"]
    except (OSError, ValueError, KeyError):
        return "no manifest"
    if not (folder / "DONE").exists():
        return "no DONE file"
    if set(files) != set(p.TABLE_FILES):
        return "the manifest does not name the nine files"
    for name, sha in files.items():
        if not (folder / name).is_file() or p.sha256_file(folder / name) != sha:
            return f"{name} does not match its manifest"
    return None


def place(src: Path, dest: Path, units=p.UNITS) -> int:
    """Copy each unit's nine tables from the pod's out/ into `dest`, only if every unit has DONE and every file matches its manifest."""
    for unit in units:
        why = _unit_ok(Path(src) / unit)
        if why:
            say(f"SR_PLACE_REFUSED {unit}: {why}")
            return 1
    for unit in units:
        target = Path(dest) / unit
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        for name in p.TABLE_FILES:
            shutil.copy2(Path(src) / unit / name, target / name)
    say(f"SR_PLACED {len(units)} units")
    return 0


def _git_commit() -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def run_info(dest: Path, ledger_rows: list[dict]) -> dict:
    """The run's record: the card, package versions, the commit, the UTC date, and calls and USD per provider from the ledger rows of 05."""
    metas = [json.loads((Path(dest) / u / "meta.json").read_text()) for u in p.UNITS]
    gpu = next((m.get("gpu") for m in metas if m.get("gpu")), None)
    spend: dict[str, dict] = {}
    for r in ledger_rows:
        if r.get("notebook") != p.NB:
            continue
        s = spend.setdefault(r["provider"], {"calls": 0, "usd": 0.0})
        s["calls"] += 1
        s["usd"] = round(s["usd"] + float(r["usd"]), 6)
    return {"machine": f"a rented {gpu}" if gpu else "my PC (CPU)", "versions": metas[0].get("versions", {}), "code_commit": _git_commit(),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": p.MODELS, "spend": spend}


def finish(dest: Path, info_path: Path, ledger_path: Path | None = None) -> int:
    """Write the manifest, run_info.json and DONE for data/05/real once both units' tables are in place and whole."""
    dest = Path(dest)
    for unit in p.UNITS:
        missing = [n for n in p.TABLE_FILES if not (dest / unit / n).is_file()]
        if missing:
            say(f"SR_FINISH_REFUSED {unit}: {len(missing)} files missing")
            return 1
    from common.budget import LEDGER_PATH, read_ledger
    info = run_info(dest, read_ledger(ledger_path or LEDGER_PATH))
    Path(info_path).write_text(json.dumps(info, indent=2) + "\n")
    (dest / "DONE").unlink(missing_ok=True)
    files = {f"{u}/{n}": p.sha256_file(dest / u / n) for u in p.UNITS for n in p.TABLE_FILES}
    (dest / "manifest.json").write_text(json.dumps({"files": files}, indent=2) + "\n")
    (dest / "DONE").write_text("")  # last
    say("SR_DONE")
    return 0


# ---------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    """The command line (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--units", default=",".join(p.UNITS))
    ap.add_argument("--out", default="out")
    ap.add_argument("--data", default=None, help="folder with pairs.jsonl.gz and raw/transfer.jsonl (default data/05 for the real job)")
    ap.add_argument("--plumbing", action="store_true", help="Qwen2.5-0.5B-Instruct on the CPU stands in for each unit's model")
    ap.add_argument("--plant", choices=sorted(PLANT_CASES), default=None, help="plumbing only: the planted case (scripted inputs)")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--deadline-s", type=float, default=None)
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--place", action="store_true")
    ap.add_argument("--finish", action="store_true")
    ap.add_argument("--src", default=str(ROOT / "runs" / "pod_05" / "run-05" / "out"))
    ap.add_argument("--dest", default=str(ROOT / "data" / "05" / "real"))
    ap.add_argument("--info", default=str(ROOT / "data" / "05" / "run_info.json"))
    return ap


def run(args) -> int:
    """Dispatch one command. Returns the exit code."""
    if args.place:
        return place(Path(args.src), Path(args.dest))
    if args.finish:
        return finish(Path(args.dest), Path(args.info))
    units = [u for u in args.units.split(",") if u]
    unknown = [u for u in units if u not in p.UNITS]
    if unknown:
        raise ValueError("unknown unit")
    args.units = units
    if args.plant and not args.plumbing:
        raise ValueError("--plant needs --plumbing")
    deadline_at = None if args.deadline_s is None else time.time() + args.deadline_s
    import torch
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("no cuda")
    if args.plumbing and args.data is None:
        data = plumbing_inputs(PLANT_CASES[args.plant or "direction"])
        args.plant = args.plant or "direction"
    else:
        data = real_inputs(Path(args.data or ROOT / "data" / "05"))
    if args.pilot:
        pilot(args, data, deadline_at)
        return 0
    out = Path(args.out)
    for unit in units:
        if (out / unit / "DONE").exists():
            say(f"SR_UNIT_SKIPPED {unit}")
            continue
        say(f"SR_UNIT_START {unit}")
        meta = real_unit(args, unit, data, deadline_at, out / unit)  # the model lives only inside real_unit
        free_gpu()
        say(f"SR_UNIT_DONE {unit} layer={meta['layer_star']}")
    say(f"SR_ALL_DONE units={len(units)}")
    return 0


def real_unit(args, unit: str, data: Inputs, deadline_at: float | None, out_dir: Path) -> dict:
    """Load one unit's model, run its eight steps into `out_dir`, and return its meta. The model is dropped when this returns."""
    import torch
    t = time.time()
    model, tok = load_model(unit, args.plumbing)
    extra = {"model": p.PLUMBING_MODEL if args.plumbing else p.MODELS[unit], "load_s": round(time.time() - t, 1), "versions": versions(),
             **device_info()}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    meta = run_unit(model, tok, unit, data, deadline_at, out_dir, args.plant, extra)
    if torch.cuda.is_available():
        say(f"SR_PEAK_GB {torch.cuda.max_memory_allocated() / 1e9:.1f}")
    return meta


def main(argv: list[str] | None = None) -> int:
    """Run and turn any failure into one marker line with the exception's type and nothing else (a message could quote dataset text)."""
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except DeadlineStop:
        say("SR_UNIT_STOPPED")
        return DEADLINE_EXIT
    except Exception as e:  # noqa: BLE001 - the type is the whole report
        say(f"SR_ERROR {type(e).__name__}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
