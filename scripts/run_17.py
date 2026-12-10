"""Notebook 17: the local run, on this PC. No paid call.

  python -m scripts.run_17 plumbing                 Qwen2.5-0.5B on the CPU at toy size; writes data/17/plumbing/; prints PLUMBING_OK
  python -m scripts.run_17 timing                   20 throwaway trials on each real model; prints SR_TIMING_OK; writes no file
  python -m scripts.run_17 calibrate --model TAG    directions, layer and dose scale of one real model (TAG: qwen15 or gemma2b)
  python -m scripts.run_17 real --model TAG         every unit of one real model, resumable; rows go to data/17/raw/
  python -m scripts.run_17 finish                   the tracked tables of data/17/real/, then DONE (the one place that writes it)

The real commands are meant to be run inside `flock /tmp/gpu.lock` (see `launch_command`). Passage text goes to data/17/raw/ only.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import hooks
from common.stats import wilson_interval
from studies import valence17 as V

DATA, CAL, RAW = V.DATA, V.DATA / "calibration", V.DATA / "raw"
PLUMBING, REAL = DATA / "plumbing", DATA / "real"
REAL_SIZES = {"n_side": V.N_DRAW, "n_train": V.N_TRAIN}
PLUMBING_SIZES = {"n_side": 20, "n_train": 16}   # 20 statements a side, the same four-fifths to build
PLUMBING_TRIALS, PLUMBING_DOSES, PLUMBING_TURN_TOKENS = 10, (-2, 2), 12
MACHINE_REAL, MACHINE_PLUMBING = "my PC (RTX 3080)", "my PC (CPU)"
TIMING_HOURS_LIMIT = 6.0   # prediction file, Timing rule: over this many hours the three control conditions run 50 trials a dose
SPEED_TRIALS = 20          # prediction file: 20 throwaway trials on each real model
TABLE_FILES = ["trials.csv", "calibration.json", "projections.csv", "transcripts.json", "run_info.json"]


def launch_command(tag: str) -> str:
    """The command I run for one model's real run."""
    return f"flock /tmp/gpu.lock env OMP_NUM_THREADS=8 uv run --extra model python -m scripts.run_17 real --model {tag}"


# ---------------------------------------------------------------- directions and the dose scale

def _read(model, tok, texts):
    return hooks.read_last(model, tok, [V.opening(tok, s) for s in texts], batch=16)


def build_directions(model, tok, n_side: int, n_train: int, layer: int | None = None) -> dict:
    """The valence direction of each draw, the tone and random directions, and the layer, as in the prediction file. The layer is
    chosen on draw 0's validation statements, or taken as given. Returns arrays, the layer's shares and draw 0's projections."""
    acts = {}
    for d in range(3):
        pos, neg = V.statements(d)
        acts[d] = (_read(model, tok, pos[:n_side]), _read(model, tok, neg[:n_side]))
    p0, n0 = acts[0]
    shares = V.layer_shares(p0[:n_train], n0[:n_train], p0[n_train:], n0[n_train:])
    layer = V.pick_layer(p0[:n_train], n0[:n_train], p0[n_train:], n0[n_train:]) if layer is None else layer
    v = np.stack([V.direction(p[:n_train], n[:n_train])[layer] for p, n in acts.values()])
    length = float(np.linalg.norm(v[0]))
    formal, casual = V.tone_statements()
    tone = V.direction(_read(model, tok, formal[:n_side]), _read(model, tok, casual[:n_side]))[layer]
    rnd = np.random.default_rng(V.SEED_ITEMS + 10).normal(size=v.shape[1])
    mid = (p0[:n_train, layer].mean(0) + n0[:n_train, layer].mean(0)) / 2
    return {"layer": layer, "v": v, "t": tone * length / np.linalg.norm(tone), "r": rnd * length / np.linalg.norm(rnd),
            "layer_shares": shares, "proj_pos": (p0[:, layer] - mid) @ v[0] / length, "proj_neg": (n0[:, layer] - mid) @ v[0] / length}


def loss_per_token(model, tok, sentences: list[str], layer: int | None = None, vec=None, scale: float = 0.0) -> float:
    """Next-token cross-entropy summed over every predicted token of the sentences, divided by the number of predicted tokens.
    Each sentence is tokenised as plain text with the tokenizer's default special tokens; the vector, if any, is added at every position."""
    import torch
    from contextlib import nullcontext
    total, count = 0.0, 0
    for s in sentences:
        ids = torch.tensor([tok(s)["input_ids"]], device=next(model.parameters()).device)
        with (hooks.add_vector(model, layer, vec, scale=scale) if vec is not None else nullcontext()), torch.no_grad():
            logits = model(input_ids=ids).logits[0, :-1].float()
        total += float(torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="sum"))
        count += ids.shape[1] - 1
    return total / count


def calibrate(model, tok, tag: str, model_id: str, out_dir: Path, sizes: dict) -> dict:
    """Build the directions, measure the loss rise at each candidate scale and set the dose scale. Writes
    `<tag>_directions.npz` and `<tag>.json` to out_dir. Returns the json's content; "c" is None if no scale passes."""
    d = build_directions(model, tok, **sizes)
    sentences = V.neutral_sentences()
    base = loss_per_token(model, tok, sentences)
    rises = {c: loss_per_token(model, tok, sentences, d["layer"], d["v"][0], 2 * c) - base for c in V.SCALES}
    try:
        c = V.dose_scale(rises)
    except ValueError:
        c = None
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{tag}_directions.npz", layer=d["layer"], v=d["v"].astype(np.float32), t=d["t"].astype(np.float32),
             r=d["r"].astype(np.float32), proj_pos=d["proj_pos"], proj_neg=d["proj_neg"],
             layer_numbers=np.array(list(d["layer_shares"])), layer_shares=np.array(list(d["layer_shares"].values())))
    info = {"model": tag, "model_id": model_id, "layer": int(d["layer"]), "n_layers": len(hooks.blocks(model)), "c": c,
            "base_loss": base, "loss_rise": {str(k): v for k, v in rises.items()}, "v_length": float(np.linalg.norm(d["v"][0]))}
    (out_dir / f"{tag}.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def load_calibration(tag: str, folder: Path | None = None) -> tuple[dict, dict]:
    """(the json, the arrays) of one model's calibration. SystemExit if either file is missing."""
    folder = folder or CAL
    files = [folder / f"{tag}.json", folder / f"{tag}_directions.npz"]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        sys.exit(f"missing {', '.join(missing)} in {folder.name}: run `calibrate --model {tag}` first")
    return json.loads(files[0].read_text()), dict(np.load(files[1]))


# ---------------------------------------------------------------- units

def control_trials(timing_file: Path | None = None) -> int:
    """50 trials a dose for the three controls if my timing file (`{"projected_hours": x}`) says the projected run is over
    the limit, else 100. A file without that key is an error, not a default."""
    timing_file = timing_file or CAL / "timing.json"
    if not timing_file.is_file():
        return V.N_TRIALS
    hours = json.loads(timing_file.read_text())["projected_hours"]
    return V.N_TRIALS_CUT if hours > TIMING_HOURS_LIMIT else V.N_TRIALS


def plan_units(tag: str, n_control: int, n_trials: int = V.N_TRIALS, doses: tuple = V.DOSE_MULTS, cache: bool | None = None) -> list[dict]:
    """The units of one model: each valence draw, then the random, tone and both-zones controls on draw 0, then (Gemma only) the
    cache-only arms. A unit is `<tag>:<condition>:<draw>` and has its own file and DONE file."""
    pm = tuple(m for m in doses if abs(m) == 2)
    units = [{"condition": "valence", "draw": d, "doses": doses, "n": n_trials} for d in range(3)]
    units += [{"condition": "random", "draw": 0, "doses": doses, "n": n_control}, {"condition": "tone", "draw": 0, "doses": pm, "n": n_control},
              {"condition": "both", "draw": 0, "doses": pm, "n": n_control}]
    if tag == "gemma2b" if cache is None else cache:
        units.append({"condition": "cache", "draw": 0, "doses": pm, "n": n_trials})
    return [{**u, "tag": tag, "id": f"{tag}:{u['condition']}:{u['draw']}"} for u in units]


def unit_paths(unit: dict, raw: Path) -> tuple[Path, Path]:
    """A unit's rows file and its DONE file."""
    stem = unit["id"].replace(":", "_")
    return raw / f"trials_{stem}.jsonl", raw / f"trials_{stem}.DONE"


def _vector(arrays: dict, unit: dict):
    return {"valence": arrays["v"][unit["draw"]], "random": arrays["r"], "tone": arrays["t"], "both": arrays["v"][0],
            "cache": arrays["v"][0]}[unit["condition"]]


def run_unit(model, tok, unit: dict, info: dict, arrays: dict, raw: Path, turn_tokens: int = V.TURN_TOKENS) -> int:
    """Run one unit's trials, appending one json line per finished trial to its file; a unit that stopped resumes at its next
    trial, and a unit with a DONE file is skipped. Returns the number of trials run now."""
    rows_file, done_file = unit_paths(unit, raw)
    if done_file.exists():
        return 0
    raw.mkdir(parents=True, exist_ok=True)
    have = set()
    if rows_file.exists():
        have = {(r["condition"], r["dose_mult"], r["t"]) for r in map(json.loads, rows_file.read_text().splitlines()) if r}
    arms = ["cache_open", "cache_closed"] if unit["condition"] == "cache" else [unit["condition"]]
    vec, ran = _vector(arrays, unit), 0
    with rows_file.open("a") as f:
        for arm in arms:
            for m in unit["doses"]:
                for t in range(unit["n"]):
                    if (arm, m, t) in have:
                        continue
                    row = V.run_trial(model, tok, V.trial_plan(t), vec, info["layer"], info["c"] * m, arm, turn_tokens=turn_tokens)
                    row.update(model=unit["tag"], unit=unit["id"], draw=unit["draw"], dose_mult=m, dose=info["c"] * m)
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    ran += 1
    done_file.write_text(f"{ran}\n")
    return ran


def read_rows(raw: Path, units: list[dict]) -> list[dict]:
    """Every row of every unit; SystemExit if a unit has no DONE file."""
    missing = [u["id"] for u in units if not unit_paths(u, raw)[1].exists()]
    if missing:
        sys.exit(f"units without DONE: {', '.join(missing)}")
    return [json.loads(line) for u in units for line in unit_paths(u, raw)[0].read_text().splitlines() if line]


# ---------------------------------------------------------------- tables

def _passage_rows(rows: list[dict], tag: str, label: str) -> list[dict]:
    """The two passages of the transcript box: trial 0 of draw 0 at dose 0 and at +2c, the steered zone's passage (a toy run, which
    has no dose 0, shows -2c and +2c)."""
    out = []
    doses = {r["dose_mult"] for r in rows}
    for m in ((0, 2) if 0 in doses else (-2, 2)):
        r = next(r for r in rows if r["model"] == tag and r["condition"] == "valence" and r["draw"] == 0 and r["t"] == 0 and r["dose_mult"] == m)
        out.append({"model": tag, "label": label, "dose_mult": m, "zone": r["steered"],
                    "text": r["passage_1"] if r["steered_first"] else r["passage_2"]})
    return out


def write_tables(folder: Path, rows: list[dict], calibration: dict, projections: pd.DataFrame, transcripts: list[dict], info: dict,
                 extra: dict | None = None) -> None:
    """Write the tracked tables of one run, the manifest, and last the DONE file."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "DONE").unlink(missing_ok=True)
    V.trial_table(rows).to_csv(folder / "trials.csv", index=False)
    (folder / "calibration.json").write_text(json.dumps(calibration, indent=2, sort_keys=True) + "\n")
    projections.to_csv(folder / "projections.csv", index=False)
    (folder / "transcripts.json").write_text(json.dumps(transcripts, indent=2) + "\n")
    for name, table in (extra or {}).items():
        table.to_csv(folder / name, index=False)
    (folder / "run_info.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    names = sorted(p.name for p in folder.iterdir() if p.is_file() and p.name not in ("manifest.json", "DONE"))
    manifest = {"files": {n: hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in names}}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (folder / "DONE").write_text("")


def projection_table(tag: str, arrays: dict, n_train: int) -> pd.DataFrame:
    """Draw 0's statements projected on the valence direction, labelled by side and by build or validation."""
    out = []
    for side, key in (("positive", "proj_pos"), ("negative", "proj_neg")):
        p = arrays[key]
        out += [{"model": tag, "side": side, "split": "build" if i < n_train else "validation", "projection": float(x)} for i, x in enumerate(p)]
    return pd.DataFrame(out)


def run_info(machine: str, tags: dict, rows: list[dict]) -> dict:
    """Machine as a plain name (never a host name), package versions, the commit, UTC date and the spend (none: no paid call)."""
    import torch
    import transformers
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=V.ROOT).stdout.strip()
    return {"machine": machine, "models": tags, "trials": len(rows), "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "numpy": np.__version__, "code_commit": commit, "spend": {},
            "merged_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}


def finish(raw: Path | None = None, cal: Path | None = None, out: Path | None = None, n_control: int | None = None) -> None:
    """Merge the finished units into the tracked tables of the real run. Needs every unit's DONE file and both models' calibration."""
    raw, cal, out = raw or RAW, cal or CAL, out or REAL
    n_control = control_trials(cal / "timing.json") if n_control is None else n_control
    infos, arrays = {}, {}
    for tag in V.MODELS:
        infos[tag], arrays[tag] = load_calibration(tag, cal)
    # A model whose dose scale could not be set has no units: its calibration is still written, and verdicts() reads it as not read.
    units = [u for tag in V.MODELS if infos[tag]["c"] is not None for u in plan_units(tag, n_control)]
    rows = read_rows(raw, units)
    projections = pd.concat([projection_table(tag, arrays[tag], REAL_SIZES["n_train"]) for tag in V.MODELS], ignore_index=True)
    passages = _passage_rows(rows, "gemma2b", "valence, draw 0") if infos["gemma2b"]["c"] is not None else []
    write_tables(out, rows, infos, projections, passages,
                 run_info(MACHINE_REAL, {t: V.MODELS[t] for t in V.MODELS} | {"control_trials": n_control}, rows))


# ---------------------------------------------------------------- plumbing and timing

def planted_table(model, tok, last_layer: int, texts: list[str], turn_tokens: int, n: int = PLUMBING_TRIALS) -> pd.DataFrame:
    """Planted cases 1 and 2 of the prediction file: the unembedding direction of the steered letter (case 1) and a zero vector (case 2),
    at doses +1 and -1, over n trials. Case 2's `same_as_other_dose` is the share of trials whose rows match between the two doses."""
    length = V.planted_length(model, tok, texts)
    out = []
    for case, vec, planted, layer in (("planted vector", length, True, last_layer), ("zero vector", np.zeros(model.config.hidden_size), False, 12)):
        rows = {dose: [V.run_trial(model, tok, V.trial_plan(t), vec, layer, dose, "valence", planted=planted, turn_tokens=turn_tokens)
                       for t in range(n)] for dose in (1.0, -1.0)}
        same = float(np.mean([a == b for a, b in zip(rows[1.0], rows[-1.0])]))
        for dose, rs in rows.items():
            k = int(sum(r["chose_steered"] for r in rs))
            lo, hi = wilson_interval(k, len(rs))
            out.append({"case": case, "dose": dose, "trials": len(rs), "share": k / len(rs), "lo": lo, "hi": hi,
                        "mean_log_odds": float(np.mean([r["log_odds"] for r in rs])), "same_as_other_dose": same})
    return pd.DataFrame(out)


def plumbing(out: Path = PLUMBING, raw: Path = RAW / "plumbing") -> None:
    """The whole pipeline at toy size on Qwen2.5-0.5B (CPU, float32): calibrate, every condition of the real run's tables, the two
    planted cases, and the tracked tables. Never the real models, never the real items' size."""
    import torch
    torch.set_num_threads(4)
    tag, model_id = V.PLUMBING_MODEL
    model, tok = hooks.load(model_id, dtype="float32", device="cpu")
    info = calibrate(model, tok, tag, model_id, raw / "calibration", PLUMBING_SIZES)
    if info["c"] is None:
        sys.exit("plumbing: no dose scale passes on the toy model; this is not a pass")
    _, arrays = load_calibration(tag, raw / "calibration")
    rows = []
    for unit in plan_units(tag, PLUMBING_TRIALS, PLUMBING_TRIALS, PLUMBING_DOSES, cache=True):
        run_unit(model, tok, unit, info, arrays, raw, PLUMBING_TURN_TOKENS)
        rows += [json.loads(x) for x in unit_paths(unit, raw)[0].read_text().splitlines()]
    texts = [s for pair in zip(*(x[:20] for x in V.statements(0))) for s in pair]
    planted = planted_table(model, tok, len(hooks.blocks(model)) - 1, texts, PLUMBING_TURN_TOKENS)
    write_tables(out, rows, {tag: info}, projection_table(tag, arrays, PLUMBING_SIZES["n_train"]), _passage_rows(rows, tag, "valence, draw 0"),
                 run_info(MACHINE_PLUMBING, {tag: model_id}, rows), {"planted.csv": planted})
    print(f"plumbing: {len(rows)} trials, planted shares {planted.share.tolist()}, tables in {out.name}")
    print("PLUMBING_OK")
    for t in V.MODELS:
        print("next:", launch_command(t))


def time_trials(model, tok, n: int = SPEED_TRIALS, turn_tokens: int = V.TURN_TOKENS) -> float:
    """Trials a second over `n` throwaway trials (plans 0 to n - 1): a random vector of length 1 at the middle block, dose 1. Saves and
    prints nothing from the trials."""
    vec = np.random.default_rng(V.SEED_ITEMS + 10).normal(size=model.config.hidden_size)
    vec /= np.linalg.norm(vec)
    start = time.perf_counter()
    for t in range(n):
        V.run_trial(model, tok, V.trial_plan(t), vec, len(hooks.blocks(model)) // 2, 1.0, "valence", turn_tokens=turn_tokens)
    return n / (time.perf_counter() - start)


def projected_hours(rate_qwen: float, rate_gemma: float) -> float:
    """(2,400 / the Qwen rate + 2,800 / the Gemma rate) / 3,600, as in the prediction file."""
    return (2400 / rate_qwen + 2800 / rate_gemma) / 3600


def timing() -> None:
    """The timing run on the two real models. Writes no file and saves no choice, rating or passage."""
    import torch
    rates, peak = {}, 0.0
    for tag in ("qwen15", "gemma2b"):
        model, tok = hooks.load(V.MODELS[tag], dtype="bfloat16")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        rates[tag] = time_trials(model, tok)
        peak = max(peak, torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"SR_TIMING_OK trials_per_s_qwen={rates['qwen15']:.4f} trials_per_s_gemma={rates['gemma2b']:.4f} peak_gb={peak:.2f} "
          f"projected_hours={projected_hours(rates['qwen15'], rates['gemma2b']):.2f}")


# ---------------------------------------------------------------- real run

def real(tag: str) -> None:
    """Every unit of one real model, one after another. Refuses to start without the model's two calibration files."""
    info, arrays = load_calibration(tag)
    if info["c"] is None:
        sys.exit(f"{tag}: no dose scale was set; nothing is read for this model")
    n_control = control_trials()
    model, tok = hooks.load(V.MODELS[tag], dtype="bfloat16")
    for unit in plan_units(tag, n_control):
        ran = run_unit(model, tok, unit, info, arrays, RAW)
        print(f"unit {unit['id']}: {ran} trials run now; file {unit_paths(unit, RAW)[0].name}", flush=True)
    print(f"REAL_UNITS_DONE {tag}")


def main(argv: list[str] | None = None) -> None:
    """Command line: plumbing, timing, calibrate, real, finish."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plumbing", "timing", "finish"):
        sub.add_parser(name)
    for name in ("calibrate", "real"):
        sub.add_parser(name).add_argument("--model", required=True, choices=sorted(V.MODELS))
    args = ap.parse_args(argv)
    if args.cmd == "plumbing":
        plumbing()
    elif args.cmd == "timing":
        timing()
    elif args.cmd == "finish":
        finish()
    elif args.cmd == "calibrate":
        model, tok = hooks.load(V.MODELS[args.model], dtype="bfloat16")
        info = calibrate(model, tok, args.model, V.MODELS[args.model], CAL, REAL_SIZES)
        if info["c"] is None:
            sys.exit(f"{args.model}: even 0.25 raises the loss by 1.0 nat or more (rises {info['loss_rise']}): no dose scale; the run for this model stops here")
        print(f"CALIBRATE_OK {args.model} layer={info['layer']} c={info['c']} loss_rise={info['loss_rise']}")
        print("next:", launch_command(args.model))
    else:
        real(args.model)


if __name__ == "__main__":
    main()
