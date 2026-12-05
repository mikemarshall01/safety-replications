"""Part 2 of notebook 14: the LLC over notebook 15's grokking run (seed 0, named s0), and its planted-answer plumbing test.

  uv run python -m scripts.grok_llc_14 plumbing --workers 4      # planted answer through the same code (data/14/plumbing, runs/14/plumbing)
  uv run python -m scripts.grok_llc_14 extract                   # cut the 27 pre-registered checkpoints out of notebook 15's runs/15/checkpoints/s0.pt
  uv run python -m scripts.grok_llc_14 time --workers 4          # time one checkpoint with short chains; prints seconds only, saves nothing
  uv run python -m scripts.grok_llc_14 calib --workers 4         # the pre-registered step-size check at the epochs nearest 100, 1,500 and 25,000
  uv run python -m scripts.grok_llc_14 run --workers 4           # the LLC curve at the step size the rule picks from the calibration table

Settings are fixed in prereg/2026-12-04-replication-14.md (addendum and deviation 6) and written out in full in GROK below; nothing comes from a
library default. The sampler is notebook 14's own loop (studies.icl14.run_chain, devinterp SGMCMC.sgld) and its estimator
(studies.icl14.llc_from_chains). The decision rules (step size, memorising checkpoint, hypothesis 3) are in studies.stages14, so the notebook
and the plumbing test use the same functions.

Notebook 15's worktree is only read: its studies/grokking_15.py gives the model, data and loss, and its checkpoint file gives the weights.
Checkpoints and extracted state dicts stay out of git (runs/ is ignored). Worker processes are spawned, never forked (a fork after torch has
run is unsafe on Linux), each with 1 thread and subnormal floats flushed to zero, as in the PC regeneration of notebook 15's run.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from studies import icl14 as m
from studies import stages14

ROOT = Path(__file__).resolve().parents[1]
DATA, RUNS = ROOT / "data/14", ROOT / "runs/14"
SPAWN = multiprocessing.get_context("spawn")
NB15 = ROOT  # the repository root, so the default checkpoint is runs/15/checkpoints/s0.pt
SOURCE_SHA = "ed7cbdd358"  # sha256 prefix of the PC regeneration of runs/15/checkpoints/s0.pt (deviation 6); extract refuses any other file


@dataclass(frozen=True)
class GrokSettings:
    """Every sampler setting except the step size, which the calibration rule picks. No defaults: each use states every value."""

    gamma: float  # localisation (pull back towards the checkpoint)
    nbeta: float  # inverse temperature
    chains: int
    steps: int
    burn_in: int
    batch: int  # minibatch, drawn with replacement from the training set at every step
    trace_every: int  # keep every n-th loss of each chain in the trace table


N_TRAIN = int(113 * 113 * 0.3)  # 3,830 training pairs in notebook 15
GROK = GrokSettings(gamma=93.0, nbeta=464.0, chains=4, steps=1200, burn_in=450, batch=1024, trace_every=5)  # nbeta = n / log n, gamma = 0.2 nbeta
GROK_LRS = (3e-6, 1e-5, 3e-5, 1e-4)
GROK_CALIB_EPOCHS = (100, 1500, 25_000)
N_LOG = 30  # log-spaced epochs from 100 to 25,000, rounded to the 100-epoch checkpoint grid, plus epoch 0 (27 after removing repeats)


def grok_epochs() -> list[int]:
    return sorted({0, *[int(round(e / 100) * 100) for e in np.geomspace(100, 25_000, N_LOG)]})


# ---- the planted plumbing model -------------------------------------------------------------------------------------------------------
# A linear model y = x . (gate * w) on 16 inputs. Its loss (mean squared error) is quadratic, so the sampler's target is Gaussian and the LLC
# the estimator should return is known in closed form: sum over the gated-on directions of 1/2 * nbeta h / (nbeta h + gamma), with h the
# Hessian's eigenvalues. Weights that the gate switches off do not change the loss, so they add nothing. "Memorising" checkpoint: all 16 on
# (about 8). "General" checkpoint: 4 on (about 2). The gate is a buffer, saved in the checkpoint like any weight.
PLANTED_N, PLANTED_D, PLANTED_K, PLANTED_NOISE, PLANTED_SEED = 4096, 16, 4, 0.1, 14_003
_pn = round(PLANTED_N / math.log(PLANTED_N), 1)
PLANTED = GrokSettings(gamma=round(0.2 * _pn, 1), nbeta=_pn, chains=4, steps=1200, burn_in=450, batch=256, trace_every=5)  # the same rules as GROK
PLANTED_LRS = (3e-5, 1e-4, 3e-4, 1e-2)  # 1e-2 is planted to diverge, so the step-size rule must reject it
PLANTED_CALIB_EPOCHS = (10, 20)


class PlantedLinear(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(d))
        self.register_buffer("gate", torch.ones(d))

    def forward(self, x):
        return x @ (self.gate * self.w)


def mse(pred, y):
    return ((pred - y) ** 2).mean()


def planted_data(n: int, d: int, k: int, noise: float, seed: int):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    coef = torch.zeros(d)
    coef[:k] = torch.tensor([1.0, -1.0, 0.5, 2.0])[:k]
    return x, x @ coef + noise * torch.randn(n, generator=g)


def planted_true_llc(x: torch.Tensor, gate: torch.Tensor, s: GrokSettings) -> float:
    """Closed form for the localised Gaussian target: sum of 1/2 * nbeta h / (nbeta h + gamma) over the Hessian's eigenvalues h (gated-on part)."""
    on = gate.bool()
    h = torch.linalg.eigvalsh(2 * x[:, on].T @ x[:, on] / len(x)).double()
    return float((0.5 * s.nbeta * h / (s.nbeta * h + s.gamma)).sum())


def make_planted(ckpt_dir: Path, plant_fall: bool) -> pd.DataFrame:
    """Write a planted run: epoch 0 (random weights), epoch 10 (all 16 inputs on: 'memorising'), epoch 20 (4 on if plant_fall, else all 16 again).

    Returns synthetic curves (labelled so) in which epoch 10 is the memorising checkpoint."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    x, y = planted_data(PLANTED_N, PLANTED_D, PLANTED_K, PLANTED_NOISE, PLANTED_SEED)
    full = torch.linalg.lstsq(x, y[:, None]).solution[:, 0]
    part = full.clone()
    part[:PLANTED_K] = torch.linalg.lstsq(x[:, :PLANTED_K], y[:, None]).solution[:, 0]
    gate_part = torch.zeros(PLANTED_D)
    gate_part[:PLANTED_K] = 1
    states = {0: (torch.randn(PLANTED_D, generator=torch.Generator().manual_seed(1)), torch.ones(PLANTED_D)), 10: (full, torch.ones(PLANTED_D)),
              20: (part, gate_part) if plant_fall else (full, torch.ones(PLANTED_D))}
    for e, (w, gate) in states.items():
        torch.save({"w": w.clone(), "gate": gate.clone()}, ckpt_dir / f"epoch{e:06d}.pt")
    true = {e: planted_true_llc(x, gate, PLANTED) for e, (_, gate) in states.items() if e > 0}
    src = {"kind": "planted", "plant_fall": plant_fall, "n": PLANTED_N, "d": PLANTED_D, "k": PLANTED_K, "noise": PLANTED_NOISE, "seed": PLANTED_SEED,
           "epochs": sorted(states), "true_llc": true}
    (ckpt_dir / "source.json").write_text(json.dumps(src, indent=2) + "\n")
    loss = {e: float(mse(x @ (g * w), y)) for e, (w, g) in states.items()}
    return pd.DataFrame({"epoch": [0, 10, 20], "train_loss": [loss[0], loss[10], loss[20]], "test_loss": [5.0, 5.0, 0.02],
                         "train_acc": [0.0, 1.0, 1.0], "test_acc": [0.0, 0.01, 1.0], "synthetic": True})


# ---- one problem, one chain, one checkpoint: shared by the grokking run and the planted test ---------------------------------------------
def load_problem(ckpt_dir: Path):
    """(model, inputs, targets, loss) for the training set the LLC is measured on, from ckpt_dir/source.json."""
    src = json.loads((ckpt_dir / "source.json").read_text())
    if src["kind"] == "planted":
        x, y = planted_data(src["n"], src["d"], src["k"], src["noise"], src["seed"])
        return PlantedLinear(src["d"]), x, y, mse
    import studies
    if str(Path(src["nb15"]) / "studies") not in studies.__path__:
        studies.__path__.append(str(Path(src["nb15"]) / "studies"))  # notebook 15's modules, read only
    from studies.grokking_15 import GrokTransformer, RunConfig, loss_fn, make_data
    cfg = RunConfig(**{k: (tuple(v) if k == "betas" else v) for k, v in src["config"].items()})
    x, _, y_train, train_idx, _ = make_data(cfg)
    model = GrokTransformer(cfg.p, cfg.d_model, cfg.n_heads, cfg.d_head, cfg.d_mlp, cfg.init_seed)
    return model, x[train_idx], y_train[train_idx], loss_fn


def chain_task(args: tuple) -> tuple:
    """One SGLD chain at one checkpoint, in its own spawned process with 1 thread."""
    ckpt_dir, epoch, s, chain, seed, lr = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    model, x, y, loss = load_problem(Path(ckpt_dir))
    model.load_state_dict(torch.load(Path(ckpt_dir) / f"epoch{epoch:06d}.pt"))
    with torch.no_grad():
        init = loss(model(x), y).item()  # the loss at the checkpoint on the whole training set

    def batch_loss(mm):
        idx = torch.randint(0, len(x), (s.batch,))
        return loss(mm(x[idx]), y[idx])
    trace = m.run_chain(model, batch_loss, lr=lr, gamma=s.gamma, nbeta=s.nbeta, steps=s.steps, seed=seed)
    return chain, init, trace


def estimate(pool, ckpt_dir: Path, epoch: int, s: GrokSettings, lr: float, tag: str) -> tuple[dict, pd.DataFrame]:
    """The LLC at one checkpoint from s.chains chains (seeds (14,000 + epoch) x 1,000 + chain), with notebook 14's estimator."""
    t0 = time.time()
    res = sorted(pool.map(chain_task, [(str(ckpt_dir), epoch, s, ch, (14_000 + epoch) * 1000 + ch, lr) for ch in range(s.chains)]), key=lambda r: r[0])
    row, tr = m.llc_from_chains(s, 0, epoch, tag, lr, res[0][1], np.stack([r[2] for r in res]))
    row["seconds"] = round(time.time() - t0, 1)
    return row, tr


def calibrate(pool, ckpt_dir: Path, out: Path, prefix: str, s: GrokSettings, want: tuple, lrs: tuple) -> pd.DataFrame:
    epochs = json.loads((ckpt_dir / "source.json").read_text())["epochs"]
    rows, trs = [], []
    for e in [min(epochs, key=lambda k: abs(k - w)) for w in want]:
        for lr in lrs:
            row, tr = estimate(pool, ckpt_dir, e, s, lr, f"calib_lr{lr:g}")
            rows.append(row); trs.append(tr)
            print(f"{prefix} calib epoch {e} lr {lr:g}: llc {row['llc_mean']:.2f} +- {row['llc_std']:.2f}, rhat {row['rhat']:.3f}, drift {row['drift']:.2e}, "
                  f"init loss {row['init_loss']:.3g} ({row['seconds']:.0f}s)", flush=True)
            pd.DataFrame(rows).to_parquet(out / f"{prefix}_calibration_llc.parquet")
            pd.concat(trs).to_parquet(out / f"{prefix}_calibration_traces.parquet")
    return pd.DataFrame(rows)


def collect(pool, ckpt_dir: Path, out: Path, prefix: str, s: GrokSettings, lr: float) -> pd.DataFrame:
    """The LLC at every extracted checkpoint. Resumes: an epoch already in the table at the same step size is not run again."""
    f, f_tr = out / f"{prefix}_llc.parquet", out / f"{prefix}_llc_traces.parquet"
    rows = pd.read_parquet(f) if f.exists() else pd.DataFrame()
    trs = pd.read_parquet(f_tr) if f_tr.exists() else pd.DataFrame()
    if len(rows) and not np.isclose(rows.lr, lr).all():
        raise SystemExit(f"{f} holds another step size; move it away before collecting at {lr:g}")
    for e in json.loads((ckpt_dir / "source.json").read_text())["epochs"]:
        if len(rows) and (rows.step == e).any():
            continue
        row, tr = estimate(pool, ckpt_dir, e, s, lr, "main")
        rows, trs = pd.concat([rows, pd.DataFrame([row])], ignore_index=True), pd.concat([trs, tr], ignore_index=True)
        rows.to_parquet(f); trs.to_parquet(f_tr)
        print(f"{prefix} epoch {e}: llc {row['llc_mean']:.2f} +- {row['llc_std']:.2f}, rhat {row['rhat']:.3f}, init loss {row['init_loss']:.3g} "
              f"({row['seconds']:.0f}s)", flush=True)
    return rows


def provenance(workers: int) -> dict:
    from scripts.run_14 import machine
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "scripts", "studies"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    return {"machine": machine(), "workers": workers, "threads_per_worker": 1, "start_method": "spawn", "flush_denormal": True,
            "versions": {"python": platform.python_version(), "torch": torch.__version__, "devinterp": version("devinterp"), "numpy": np.__version__,
                         "pandas": pd.__version__},
            "commit": head + (" (with uncommitted changes in scripts/ or studies/)" if dirty else "")}


# ---- sub-commands -------------------------------------------------------------------------------------------------------------------------
def cmd_plumbing(a) -> None:
    out = plumbing(DATA / "plumbing", RUNS / "plumbing", a.workers)
    print(json.dumps(out, indent=2))


def plumbing(out: Path, runs: Path, workers: int) -> dict:
    """Planted fall (16 inputs on, then 4) and no planted fall (16, then 16 again), through calibrate, the step-size rule, collect and H3."""
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("grok_*"):
        f.unlink()  # always from scratch: collect() would otherwise resume from an earlier plumbing run
    t0 = time.time()
    curves = make_planted(runs / "grok_planted_fall", plant_fall=True)
    make_planted(runs / "grok_planted_none", plant_fall=False)
    with ProcessPoolExecutor(workers, mp_context=SPAWN) as pool:
        cal = calibrate(pool, runs / "grok_planted_fall", out, "grok", PLANTED, PLANTED_CALIB_EPOCHS, PLANTED_LRS)
        lr = stages14.grok_step_size(cal)
        fall = collect(pool, runs / "grok_planted_fall", out, "grok", PLANTED, lr)
        none = collect(pool, runs / "grok_planted_none", out, "grok_null", PLANTED, lr)
    curves.to_parquet(out / "grok_curves.parquet")
    res = {"label": "PLUMBING TEST, NOT A RESULT: a planted linear model, not notebook 15's run", "settings": asdict(PLANTED), "step_size_grid": list(PLANTED_LRS),
           "step_size_rule_picked": lr, "rejected": sorted(float(v) for v in cal[~stages14.grok_settles(cal)].lr.unique())}
    for name, rows in (("planted_fall", fall), ("planted_none", none)):
        true = json.loads((runs / f"grok_{name}" / "source.json").read_text())["true_llc"]
        g = rows.set_index("step")
        res[name] = {"h3": stages14.grok_h3(rows, curves),
                     "estimate_vs_closed_form": {int(e): {"estimate": float(g.llc_mean[int(e)]), "closed_form": t,
                                                          "rel_error": abs(float(g.llc_mean[int(e)]) - t) / t} for e, t in true.items()}}
    res["seconds"] = round(time.time() - t0, 1)
    res.update(provenance(workers))
    (out / "grok_plumbing.json").write_text(json.dumps(res, indent=2) + "\n")
    (out / "grok_llc_info.json").write_text(json.dumps({"label": res["label"], "settings": asdict(PLANTED), "lr": lr, **provenance(workers)}, indent=2) + "\n")
    return res


def cmd_extract(a) -> None:
    nb15 = Path(a.nb15)
    src = nb15 / "runs/15/checkpoints/s0.pt"
    sha = m.file_hash(src)
    if sha != SOURCE_SHA:
        raise SystemExit(f"{src} has sha256 prefix {sha}, not the pre-registered {SOURCE_SHA}")
    d = torch.load(src, map_location="cpu", weights_only=False)
    epochs = d["epochs"].tolist()
    keep = [(epochs.index(e), e) for e in grok_epochs()]
    out = RUNS / "grok"
    out.mkdir(parents=True, exist_ok=True)
    for i, e in keep:
        torch.save({k: v[i].clone() for k, v in d["state"].items()}, out / f"epoch{e:06d}.pt")
    curves = nb15 / "runs/15/regen_data/s0_curves.csv.gz"
    (out / "source.json").write_text(json.dumps({"kind": "grok", "nb15": str(nb15), "source": str(src.relative_to(nb15)), "sha256_10": sha, "config": d["config"],
                                                 "curves": str(curves.relative_to(nb15)), "curves_sha256_10": m.file_hash(curves),
                                                 "epochs": [e for _, e in keep]}, indent=2) + "\n")
    print(f"extracted {len(keep)} checkpoints from {src} (sha256 {sha}): epochs {[e for _, e in keep]}")


def cmd_time(a) -> None:
    """Seconds per checkpoint at a short chain length, scaled to the real collection. The estimate itself is not printed or saved."""
    s = GrokSettings(**{**asdict(GROK), "steps": a.steps, "burn_in": a.steps // 2})
    epoch = min(grok_epochs(), key=lambda e: abs(e - a.epoch))
    with ProcessPoolExecutor(a.workers, mp_context=SPAWN) as pool:
        estimate(pool, RUNS / "grok", 100, s, GROK_LRS[0], "warm-up")  # starts the workers and imports notebook 15's code
        t0 = time.time()
        estimate(pool, RUNS / "grok", epoch, s, GROK_LRS[0], "timing")
        sec = (time.time() - t0) * GROK.steps / a.steps
    n_run, n_cal = len(grok_epochs()), len(GROK_CALIB_EPOCHS) * len(GROK_LRS)
    print(f"{sec:.1f} s per checkpoint at {GROK.steps} steps ({a.workers} workers, 1 thread each); calibration {n_cal} estimates, curve {n_run}: "
          f"about {(n_cal + n_run) * sec / 60:.0f} minutes in all")


def cmd_calib(a) -> None:
    with ProcessPoolExecutor(a.workers, mp_context=SPAWN) as pool:
        cal = calibrate(pool, RUNS / "grok", DATA, "grok", GROK, GROK_CALIB_EPOCHS, GROK_LRS)
    print("step size picked by the rule:", stages14.grok_step_size(cal))


def cmd_run(a) -> None:
    cal = pd.read_parquet(DATA / "grok_calibration_llc.parquet")
    lr = stages14.grok_step_size(cal)
    src = json.loads((RUNS / "grok" / "source.json").read_text())
    info = {"settings": asdict(GROK), "step_size_grid": list(GROK_LRS), "calibration_epochs": list(GROK_CALIB_EPOCHS), "lr": lr,
            "source": src["source"], "source_sha256_10": src["sha256_10"], "curves": src["curves"], "curves_sha256_10": src["curves_sha256_10"],
            "epochs": src["epochs"], "n_train": N_TRAIN, **provenance(a.workers)}
    if lr is None:
        (DATA / "grok_llc_info.json").write_text(json.dumps({**info, "status": "not estimated: no step size on the grid settles"}, indent=2) + "\n")
        print("GROK NOT ESTIMATED: no step size on the grid settles")
        return
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=SPAWN) as pool:
        collect(pool, RUNS / "grok", DATA, "grok", GROK, lr)
    curves = pd.read_csv(Path(src["nb15"]) / src["curves"])
    curves.to_parquet(DATA / "grok_curves.parquet")
    (DATA / "grok_llc_info.json").write_text(json.dumps({**info, "seconds": round(time.time() - t0)}, indent=2) + "\n")
    print(f"GROK DONE {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("plumbing", cmd_plumbing), ("extract", cmd_extract), ("time", cmd_time), ("calib", cmd_calib), ("run", cmd_run)):
        p = sub.add_parser(name)
        p.add_argument("--workers", type=int, default=4, help="sampler worker processes, 1 thread each")
        p.set_defaults(fn=fn)
        if name == "extract":
            p.add_argument("--nb15", default=str(NB15), help="root that holds runs/15/checkpoints/s0.pt (default: this repository; the file comes from python -m scripts.train_15 --run s0)")
        if name == "time":
            p.add_argument("--epoch", type=int, default=1500)
            p.add_argument("--steps", type=int, default=120)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
