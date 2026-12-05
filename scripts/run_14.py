"""Collect steps for notebook 14. Training and LLC estimation run here, never in the notebook.

  uv run python -m scripts.run_14 train --seed 0            # train, save checkpoints (runs/14, not for git) and behaviour tables (data/14)
  uv run python -m scripts.run_14 llc --seeds 0 1 --workers 4            # LLC at every checkpoint, main settings
  uv run python -m scripts.run_14 llc --seeds 0 --tag eps_0p3 --every 4   # step-size sensitivity (see SENS below)
  uv run python -m scripts.run_14 toy                       # known-answer check
  add --plumbing to any command for the 1-layer, 16-wide, 500-step test (data/14/plumbing, runs/14/plumbing)

Threads: the machine is shared, so the budget is 4 threads. Two training runs use 1 thread each; LLC uses 4 worker processes with 1 thread
each (one per chain). A single process with 4 threads was measured and is no faster for a model this small.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from studies import icl14 as m

ROOT = Path(__file__).resolve().parents[1]
def machine() -> str:
    """Which machine ran a collect step, for run_info.json (the Mac collected the first tables; the PC took over on 4 Dec 2026)."""
    name = "Mac (Apple silicon)" if platform.system() == "Darwin" else "PC (WSL Ubuntu)"
    return f"{name}, {platform.system()} {platform.release()}, {platform.machine()}, {os.cpu_count()} cores, shared, CPU only"


SPAWN = multiprocessing.get_context("spawn")  # Linux forks by default, and a fork after autograd has run is unsafe (the Mac spawns)

SENS = {"main": 1.0, "eps_0p3": 0.3, "eps_0p1": 0.1}  # step-size sensitivity: multiples of the main step size 0.001, so 0.0003 and 0.0001 (0.003 diverged in calibration)


def paths(plumbing: bool, calib: bool = False) -> tuple[Path, Path]:
    sub = "plumbing" if plumbing else "calibration" if calib else ""
    return ROOT / "data/14" / sub, ROOT / "runs/14" / sub


def settings(plumbing: bool) -> m.LLCSettings:
    base = m.LLCSettings()
    return replace(base, steps=200, burn_in=50, n_data=1024, batch=64, trace_every=2) if plumbing else base


def cmd_train(a) -> None:
    torch.set_num_threads(1)
    cfg = m.PLUMBING if a.plumbing else m.Cfg(steps=a.steps) if a.steps else m.Cfg()
    data, runs = paths(a.plumbing, a.calib)
    data.mkdir(parents=True, exist_ok=True)
    ckpt = runs / f"ckpt/seed{a.seed}"
    t0 = time.time()
    log = m.train(cfg, a.seed, ckpt, progress=lambda s, l: print(f"seed {a.seed} step {s} loss {l:.4f} ({time.time() - t0:.0f}s)", flush=True))
    train_s = time.time() - t0
    ev = m.eval_data(cfg)
    rows, kts, demos = [], [], []
    for f in sorted(ckpt.glob("step*.pt")):
        step = int(f.stem[4:])
        r, kt, d = m.behaviour(cfg, m.load_model(cfg, f), ev, a.seed, step)
        rows.append(r); kts.append(kt); demos.append(d)
    pd.DataFrame(rows).to_parquet(data / f"behaviour_seed{a.seed}.parquet")
    pd.concat(kts).to_parquet(data / f"loss_by_k_seed{a.seed}.parquet")
    pd.concat(demos).to_parquet(data / f"demo_seed{a.seed}.parquet")
    log.to_parquet(data / f"train_log_seed{a.seed}.parquet")
    m.baseline_table(cfg, ev).to_parquet(data / "baselines.parquet")
    info = {"seed": a.seed, "train_seconds": round(train_s), "checkpoints": len(rows), "cfg": asdict(cfg), "torch": torch.__version__, "machine": machine()}
    (data / f"train_info_seed{a.seed}.json").write_text(json.dumps(info, indent=2) + "\n")
    print("saved", info)


def cmd_llc(a) -> None:
    cfg = m.PLUMBING if a.plumbing else m.Cfg()
    s = settings(a.plumbing)
    if a.lr:
        s = replace(s, lr=a.lr)
    if a.steps:
        s = replace(s, steps=a.steps, burn_in=a.steps // 5)
    data, runs = paths(a.plumbing, a.calib)
    mult = SENS[a.tag]
    lr = s.lr * mult
    with ProcessPoolExecutor(a.workers, mp_context=SPAWN) as pool:
        for seed in a.seeds:
            out, out_tr = data / f"llc_seed{seed}_{a.tag}.parquet", data / f"llc_traces_seed{seed}_{a.tag}.parquet"
            done_rows = pd.read_parquet(out) if out.exists() else pd.DataFrame()
            done_tr = pd.read_parquet(out_tr) if out_tr.exists() else pd.DataFrame()
            every_file = sorted((runs / f"ckpt/seed{seed}").glob("step*.pt"))
            # every n-th checkpoint by position (the position of a file never changes while training is still adding later ones), plus the last
            files = [f for i, f in enumerate(every_file) if i % a.every == 0 or int(f.stem[4:]) == cfg.steps]
            for f in files:
                step = int(f.stem[4:])
                if time.time() - f.stat().st_mtime < 15:
                    continue  # still being written by a training run; the next pass picks it up
                if len(done_rows) and ((done_rows.step == step)).any():
                    continue
                t0 = time.time()
                res = list(pool.map(m.chain_task, [(cfg, str(f), s, ch, seed * 100_000 + step, lr) for ch in range(s.chains)]))
                traces = np.stack([r[2] for r in sorted(res, key=lambda r: r[0])])
                row, tr = m.llc_from_chains(s, seed, step, a.tag, lr, res[0][1], traces)
                row["seconds"] = round(time.time() - t0, 1)
                done_rows = pd.concat([done_rows, pd.DataFrame([row])], ignore_index=True)
                done_tr = pd.concat([done_tr, tr], ignore_index=True)
                done_rows.to_parquet(out)
                done_tr.to_parquet(out_tr)
                print(f"seed {seed} {a.tag} step {step}: llc {row['llc_mean']:.2f} +- {row['llc_std']:.2f}, rhat {row['rhat']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    meta = {"settings": asdict(s), "tag": a.tag, "lr_used": lr, "workers": a.workers, "devinterp_sampler": "SGMCMC.sgld", "machine": machine(),
            "every": a.every}
    info_f = data / f"llc_info_{a.tag}.json"
    old = json.loads(info_f.read_text()) if info_f.exists() else {}
    meta["seeds"] = sorted(set(old.get("seeds", [])) | set(a.seeds))  # seeds may run as separate processes
    (data / f"llc_info_{a.tag}.json").write_text(json.dumps(meta, indent=2) + "\n")


CALIB_STEPS = (100, 1000, 20000)  # early, middle and late checkpoints of the spare calibration run (seed 99, 20,000 steps)
CALIB_LRS = (1e-4, 3e-4, 1e-3, 3e-3)
GAMMA_OVER_NBETA = 0.2  # the paper's ratio: localisation 13.3 over inverse temperature 66.7


def cmd_calib(a) -> None:
    """Try a grid of step sizes and inverse temperatures on the spare seed's checkpoints and append the results to the calibration tables.

    Picks nothing: the choice rule is in the pre-registration. Localisation is always 0.2 x the inverse temperature, as in the paper."""
    cfg = m.Cfg()
    base = settings(False)
    data, runs = paths(False, True)
    files = {int(f.stem[4:]): f for f in (runs / "ckpt/seed99").glob("step*.pt")}
    out, out_tr = data / "calibration_llc.parquet", data / "calibration_traces.parquet"
    rows = [pd.read_parquet(out)] if out.exists() else []
    trs = [pd.read_parquet(out_tr)] if out_tr.exists() else []
    with ProcessPoolExecutor(a.workers, mp_context=SPAWN) as pool:
        for want in a.steps or CALIB_STEPS:
            step = min(files, key=lambda k: abs(k - want))
            for nbeta in a.nbetas or (base.nbeta,):
                s = replace(base, nbeta=nbeta, gamma=round(GAMMA_OVER_NBETA * nbeta, 3))
                for lr in a.lrs or CALIB_LRS:
                    t0 = time.time()
                    res = list(pool.map(m.chain_task, [(cfg, str(files[step]), s, ch, 99 * 100_000 + step, lr) for ch in range(s.chains)]))
                    traces = np.stack([r[2] for r in sorted(res, key=lambda r: r[0])])
                    row, tr = m.llc_from_chains(s, 99, step, f"calib_nb{nbeta:g}_lr{lr:g}", lr, res[0][1], traces)
                    row["seconds"] = round(time.time() - t0, 1)
                    rows.append(pd.DataFrame([row])); trs.append(tr)
                    print(f"step {step} nbeta {nbeta:g} lr {lr:g}: llc {row['llc_mean']:.2f} +- {row['llc_std']:.2f}, rhat {row['rhat']:.3f}, drift {row['drift']:.4f}, "
                          f"mean loss {traces[:, s.burn_in:].mean():.3f} vs init {row['init_loss']:.3f} ({time.time() - t0:.0f}s)", flush=True)
                    pd.concat(rows, ignore_index=True).to_parquet(out)
                    pd.concat(trs, ignore_index=True).to_parquet(out_tr)


def cmd_info(a) -> None:
    """Write run_info.json (the notebook's status box) from the saved tables."""
    data, _ = paths(a.plumbing, False)
    infos = [json.loads(f.read_text()) for f in sorted(data.glob("train_info_seed*.json"))]
    llc_files = sorted(data.glob("llc_seed*_*.parquet"))
    llc_secs = sum(float(pd.read_parquet(f).get("seconds", pd.Series(dtype=float)).sum()) for f in llc_files)
    cfg = infos[0]["cfg"]
    li = json.loads((data / "llc_info_eps_0p3.json").read_text())
    smp = {**li["settings"], "lr": li["lr_used"]}
    info = {
        "status_text": a.status,
        "model": f"{cfg['layers']}-layer transformer, {cfg['heads']} heads, width {cfg['d_embed']}, trained from scratch on in-context linear regression (the paper's sizes)" if not a.plumbing
        else f"{cfg['layers']}-layer, width {cfg['d_embed']} (plumbing test only)",
        "training": f"{cfg['steps']:,} steps, batch {cfg['batch']}, Adam with a one-cycle schedule, 0 USD",
        "seeds": ", ".join(str(i["seed"]) for i in infos) + " (named constants in scripts/run_14.py commands)",
        "checkpoints": f"{cfg['n_ckpt']} log-spaced per seed, plus step 0",
        "sampler": f"devinterp 2.0.1 SGMCMC.sgld, {smp['chains']} chains of {smp['steps']:,} steps, step size {smp['lr']}, localisation {smp['gamma']}, inverse temperature {smp['nbeta']} (step sizes 0.001 and 0.0001 as checks)",
        "run_date": a.date,
        "machine": sorted({i.get("machine", "Mac (Apple silicon)") for i in infos + [li]}),
        "compute": f"{' and '.join(sorted({i.get('machine', 'Mac (Apple silicon)').split(',')[0] for i in infos + [li]}))}, CPU, 1 thread per training run and per sampler chain; training {sum(i['train_seconds'] for i in infos) / 3600:.1f} hours (all seeds, run in parallel), LLC sampling {llc_secs / 3600:.1f} hours of wall time; 0 USD",
        "commit": "see git log (the commit that adds data/14)",
    }
    (data / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


def cmd_toy(a) -> None:
    torch.set_num_threads(1)
    data, _ = paths(a.plumbing)
    data.mkdir(parents=True, exist_ok=True)
    res = m.toy_known_answer()
    (data / "toy_known_answer.json").write_text(json.dumps(res, indent=2) + "\n")
    print(res)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("train", cmd_train), ("llc", cmd_llc), ("toy", cmd_toy), ("calib", cmd_calib), ("info", cmd_info)):
        p = sub.add_parser(name)
        p.add_argument("--plumbing", action="store_true")
        p.add_argument("--calib", action="store_true", help="write to data/14/calibration: the sampler calibration on a spare seed")
        p.set_defaults(fn=fn)
        if name == "train":
            p.add_argument("--seed", type=int, required=True)
            p.add_argument("--steps", type=int, default=0, help="override the number of steps (calibration run only)")
        if name == "info":
            p.add_argument("--status", required=True)
            p.add_argument("--date", required=True)
        if name == "calib":
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--nbetas", type=float, nargs="*")
            p.add_argument("--lrs", type=float, nargs="*")
            p.add_argument("--steps", type=int, nargs="*")
        if name == "llc":
            p.add_argument("--seeds", type=int, nargs="+", required=True)
            p.add_argument("--tag", default="main", choices=list(SENS))
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--every", type=int, default=1, help="use every n-th checkpoint")
            p.add_argument("--lr", type=float, default=0.0, help="override the main step size (calibration only)")
            p.add_argument("--steps", type=int, default=0, help="override chain length (calibration only)")
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
