"""Collect steps for notebook 26. Training and LLC sampling run here, never in the notebook.

  uv sync --extra devinterp                                             # once: the sampler is an optional extra
  uv run python -m scripts.run_26 plumbing                              # the whole pipeline at toy size -> data/26/plumbing
  uv run python -m scripts.run_26 calib                                 # spare seed 99: choose sizes and sampler settings
  uv run python -m scripts.run_26 real a b c d e f g known x ct          # the real run, part by part -> data/26

Threads: the machine is shared, so the budget is 4 threads (4 worker processes of 1 thread for the LLC).
data/26/parts.json records which machine collected each real part; run_info.json copies it.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from studies import toy26 as t

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026  # the named seed for every real training run
SPARE_SEED = 99  # calibration only, never used for a prediction
N_SEEDS = 5


@dataclass(frozen=True)
class Plan:
    """Every size and constant of the real run. The plumbing run uses PLUMBING, the same code at toy size."""

    a_steps: int = 10_000
    a_levels: tuple = (0.0, 0.7, 0.95)
    b_n: int = 20
    b_m: int = 5
    b_steps: int = 10_000
    b_levels: tuple = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
    b_shuffle_S: float = 0.95
    c_grid: int = 20
    c_steps: int = 8_000
    c_batch: int = 512
    d_n: int = 200
    d_m: int = 20
    d_levels: int = 12
    d_steps: int = 8_000
    d_batch: int = 512
    e_n: int = 6
    e_m: int = 2
    e_S: float = 0.95
    e_steps: int = 10_000
    dyn_init: float = 0.1  # weights start small in (e), (f) and (g), so every feature starts below the 0.5 line and its onset can be seen
    e_ckpts: int = 40
    g_S: float = 0.99
    g_fork: int = 200
    g_steps: int = 3_000
    g_every: int = 10
    seeds: int = N_SEEDS
    llc: t.LLCSettings = t.LLCSettings()


PLUMBING = Plan(a_steps=300, b_n=6, b_m=3, b_steps=300, b_levels=(0.0, 0.9, 0.99), c_grid=4, c_steps=300, d_n=12, d_m=3, d_levels=3,
                d_steps=300, e_n=3, e_m=2, e_steps=400, e_ckpts=6, g_fork=100, g_steps=300, g_every=25, seeds=2,
                llc=t.LLCSettings(chains=2, steps=120, burn_in=40, batch=64, n_data=512))
DENSITY = lambda k, lo: np.geomspace(1.0, lo, k)  # 1 - S, from dense to sparse


def out_dirs(plumbing: bool, calib: bool = False) -> tuple[Plan, Path]:
    d = ROOT / "data/26" / ("plumbing" if plumbing else "calibration" if calib else "")
    d.mkdir(parents=True, exist_ok=True)
    return (PLUMBING if plumbing else Plan()), d


def stack(snaps: list[dict], key: str) -> np.ndarray:
    return np.stack([s[key] for s in snaps])


# ---------------------------------------------------------------- parts (a) to (d)
def part_a(p: Plan, d: Path) -> None:
    n, m = (5, 2) if p is not PLUMBING else (4, 2)
    imp = t.importance(n)
    S = np.repeat(p.a_levels, p.seeds)
    tr = t.Trainer(n, m, S, imp, seed=SEED)
    tr.run_to(p.a_steps, [])
    W = tr.W.detach().numpy().reshape(len(p.a_levels), p.seeds, m, n)
    eq = t.Trainer(n, m, np.full(p.seeds, 0.95), np.ones(n), seed=SEED + 1)
    eq.run_to(p.a_steps, [])
    np.savez_compressed(d / "a.npz", S=np.array(p.a_levels), W=W, imp=imp, W_equal=eq.W.detach().numpy())


def part_b(p: Plan, d: Path) -> None:
    n, m, L, k = p.b_n, p.b_m, np.array(p.b_levels), p.seeds
    imp = t.importance(n)
    out: dict = {"S": L, "imp": imp}
    for name, relu in (("relu", True), ("linear", False)):
        tr = t.Trainer(n, m, np.repeat(L, k), imp, relu=relu, seed=SEED + 10, eval_samples=4096)
        init = tr.snapshot()
        tr.run_to(p.b_steps, [])
        s = tr.snapshot()
        out[f"W_{name}"] = s["W"].reshape(len(L), k, m, n)
        out[f"b_{name}"] = s["b"].reshape(len(L), k, n)
        out[f"loss_{name}"] = s["loss"].reshape(len(L), k)
        if relu:
            out["W_init"] = init["W"].reshape(len(L), k, m, n)[0]  # an untrained model is the same at every sparsity
            out["loss_init"] = init["loss"].reshape(len(L), k)
    perm = np.random.default_rng(SEED).permutation(n)
    tr = t.Trainer(n, m, np.full(k, p.b_shuffle_S), imp[perm], seed=SEED + 11, eval_samples=4096)
    tr.run_to(p.b_steps, [])
    out.update(W_shuffled=tr.W.detach().numpy(), perm=perm, S_shuffled=p.b_shuffle_S)
    np.savez_compressed(d / "b.npz", **out)


def part_c(p: Plan, d: Path) -> None:
    g = p.c_grid
    dens, rel = DENSITY(g, 0.01), np.geomspace(0.1, 10, g)
    for n, m in ((2, 1), (3, 2)):
        S = np.repeat(1 - dens, g * p.seeds)  # index order: density, relative importance, seed
        r = np.tile(np.repeat(rel, p.seeds), g)
        imp = np.ones((len(S), n), dtype=np.float32)
        imp[:, -1] = r
        tr = t.Trainer(n, m, S, imp, seed=SEED + 20 + n, batch=p.c_batch)
        tr.run_to(p.c_steps, [])
        W = tr.W.detach().numpy().reshape(g, g, p.seeds, m, n)
        loss = t.per_model_loss(tr.W, tr.b, t.sample_features(tr.S, 2048, n, torch.Generator().manual_seed(t.EVAL_SEED)), tr.imp).detach().numpy()
        np.savez_compressed(d / f"c_{n}_{m}.npz", density=dens, rel=rel, W=W, loss=loss.reshape(g, g, p.seeds))


def theory_losses(dens: np.ndarray, rel: np.ndarray, steps: int, samples: int = 20_000) -> np.ndarray:
    """Best loss for each cell (density, relative importance) and each of the three shapes [1, 0], [0, 1], [1, -1] for n = 2, m = 1,
    with the length of W and the biases free. Returns (len(dens), len(rel), 3)."""
    g1, g2 = len(dens), len(rel)
    patterns = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
    S = torch.tensor(np.repeat(1 - dens, g2 * 3), dtype=torch.float32)
    imp = torch.ones(g1 * g2 * 3, 2)
    imp[:, 1] = torch.tensor(np.tile(np.repeat(rel, 3), g1), dtype=torch.float32)
    pat = patterns.repeat(g1 * g2, 1)[:, None, :]  # (cells x 3, 1, 2)
    x = t.sample_features(S, samples, 2, torch.Generator().manual_seed(t.EVAL_SEED))
    w = torch.ones(g1 * g2 * 3, 1, 1, requires_grad=True)
    # Every bias starts at its feature's mean, (1 - S) / 2. A shape that throws a feature away rebuilds it as ReLU(b), and the best constant
    # is the mean. Starting at 0 left that bias stuck, because the ReLU passes no gradient at 0 (prereg Deviations, 4 Dec 2026).
    b = (S[:, None] * 0 + (1 - S[:, None]) / 2).repeat(1, 2).clone().requires_grad_(True)
    opt = torch.optim.Adam([w, b], lr=0.02)
    for _ in range(steps):
        loss = t.per_model_loss(w * pat, b, x, imp).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return t.per_model_loss(w * pat, b, x, imp).detach().numpy().reshape(g1, g2, 3)


def part_c_theory(p: Plan, d: Path) -> None:
    """The paper's 'toy model of the toy model' for n = 2, m = 1, drawn by optimisation: for each cell, the best loss with W fixed
    in direction to [1, 0] (extra feature not stored), [0, 1] (extra feature has its own dimension) or [1, -1] (superposition),
    with the length of W and the biases free. The structure with the lowest loss is the theory's phase for that cell."""
    g = p.c_grid
    dens, rel = DENSITY(g, 0.01), np.geomspace(0.1, 10, g)
    L = theory_losses(dens, rel, 1500 if p is not PLUMBING else 200)
    np.savez_compressed(d / "c_theory_2_1.npz", density=dens, rel=rel, loss=L, phase=L.argmin(-1))


def part_examples(p: Plan, d: Path) -> None:
    """Example inputs for the Data section, and a check of the generator: share of zeros and mean of the non-zero values at each sparsity."""
    levels = (0.0, 0.7, 0.9, 0.99)
    g = torch.Generator().manual_seed(SEED)
    x = t.sample_features(torch.tensor(levels), 12, 20, g)
    big = t.sample_features(torch.tensor(levels), 100_000, 20, torch.Generator().manual_seed(SEED + 1))
    zeros = (big == 0).float().mean((1, 2)).numpy()
    nz_mean = np.array([float(big[i][big[i] > 0].mean()) for i in range(len(levels))])
    np.savez_compressed(d / "examples.npz", S=np.array(levels), x=x.numpy(), zero_share=zeros, nonzero_mean=nz_mean)


def part_d(p: Plan, d: Path) -> None:
    dens = DENSITY(p.d_levels, 0.005)
    tr = t.Trainer(p.d_n, p.d_m, np.repeat(1 - dens, p.seeds), np.ones(p.d_n), seed=SEED + 30, batch=p.d_batch)
    tr.run_to(p.d_steps, [])
    W = tr.W.detach().numpy().reshape(p.d_levels, p.seeds, p.d_m, p.d_n)
    np.savez_compressed(d / "d.npz", density=dens, W=W.astype(np.float32))


# ---------------------------------------------------------------- (e) training dynamics
def part_e(p: Plan, d: Path, seed: int = SEED + 40, S: float | None = None, steps: int | None = None, tag: str = "e") -> dict:
    n, m = p.e_n, p.e_m
    S = p.e_S if S is None else S
    steps = p.e_steps if steps is None else steps
    imp = t.importance(n)
    ck = t.log_steps(steps, p.e_ckpts)
    tr = t.Trainer(n, m, np.full(p.seeds, S), imp, seed=seed, eval_samples=4096, init_scale=p.dyn_init)
    snaps = tr.run_to(steps, ck)
    out = {"steps": np.array(ck), "W": stack(snaps, "W"), "b": stack(snaps, "b"), "loss": stack(snaps, "loss"), "imp": imp, "S": S}
    np.savez_compressed(d / f"{tag}.npz", **out)
    return out


# ---------------------------------------------------------------- (f) LLC over the checkpoints of (e)
def _llc_task(args):
    torch.set_num_threads(1)
    W, b, imp, S, s, seed, si, ti = args
    r = t.llc_at(W, b, imp, S, s, seed=seed)
    return si, ti, r


def part_f(p: Plan, d: Path, src: str = "e", dst: str = "f", workers: int = 4, steps_subset=None) -> None:
    e = np.load(d / f"{src}.npz")
    tasks = []
    for si in range(e["W"].shape[1]):
        for ti, step in enumerate(e["steps"]):
            if steps_subset is None or step in steps_subset:
                tasks.append((e["W"][ti, si], e["b"][ti, si], e["imp"], float(e["S"]), p.llc, 1000 * (si + 1) + ti, si, ti))
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:  # spawn: Linux's default fork breaks autograd
        res = list(ex.map(_llc_task, tasks, chunksize=1))
    T, K, C = e["W"].shape[0], e["W"].shape[1], p.llc.chains
    keep = np.arange(0, p.llc.steps, 5)
    llc = np.full((T, K, C), np.nan); rhat = np.full((T, K), np.nan); drift = np.full((T, K), np.nan); init = np.full((T, K), np.nan)
    traces = np.full((T, K, C, len(keep)), np.nan, dtype=np.float32)
    for si, ti, r in res:
        llc[ti, si], rhat[ti, si], drift[ti, si], init[ti, si] = r["llc_chain"], r["rhat"], r["drift"], r["init_loss"]
        traces[ti, si] = r["traces"][:, keep]
    np.savez_compressed(d / f"{dst}.npz", steps=e["steps"], llc=llc, rhat=rhat, drift=drift, init_loss=init, traces=traces, trace_t=keep,
                        settings=json.dumps(asdict(p.llc)))
    print(f"LLC: {len(tasks)} checkpoints in {time.time() - t0:.0f}s")


def known(p: Plan, d: Path) -> None:
    res = {"toy_14": t.known_answer_14(), "quadratic": t.known_answer_quadratic(p.e_m * p.e_n + p.e_n, p.llc)}  # same number of weights as the real model
    (d / "known_answer.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


# ---------------------------------------------------------------- (g) the fork
def make_g_trainer(p: Plan, seed: int) -> t.Trainer:
    return t.Trainer(20, 5, np.full(p.seeds, p.g_S), t.importance(20), seed=seed, eval_samples=4096, init_scale=p.dyn_init)


def part_g(p: Plan, d: Path, seed: int = SEED + 50, tag: str = "g", knob: int = 0) -> None:
    ck = list(range(0, p.g_steps + 1, p.g_every))
    tr = make_g_trainer(p, seed)
    pre = tr.run_to(p.g_fork, [c for c in ck if c <= p.g_fork])
    tr.save_state(d / f"{tag}_fork_state.pt")  # weights, AdamW moments, step counts and the random-number state at the fork
    post = tr.run_to(p.g_steps, [c for c in ck if c > p.g_fork])
    orig = pre + post
    final_norms = t.norms(orig[-1]["W"])  # (models, features)
    never = [j for j in range(19, -1, -1) if (final_norms[:, j] <= t.STORED).all()]
    control = never[0] if never else -1  # the least important feature that is not stored in any model at the end of the original run
    forks = {"orig": orig}
    for name, changed in (("unchanged", None), ("knob", knob), ("control", control)):
        f = make_g_trainer(p, seed + 1)  # a different seed: the saved state must be what makes the run the same
        f.load_state(d / f"{tag}_fork_state.pt")
        if changed is not None and changed >= 0:
            f.imp[:, changed] = 0.0
        forks[name] = f.run_to(p.g_steps, [c for c in ck if c >= p.g_fork])
    arrays = {"steps": np.array(ck), "imp": t.importance(20), "knob": knob, "control": control, "fork": p.g_fork, "S": p.g_S}
    for name, snaps in forks.items():
        arrays[f"W_{name}"] = stack(snaps, "W")
        arrays[f"loss_{name}"] = stack(snaps, "loss")
    arrays["steps_fork"] = np.array([s["step"] for s in forks["knob"]])
    np.savez_compressed(d / f"{tag}.npz", **arrays)
    print(f"fork at step {p.g_fork}; knob feature {knob}; control feature {control}")


# ---------------------------------------------------------------- the plumbing test's known answer
def known_answer_n3(d: Path) -> dict:
    """n = 3, m = 2, dense features, importances 1, 0.5, 0.25: W^T W must be within 0.1 of diag(1, 1, 0), with and without the ReLU.

    Fixed learning rate on a fixed dataset, no weight decay, until the loss changes by under one part in a million over 500 steps
    (cap 20,000). Without a ReLU the answer is the top two components of the importance-weighted covariance."""
    x = t.sample_features(torch.zeros(1), 65_536, 3, torch.Generator().manual_seed(7))
    res = {}
    for name, relu in (("relu", True), ("linear", False)):
        tr = t.Trainer(3, 2, [0.0], [1.0, 0.5, 0.25], relu=relu, seed=1, lr=1e-2, weight_decay=0.0, fixed_x=x)
        conv = t.train_until_converged(tr, check_every=500, tol=1e-6, cap=20_000)
        G = t.wtw(tr.W.detach().numpy()[0])
        res[name] = {"converged": bool(conv["converged"]), "steps": int(conv["steps"]), "WtW": G.round(4).tolist(),
                     "max_abs_error": float(np.abs(G - np.diag([1, 1, 0])).max())}
    (d / "known_answer_n3.json").write_text(json.dumps(res, indent=2))
    return res


# ---------------------------------------------------------------- calibration on the spare seed
def cmd_calib(a) -> None:
    """Spare seed 99 only. (e): which sparsity gives features that switch on one at a time? (g): which sparsity, fork step and length?
    Writes data/26/calibration/*.npz and prints the onset steps. Nothing here is used for a prediction."""
    p, d = out_dirs(False, calib=True)
    for S in (0.9, 0.95):
        r = part_e(replace(p, seeds=3), d, seed=SPARE_SEED, S=S, tag=f"calib_e_S{S}")
        nr = t.norms(r["W"])  # (ckpt, model, feature)
        print(f"(e) S={S}: onsets per model", [[t.onset_step(r["steps"], nr[:, k, j]) for j in range(p.e_n)] for k in range(3)],
              "final loss", r["loss"][-1].round(4), flush=True)
    for S, every, total in ((0.9, 50, 8_000), (0.95, 50, 8_000), (0.97, 100, 12_000), (0.99, 100, 12_000)):
        tr = t.Trainer(20, 5, np.full(3, S), t.importance(20), seed=SPARE_SEED, eval_samples=4096, init_scale=p.dyn_init)
        ck = list(range(0, total + 1, every))
        W = stack(tr.run_to(total, ck), "W")
        nr = t.norms(W)
        np.savez_compressed(d / f"calib_g_S{S}.npz", steps=np.array(ck), W=W)
        print(f"(g) S={S}: stored at steps 500/1000/2000/4000/8000:",
              [[int((nr[ck.index(s), k] > t.STORED).sum()) for s in (500, 1000, 2000, 4000, 8000)] for k in range(3)])
        for k in range(3):
            print(f"   onsets model {k}:", [t.onset_step(np.array(ck), nr[:, k, j]) for j in range(20)], flush=True)


def cmd_calib_llc(a) -> None:
    """Sampler step size on the spare seed only: the largest step size on the grid at which all chains settle at three checkpoints
    (R-hat under 1.1, no non-finite loss, absolute drift under 10% of the loss rise). Rule fixed in the prereg."""
    p, d = out_dirs(False, calib=True)
    e = part_e(replace(p, seeds=2), d, seed=SPARE_SEED, tag="calib_e_final")
    rows = []
    for target in (30, 300, 10_000):
        ti = int(np.argmin(np.abs(e["steps"] - target)))
        for lr in (3e-5, 1e-4, 3e-4, 1e-3):
            r = t.llc_at(e["W"][ti, 0], e["b"][ti, 0], e["imp"], float(e["S"]), replace(p.llc, lr=lr), seed=7)
            rise = float(np.mean(r["traces"][:, p.llc.burn_in:]) - r["init_loss"])
            ok = bool(np.isfinite(r["traces"]).all() and r["rhat"] < 1.1 and abs(r["drift"]) < 0.1 * abs(rise))
            rows.append({"step": int(e["steps"][ti]), "lr": lr, "llc": float(r["llc_chain"].mean()), "rhat": r["rhat"], "drift": r["drift"], "rise": rise, "settled": ok})
            print(rows[-1], flush=True)
    (d / "calib_llc.json").write_text(json.dumps(rows, indent=1))
    good = [lr for lr in (3e-5, 1e-4, 3e-4, 1e-3) if all(x["settled"] for x in rows if x["lr"] == lr)]
    print("largest step size that settles at all three checkpoints:", max(good) if good else "none")


# ---------------------------------------------------------------- commands
def cmd_plumbing(a) -> None:
    p, d = out_dirs(True)
    t0 = time.time()
    for fn in (part_examples, part_a, part_b, part_c, part_c_theory, part_d):
        fn(p, d)
    part_e(p, d)
    part_f(p, d, workers=2)
    part_g(p, d)
    known(p, d)
    print(json.dumps(known_answer_n3(d), indent=1))
    _write_run_info(d, p, plumbing=True, seconds=time.time() - t0)


def cmd_real(a) -> None:
    p, d = out_dirs(False)
    t0 = time.time()
    for name in a.parts:
        t1 = time.time()
        {"x": part_examples, "a": part_a, "b": part_b, "c": part_c, "ct": part_c_theory, "d": part_d, "e": part_e, "f": part_f, "g": part_g, "known": known}[name](p, d)
        print(f"part {name}: {time.time() - t1:.0f}s", flush=True)
        tf = d / "timing.json"
        timing = json.loads(tf.read_text()) if tf.exists() else {}
        timing[name] = round(time.time() - t1)
        tf.write_text(json.dumps(timing))
        pf = d / "parts.json"  # which machine collected each part, so Mac and PC data are never mixed without saying so
        parts = json.loads(pf.read_text()) if pf.exists() else {}
        parts[name] = {"machine": machine(), "seconds": timing[name], "date": time.strftime("%Y-%m-%d %H:%M"), "commit": _commit(),
                       "torch": torch.__version__}
        pf.write_text(json.dumps(parts, indent=1))
    if not a.no_info:
        _write_run_info(d, p, plumbing=False, seconds=sum(json.loads((d / "timing.json").read_text()).values()))


def machine() -> str:
    return f"{platform.system()} {platform.release()} {platform.machine()}, {os.cpu_count()} cores, CPU"


def _commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def _write_run_info(d: Path, p: Plan, plumbing: bool, seconds: float) -> None:
    info = {"plan": {k: v for k, v in asdict(p).items() if k != "llc"}, "llc_settings": asdict(p.llc), "plumbing": plumbing,
            "seconds": round(seconds), "commit": _commit(), "date": time.strftime("%Y-%m-%d"), "seed": SEED, "torch": torch.__version__,
            "machine": machine()}
    pf = d / "parts.json"
    if pf.exists():
        info["parts"] = json.loads(pf.read_text())  # per part: the machine, date and commit that collected it
    (d / "run_info.json").write_text(json.dumps(info, indent=2))
    print("hashes:", {f.name: t.file_hash(f) for f in sorted(d.glob("*.npz"))})


def main() -> None:
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plumbing")
    sub.add_parser("calib")
    sub.add_parser("calib_llc")
    r = sub.add_parser("real")
    r.add_argument("parts", nargs="+", choices=["x", "a", "b", "c", "ct", "d", "e", "f", "g", "known"])
    r.add_argument("--no-info", action="store_true")
    a = ap.parse_args()
    {"plumbing": cmd_plumbing, "calib": cmd_calib, "calib_llc": cmd_calib_llc, "real": cmd_real}[a.cmd](a)


if __name__ == "__main__":
    main()
