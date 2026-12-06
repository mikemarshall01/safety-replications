"""Collect step for notebook 29 (Building your own concept extractor). The GPU run is started by hand; nothing here is paid.

  uv run python -m scripts.collect_29 --planted             # plumbing step 1: planted directions, CPU, about 30 seconds
  uv run python -m scripts.collect_29 --plumbing            # plumbing step 2: about 200,000 real activations, three small dictionaries, CPU
  uv run python -m scripts.collect_29 --pilot               # GPU, a few minutes: tokens per second and peak memory, nothing kept
  uv run python -m scripts.collect_29 --full                # GPU, many hours: every stage, resumes where it stopped
  uv run python -m scripts.collect_29 --full --stage analyse   # only the measurements, from saved weights
  uv run python -m scripts.collect_29 --full --extend       # after the 16 times size failed its convergence rule: run it to 800 million tokens
  uv run python -m scripts.collect_29 --full --mult 1,2,8   # the fallback sizes if 16 times still fails (write the Deviations entry first;
                                                            # the controls and Part B then move to 2 times, so ask before using it)

Stages in order: prepare (downloads, checks), sweep (three L1 weights at the middle size), train (groups A, B, C), analyse.
Every run ends with one line starting DONE or STOPPED. Tables go to data/29/<plumbing|real>/ (small, committed). Weights and
resumable saves go to data/29/big/ (large, git-ignored).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/29"
BIG = DATA / "big"
HELD_OUT_SHARD = 27  # the last of the 28 shards: never trained on, used for every held-out measure
LAMBDAS = (0.0006, 0.0024, 0.0096)  # L1 weights for the sweep: 5 / 2048 (the paper-style value for this width), a quarter and four times that
SWEEP_STEPS = 12_500  # 50 million tokens
STOP = {"flag": False, "why": "", "deadline": None}  # deadline: a time.time() value after which the run saves and stops
ALL_GROUPS = ("sweep", "A", "B", "C")
_clock = time.time  # patched by the tests


def stopped() -> bool:
    """True once a stop was requested (a signal) or the deadline has passed. train_group saves its states when this is true."""
    if not STOP["flag"] and STOP["deadline"] is not None and _clock() > STOP["deadline"]:
        STOP.update(flag=True, why="deadline")
    return STOP["flag"]


def parse_groups(text: str) -> tuple[str, ...]:
    """"sweep,A,C" -> ("sweep", "A", "C"), in the run's own order. A name that is not a group is refused."""
    names = [g.strip() for g in text.split(",") if g.strip()]
    bad = [g for g in names if g not in ALL_GROUPS]
    if bad or not names:
        raise ValueError(f"--groups takes some of {', '.join(ALL_GROUPS)}; got {text!r}")
    return tuple(g for g in ALL_GROUPS if g in names)


def require_sweep(outdir: Path) -> float:
    """The L1 weight chosen by the sweep. A run of group B (or any group) cannot start without it."""
    path = outdir / "sweep.json"
    if not path.exists():
        raise RuntimeError(f"{rel(path)} does not exist: the sweep has to finish (or its sweep.json has to be copied here) before any group trains")
    return json.loads(path.read_text())["chosen"]


def note_machine(big: Path, groups: str, machine: dict, precision: dict) -> None:
    """Record which machine trained these groups, in big/trained_on_<groups>.json (a pod sends its file home with the weights)."""
    big.mkdir(parents=True, exist_ok=True)
    (big / f"trained_on_{groups}.json").write_text(json.dumps({"groups": groups, "machine": machine, "precision": precision}, indent=1) + "\n")


def trained_on(big: Path) -> dict:
    """{groups: machine record} for every note_machine file in big."""
    return {f.stem.removeprefix("trained_on_"): json.loads(f.read_text()) for f in sorted(big.glob("trained_on_*.json"))}


def missing_weights(cfg: "Cfg", lam: float, mults: tuple, big: Path) -> list[str]:
    """Names of the autoencoders (groups A, B and C) whose final weights file does not exist yet."""
    from studies.train29 import weights_path
    specs = [sp for group in group_specs(cfg, lam, False, mults).values() for sp in group]
    return [sp.name for sp in specs if not weights_path(big, sp.name).exists()]


@dataclass
class Cfg:
    name: str
    mults: tuple
    batch: int
    chunk_texts: int
    mark_every: int
    ckpt_every: int
    sweep_steps: int
    pool_texts: int
    conv_texts: int
    splice_texts: int
    cycle: bool = False  # plumbing: one small set of texts, used again and again in new orders

    def budget(self, mult: float) -> int:
        """Steps for a dictionary size: 25,000 x sqrt(mult), so 1 times 100M tokens, 4 times 200M, 16 times 400M (batch 4,000)."""
        if self.name == "full":
            return int(round(25_000 * math.sqrt(mult) / 2500) * 2500)
        return self.mark_every * 6


FULL = Cfg("full", (1, 4, 16), 4000, 500, 2500, 12_500, SWEEP_STEPS, 2048, 64, 256)
PLUMBING = Cfg("plumbing", (0.25, 0.5, 1), 1000, 200, 100, 300, 300, 128, 16, 32, cycle=True)


def set_precision(bf16: bool = False) -> dict:
    """TF32 matmuls (the Deviations entry of 5 Dec: no bf16). Returns what is in force, for run_info.json."""
    import torch
    if bf16:
        raise RuntimeError("bf16 is not allowed: the prediction file records the run in TF32")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    return {"tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32), "matmul_precision": torch.get_float32_matmul_precision(), "bf16": False}


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime())


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def sha8(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


def ae_name(mult: float, seed: int) -> str:
    return f"x{mult:g}_s{seed}"


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1) + "\n")
    log(f"saved {rel(path)} ({path.stat().st_size / 1e3:.0f} kB, sha {sha8(path)})")


def save_npz(path: Path, **arrays) -> None:
    np.savez_compressed(path, **arrays)
    log(f"saved {rel(path)} ({path.stat().st_size / 1e3:.0f} kB, sha {sha8(path)})")


# ---------------------------------------------------------------- plumbing step 1

def run_planted_step(out: Path) -> None:
    from studies.train29 import run_planted
    out.mkdir(parents=True, exist_ok=True)
    r = run_planted()
    write_json(out / "planted.json", r)
    p, n = r["planted"], r["noise"]
    log(f"PLANTED: recovered {p['n_recovered']} of {p['n_planted']} planted directions ({p['share']:.1%}, need 90%); "
        f"noise: recovered {n['n_recovered']} of {n['n_planted']}; chance share {r['chance_share']:.1%}")
    if p["share"] < 0.9 or n["n_recovered"] > 0:
        raise RuntimeError("the planted test failed: do not start a real run")


# ---------------------------------------------------------------- data and model

def shard_paths(which: str) -> list[Path]:
    """Local paths of the dataset shards, downloaded on first use ("all", or "ends" for the first and the held-out shard)."""
    from huggingface_hub import HfApi, hf_hub_download
    from studies.train29 import DATASET_REPO
    files = sorted(f for f in HfApi().list_repo_files(DATASET_REPO, repo_type="dataset") if f.endswith(".parquet"))
    pick = files if which == "all" else [files[0], files[HELD_OUT_SHARD]]
    return [Path(hf_hub_download(DATASET_REPO, f, repo_type="dataset")) for f in pick]


def build(cfg: Cfg, device: str, shards: list[Path]):
    """Training tokens, held-out tokens, and the model runner."""
    from studies.train29 import ArrayTokens, ModelRunner, ShardTokens, read_shard
    held = read_shard(shards[-1])
    assert (held[:, 0] == 1).all(), "every text should start with the start token"
    if cfg.cycle:
        train = ArrayTokens(read_shard(shards[0], cfg.chunk_texts))
    else:
        train = ShardTokens(shards[:-1])
    return train, held, ModelRunner(device)


def model_info() -> dict:
    from huggingface_hub import HfApi, hf_hub_download
    from studies.train29 import DATASET_REPO, HOOK, MODEL_REPO
    cfg = json.load(open(hf_hub_download(MODEL_REPO, "config.json")))
    return {"model_repo": MODEL_REPO, "model_revision": HfApi().model_info(MODEL_REPO).sha, "tl_name": "gelu-1l", "hook": HOOK,
            "dataset_repo": DATASET_REPO, "dataset_revision": HfApi().dataset_info(DATASET_REPO).sha,
            "model_config": {k: cfg[k] for k in ("n_layers", "d_model", "d_mlp", "n_heads", "act_fn", "normalization", "n_ctx",
                                                  "d_vocab", "tokenizer_name", "dataset_name", "attn_only", "n_params")}}


def machine_info(device: str) -> dict:
    import torch
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else None
    return {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__, "device": device,
            "gpu": gpu, "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                                 text=True).stdout.strip(), "date_utc": now()}


# ---------------------------------------------------------------- stages

def make_sources(cfg: Cfg, device: str, train, held, runner):
    """The real stream, and (built on demand) the random-weights and shuffled streams."""
    from studies.train29 import ActSource, ModelRunner
    real = ActSource(runner, train, held[:cfg.conv_texts], cfg.batch, cfg.chunk_texts, device, "real")
    srcs = {"real": real}

    def extra(kind: str):
        if kind == "shuffled":
            return ActSource(runner, train, held[:cfg.conv_texts], cfg.batch, cfg.chunk_texts, device, "shuffled", scale=real.scale)
        return ActSource(ModelRunner(device, random_weights=29_029), train, held[:cfg.conv_texts], cfg.batch, cfg.chunk_texts,
                         device, "random")

    return srcs, extra


def settings_for(cfg: Cfg, device: str, bf16: bool):
    from studies.train29 import Settings
    toy = cfg.name != "full"  # the plumbing run is 600 steps long: a faster start and a larger step make it learn something at all
    return Settings(batch=cfg.batch, mark_every=cfg.mark_every, ckpt_every=cfg.ckpt_every, device=device, autocast=bf16,
                    lr=1e-3 if toy else 1e-4, warmup=50 if toy else 2000)


def stage_sweep(cfg: Cfg, device: str, srcs, bf16: bool, out: Path, outdir: Path) -> float:
    """Three L1 weights at the middle size, one seed, the same stream. The chosen weight is the one whose active features per
    token are closest to 20 (log scale). It is used for every size."""
    from studies.sae29 import L0_TARGET, pick_lambda
    from studies.train29 import Spec, train_group
    mid = cfg.mults[1]
    base = cfg.budget(mid)
    lams = list(LAMBDAS)
    while True:
        specs = [Spec(f"sweep_{lam:g}", int(mid * 2048), 0, lam, cfg.sweep_steps, base) for lam in lams]
        states = train_group(specs, srcs, settings_for(cfg, device, bf16), out / "sweep", log=log, stop=stopped)
        if stopped() or not all(st.done for st in states.values()):
            raise KeyboardInterrupt  # never choose a weight from a part-trained sweep
        l0 = {lam: states[f"sweep_{lam:g}"].curve[-1]["l0"] for lam in lams}
        chosen = pick_lambda(l0, L0_TARGET)
        at_edge = chosen in (min(lams), max(lams))
        if not at_edge or len(lams) > len(LAMBDAS):
            break
        lams.append(chosen / 4 if chosen == min(lams) else chosen * 4)  # Deviations, 5 Dec: one more weight, once
        log(f"sweep: {chosen:g} is at the edge of the grid; adding {lams[-1]:g} (once)")
    write_json(outdir / "sweep.json", {"mult": mid, "steps": cfg.sweep_steps, "target_l0": L0_TARGET, "chosen": chosen,
                                      "at_edge_of_grid": at_edge, "grid": lams,
                                      "runs": {f"{lam:g}": {k: states[f"sweep_{lam:g}"].curve[-1][k] for k in ("l0", "var", "mse", "tokens")}
                                               for lam in lams}})
    log(f"sweep: active features per token {l0}; chosen L1 weight {chosen:g}" + ("  (still at the edge after one extension: used as it is)" if at_edge else ""))
    return chosen


def group_specs(cfg: Cfg, lam: float, extend: bool, mults: tuple) -> dict[str, list]:
    from studies.train29 import Spec
    A, B = [], []
    for m in mults:
        n = int(m * 2048)
        base = cfg.budget(m)
        steps = base * 2 if (extend and n >= 16384) else base
        for s in (0, 1):
            sp = Spec(ae_name(m, s), n, s, lam, steps, base, keep_state=n >= 16384)
            (B if n >= 16384 else A).append(sp)
    mid = mults[1] if len(mults) > 1 else mults[0]
    C = [Spec(f"{ae_name(mid, 0)}_random", int(mid * 2048), 0, lam, cfg.budget(mid), cfg.budget(mid), source="random"),
         Spec(f"{ae_name(mid, 0)}_shuffled", int(mid * 2048), 0, lam, cfg.budget(mid), cfg.budget(mid), source="shuffled")]
    return {"A": A, "B": B, "C": C}


def stage_train(cfg, device, srcs, extra, lam, extend, mults, bf16, big: Path, max_steps=None, only=None, smoke_steps=None) -> dict:
    from studies.train29 import train_group
    groups = group_specs(cfg, lam, extend, mults)
    S = settings_for(cfg, device, bf16)
    srcs = dict(srcs)
    results = {}
    for g in (only or "ABC"):
        specs = groups[g]
        if not specs:
            continue
        if smoke_steps:  # the pod's smoke test: a few steps of the real configuration, saved apart from the real run
            for sp in specs:
                sp.steps = smoke_steps
        for sp in specs:
            if sp.source not in srcs:
                srcs[sp.source] = extra(sp.source)
        log(f"group {g}: {[s.name for s in specs]}, steps {[s.steps for s in specs]}")
        results[g] = train_group(specs, srcs, S, big, log=log, max_steps=max_steps, stop=stopped)
        if stopped():
            break
    return results


def stage_analyse(cfg: Cfg, device: str, runner, held: np.ndarray, mults: tuple, big: Path, outdir: Path, lam: float,
                  extend_seen: bool) -> dict:
    """Every table the notebook reads, from the saved weights."""
    import torch
    from studies import sae29 as a
    from studies.train29 import (ModelRunner, evaluate, load_ae, pool_stats, top_matches, cosine_table)
    outdir.mkdir(parents=True, exist_ok=True)
    pool, splice, conv = held[:cfg.pool_texts], held[:cfg.splice_texts], held[:cfg.conv_texts]
    tok = runner.model.tokenizer
    names = {(m, s): ae_name(m, s) for m in mults for s in (0, 1)}
    mid = mults[1]
    random_runner = None
    quality, density, tops, decoders = {}, {}, {}, {}

    def eval_x(r, scale):
        return torch.cat([r.acts(conv[i:i + 25]).reshape(-1, 2048) for i in range(0, len(conv), 25)]) / scale

    def spliced(ae, scale):
        out = {"clean": [], "zero": [], "ae": []}
        for i in range(0, len(splice), 8):
            t = splice[i:i + 8]
            out["clean"].append(runner.losses(t)), out["zero"].append(runner.losses(t, "zero"))
            out["ae"].append(runner.losses(t, "ae", ae, scale))
        m = {k: float(torch.cat(v).mean()) for k, v in out.items()}
        return {"clean": m["clean"], "zero": m["zero"], "spliced": m["ae"], "recovered": a.loss_recovered(m["clean"], m["ae"], m["zero"])}

    controls = {f"{ae_name(mid, 0)}_random": "random", f"{ae_name(mid, 0)}_shuffled": "shuffled"}
    for name in [*names.values(), *controls]:
        ae, blob = load_ae(big / f"ae_{name}.pt", device)
        sp, scale = blob["spec"], blob["scale"]
        kind = controls.get(name, "real")
        if kind == "random":
            random_runner = random_runner or ModelRunner(device, random_weights=29_029)
            r = random_runner
        else:
            r = runner
        xe = eval_x(r, scale)
        if kind == "shuffled":  # the shuffled stream's own held-out set, as in training
            from studies.train29 import shuffle_dims
            g = torch.Generator().manual_seed(29 * 15485863)
            off = torch.randint(0, len(xe), (xe.shape[1],), generator=g)
            xe = shuffle_dims(xe.cpu(), off, torch.arange(len(xe))).to(device)
        ev = evaluate(ae, xe)
        ps = pool_stats(lambda x: ae.encode(x), r if kind != "shuffled" else runner, pool, scale, sp["n_features"], device)
        cls = a.density_classes(ps["n_active"], ps["n_tokens"])
        entry = {"mult": sp["n_features"] / 2048, "n_features": sp["n_features"], "seed": sp["seed"], "lam": sp["lam"], "kind": kind,
                 "steps": sp["steps"], "tokens": sp["steps"] * cfg.batch, "final": ev, "curve": blob["curve"],
                 "convergence": a.convergence({k: [c[k] for c in blob["curve"]] for k in ("tokens", "mse", "l0", "dead")}),
                 "dead_share": cls["dead_share"], "ultralow_share": cls["ultralow_share"], "dense_share": cls["dense_share"],
                 "live_share": cls["live_share"], "pool_tokens": ps["n_tokens"]}
        if kind == "real":
            entry["loss"] = spliced(ae, scale)
        quality[name] = entry
        density[name] = ps["n_active"].astype(np.int32)
        tops[name] = ps
        decoders[name] = ae.W_dec.detach().T.cpu()
        log(f"analysed {name}: variance explained {ev['var']:.3f}, active per token {ev['l0']:.1f}, dead {cls['dead_share']:.3f}, "
            f"live {cls['live_share']:.3f}, converged {entry['convergence']['ok']}")
        del ae
    # the neurons themselves, as the baseline
    ps = pool_stats(lambda x: x, runner, pool, 1.0, 2048, device)
    tops["neurons"], density["neurons"] = ps, ps["n_active"].astype(np.int32)
    save_npz(outdir / "density.npz", n_tokens=np.array(tops[names[(mid, 0)]]["n_tokens"]), **density)
    save_npz(outdir / "top20.npz", **{f"{n}__{k}": (v[k].astype(np.float16) if k == "val" else v[k].astype(np.int32))
                                      for n, v in tops.items() if n in (*[names[(m, 0)] for m in mults], *controls, "neurons")
                                      for k in ("val", "text", "pos", "tok")})
    live = {n: a.density_classes(density[n], tops[n]["n_tokens"])["live"] for n in density}

    def context(text: int, pos: int, before=24, after=4) -> dict:
        lo, hi = max(0, pos - before), min(pool.shape[1], pos + after + 1)
        return {"tokens": [tok.decode([int(t)]) for t in pool[text, lo:hi]], "peak": pos - lo}

    def contexts(ps_, fid):
        return [context(int(ps_["text"][fid, k]), int(ps_["pos"][fid, k])) for k in range(a.TOP_N) if ps_["tok"][fid, k] >= 0]

    # Part B: random features and random neurons, and their top examples
    nm0 = names[(mid, 0)]
    n_pick = 30 if cfg.name == "full" else 8
    if live[nm0].sum() < n_pick:
        raise RuntimeError(f"only {int(live[nm0].sum())} live features in {nm0}; the sample of {n_pick} cannot be drawn")
    feats = a.sample_ids(np.flatnonzero(live[nm0]), n_pick, 29_001)
    neus = a.sample_ids(np.arange(2048), n_pick, 29_002)
    examples = {"features": {int(f): contexts(tops[nm0], int(f)) for f in feats},
                "neurons": {int(n): contexts(tops["neurons"], int(n)) for n in neus}, "dictionary": nm0}
    # Part A picture: one passage shaded by the first sampled feature, from its best example
    f0 = int(feats[0])
    text, pos = int(tops[nm0]["text"][f0, 0]), int(tops[nm0]["pos"][f0, 0])
    ae0, blob0 = load_ae(big / f"ae_{nm0}.pt", device)
    with torch.no_grad():
        fa = ae0.encode(runner.acts(pool[text:text + 1]).reshape(-1, 2048) / blob0["scale"])[:, f0].cpu().numpy()
    lo, hi = max(1, pos - 40), min(pool.shape[1], pos + 10)
    write_json(outdir / "passage.json", {"feature": f0, "dictionary": nm0, "tokens": [tok.decode([int(t)]) for t in pool[text, lo:hi]],
                                       "acts": [round(float(v), 4) for v in fa[lo - 1:hi - 1]], "peak": pos - lo})
    # Part C: splitting. Every size-0 (smallest) feature's best matches in each bigger dictionary
    for seed in (0, 1):
        arrs = {}
        for k in range(1, len(mults)):
            idx, cos = top_matches(decoders[names[(mults[0], seed)]], decoders[names[(mults[k], seed)]], 16)
            arrs[f"idx{k}"], arrs[f"cos{k}"] = idx.astype(np.int32), cos.astype(np.float16)
        save_npz(outdir / f"split_s{seed}.npz", **arrs)
    # Part D: matching across seeds, chance level, and the one-to-one pairing where the table fits in memory
    pairing, rng = {}, np.random.default_rng(29_003)
    for k, m in enumerate(mults):
        A_, B_ = decoders[names[(m, 0)]], decoders[names[(m, 1)]]
        i01, c01 = top_matches(A_, B_, 5)
        i10, c10 = top_matches(B_, A_, 5)
        rand = torch.tensor(rng.standard_normal(A_.shape), dtype=torch.float32)
        _, cc = top_matches(A_, rand, 1)
        save_npz(outdir / f"match_{k}.npz", idx01=i01.astype(np.int32), cos01=c01.astype(np.float16), idx10=i10.astype(np.int32),
                 cos10=c10.astype(np.float16), chance=cc[:, 0].astype(np.float16))
        mb = a.mutual_best_share(i01[:, 0], c01[:, 0], i10[:, 0], live[names[(m, 0)]], live[names[(m, 1)]])
        pairing[str(k)] = {"mult": m, "mutual_pairs": mb["pairs"], "mutual_share": mb["share"]}
        if A_.shape[0] <= 8192:
            hp = a.pairing_share(cosine_table(A_, B_), live[names[(m, 0)]], live[names[(m, 1)]])
            pairing[str(k)].update({"pairing_pairs": hp["pairs"], "pairing_share": hp["share"]})
    write_json(outdir / "pairing.json", pairing)
    # Trees: roots chosen by their number of children, never by what they mean
    sp0 = np.load(outdir / "split_s0.npz")
    big_k = len(mults) - 1
    live_small = np.flatnonzero(live[names[(mults[0], 0)]])
    kids = {k: a.n_children(sp0[f"cos{k}"].astype(np.float32), live[names[(mults[k], 0)]][sp0[f"idx{k}"]]) for k in range(1, len(mults))}
    roots = a.pick_roots(kids[big_k][live_small])
    trees = {}
    for label, j in roots.items():
        root = int(live_small[j])
        node = {"root": root, "contexts": contexts(tops[names[(mults[0], 0)]], root)[:3], "children": {}}
        for k in range(1, len(mults)):
            ch = [(int(i), float(c)) for i, c in zip(sp0[f"idx{k}"][root], sp0[f"cos{k}"][root].astype(np.float32))
                  if c > a.SPLIT_COS and live[names[(mults[k], 0)]][i]][:6]
            node["children"][str(k)] = [{"feature": i, "cosine": c, "contexts": contexts(tops[names[(mults[k], 0)]], i)[:3]} for i, c in ch]
            node["n_children"] = {**node.get("n_children", {}), str(k): int(kids[k][root])}
        trees[label] = node
    write_json(outdir / "trees.json", {"roots": trees, "rule": "most children, median, fewest; ties to the lowest feature number"})
    write_json(outdir / "examples.json", examples)
    write_json(outdir / "quality.json", quality)
    return quality


def convergence_report(quality: dict, mults: tuple) -> dict:
    """Which sizes meet the rule (both seeds)."""
    ok = {}
    for m in mults:
        both = [quality[ae_name(m, s)]["convergence"]["ok"] for s in (0, 1)]
        ok[m] = bool(all(both))
    return ok


# ---------------------------------------------------------------- the three modes

def prepare(cfg: Cfg, device: str, which: str):
    log(f"prepare: {cfg.name}, device {device}")
    if device == "cuda":
        import torch
        free, total = torch.cuda.mem_get_info()
        log(f"GPU memory free {free / 1e9:.1f} GB of {total / 1e9:.1f} GB")
        if free < 7e9:
            raise RuntimeError(f"only {free / 1e9:.1f} GB of GPU memory is free; group B needs about 7 GB")
    free_disk = shutil.disk_usage(ROOT).free / 1e9
    log(f"disk free {free_disk:.0f} GB")
    if cfg.name == "full" and free_disk < 30:
        raise RuntimeError("less than 30 GB of disk is free")
    shards = shard_paths(which)
    return shards


def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--planted", action="store_true")
    mode.add_argument("--plumbing", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full", action="store_true")
    ap.add_argument("--stage", default="all", choices=["all", "sweep", "train", "analyse"])
    ap.add_argument("--extend", action="store_true", help="run the 16 times size on to 800 million tokens")
    ap.add_argument("--mult", default=None, help="dictionary sizes, for example 1,2,8 (the fallback)")
    ap.add_argument("--bf16", action="store_true", help="bf16 matmuls (only if the pilot says the run is too slow in TF32)")
    ap.add_argument("--pilot-steps", type=int, default=120)
    ap.add_argument("--groups", default=",".join(ALL_GROUPS), help="which of sweep, A (1x and 4x), B (16x), C (controls) this run trains; "
                    "the measurements run only when every group's weights exist")
    ap.add_argument("--deadline-s", type=float, default=None, help="save and stop after this many seconds (a pod must stop before its timer)")
    ap.add_argument("--smoke", type=int, default=None, help="group B for this many steps, saved in data/29/big/smoke (the pod's smoke test)")
    args = ap.parse_args()

    groups = parse_groups(args.groups)
    if args.deadline_s:
        STOP["deadline"] = _clock() + args.deadline_s
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: STOP.update(flag=True))
    label = "planted" if args.planted else "plumbing" if args.plumbing else "pilot" if args.pilot else "full"
    try:
        if args.planted:
            run_planted_step(DATA / "plumbing")
            log("DONE 29 planted")
            return
        import torch
        device = "cuda" if (torch.cuda.is_available() and not args.plumbing) else "cpu"
        precision = {"note": "CPU, float32"}
        if args.plumbing:
            torch.set_num_threads(4)
        else:
            precision = set_precision(args.bf16)
        cfg = PLUMBING if args.plumbing else FULL
        mults = tuple(float(x) for x in args.mult.split(",")) if args.mult else cfg.mults
        if len(mults) != 3 and not args.plumbing:
            raise RuntimeError("use three sizes (the middle one is where the L1 weight is chosen)")
        outdir = DATA / ("plumbing" if args.plumbing else "real")
        if args.smoke:
            groups = ("B",)
        big = BIG / ("plumbing" if args.plumbing else "pilot" if args.pilot else "smoke" if args.smoke else "real")
        big.mkdir(parents=True, exist_ok=True)
        (BIG / ".gitignore").write_text("*\n")
        shards = prepare(cfg, device, "ends" if args.plumbing else "all")
        train, held, runner = build(cfg, device, shards)
        srcs, extra = make_sources(cfg, device, train, held, runner)
        info = {"mode": label, "mults": list(mults), "settings": {"batch": cfg.batch, "chunk_texts": cfg.chunk_texts,
                "budgets_steps": {str(m): cfg.budget(m) for m in mults}, "lr": 1e-3 if cfg.name != "full" else 1e-4, "warmup": 50 if cfg.name != "full" else 2000, "bf16": args.bf16, "lambdas": list(LAMBDAS), "precision": precision},
                "machine": machine_info(device), **model_info()}
        outdir.mkdir(parents=True, exist_ok=True)
        if args.pilot:
            run_pilot(cfg, device, srcs, extra, mults, args.bf16, big, args.pilot_steps, info)
            return
        sweep_path = outdir / "sweep.json"
        if "sweep" in groups and args.stage in ("all", "sweep") and not sweep_path.exists():
            lam = stage_sweep(cfg, device, srcs, args.bf16, big, outdir)
        else:
            lam = require_sweep(outdir)  # a pod gets the sweep.json that was chosen locally
        train_groups = "".join(g for g in groups if g in "ABC")
        t_start = time.time()
        if args.stage in ("all", "train") and train_groups:
            stage_train(cfg, device, srcs, extra, lam, args.extend, mults, args.bf16, big, only=train_groups, smoke_steps=args.smoke)
            note_machine(big, train_groups, machine_info(device), precision)  # which machine trained these groups (also if it stopped)
            if stopped():
                raise KeyboardInterrupt
        if args.smoke:
            import torch as _t
            write_json(big / "smoke.json", {"steps": args.smoke, "batch": cfg.batch, "seconds": round(time.time() - t_start, 1),
                       "gpu": machine_info(device)["gpu"], "peak_gpu_gb": round(_t.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
                       "precision": precision, "lambda": lam})
            log("DONE 29 smoke")
            return
        gaps = missing_weights(cfg, lam, mults, big)
        if args.stage in ("all", "analyse") and gaps and args.stage == "analyse":
            raise RuntimeError(f"cannot analyse: no final weights for {', '.join(gaps)}")
        if args.stage in ("all", "analyse") and not gaps:
            q = stage_analyse(cfg, device, runner, held, mults, big, outdir, lam, args.extend)
            conv = convergence_report(q, mults)
            info["convergence"] = {str(k): v for k, v in conv.items()}
            info["chosen_lambda"] = lam
            info["trained_on"] = trained_on(big)
            write_json(outdir / "run_info.json", info)
            log(f"convergence by size: {conv}")
            if not conv[mults[-1]] and not args.extend and cfg.name == "full":
                log("NOTE: the largest size did not meet the convergence rule. Next: rerun with --extend (800 million tokens), "
                    "then --mult 1,2,8 if it still fails.")
        elif gaps:
            log(f"measurements not run: no final weights yet for {', '.join(gaps)}")
        log(f"DONE 29 {label}")
    except KeyboardInterrupt:
        log(f"STOPPED 29 {label}: {'deadline reached' if STOP['why'] == 'deadline' else 'stopped on request'}; everything is saved and resumable, run the same command again")
        sys.exit(2)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        log(f"STOPPED 29 {label}: {type(e).__name__}: {e}")
        sys.exit(1)


def run_pilot(cfg, device, srcs, extra, mults, bf16, big, steps, info) -> None:
    """A few minutes of the real configuration: tokens per second and peak GPU memory for each group, projected hours."""
    import torch
    from studies.train29 import Spec, train_group
    groups = group_specs(cfg, LAMBDAS[1], False, mults)
    S = settings_for(cfg, device, bf16)
    S.mark_every = steps  # one held-out evaluation at the end, to time it
    S.ckpt_every = 10**9
    srcs = dict(srcs)
    out = {}
    for g in "ABC":
        specs = groups[g]
        for sp in specs:
            if sp.source not in srcs:
                srcs[sp.source] = extra(sp.source)
            sp.steps = steps
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.time()
        shutil.rmtree(big / f"pilot_{g}", ignore_errors=True)
        train_group(specs, srcs, S, big / f"pilot_{g}", log=log)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        full_steps = {s.name: cfg.budget(s.n_features / 2048) if s.source == "real" else cfg.budget(mults[1]) for s in specs}
        total_steps = max(full_steps.values())
        sec_per_step = dt / steps
        out[g] = {"autoencoders": [s.name for s in specs], "steps": steps, "seconds": round(dt, 1), "seconds_per_step": round(sec_per_step, 4),
                  "tokens_per_second": round(steps * cfg.batch / dt),
                  "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
                  "projected_hours_if_all_stay_active": round(total_steps * sec_per_step / 3600, 1)}
        log(f"pilot group {g}: {out[g]}")
        shutil.rmtree(big / f"pilot_{g}", ignore_errors=True)
    out["note"] = ("projected hours are an upper bound for groups A and C (their smaller members finish earlier), and exact for B. "
                   "The first steps include start-up and one chunk of text, so the true rate is a little better.")
    (DATA / "pilot").mkdir(exist_ok=True)
    write_json(DATA / "pilot" / "pilot.json", {"info": info, "groups": out})
    log("DONE 29 pilot")


if __name__ == "__main__":
    main()
