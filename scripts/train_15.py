"""Collect step for notebook 15 (Grokking): train the runs and save the tables. Local, no paid calls.

  uv run python -m scripts.train_15 --plumbing           # modulus 17, 300 epochs, saved to data/15/plumbing/ (seconds)
  uv run python -m scripts.train_15 --run s0             # one real run: s0 s1 s2 nowd frac60 shuffled
  uv run python -m scripts.train_15 --run s0 --epochs 40000    # the one allowed extension, if a run has not grokked

Saved per run (tier 1, in the repo, small):  data/15/<run>_curves.csv.gz   loss and accuracy every 10 epochs
                                             data/15/<run>_progress.csv.gz  one row per checkpoint: losses, restricted and
                                                                            excluded loss, weight size, Fourier weights
                                             data/15/<run>_embeddings.npz   two embedding matrices, attention, example logits
                                             data/15/<run>_meta.json        config, key frequencies, timing
Saved per run (tier 2, NOT in git, would go to R2):  runs/15/checkpoints/<run>.pt
    a dict {"epochs": [n], "state": {name: tensor [n, ...]}, "config": {...}}: every 100th epoch from 0, float32.
    Notebook 14 loads these. Load one checkpoint with studies.grokking_15.load_state(model, d["state"], i).
The table is CSV (gzip), not parquet: pyarrow is not a dependency of this repository yet.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from studies.grokking_15 import (GrokTransformer, RunConfig, attention_summary, config_dict, load_state,
                                 make_data, progress_table, train_run)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/15"
CKPT = ROOT / "runs/15/checkpoints"
RUNS = {
    "s0": RunConfig("s0", data_seed=598, init_seed=999),          # the public notebook's seeds
    "s1": RunConfig("s1", data_seed=1598, init_seed=1999),
    "s2": RunConfig("s2", data_seed=2598, init_seed=2999),
    "nowd": RunConfig("nowd", weight_decay=0.0),                  # same data and start as s0, no weight decay
    "frac60": RunConfig("frac60", frac_train=0.6),                # same seeds as s0, 60% of pairs for training
    "shuffled": RunConfig("shuffled", shuffle_labels=True),       # same as s0 but the training answers are shuffled
}
PLUMBING = RunConfig("plumbing", p=17, epochs=300, checkpoint_every=10, curve_every=1)
EXAMPLES = [(30, 45), (100, 90), (7, 7), (56, 57)]               # inputs whose logits are saved for the clock-hands figure


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def ideal_logits(p: int, freqs: list[int], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The clock-hands rule: for each answer c, add cos(w_k (a + b - c)) over the key frequencies. Shape (len(a), p)."""
    c = np.arange(p)[None, :]
    s = (a + b)[:, None]
    return sum(np.cos(2 * np.pi * k * (s - c) / p) for k in freqs)


def save_run(cfg: RunConfig, out: Path, ckpt_dir: Path | None, log=print, device: str | None = None) -> dict:
    """Train, then write every file described in the module docstring. Returns the meta dict."""
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    curve, stacked, epochs, _ = train_run(cfg, log=log, device=device)
    seconds = time.time() - t0
    rows, keys, fallback = progress_table(cfg, stacked, epochs)
    prog = pd.DataFrame(rows)
    pd.DataFrame(curve).to_csv(out / f"{cfg.name}_curves.csv.gz", index=False)
    prog.to_csv(out / f"{cfg.name}_progress.csv.gz", index=False)

    # Two embedding matrices: just after the model has memorised the training set, and at the end.
    memorised = np.flatnonzero(prog.train_acc.to_numpy() >= 0.99)
    i_before = int(memorised[0]) if len(memorised) else len(epochs) // 4
    i_after = len(epochs) - 1
    data = make_data(cfg)
    model = GrokTransformer(cfg.p, cfg.d_model, cfg.n_heads, cfg.d_head, cfg.d_mlp)
    snap = {}
    ex = np.array([(a % cfg.p, b % cfg.p) for a, b in EXAMPLES])
    ex_tokens = torch.tensor([[a, b, cfg.p] for a, b in ex])
    for tag, i in (("before", i_before), ("after", i_after)):
        load_state(model, stacked, i)
        snap[f"W_E_{tag}"] = model.W_E[:cfg.p].detach().numpy().copy()
        snap[f"attn_{tag}"] = attention_summary(model, data)
        with torch.no_grad():
            snap[f"example_logits_{tag}"] = model(ex_tokens).numpy()
        snap[f"epoch_{tag}"] = np.array(epochs[i])
    np.savez_compressed(out / f"{cfg.name}_embeddings.npz", examples=ex, key_freqs=np.array(keys), **snap)

    # How well does the clock-hands rule (cosines at the key frequencies) match the model's logits at the end?
    load_state(model, stacked, i_after)
    x = data[0]
    with torch.no_grad():
        logits = model(x).numpy()
    ideal = ideal_logits(cfg.p, keys, x[:, 0].numpy(), x[:, 1].numpy())
    corr = float(np.corrcoef((logits - logits.mean(1, keepdims=True)).ravel(), (ideal - ideal.mean(1, keepdims=True)).ravel())[0, 1])

    meta = {"config": config_dict(cfg), "key_freqs": keys, "key_freqs_are_fallback_top5": fallback,
            "seconds": round(seconds, 1), "epochs_trained": cfg.epochs, "before_epoch": int(epochs[i_before]),
            "after_epoch": int(epochs[i_after]), "ideal_logit_correlation": round(corr, 4),
            "torch": torch.__version__, "device": device, "threads": torch.get_num_threads(),
            "final": {k: float(prog.iloc[-1][k]) for k in ("train_loss", "test_loss", "train_acc", "test_acc")}}
    (out / f"{cfg.name}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"epochs": torch.tensor(epochs), "state": stacked, "config": config_dict(cfg)}, ckpt_dir / f"{cfg.name}.pt")
    for f in sorted(out.glob(f"{cfg.name}_*")):
        log(f"saved {f.relative_to(ROOT)} ({f.stat().st_size / 1e3:.0f} KB, sha256 {sha(f)})")
    return meta


def write_run_info() -> None:
    """Write data/15/run_info.json (the notebook's status box) from the saved meta files."""
    metas = {n: json.loads((DATA / f"{n}_meta.json").read_text()) for n in RUNS}
    n_weights = sum(q.numel() for q in GrokTransformer(113).parameters())
    epochs = sorted({m["epochs_trained"] for m in metas.values()})
    info = {
        "status_text": "Complete. Version 2, 4 Dec 2026. All six runs trained and saved; plumbing test passed. Numbers below are from the saved tables.",
        "model": f"1-layer transformer, {n_weights:,} weights (width 128, 4 attention heads, 512 MLP units), trained from scratch in PyTorch",
        "runs": "3 seeds (30% of pairs, weight decay 1), no weight decay, 60% of pairs, shuffled answers; "
                + ("25,000 epochs each" if epochs == [25000] else "epochs per run: " + ", ".join(f"{n} {m['epochs_trained']:,}" for n, m in metas.items()))
                + "; checkpoint every 100 epochs",
        "compute": f"Local, Apple GPU (mps), PyTorch {metas['s0']['torch']}; {sum(m['seconds'] for m in metas.values()) / 60:.0f} minutes for all six runs",
        "run_date": "4 Dec 2026",
        "spend_text": "0 USD (no paid service used)",
        "commit": "private history (see prereg/README.md)",
    }
    (DATA / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=sorted(RUNS))
    ap.add_argument("--plumbing", action="store_true")
    ap.add_argument("--info", action="store_true", help="write data/15/run_info.json from the saved meta files")
    ap.add_argument("--epochs", type=int, help="override the epoch count (the one allowed extension)")
    args = ap.parse_args()
    torch.set_num_threads(4)  # other jobs share this machine (matters for the CPU parts)
    if args.info:
        write_run_info()
        return
    if args.plumbing:
        save_run(PLUMBING, DATA / "plumbing", None, device="cpu")  # the plumbing test stays on the CPU
        return
    cfg = RUNS[args.run]
    if args.epochs:
        cfg = RunConfig(**{**config_dict(cfg), "betas": cfg.betas, "epochs": args.epochs})
    meta = save_run(cfg, DATA, CKPT)
    print(json.dumps({k: meta[k] for k in ("key_freqs", "final", "seconds", "ideal_logit_correlation")}))


if __name__ == "__main__":
    main()
