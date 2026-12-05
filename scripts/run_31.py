"""Train and read the lenses for notebook 31 (Reading each layer's guess). Resumable. The log ends with DONE or STOPPED.

  uv run --extra model --extra concepts python -m scripts.run_31 --plumbing   # CPU, tiny models built here, a few minutes, no download
  flock /tmp/gpu.lock uv run --extra model --extra concepts python -m scripts.run_31 --pilot > ~/sr-logs/31_pilot.log 2>&1
  flock /tmp/gpu.lock uv run --extra model --extra concepts python -m scripts.run_31 > ~/sr-logs/31_lens.log 2>&1; echo "EXIT $?"

Full run, in this order (a unit whose _done.json exists is skipped, so a stopped run resumes at the first unit not done):
  GPT-2 small: logit lens, tuned lens seeds 0 1 2, shuffled-target control, the library's published lens
  pythia-160m step 143000: logit lens, tuned lens seeds 0 1 2, shuffled-target control
  pythia-160m steps 20000, 1000 and 0 (each downloaded, used, then deleted from the cache): logit lens, tuned lens seed 0
Trained weights go to data/31/lenses/<tag>/<unit>.pt (git-ignored). The small tables the notebook reads go to
data/31/summaries/<tag>/<unit>/, each folder with a _done.json marker. The recipe is in the prediction file and studies.lens31.RECIPE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from common.pythia import delete_checkpoint, load_pythia, write_done
from studies import lens31 as LN
from studies.collect31 import EXAMPLES
from studies.passages_pythia import P31, clean, load_passages

ROOT = Path(__file__).resolve().parents[1]
DATA31 = ROOT / "data" / "31"
PLUMBING = ROOT / "data" / "pythia" / "plumbing" / "31" / "lens"
SHARD = "wikitext-103-raw-v1/train-00000-of-00002.parquet"
N_EVAL, EVAL_LEN = 500, 128
N_VAL = 64                                   # sequences after the training stream, for the pilot's check on training text (never the test passages)
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
UNITS = ["logit", "tuned_seed0", "tuned_seed1", "tuned_seed2", "shuffled_seed0", "library"]


def commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- text

def wikitext_tokens(tok, n_tokens: int) -> tuple[np.ndarray, str]:
    """The first n_tokens tokens of WikiText-103 train shard 0, in order. Lines cleaned and joined as the test passages were."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("Salesforce/wikitext", SHARD, repo_type="dataset")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    out, have, buf = [], 0, []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=500, columns=["text"]):
        for t in batch.column("text").to_pylist():
            if t.strip() and not t.strip().startswith("="):
                buf.append(clean(t))
        if len(buf) >= 200:
            ids = tok(" ".join(buf))["input_ids"]
            out.append(np.array(ids, dtype=np.int64)); have += len(ids); buf = []
        if have >= n_tokens:
            break
    return np.concatenate(out)[:n_tokens], h.hexdigest()[:16]


def stream_sequences(tok, bos: int, n_seqs: int, seq_len: int) -> tuple[np.ndarray, str]:
    """n_seqs rows of seq_len tokens: a start token, then seq_len - 1 consecutive text tokens."""
    toks, sha = wikitext_tokens(tok, n_seqs * (seq_len - 1))
    assert len(toks) == n_seqs * (seq_len - 1), "the shard ended before the training text did"
    return np.concatenate([np.full((n_seqs, 1), bos), toks.reshape(n_seqs, seq_len - 1)], 1), sha


def eval_ids(tok, bos: int, passages: list[str], n: int = N_EVAL, length: int = EVAL_LEN) -> np.ndarray:
    rows = []
    for p in passages[:n]:
        t = tok(p)["input_ids"][: length - 1]
        assert len(t) == length - 1, "passage too short"
        rows.append([bos] + t)
    return np.array(rows)


# ---------------------------------------------------------------- one unit

def save_weights(lens, losses, path: Path, lr: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**lens.state_dict(), "train_loss": torch.as_tensor(losses, dtype=torch.float32), "lr": torch.tensor(lr, dtype=torch.float64)}, path)


def check_trained(losses: np.ndarray, where: str) -> None:
    """A tuned lens has failed to train (prediction file, entry 2) if its loss is not finite, or if its mean loss over the maps
    at the last step is not below its value at the first step."""
    if not np.isfinite(losses).all() or not float(losses[-1].mean()) < float(losses[0].mean()):
        raise RuntimeError(f"{where}: the lens failed to train (first-step mean KL {float(losses[0].mean()):.4f}, last-step {float(losses[-1].mean()):.4f}); "
                           f"re-run that model at the next rate with --lr TAG=VALUE after the dated entry, moving its unit folders aside")


def load_weights(d: int, n_maps: int, path: Path):
    sd = torch.load(path, weights_only=True, map_location="cpu")
    losses = sd.pop("train_loss").numpy()
    lr = float(sd.pop("lr"))
    lens = LN.AffineLens(d, n_maps)
    lens.load_state_dict(sd)
    return lens.eval(), losses, lr


def write_unit(d: Path, ev: dict, examples: list[dict], meta: dict, losses: np.ndarray | None, seconds: float, device: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "per_passage.npz", loss=ev["loss"].astype(np.float32), kl_to_final=ev["kl_to_final"].astype(np.float32),
                        top1_acc=ev["top1_acc"].astype(np.float32))
    np.save(d / "depth.npy", ev["depth"])
    (d / "bias.json").write_text(json.dumps({"kl_mean_final_to_mean_lens": ev["bias"].tolist()}) + "\n")
    (d / "examples.json").write_text(json.dumps(examples) + "\n")
    if losses is not None:
        np.save(d / "train_loss.npy", losses.astype(np.float32))
    (d / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    write_done(d, seconds, device, "float32")


class Job:
    """One model (or one checkpoint) with everything its units need."""

    def __init__(self, tag, model, d, device, bf, pp, train, val, ev, examples, decode, recipe, summaries: Path, lenses: Path):
        self.tag, self.model, self.d, self.device, self.bf, self.pp = tag, model, d, device, bf, pp
        self.train, self.val, self.ev, self.examples, self.decode, self.recipe = train, val, ev, examples, decode, recipe
        self.summaries, self.lenses = summaries / tag, lenses / tag
        self.L = len(pp.blocks)

    def done(self, unit: str) -> bool:
        return (self.summaries / unit / "_done.json").exists()

    def read_unit(self, unit: str, lens, losses, extra_meta: dict, t0: float) -> None:
        ev = LN.evaluate(self.bf, self.pp, self.ev, lens)
        ex = LN.example_grids(self.bf, self.pp, self.examples, self.decode, lens)
        meta = {"tag": self.tag, "unit": unit, "recipe": self.recipe, **extra_meta}
        if losses is not None:
            meta["train_kl_first_step"], meta["train_kl_last_step"] = float(losses[0].mean()), float(losses[-1].mean())
        write_unit(self.summaries / unit, ev, ex, meta, losses, time.time() - t0, str(self.device))
        log(f"  {self.tag} {unit}: mean KL over readings below the last {ev['kl_to_final'][:, :-1].mean():.4f}, "
            f"loss at the last {ev['loss'][:, -1].mean():.3f} ({time.time() - t0:.0f} s)")

    def trained(self, unit: str, seed: int, shuffle: bool):
        w = self.lenses / f"{unit}.pt"
        if w.exists():
            log(f"  {self.tag} {unit}: weights already trained, reading them")
            lens, losses, lr = load_weights(self.d, self.L, w)
            if lr != self.recipe["lr"]:
                raise RuntimeError(f"{w} was trained at rate {lr} but this run uses {self.recipe['lr']} for {self.tag}; move {w} and "
                                   f"{self.summaries / unit} aside to retrain, or run with --lr {self.tag}={lr}")
            return lens.to(self.device), losses
        r = self.recipe
        lens, losses = LN.train_lens(self.bf, self.pp, self.d, self.L, self.train, seed=seed, device=self.device, steps=r["steps"], lr=r["lr"],
                                     micro_seqs=r["micro_seqs"], shuffle_targets=shuffle, log=log)
        check_trained(losses, f"{self.tag} {unit}")                 # raises before anything is saved
        save_weights(lens.cpu(), losses, w, r["lr"])
        return lens.to(self.device), losses

    def identity_control(self) -> dict:
        """A lens with zero weights against the logit lens on the first 20 test passages: largest absolute differences (tolerance 1e-4)."""
        a = LN.evaluate(self.bf, self.pp, self.ev[:20], None)
        b = LN.evaluate(self.bf, self.pp, self.ev[:20], LN.AffineLens(self.d, self.L).to(self.device))
        return {"identity_max_abs_diff_loss": float(np.abs(a["loss"] - b["loss"]).max()), "identity_max_abs_diff_kl": float(np.abs(a["kl_to_final"] - b["kl_to_final"]).max()),
                "identity_passages": 20}

    def run(self, seeds=(0, 1, 2), shuffled=True, library=None) -> None:
        if not self.done("logit"):
            ctl = self.identity_control()
            log(f"  {self.tag} identity control: largest difference in loss {ctl['identity_max_abs_diff_loss']:.1e}, in KL {ctl['identity_max_abs_diff_kl']:.1e} (tolerance 1e-4)")
            self.read_unit("logit", None, None, {"kind": "logit lens (identity map)", **ctl}, time.time())
        todo = [(f"tuned_seed{s}", s, False) for s in seeds] + ([("shuffled_seed0", 0, True)] if shuffled else [])
        for unit, seed, shuffle in todo:
            if self.done(unit):
                old = json.loads((self.summaries / unit / "meta.json").read_text())["recipe"]["lr"]
                if old != self.recipe["lr"]:
                    raise RuntimeError(f"{self.summaries / unit} was made at rate {old} but this run uses {self.recipe['lr']} for {self.tag}; move "
                                       f"{self.summaries / unit} and {self.lenses / (unit + '.pt')} aside to retrain, or run with --lr {self.tag}={old}")
                continue
            t0 = time.time()
            log(f"  {self.tag} {unit}: training")
            lens, losses = self.trained(unit, seed, shuffle)
            self.read_unit(unit, lens, losses, {"kind": "affine lens", "seed": seed, "shuffled_targets": shuffle}, t0)
        if library is not None and not self.done("library") and not (self.summaries / "library" / "_not_tested.json").exists():
            t0 = time.time()
            try:
                lens = library().to(self.device)
            except (ValueError, RuntimeError) as e:             # a failed hash, config or shape check: P4 is "not tested" and the run goes on
                d = self.summaries / "library"
                d.mkdir(parents=True, exist_ok=True)
                (d / "_not_tested.json").write_text(json.dumps({"reason": str(e)}, indent=1) + "\n")
                log(f"  {self.tag} library: NOT TESTED, {e}")
                return
            self.read_unit("library", lens, None, {"kind": "the library's published lens", **library.meta}, t0)


# ---------------------------------------------------------------- real models

def library_loader(d: int, n_maps: int, base: str):
    from huggingface_hub import hf_hub_download

    params = hf_hub_download(LN.LIBRARY_REPO, LN.LIBRARY_GPT2, repo_type="space", revision=LN.LIBRARY_REVISION)
    config = hf_hub_download(LN.LIBRARY_REPO, "lens/gpt2/config.json", repo_type="space", revision=LN.LIBRARY_REVISION)
    sha = hashlib.sha256(Path(params).read_bytes()).hexdigest()[:16]

    def load():
        if sha != LN.LIBRARY_GPT2_SHA256:
            raise ValueError(f"the library's gpt2 lens has hash {sha}, expected {LN.LIBRARY_GPT2_SHA256}")
        return LN.load_library_lens(params, config, d, n_maps, base)
    load.meta = {"library_repo": LN.LIBRARY_REPO, "library_revision": LN.LIBRARY_REVISION, "library_file": LN.LIBRARY_GPT2, "library_sha256_16": sha}
    return load


def in_cache(size: str, step: int) -> bool:
    """Whether this checkpoint's revision is already in the Hugging Face cache (recorded before a download, so only new ones are deleted)."""
    from huggingface_hub import scan_cache_dir
    from common.pythia import repo_id

    return any(f"step{step}" in rev.refs for repo in scan_cache_dir().repos if repo.repo_id == repo_id(size) for rev in repo.revisions)


def release_checkpoint(size: str, step: int, was_cached: bool) -> str:
    """Delete the checkpoint from the cache only if this run fetched it (it was not cached before)."""
    if was_cached:
        return "  left the checkpoint in the cache (it was there before)"
    return f"  freed {delete_checkpoint(size, step) / 1e6:.0f} MB from the cache"


def make_job(tag: str, model, tok, bos: int, device, recipe: dict, summaries: Path, lenses: Path, n_seqs: int, sha_box: dict,
             lr_by_tag: dict | None = None) -> Job:
    recipe = dict(recipe, lr=(lr_by_tag or {}).get(tag, recipe["lr"]))
    pp = LN.parts(model)
    for p in model.parameters():
        p.requires_grad_(False)
    seqs, sha = stream_sequences(tok, bos, n_seqs + N_VAL, recipe["seq_len"])
    sha_box["wikitext_shard_sha256_16"] = sha
    ex = [[bos] + tok(s)["input_ids"] for s in EXAMPLES]
    d = model.get_output_embeddings().weight.shape[1]
    return Job(tag, model, d, device, LN.model_batch_fn(model), pp, seqs[:n_seqs], seqs[n_seqs:], eval_ids(tok, bos, load_passages(P31)), ex,
               lambda i: tok.decode([i]), recipe, summaries, lenses)


def run_full(device: str, summaries: Path = DATA31 / "summaries", lenses: Path = DATA31 / "lenses", lr_by_tag: dict | None = None) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    recipe = dict(LN.RECIPE)
    n_seqs = recipe["steps"] * recipe["tokens_per_step"] // recipe["seq_len"]
    info: dict = {"seconds": {}}
    t_all = time.time()

    def pending(tag: str, seeds: tuple, shuffled: bool, library: bool) -> bool:
        units = ["logit"] + [f"tuned_seed{s}" for s in seeds] + (["shuffled_seed0"] if shuffled else []) + (["library"] if library else [])
        return any(not ((summaries / tag / u / "_done.json").exists() or (u == "library" and (summaries / tag / u / "_not_tested.json").exists())) for u in units)

    if pending("gpt2", (0, 1, 2), True, True):
        log("GPT-2 small")
        tok = AutoTokenizer.from_pretrained("openai-community/gpt2", revision=GPT2_REVISION)
        model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", revision=GPT2_REVISION, dtype=torch.float32).to(device).eval()
        job = make_job("gpt2", model, tok, tok.eos_token_id, device, recipe, summaries, lenses, n_seqs, info, lr_by_tag)
        job.run(library=library_loader(job.d, job.L, "gpt2"))
        del model, job
        torch.cuda.empty_cache()
    for step, seeds, shuffled in ((143000, (0, 1, 2), True), (20000, (0,), False), (1000, (0,), False), (0, (0,), False)):
        tag = f"pythia160m_s{step}"
        if not pending(tag, seeds, shuffled, False):
            continue
        log(f"pythia-160m step {step}")
        was_cached = in_cache("160m", step)
        log(f"  checkpoint step{step} already in the cache: {was_cached}")
        model, tok = load_pythia("160m", step, device)
        try:
            job = make_job(tag, model, tok, 0, device, recipe, summaries, lenses, n_seqs, info, lr_by_tag)
            job.run(seeds=seeds, shuffled=shuffled)
        finally:
            del model
            torch.cuda.empty_cache()
            log(release_checkpoint("160m", step, was_cached))
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    run_info = {"pilot": False, "run_date": time.strftime("%-d %b %Y"), "commit": commit(), "machine": f"{gpu}, torch {torch.__version__}", "recipe": recipe, "tokens_per_lens": n_seqs * recipe["seq_len"],
                "seconds_total": round(time.time() - t_all), **{k: v for k, v in info.items() if k != "seconds"},
                "library_file_sha256_16": LN.LIBRARY_GPT2_SHA256,
                "learning_rates": {t: (lr_by_tag or {}).get(t, recipe["lr"]) for t in ("gpt2", "pythia160m_s143000", "pythia160m_s20000", "pythia160m_s1000", "pythia160m_s0")},
                "units": sorted(str(p.parent.relative_to(summaries)) for p in summaries.rglob("_done.json"))}
    (DATA31 / "run_info.json").write_text(json.dumps(run_info, indent=1) + "\n")


# ---------------------------------------------------------------- pilot: speed, memory and the training loss on GPT-2 small

def run_pilot(device: str, steps: int) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    recipe = dict(LN.RECIPE)
    n_seqs = recipe["steps"] * recipe["tokens_per_step"] // recipe["seq_len"]
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2", revision=GPT2_REVISION)
    model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", revision=GPT2_REVISION, dtype=torch.float32).to(device).eval()
    pp = LN.parts(model)
    for p in model.parameters():
        p.requires_grad_(False)
    t0 = time.time()
    seqs, sha = stream_sequences(tok, tok.eos_token_id, n_seqs + N_VAL, recipe["seq_len"])
    log(f"text ready in {time.time() - t0:.0f} s: {len(seqs)} sequences of {recipe['seq_len']}, shard hash {sha}")
    bf = LN.model_batch_fn(model)
    d = model.get_output_embeddings().weight.shape[1]
    val = seqs[n_seqs:]
    base = LN.evaluate(bf, pp, val, None)["kl_to_final"][:, :-1].mean()
    log(f"held-out training text, logit lens, mean KL over readings below the last: {base:.4f}")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.time()
    # The pilot uses the first `steps` steps of the real schedule's batches but a schedule that ends at `steps`.
    lens, losses = LN.train_lens(bf, pp, d, len(pp.blocks), seqs[:steps * recipe["tokens_per_step"] // recipe["seq_len"]], seed=0, device=device,
                                 steps=steps, lr=recipe["lr"], micro_seqs=recipe["micro_seqs"], log=log)
    if device == "cuda":
        torch.cuda.synchronize()
    secs = time.time() - t0
    toks = steps * recipe["tokens_per_step"]
    after = LN.evaluate(bf, pp, val, lens)["kl_to_final"][:, :-1].mean()
    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else float("nan")
    per_lens = secs / steps * recipe["steps"]
    log(f"training loss by step (mean KL over the maps): {[round(float(x), 3) for x in losses.mean(1)]}")
    log(f"held-out training text after {steps} steps: {after:.4f} (before: {base:.4f}); finite: {bool(np.isfinite(losses).all())}")
    log(f"speed: {toks / secs:,.0f} tokens per second, {secs / steps:.2f} s per step, peak GPU memory {peak:.2f} GB")
    n_lens = 4 + 4 + 3
    log(f"projection: {per_lens / 60:.1f} min per lens of {recipe['steps']} steps; {n_lens} lenses = {n_lens * per_lens / 3600:.2f} h of training, "
        f"plus evaluation and the downloads")
    (DATA31 / "pilot_speed.json").write_text(json.dumps({"tokens_per_second": toks / secs, "peak_gpu_gb": peak, "steps": steps, "seconds": secs,
                                                         "train_kl_by_step": [float(x) for x in losses.mean(1)], "val_kl_before": float(base),
                                                         "val_kl_after": float(after)}, indent=1) + "\n")


# ---------------------------------------------------------------- plumbing: tiny models built here, CPU only

def markov_stream(rng, n_tokens: int, vocab: int = 128, fan: int = 3) -> np.ndarray:
    """A stream where each token is followed by one of `fan` favoured tokens: simple enough for a tiny model to learn."""
    nxt = rng.integers(1, vocab, size=(vocab, fan))
    out = np.empty(n_tokens, dtype=np.int64)
    out[0] = rng.integers(1, vocab)
    for i in range(1, n_tokens):
        out[i] = nxt[out[i - 1], rng.integers(0, fan)]
    return out


def tiny_models(seed: int, vocab: int = 128):
    from transformers import GPT2Config, GPT2LMHeadModel, GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(seed)
    gpt2 = GPT2LMHeadModel(GPT2Config(vocab_size=vocab, n_positions=256, n_embd=48, n_layer=4, n_head=4, bos_token_id=0, eos_token_id=0))
    cfg = GPTNeoXConfig(hidden_size=48, num_hidden_layers=4, num_attention_heads=4, intermediate_size=96, vocab_size=vocab,
                        max_position_embeddings=256, rotary_pct=0.25, use_parallel_residual=True)
    cfg._attn_implementation = "eager"
    neox = GPTNeoXForCausalLM(cfg)
    return gpt2.eval(), neox.eval()


def fit_tiny(model, stream: np.ndarray, steps: int, snapshots: tuple = (), seq: int = 64, batch: int = 16) -> dict:
    """Train a tiny model with Adam for `steps` steps; return the state dict at each step in `snapshots` (0 = before training)."""
    rng = np.random.default_rng(0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    snap = {}
    if 0 in snapshots:
        snap[0] = {k: v.clone() for k, v in model.state_dict().items()}
    model.train()
    for s in range(1, steps + 1):
        starts = rng.integers(0, len(stream) - seq - 1, size=batch)
        ids = torch.as_tensor(np.stack([stream[a:a + seq] for a in starts]))
        loss = model(ids, labels=ids).loss
        opt.zero_grad(); loss.backward(); opt.step()
        if s in snapshots:
            snap[s] = {k: v.clone() for k, v in model.state_dict().items()}
    model.eval()
    return snap


def run_plumbing(out: Path = PLUMBING, steps: int = 40, fit_steps: int = 150, bad_library: bool = False) -> None:
    """Everything the full run does, on tiny models and made-up text: the same units, the same files, every notebook chart.

    Tiny GPT-2 style and GPT-NeoX style models, trained a little on a Markov stream, so that early readings are worse than late ones.
    The tiny GPT-2 also gets a stand-in for the library's lens (its own trained lens saved in the library's file format and loaded
    back), which tests the loader. The tiny GPT-NeoX is also read at two earlier points of its own training. Nothing here is a finding.
    """
    import tempfile

    recipe = dict(LN.RECIPE, steps=steps, tokens_per_step=8 * 64, seq_len=64, micro_seqs=4, lr=0.05)   # tiny models are unstable at the recipe's 1.0; their rate is recorded in every unit
    n_seqs = recipe["steps"] * recipe["tokens_per_step"] // recipe["seq_len"]
    rng = np.random.default_rng(31)
    stream = markov_stream(rng, 60000)
    gpt2, neox = tiny_models(0)
    fit_tiny(gpt2, stream, fit_steps)
    snaps = fit_tiny(neox, stream, fit_steps, snapshots=(0, 30, fit_steps))
    train = np.concatenate([np.zeros((n_seqs, 1), dtype=np.int64), stream[None, :n_seqs * 63].reshape(n_seqs, 63)], 1)
    rest = stream[n_seqs * 63:]
    ev = np.concatenate([np.zeros((40, 1), dtype=np.int64), rest[:40 * 63].reshape(40, 63)], 1)
    examples = [[0] + rest[i * 10:(i + 1) * 10].tolist() for i in range(6)]
    decode = lambda i: f"w{i}"
    device = torch.device("cpu")
    out = Path(out)
    lenses = Path(tempfile.mkdtemp(prefix="lenses31_"))

    def job(tag, model):
        pp = LN.parts(model)
        return Job(tag, model, 48, device, LN.model_batch_fn(model), pp, train, train[:8], ev, examples, decode, recipe, out, lenses)

    # tiny GPT-2 with the stand-in library lens
    j = job("tiny_gpt2", gpt2)
    standin = lenses / "standin"
    standin.mkdir(parents=True)

    def library():
        lens, _, _ = load_weights(48, 4, lenses / "tiny_gpt2" / "tuned_seed0.pt")
        LN.save_library_format(lens, standin / "params.pt")
        (standin / "config.json").write_text(json.dumps({"base_model_name_or_path": "tiny_gpt2", "d_model": 48, "num_hidden_layers": 5 if bad_library else 4,
                                                          "bias": True, "lens_type": "linear_tuned_lens"}))
        return LN.load_library_lens(standin / "params.pt", standin / "config.json", 48, 4, "tiny_gpt2")
    library.meta = {"stand_in": "the plumbing run's own tuned lens, saved in the library's file format and loaded back"}
    j.run(library=library)
    # tiny GPT-NeoX at its end, and at two earlier points of its training (stand-ins for the checkpoints)
    final = snaps[fit_steps]
    for name, state, seeds, shuffled in (("tiny_neox", final, (0, 1, 2), True), ("tiny_neox_s30", snaps[30], (0,), False), ("tiny_neox_s0", snaps[0], (0,), False)):
        neox.load_state_dict(state)
        job(name, neox).run(seeds=seeds, shuffled=shuffled)
    info = {"pilot": True, "commit": commit(), "machine": f"CPU, torch {torch.__version__}", "recipe": recipe, "units": sorted(str(p.parent.relative_to(out)) for p in out.rglob("_done.json"))}
    (out / "run_info.json").write_text(json.dumps(info, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plumbing", action="store_true", help="tiny models on the CPU, no download")
    ap.add_argument("--pilot", action="store_true", help="GPT-2 small on the GPU: speed, memory and training loss over a few steps")
    ap.add_argument("--steps", type=int, default=8, help="pilot: number of steps")
    ap.add_argument("--device", default=None)
    ap.add_argument("--lr", action="append", default=[], metavar="TAG=VALUE", help="learning rate for one model or checkpoint tag (default 1.0); repeatable")
    a = ap.parse_args()
    try:
        if a.plumbing:
            torch.set_num_threads(4)
            run_plumbing()
            log("DONE 31 plumbing")
            return
        device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if device != "cuda":
            raise RuntimeError("no GPU: the pilot and the full run need one (use --plumbing for the CPU test)")
        if a.pilot:
            run_pilot(device, a.steps)
            log("DONE 31 pilot")
        else:
            run_full(device, lr_by_tag={k: float(v) for k, v in (x.split("=", 1) for x in a.lr)})
            log("DONE 31 lens run")
    except BaseException as e:                              # a stopped run is resumable; say so in the last line
        traceback.print_exc()
        log(f"STOPPED: {type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
