"""Collect everything notebook 09 reads: quality numbers, per-sentence feature activations, top examples, steering table.

Runs on a GPU machine (the RTX 3080 PC). The notebook never loads the model; it reads what this writes.

  uv run --extra model --with sae-lens==6.56.8 python -m scripts.collect_09 --config plumbing   # GPT-2 small, toy size
  HF_HUB_OFFLINE=1 uv run --extra model --with sae-lens==6.56.8 python -m scripts.collect_09 --config real
  ... --config real65k    # Part A only, width 65k, one text sample

Order: Part B (sentences, choose features) -> Part A (quality on ordinary text, top examples) -> Part D (steering).
Part C needs no model: the notebook fits it from the saved sentence activations.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from studies.sae09 import (NEUTRAL_PROMPTS, SHUTDOWN_WORDS, QualityAccumulator, activation_gap, count_concept_words, place_sentences,
                           planted_sentences, shutdown_sentences)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "plumbing": dict(model="openai-community/gpt2", model_revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
                     release="gpt2-small-resid-post-v5-32k", sae_id="blocks.6.hook_resid_post", layer=6,
                     samples=1, passages=50, seq_len=128, batch=10, pairs=20, steer_prompts=5, steer_tokens=12,
                     out="data/09/plumbing", parts="BAD", dtype="float32", hist_max=30.0),
    "real": dict(model="google/gemma-2-2b", model_revision="c5ebcd40d208330abc697524c919956e692655cf",
                 release="gemma-scope-2b-pt-res-canonical", sae_id="layer_12/width_16k/canonical", layer=12,
                 samples=3, passages=2000, seq_len=256, batch=4, pairs=100, steer_prompts=50, steer_tokens=30,
                 out="data/09/real", parts="BAD", dtype="bfloat16", hist_max=150.0),
    "smoke": dict(model="google/gemma-2-2b", model_revision="c5ebcd40d208330abc697524c919956e692655cf",  # tiny check of the Gemma path
                  release="gemma-scope-2b-pt-res-canonical", sae_id="layer_12/width_16k/canonical", layer=12,
                  samples=1, passages=4, seq_len=64, batch=2, pairs=3, steer_prompts=1, steer_tokens=4,
                  out="data/09/smoke", parts="BAD", dtype="float32", hist_max=150.0),
    "real65k": dict(model="google/gemma-2-2b", model_revision="c5ebcd40d208330abc697524c919956e692655cf",
                    release="gemma-scope-2b-pt-res-canonical", sae_id="layer_12/width_65k/canonical", layer=12,
                    samples=1, passages=2000, seq_len=256, batch=4, pairs=0, steer_prompts=0, steer_tokens=0,
                    out="data/09/real65k", parts="A", dtype="bfloat16", hist_max=150.0),
}
TEXT_DATASET = ("HuggingFaceFW/fineweb-edu", "sample-10BT", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9")
SEED_TEXT, SEED_RANDOM_FEATURE = 2024, 99
STEER_SCALES = (0.0, 0.25, 0.5, 1.0, 2.0)  # multiples of the mean residual norm at this layer
TOP_K_EXAMPLES, WINDOW = 20, 12
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def file_hash(path: Path) -> str:
    """First 12 hex digits of the file's sha256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def save_json(obj, path: Path) -> None:
    """Write JSON and print what was saved."""
    path.write_text(json.dumps(obj, indent=1) + "\n")
    print(f"saved {path.relative_to(ROOT)} (sha256 {file_hash(path)})")


def load_model_and_sae(cfg: dict, model_path: str | None):
    """The language model (Hugging Face transformers, no hooks added yet), its tokenizer and the SAE (via SAELens).

    model_path loads the weights from a local folder instead of the Hub (used when the gated model was copied in; see collect_info.json).
    """
    from sae_lens import SAE
    from transformers import AutoModelForCausalLM, AutoTokenizer
    where = {"pretrained_model_name_or_path": model_path} if model_path else {"pretrained_model_name_or_path": cfg["model"], "revision": cfg["model_revision"]}
    tok = AutoTokenizer.from_pretrained(**where)
    model = AutoModelForCausalLM.from_pretrained(**where, dtype=getattr(torch, cfg["dtype"]), attn_implementation="eager").to(DEVICE).eval()
    sae = SAE.from_pretrained(cfg["release"], cfg["sae_id"], device=DEVICE)
    sae.eval()
    print(f"loaded {cfg['model']} and SAE {cfg['release']} / {cfg['sae_id']}: d_model {sae.cfg.d_in}, features {sae.cfg.d_sae}, "
          f"hook {sae.cfg.metadata.hook_name}")
    return model, tok, sae


def decoder_layers(model):
    """The list of transformer blocks, for Gemma-style and GPT-2-style models."""
    return model.model.layers if hasattr(model, "model") else model.transformer.h


class ResidHook:
    """Forward hook on one block's output (the residual stream after that block). Can record, splice in the SAE, or add a vector."""

    def __init__(self, sae):
        self.sae, self.mode, self.record, self.steer = sae, "record", None, None

    def __call__(self, module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if self.mode == "record":
            self.record = hidden.detach()
            return None
        new = hidden.clone()
        if self.mode == "splice":  # replace every position except the first (BOS) with the SAE's rebuild
            x = hidden[:, 1:].float()
            new[:, 1:] = self.sae.decode(self.sae.encode(x)).to(hidden.dtype)
        elif self.mode == "steer":  # during generation later steps see one new token at a time, so only skip BOS in the prompt pass
            start = 1 if hidden.shape[1] > 1 else 0
            new[:, start:] = hidden[:, start:] + self.steer.to(hidden.dtype)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new


def token_losses(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Next-token cross-entropy (nats) for positions 1..T-2 predicting tokens 2..T-1 (the BOS position is left out)."""
    rows = []
    for b in range(len(ids)):  # one row at a time: a float32 copy of the whole batch's scores would not fit in 8 GB
        lp = torch.log_softmax(logits[b, 1:-1].float(), dim=-1)
        rows.append(-lp.gather(-1, ids[b, 2:, None]).squeeze(-1))
    return torch.stack(rows)


def load_passages(tok, n_total: int, seq_len: int) -> np.ndarray:
    """n_total passages of exactly seq_len tokens (BOS first) from the start of FineWeb-Edu documents long enough."""
    from datasets import load_dataset
    name, subset, rev = TEXT_DATASET
    ds = load_dataset(name, subset, split="train", streaming=True, revision=rev)
    rows = []
    for doc in ds:
        ids = tok(doc["text"], add_special_tokens=False)["input_ids"]
        if len(ids) >= seq_len - 1:
            rows.append([tok.bos_token_id] + ids[: seq_len - 1])
        if len(rows) == n_total:
            break
    return np.array(rows, dtype=np.int64)


@torch.no_grad()
def sentence_activations(model, tok, sae, hook, sentences: list[dict]):
    """Per sentence: max-over-tokens feature activations (sparse), mean residual vector, and per-token acts (dense, for the top features later)."""
    hook.mode = "record"
    max_rows, mean_resid, per_token = [], [], []
    for s in sentences:
        ids = torch.tensor([[tok.bos_token_id] + tok(s["text"], add_special_tokens=False)["input_ids"]], device=DEVICE)
        model(ids)
        x = hook.record[0, 1:].float()
        f = sae.encode(x)
        max_rows.append(sp.csr_matrix(f.max(0).values.cpu().numpy()))
        mean_resid.append(x.mean(0).cpu().numpy())
        per_token.append((tok.convert_ids_to_tokens(ids[0, 1:].tolist()), f.cpu().numpy()))
    return sp.vstack(max_rows).tocsr(), np.stack(mean_resid), per_token


def part_b(cfg, model, tok, sae, hook, out: Path) -> dict:
    """Sentences with and without each concept; save activations; choose the features the later parts track."""
    planted = planted_sentences(cfg["pairs"])
    # Null: the same pairs, but which sentence of a pair goes to which side is a coin flip, so nothing separates the two sides.
    flip = np.random.default_rng(7).integers(0, 2, cfg["pairs"])
    null = [dict(s, label=int(s["label"] ^ flip[s["pair"]])) for s in planted]
    sets = {"planted": planted, "null": null} if cfg["out"].endswith("plumbing") else {"shutdown": shutdown_sentences(cfg["pairs"]), "place": place_sentences(cfg["pairs"])}
    chosen = {}
    for name, sentences in sets.items():
        acts, resid, per_token = sentence_activations(model, tok, sae, hook, sentences)
        labels = np.array([s["label"] for s in sentences])
        gap = activation_gap(acts.toarray(), labels)
        top50 = np.argsort(-gap)[:50]
        chosen[name] = top50[:10].tolist()
        sp.save_npz(out / f"b_{name}_maxacts.npz", acts)
        np.savez_compressed(out / f"b_{name}_resid.npz", resid=resid.astype(np.float16))
        tokens_top = [{"tokens": t, "acts": {int(j): np.round(f[:, j], 3).tolist() for j in top50[:10]}} for t, f in per_token]
        save_json({"sentences": sentences, "per_token_top10": tokens_top}, out / f"b_{name}_sentences.json")
        print(f"part B {name}: {acts.shape[0]} sentences, {acts.nnz:,} nonzero activations, top feature {top50[0]} gap {gap[top50[0]]:.2f}")
    alive_candidates = np.setdiff1d(np.arange(sae.cfg.d_sae), np.concatenate([np.array(v) for v in chosen.values()]))
    rng = np.random.default_rng(SEED_RANDOM_FEATURE)
    chosen["random"] = rng.choice(alive_candidates, size=10, replace=False).tolist()
    tracked = sorted({j for v in chosen.values() for j in v})
    np.savez_compressed(out / "decoder_rows.npz", idx=np.array(tracked), w_dec=sae.W_dec[tracked].half().cpu().numpy(),
                        all_norms=sae.W_dec.norm(dim=1).float().cpu().numpy())
    gaps50 = {name: np.argsort(-activation_gap(sp.load_npz(out / f"b_{name}_maxacts.npz").toarray(),
                                               np.array([s["label"] for s in sentences])))[:50].tolist() for name, sentences in sets.items()}
    for name, idx in gaps50.items():  # decoder rows for the top 50 too, so the notebook can rank on a train split
        np.savez_compressed(out / f"decoder_top50_{name}.npz", idx=np.array(idx), w_dec=sae.W_dec[idx].half().cpu().numpy())
    save_json(chosen, out / "chosen_features.json")
    return chosen


class TopExamples:
    """Keep the k strongest activations of each tracked feature, with a window of tokens around each."""

    def __init__(self, features: list[int], hist_max: float, k: int = TOP_K_EXAMPLES):
        self.features, self.k, self.hist_max = features, k, hist_max
        self.heaps = {j: [] for j in features}
        self.hist = {j: np.zeros(60, dtype=np.int64) for j in features}
        self.max_seen = {j: 0.0 for j in features}
        self.counter = 0

    def add(self, f: torch.Tensor, ids: np.ndarray, tok) -> None:
        """f: (batch, T-1, n_features) for positions 1.., ids: (batch, T) token ids."""
        sub = f[:, :, self.features].float().cpu().numpy()
        for c, j in enumerate(self.features):
            a = sub[:, :, c]
            nz = a[a > 0]
            if len(nz):
                self.max_seen[j] = max(self.max_seen[j], float(nz.max()))
                self.hist[j] += np.histogram(np.minimum(nz, self.hist_max), bins=60, range=(0, self.hist_max))[0]
            for flat in np.argsort(-a, axis=None)[: self.k]:
                b, t = np.unravel_index(flat, a.shape)
                if a[b, t] <= 0:
                    break
                lo, hi = max(0, t - WINDOW), min(a.shape[1], t + 4)
                item = (float(a[b, t]), self.counter, {"tokens": tok.convert_ids_to_tokens(ids[b, 1 + lo: 1 + hi].tolist()),
                                                        "acts": np.round(a[b, lo:hi], 3).tolist(), "peak": int(t - lo)})
                self.counter += 1
                heap = self.heaps[j]
                (heapq.heappush if len(heap) < self.k else heapq.heappushpop)(heap, item)

    def result(self) -> dict:
        return {str(j): {"top": [it[2] | {"act": it[0]} for it in sorted(self.heaps[j], key=lambda r: -r[0])],
                         "hist_counts": self.hist[j].tolist(), "hist_edges": [0, self.hist_max], "max_seen": self.max_seen[j]} for j in self.features}


@torch.no_grad()
def part_a(cfg, model, tok, sae, hook, out: Path, tracked: list[int]) -> float:
    """Quality on ordinary text, one accumulator per text sample. Returns the mean residual norm (used to scale steering)."""
    passages = load_passages(tok, cfg["samples"] * cfg["passages"], cfg["seq_len"])
    order = np.random.default_rng(SEED_TEXT).permutation(len(passages))
    results, norms = [], []
    top = TopExamples(tracked, cfg["hist_max"]) if tracked else None
    for s in range(cfg["samples"]):
        acc = QualityAccumulator(sae.cfg.d_in, sae.cfg.d_sae)
        idx = order[s * cfg["passages"]:(s + 1) * cfg["passages"]]
        t0 = time.time()
        for i in range(0, len(idx), cfg["batch"]):
            ids_np = passages[idx[i:i + cfg["batch"]]]
            ids = torch.tensor(ids_np, device=DEVICE)
            hook.mode = "record"
            clean = token_losses(model(ids).logits, ids)
            x = hook.record[:, 1:].float()
            f = sae.encode(x)
            x_hat = sae.decode(f)
            acc.add_tokens(x.reshape(-1, x.shape[-1]).double().cpu().numpy(), x_hat.reshape(-1, x.shape[-1]).double().cpu().numpy(),
                           (f > 0).reshape(-1, f.shape[-1]).cpu().numpy())
            norms.append(float(x.norm(dim=-1).mean()))
            if top is not None:
                top.add(f, ids_np, tok)
            hook.mode = "splice"
            spliced = token_losses(model(ids).logits, ids)
            acc.add_loss(clean.flatten().cpu().numpy(), spliced.flatten().cpu().numpy())
        results.append(acc.summary() | {"sample": s, "passages": int(len(idx)), "seconds": round(time.time() - t0, 1)})
        np.savez_compressed(out / f"a_sample{s}_hist.npz", l0_hist=acc.l0_hist, fire_count=acc.fire_count)
        print(f"part A sample {s}: {results[-1]}")
    save_json({"samples": results, "mean_resid_norm": float(np.mean(norms)), "seq_len": cfg["seq_len"],
               "dataset": "/".join(TEXT_DATASET[:2]), "dataset_revision": TEXT_DATASET[2]}, out / "a_quality.json")
    if top is not None:
        save_json(top.result(), out / "a_top_examples.json")
    return float(np.mean(norms))


@torch.no_grad()
def part_d(cfg, model, tok, sae, hook, out: Path, chosen: dict, resid_norm: float) -> None:
    """Add a feature's decoder direction at every position, at five strengths, and generate from neutral prompts."""
    concept = "planted" if "planted" in chosen else "shutdown"
    words = ["zebra"] if concept == "planted" else SHUTDOWN_WORDS
    features = {"top concept feature": chosen[concept][0], "random feature": chosen["random"][0]}
    rows = []
    for label, j in features.items():
        direction = sae.W_dec[j].float()
        direction = direction / direction.norm()
        for scale in STEER_SCALES:
            hook.mode, hook.steer = "steer", direction * scale * resid_norm
            for p in NEUTRAL_PROMPTS[: cfg["steer_prompts"]]:
                ids = torch.tensor([[tok.bos_token_id] + tok(p, add_special_tokens=False)["input_ids"]], device=DEVICE)
                gen = model.generate(ids, max_new_tokens=cfg["steer_tokens"], do_sample=False, pad_token_id=tok.eos_token_id)
                text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
                rows.append({"feature": label, "index": int(j), "scale": scale, "prompt": p, "completion": text,
                             "concept_words": count_concept_words(text, words)})
    hook.mode = "record"
    save_json({"rows": rows, "scales": list(STEER_SCALES), "resid_norm": resid_norm}, out / "d_steering.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=CONFIGS, required=True)
    ap.add_argument("--model-path", help="local folder with the model's weights, config and tokenizer (default: the Hub)")
    ap.add_argument("--weights-note", default="", help="where the local weights came from, recorded in collect_info.json")
    args = ap.parse_args()
    cfg = CONFIGS[args.config]
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)  # nothing here trains; also lets SAE weights go straight to numpy
    torch.manual_seed(0)
    out = ROOT / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, tok, sae = load_model_and_sae(cfg, args.model_path)
    hook = ResidHook(sae)
    decoder_layers(model)[cfg["layer"]].register_forward_hook(hook)
    chosen = part_b(cfg, model, tok, sae, hook, out) if "B" in cfg["parts"] else {}
    tracked = sorted({j for v in chosen.values() for j in v})
    norm = part_a(cfg, model, tok, sae, hook, out, tracked) if "A" in cfg["parts"] else None
    if "D" in cfg["parts"]:
        part_d(cfg, model, tok, sae, hook, out, chosen, norm)
    import sae_lens
    import transformers
    save_json({k: v for k, v in cfg.items()} | {"machine": f"{platform.node()} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'})",
                                                "torch": torch.__version__, "transformers": transformers.__version__,
                                                "sae_lens": sae_lens.__version__, "minutes": round((time.time() - t0) / 60, 1),
                                                "date": time.strftime("%Y-%m-%d"),
                                                "weights": args.weights_note or ("local folder" if args.model_path else "Hugging Face Hub at model_revision")}, out / "collect_info.json")


if __name__ == "__main__":
    main()
