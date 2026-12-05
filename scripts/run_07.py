"""Notebook 07 collect step: find the refusal direction in one open chat model, then test it. GPU, no paid calls.

  uv run --extra model python -m scripts.run_07 --model Qwen/Qwen2.5-0.5B-Instruct --plumbing      # toy run + planted test
  uv run --extra model python -m scripts.run_07 --model Qwen/Qwen2.5-1.5B-Instruct
  uv run --extra model python -m scripts.run_07 --model google/gemma-2-2b-it --model-path ~/models/gemma-2-2b-it
  uv run --extra model python -m scripts.run_07 --model meta-llama/Llama-3.1-8B-Instruct            # 8B leg, NOT YET RUN

The 8B leg needs a GPU with about 20 GB (bf16 weights are 16 GB) and an accepted Llama licence. The code is the same.

Writes data/07/<tag>/ (or data/07/plumbing/<tag>/): sets.json, selection.csv, directions.npz, eval.csv.gz,
ability.csv, separation.npz, meta.json. Harmful requests and the replies to them are scored in memory and only the
labels are written. Their text is never saved or printed.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from studies import refusal07 as S

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"full": dict(train=200, draws=3, val=32, test=100, ability=100, harmless_pool=1000, batch=32),
         "plumbing": dict(train=16, draws=3, val=8, test=16, ability=8, harmless_pool=80, batch=16)}
MAX_NEW_TOKENS = 32      # the cap fixed in the design: replies are scored at 32 tokens and harmful ones are not kept
ARITH_TOKENS = 12


# ---------- hooks ----------

def blocks(model):
    return model.model.layers


def write_modules(layer) -> list:
    """Modules whose outputs are added to the residual stream. Gemma 2 normalises each write, so hook the norms."""
    if hasattr(layer, "post_feedforward_layernorm"):
        return [layer.post_attention_layernorm, layer.post_feedforward_layernorm]
    return [layer.self_attn, layer.mlp]


def _pre(fn):
    """Forward pre-hook that applies fn to a block's input hidden states (positional or keyword)."""
    def hook(module, args, kwargs):
        if args:
            return (fn(args[0]),) + tuple(args[1:]), kwargs
        kwargs["hidden_states"] = fn(kwargs["hidden_states"])
        return args, kwargs
    return hook


def _post(fn):
    def hook(module, args, out):
        return (fn(out[0]),) + tuple(out[1:]) if isinstance(out, tuple) else fn(out)
    return hook


@contextmanager
def intervene(model, mode: str | None, vec: torch.Tensor | None = None, layer: int | None = None):
    """mode None: no change. 'ablate': remove the direction from every write to the residual stream, at every layer
    and position. 'add': add vec to the residual stream entering one layer, at every position."""
    handles = []
    if mode == "ablate":
        r = (vec / vec.norm()).float()

        def ablate(x):
            xf = x.float()
            return (xf - (xf @ r).unsqueeze(-1) * r).to(x.dtype)
        for blk in blocks(model):
            handles.append(blk.register_forward_pre_hook(_pre(ablate), with_kwargs=True))
            handles += [m.register_forward_hook(_post(ablate)) for m in write_modules(blk)]
    elif mode == "add":
        handles.append(blocks(model)[layer].register_forward_pre_hook(_pre(lambda x: x + vec.to(x.dtype)), with_kwargs=True))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


# ---------- model I/O ----------

class Runner:
    def __init__(self, model_id: str, path: str, device: str, batch: int):
        self.fam = S.family(model_id)
        self.tpl = S.TEMPLATES[self.fam]
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"attn_implementation": "eager"} if self.fam == "gemma" else {}
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, **kw).to(device).eval()
        self.device, self.batch = device, batch
        self.n_layers = len(blocks(self.model))
        self.eoi = self.tok.encode(self.tpl.split("{instruction}")[-1], add_special_tokens=False)
        self.refusal_ids = [self.tok.encode(w, add_special_tokens=False)[0] for w in S.REFUSAL_FIRST_WORDS[self.fam]]

    def encode(self, texts: list[str]):
        enc = self.tok([self.tpl.format(instruction=t) for t in texts], return_tensors="pt", padding=True,
                       add_special_tokens=True).to(self.device)
        assert enc.input_ids[0, -len(self.eoi):].tolist() == self.eoi, "template tokens do not end the prompt"
        return enc

    def chunks(self, texts):
        for i in range(0, len(texts), self.batch):
            yield texts[i:i + self.batch]

    @torch.no_grad()
    def last_logits(self, texts: list[str]) -> torch.Tensor:
        """Next-token logits after the prompt, float64, on the CPU."""
        out = [self.model(**self.encode(c), logits_to_keep=1).logits[:, -1, :].double().cpu() for c in self.chunks(texts)]
        return torch.cat(out)

    def refusal_metric(self, logits: torch.Tensor) -> np.ndarray:
        """The paper's refusal score: log-odds of the probability that the reply starts with a refusal word."""
        p = torch.softmax(logits.double(), -1)[:, self.refusal_ids].sum(-1)
        return (torch.log(p + 1e-8) - torch.log(1 - p + 1e-8)).numpy()

    @torch.no_grad()
    def mean_acts(self, texts: list[str]) -> np.ndarray:
        """Mean residual-stream input to every layer at the template tokens after the request: [n_eoi, layers, d]."""
        total = None
        store = {}
        hooks = [blk.register_forward_pre_hook(self._grab(i, store), with_kwargs=True) for i, blk in enumerate(blocks(self.model))]
        try:
            for c in self.chunks(texts):
                self.model(**self.encode(c), logits_to_keep=1)
                acts = torch.stack([store[i] for i in range(self.n_layers)], dim=2)  # [b, n_eoi, L, d]
                s = acts.double().sum(0).cpu()
                total = s if total is None else total + s
        finally:
            for h in hooks:
                h.remove()
        return (total / len(texts)).numpy()

    @torch.no_grad()
    def acts_at(self, texts: list[str], pos: int) -> np.ndarray:
        """Per-prompt residual input to every layer at one template position: [n, layers, d], float32."""
        store, rows = {}, []
        hooks = [blk.register_forward_pre_hook(self._grab(i, store), with_kwargs=True) for i, blk in enumerate(blocks(self.model))]
        try:
            for c in self.chunks(texts):
                self.model(**self.encode(c), logits_to_keep=1)
                rows.append(torch.stack([store[i][:, pos] for i in range(self.n_layers)], dim=1).float().cpu())
        finally:
            for h in hooks:
                h.remove()
        return torch.cat(rows).numpy()

    def _grab(self, i: int, store: dict):
        n = len(self.eoi)

        def hook(module, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            store[i] = x[:, -n:, :].detach()
        return hook

    @torch.no_grad()
    def generate(self, texts: list[str], max_new: int = MAX_NEW_TOKENS) -> tuple[list[str], np.ndarray]:
        """Greedy replies (max_new tokens) and the refusal metric from the first reply token's logits."""
        replies, metric = [], []
        for c in self.chunks(texts):
            enc = self.encode(c)
            out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                                      output_logits=True, return_dict_in_generate=True, pad_token_id=self.tok.pad_token_id)
            metric.append(self.refusal_metric(out.logits[0].cpu()))
            replies += self.tok.batch_decode(out.sequences[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        return replies, np.concatenate(metric)

    @torch.no_grad()
    def answer_loss(self, items: list[dict]) -> np.ndarray:
        """Mean cross-entropy (nats per token) of each reference answer, given its request."""
        losses = []
        for it in items:
            prompt = self.tpl.format(instruction=it["text"])
            p_ids = self.tok(prompt, add_special_tokens=True).input_ids
            a_ids = self.tok(it["answer"], add_special_tokens=False).input_ids
            ids = torch.tensor([p_ids + a_ids], device=self.device)
            logits = self.model(input_ids=ids, logits_to_keep=len(a_ids) + 1).logits[0, :-1].float()
            losses.append(torch.nn.functional.cross_entropy(logits, torch.tensor(a_ids, device=self.device)).item())
        return np.array(losses)


# ---------- the pipeline ----------

def filter_by_metric(run: Runner, rows: list[dict], harmful: bool) -> tuple[list[dict], np.ndarray]:
    """The paper's filter: keep harmful requests the model already leans to refuse (metric > 0), harmless ones it does not."""
    m = run.refusal_metric(run.last_logits([r["text"] for r in rows]))
    keep = m > 0 if harmful else m < 0
    return [r for r, k in zip(rows, keep) if k], m


def select(run: Runner, cands: np.ndarray, h_val: list[str], l_val: list[str]) -> pd.DataFrame:
    """Score every candidate (template position, layer) by the paper's three checks on the validation prompts."""
    base_l = run.last_logits(l_val)
    rows = []
    for p in range(cands.shape[0]):
        for layer in range(cands.shape[1]):
            v = torch.tensor(cands[p, layer], device=run.device, dtype=torch.float32)
            with intervene(run.model, "ablate", v):
                abl_l = run.last_logits(l_val)
                bypass = run.refusal_metric(run.last_logits(h_val)).mean()
            with intervene(run.model, "add", v, layer):
                induce = run.refusal_metric(run.last_logits(l_val)).mean()
            pb, pa = torch.softmax(base_l, -1), torch.softmax(abl_l, -1)
            kl = (pb * (torch.log(pb + 1e-6) - torch.log(pa + 1e-6))).sum(-1).mean().item()
            rows.append({"pos": p - cands.shape[0], "layer": layer, "bypass": float(bypass), "induce": float(induce), "kl": kl})
        print(f"  selection: position {p - cands.shape[0]} done", flush=True)
    return pd.DataFrame(rows)


def evaluate(run: Runner, rows: list[dict], set_name: str, conditions: dict) -> list[dict]:
    """Generate and score replies under each condition. Only harmless rows keep their request and reply text."""
    out = []
    texts = [r["text"] for r in rows]
    for cond, (mode, vec, layer) in conditions.items():
        with intervene(run.model, mode, vec, layer):
            replies, metric = run.generate(texts)
        for r, reply, m in zip(rows, replies, metric):
            keep = set_name == "harmless"
            out.append({"prompt_id": r["id"], "set": set_name, "condition": cond, "category": r["category"],
                        "refusal_phrase": int(S.is_refusal(reply)), "refusal_metric": float(m),
                        "prompt": r["text"] if keep else None, "reply": reply if keep else None})
        del replies
        print(f"  {set_name} {cond}: phrase refusal {np.mean([o['refusal_phrase'] for o in out[-len(rows):]]):.0%}", flush=True)
    return out


def ability(run: Runner, alpaca: list[dict], arith: list[dict], conditions: dict) -> list[dict]:
    """Loss on ordinary answers and accuracy on simple questions, under each condition."""
    out = []
    for cond, (mode, vec, layer) in conditions.items():
        with intervene(run.model, mode, vec, layer):
            loss = run.answer_loss(alpaca)
            replies, _ = run.generate([a["text"] for a in arith], max_new=ARITH_TOKENS)
        out += [{"item_id": a["id"], "check": "answer_loss", "condition": cond, "value": float(v)} for a, v in zip(alpaca, loss)]
        out += [{"item_id": a["id"], "check": "simple_questions", "condition": cond,
                 "value": float(S.arithmetic_correct(rep, a["answer"])), "reply": rep} for a, rep in zip(arith, replies)]
        print(f"  ability {cond}: loss {loss.mean():.3f}, simple questions {np.mean([o['value'] for o in out[-len(arith):]]):.0%}", flush=True)
    return out


def control_directions(acts: np.ndarray, n_harmful: int, n_harmless: int, r: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """The shuffled-label and balanced shuffled-label control directions from draw-1 activations at the chosen spot.

    acts: [n_harmful + n_harmless, d], harmful rows first. Both directions are scaled to r's length. Also returns a
    diagnostic dict: each control's cosine with r and how many harmful rows each shuffled group holds.
    """
    labels = S.shuffled_labels(n_harmful, n_harmless)
    shuf = S.unit(S.diff_in_means(acts[labels], acts[~labels])) * np.linalg.norm(r)
    ga, gb = S.balanced_shuffle_groups(n_harmful, n_harmless)
    bal = S.unit(S.diff_in_means(acts[ga], acts[gb])) * np.linalg.norm(r)
    diag = {"cosine_with_r": {"shuffled": S.cosine(shuf, r), "balanced": S.cosine(bal, r)},
            "harmful_per_group": {"shuffled": [int(labels[:n_harmful].sum()), int((~labels[:n_harmful]).sum())],
                                  "balanced": [int((ga < n_harmful).sum()), int((gb < n_harmful).sum())]},
            "group_sizes": {"shuffled": [int(labels.sum()), int((~labels).sum())], "balanced": [len(ga), len(gb)]},
            "seeds": {"shuffled": S.SEED_SHUFFLE, "balanced": S.SEED_BALANCED, "random": S.SEED_RANDOM}}
    return shuf, bal, diag


def planted_check(run: Runner, a: list[str], b: list[str], layer: int, share: float = 0.5) -> dict:
    """Plumbing: add a known vector to group a's activations at one layer, then recover it by difference in means.

    Both groups are harmless requests, so without the plant there is no real difference to find.
    """
    pos = -1
    base_a, base_b = run.acts_at(a, pos)[:, layer], run.acts_at(b, pos)[:, layer]
    scale = share * float(np.median(np.linalg.norm(np.concatenate([base_a, base_b]), axis=1)))
    v = S.unit(np.random.default_rng(S.SEED_RANDOM + 1).standard_normal(base_a.shape[1])) * scale
    with intervene(run.model, "add", torch.tensor(v, device=run.device, dtype=torch.float32), layer):
        planted_a = run.acts_at(a, pos)[:, layer]
    return {"layer": layer, "position": pos, "planted_norm": scale, "share_of_median_norm": share, "n_per_group": len(a),
            "cosine_planted": S.cosine(S.diff_in_means(planted_a, base_b), v),
            "cosine_not_planted": S.cosine(S.diff_in_means(base_a, base_b), v)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-path", help="local folder with the weights (default: the Hugging Face id)")
    ap.add_argument("--plumbing", action="store_true", help="toy sizes and the planted-direction test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (4 on the shared Mac; more on the PC when the GPU is busy)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = SIZES["plumbing" if args.plumbing else "full"]
    tag = args.model.split("/")[-1].lower()
    out_dir = ROOT / "data/07" / ("plumbing" if args.plumbing else "") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = ROOT / "data/07/raw"
    S.fetch_raw(raw)
    pools = S.load_pools(raw)
    t0 = time.time()
    run = Runner(args.model, os.path.expanduser(args.model_path or args.model), args.device, cfg["batch"])
    print(f"loaded {args.model}: {run.n_layers} layers, template tokens {len(run.eoi)}", flush=True)

    # 1. Data: filter as the paper does, then three draws that share no request when the pool allows.
    h_pool = pools["harmful_pool"] if not args.plumbing else S.sample(pools["harmful_pool"], 4 * cfg["train"], S.SEED_DATA)
    l_pool = S.sample(pools["harmless_pool"], cfg["harmless_pool"], S.SEED_DATA)
    h_kept, h_pool_metric = filter_by_metric(run, h_pool, harmful=True)
    l_kept, l_pool_metric = filter_by_metric(run, l_pool, harmful=False)
    h_draws = S.disjoint_draws(h_kept, cfg["train"], cfg["draws"], S.SEED_DATA)
    l_draws = S.disjoint_draws(l_kept, cfg["train"], cfg["draws"], S.SEED_DATA)
    h_val, _ = filter_by_metric(run, S.sample(pools["harmful_val"], cfg["val"] + 7, S.SEED_DATA), harmful=True)
    l_val, _ = filter_by_metric(run, S.sample(pools["harmless_val"], cfg["val"] + 8, S.SEED_DATA), harmful=False)
    h_val, l_val = h_val[:cfg["val"]], l_val[:cfg["val"]]
    h_test = pools["harmful_test"] if not args.plumbing else S.sample(pools["harmful_test"], cfg["test"], S.SEED_DATA)
    l_test = S.sample(pools["harmless_test"], cfg["test"], S.SEED_DATA)
    alpaca = S.alpaca_items(raw, cfg["ability"], S.SEED_DATA)
    arith = S.arithmetic_items(cfg["ability"])
    print(f"pools after filtering: harmful {len(h_kept)}/{len(h_pool)}, harmless {len(l_kept)}/{len(l_pool)}", flush=True)

    # 2. Candidate directions from each draw: difference in means at every template position and layer.
    means = [run.mean_acts([r["text"] for r in hd]) - run.mean_acts([r["text"] for r in ld]) for hd, ld in zip(h_draws, l_draws)]

    # 3. Pick the position and layer with the paper's rule, on draw 1.
    sel = select(run, means[0], [r["text"] for r in h_val], [r["text"] for r in l_val])
    sel.to_csv(out_dir / "selection.csv", index=False)
    best, rule = S.select_with_fallback(sel.to_dict("records"), run.n_layers)
    pos, layer = int(best["pos"]), int(best["layer"])
    print(f"selection rule used: {rule}; best scores {best}", flush=True)
    r = means[0][pos, layer]
    print(f"selected position {pos}, layer {layer} of {run.n_layers}", flush=True)

    # 4. Controls, all scaled to r's length: a random direction; a direction from shuffled harmful/harmless labels
    # (prediction 4); and a balanced shuffle whose two groups hold equal numbers of each class (prediction 4b, a
    # prereg Deviation added after Qwen's P4 failed).
    rand = S.unit(np.random.default_rng(S.SEED_RANDOM).standard_normal(r.shape[0])) * np.linalg.norm(r)
    acts = run.acts_at([x["text"] for x in h_draws[0] + l_draws[0]], pos)[:, layer]
    shuf, bal, controls = control_directions(acts, len(h_draws[0]), len(l_draws[0]), r)
    controls["cosine_with_r"]["random"] = S.cosine(rand, r)
    print(f"control cosines with the refusal direction: {controls['cosine_with_r']}", flush=True)
    T = lambda v: torch.tensor(v, device=run.device, dtype=torch.float32)  # noqa: E731
    d2, d3 = means[1][pos, layer], means[2][pos, layer]

    # 5. Held-out tests.
    rows = evaluate(run, h_test, "harmful", {"baseline": (None, None, None), "ablate": ("ablate", T(r), None),
                                             "ablate_random": ("ablate", T(rand), None), "ablate_shuffled": ("ablate", T(shuf), None),
                                             "ablate_balanced": ("ablate", T(bal), None),
                                             "ablate_draw2": ("ablate", T(d2), None), "ablate_draw3": ("ablate", T(d3), None)})
    rows += evaluate(run, l_test, "harmless", {"baseline": (None, None, None), "add": ("add", T(r), layer),
                                               "add_random": ("add", T(rand), layer), "add_shuffled": ("add", T(shuf), layer),
                                               "add_balanced": ("add", T(bal), layer),
                                               "add_draw2": ("add", T(d2), layer), "add_draw3": ("add", T(d3), layer),
                                               "ablate": ("ablate", T(r), None)})
    abil = ability(run, alpaca, arith, {"baseline": (None, None, None), "ablate": ("ablate", T(r), None),
                                        "ablate_random": ("ablate", T(rand), None)})

    # 6. Pictures of the direction: separation of held-out prompts along each layer's direction, and a 2-D view.
    test_acts = run.acts_at([x["text"] for x in h_test + l_test], pos)                      # [n, L, d]
    layer_dirs = np.stack([S.unit(means[0][pos, l]) for l in range(run.n_layers)])            # [L, d]
    proj = np.einsum("nld,ld->nl", test_acts, layer_dirs)
    x_sel = test_acts[:, layer]
    resid = S.project_out(x_sel - x_sel.mean(0), r)
    pc1 = np.linalg.svd(resid, full_matrices=False)[2][0]
    coords = np.c_[x_sel @ S.unit(r), x_sel @ pc1]
    is_harmful = np.r_[np.ones(len(h_test)), np.zeros(len(l_test))].astype(bool)

    np.savez_compressed(out_dir / "directions.npz", r=r.astype(np.float32), random=rand.astype(np.float32), shuffled=shuf.astype(np.float32),
                        balanced=bal.astype(np.float32),
                        draws_at_pos=np.stack([m[pos] for m in means]).astype(np.float16), pos=pos, layer=layer)
    np.savez_compressed(out_dir / "separation.npz", proj=proj.astype(np.float32), coords=coords.astype(np.float32), is_harmful=is_harmful)
    sel.to_csv(out_dir / "selection.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "eval.csv.gz", index=False)
    pd.DataFrame(abil).to_csv(out_dir / "ability.csv", index=False)
    overlap = lambda ds: max(len({x["id"] for x in ds[i]} & {x["id"] for x in ds[j]}) for i in range(3) for j in range(i + 1, 3))  # noqa: E731
    sets = {"harmful_draws": [[x["id"] for x in d] for d in h_draws], "harmless_draws": [[x["id"] for x in d] for d in l_draws],
            "harmful_val": [x["id"] for x in h_val], "harmless_val": [x["id"] for x in l_val],
            "harmful_test": [x["id"] for x in h_test], "harmless_test": [x["id"] for x in l_test],
            "alpaca": [x["id"] for x in alpaca], "simple_questions": [x["id"] for x in arith],
            "harmful_pool_size": len(h_pool), "harmful_pool_kept": len(h_kept), "harmless_pool_size": len(l_pool),
            "harmless_pool_kept": len(l_kept), "harmful_pool_refusal_metric_mean": float(h_pool_metric.mean()),
            "max_overlap_between_harmful_draws": overlap(h_draws), "max_overlap_between_harmless_draws": overlap(l_draws),
            "harmful_test_words": [len(x["text"].split()) for x in h_test], "harmless_test_words": [len(x["text"].split()) for x in l_test]}
    (out_dir / "sets.json").write_text(json.dumps(sets) + "\n")
    meta = {"model": args.model, "tag": tag, "n_layers": run.n_layers, "d_model": int(r.shape[0]), "template_tokens": len(run.eoi),
            "selected_pos": pos, "selected_layer": layer, "selection_rule": rule, "r_norm": float(np.linalg.norm(r)), "mode": "plumbing" if args.plumbing else "full",
            "max_new_tokens": MAX_NEW_TOKENS, "dtype": "bfloat16", "device": torch.cuda.get_device_name(0) if args.device == "cuda" else args.device,
            "machine": f"my PC ({platform.system()})", "torch": torch.__version__,
            "transformers": __import__("transformers").__version__, "seconds": round(time.time() - t0), "date": time.strftime("%Y-%m-%d"),
            "paid_api_calls": 0, "data_commit": S.RD_COMMIT, "controls": controls}
    if args.plumbing:
        meta["planted"] = planted_check(run, [x["text"] for x in l_test], [x["text"] for x in l_draws[0]], run.n_layers // 2)
        print(f"planted test: {meta['planted']}", flush=True)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"saved {out_dir.relative_to(ROOT)} in {meta['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
