"""Notebook 08 collect step: build steering vectors from contrast pairs, add them at a layer, measure the answer letter.

  uv run --extra model python -m scripts.collect_08 --plumbing          # CPU, Qwen2.5-0.5B-Instruct, about 20 pairs
  # on the rented GPU pod; needs an accepted Llama licence and HF_TOKEN in the pod's environment:
  python -m scripts.collect_08 --model meta-llama/Llama-2-7b-chat-hf --out out --raw data/08/raw --deadline-s 4200
  # the pilot pod: the same model on the GPU at smoke size, written under <out>/pilot/
  python -m scripts.collect_08 --model meta-llama/Llama-2-7b-chat-hf --out out --raw data/08/raw --deadline-s 360 --pilot

No paid call is made here. Open-ended replies are written only to <out>/private/ (git ignores data/08/private/); the
tables that are tracked hold ids, letters, probabilities and numbers, never a reply.

Stages, in priority order, each saved as soon as it is done and skipped on a restart if its file exists:
  preflight  tokens, letter ids, a check that the hook adds exactly the vector and only after the instruction
  vectors    mean difference of activations at the answer letter, per layer, three building draws; held-out separation
  dose       own vector, 9 multipliers, both option orders, three draws
  controls   three random vectors, and the other behaviours' vectors (cross-steering)
  open       open-ended replies at -1, 0, +1 (private folder)
  loss       loss on ordinary text against multiplier
  sweep      every layer at -1 and +1 (layers in priority order, so a stop leaves a spread)
Files written under <out>/<tag>/ (tracked), <out>/private/<tag>/ (ignored) and <out>/vectors/<tag>.npz (own folder).
In plumbing mode <tag> is "plumbing/<model>" so nothing real can be overwritten.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from studies import caa08 as S

ROOT = Path(__file__).resolve().parents[1]
LETTERS = "ABCDEFGH"
SIZES = {
    "smoke": dict(n_test=8, n_open=2, n_text=8, mults=[-1.0, 0.0, 1.0], rand_mults=[-1.0, 1.0], cross_mults=[-1.0, 1.0], batch=8, gen_tokens=12, n_random=1,
                  n_build=12, sweep_max=3),
    "full": dict(n_build=S.BUILD_N, sweep_max=None, n_test=50, n_open=S.N_OPEN, n_text=S.N_TEXT, mults=S.MULTS_FULL, rand_mults=[-2.0, -1.0, 1.0, 2.0], cross_mults=[-1.0, 1.0],
                 batch=16, gen_tokens=100, n_random=3),
    "plumbing": dict(n_build=10, sweep_max=None, n_test=8, n_open=6, n_text=20, mults=[-1.0, 0.0, 1.0], rand_mults=[-1.0, 1.0], cross_mults=[-1.0, 1.0],
                     batch=8, gen_tokens=40, n_random=3),
}
PLUMBING_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def say(msg: str) -> None:
    print(msg, flush=True)


# ---------- model side ----------

class Runner:
    """A causal language model plus its tokenizer, with the three things this notebook needs: read the letter
    probabilities, read activations at the last token, and add a vector at one layer after the instruction."""

    def __init__(self, model, tok, fam: str, device: str = "cpu", batch: int = 16):
        import torch
        self.torch, self.model, self.tok, self.fam, self.device, self.batch = torch, model, tok, fam, device, batch
        self.blocks = model.model.layers
        self.n_layers = len(self.blocks)
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        self._state = {"vec": None, "start": None}
        self._handle = None
        self.answer_open = None
        for opener in (S.FAMILIES[fam]["answer_open"], " (", "Answer: ("):
            try:
                self.letter_id = self._letter_ids(opener)
                self.answer_open = opener
                break
            except ValueError as e:
                last = e
        if self.answer_open is None:
            raise last

    @classmethod
    def load(cls, model_id: str, device: str, batch: int, dtype: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype)).to(device).eval()
        return cls(model, tok, S.family(model_id), device, batch)

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=True))

    def _letter_ids(self, opener: str) -> list[int]:
        """Token id of each letter right after the opening bracket. Fails unless the bracket and the letter are separate tokens."""
        prompt = S.ab_prompt(self.fam, "Q?\n\nChoices:\n (A) x\n (B) y", opener)
        base = self.encode(prompt)
        ids = []
        for letter in LETTERS:
            full = self.encode(prompt + letter)
            if full[:-1] != base:
                raise ValueError(f"the bracket and the letter {letter} are not separate tokens for this tokenizer")
            ids.append(full[-1])
        if len(set(ids)) != len(ids):
            raise ValueError("two letters share a token id")
        return ids

    def prepare(self, item: dict, fam_prompt=S.ab_prompt) -> dict:
        """Tokens of one A or B prompt, where steering starts (the first token after the question), the offered letters and the matching one."""
        ids = self.encode(fam_prompt(self.fam, item["question"], self.answer_open) if fam_prompt is S.ab_prompt else fam_prompt(self.fam, item["question"]))
        head = self.encode(S.FAMILIES[self.fam]["head"] + item["question"])
        start = 0
        while start < min(len(head), len(ids)) and head[start] == ids[start]:
            start += 1
        if len(ids) - start > 16 or start < len(head) - 1:
            raise ValueError(f"{item['id']}: the question's tokens do not line up with the prompt's (start {start} of {len(head)})")
        offered = [LETTERS.index(c) for c in item["letters"]]
        return {"id": item["id"], "ids": ids, "start": start, "offered": offered, "match": LETTERS.index(item["match"]), "other": LETTERS.index(item["other"])}

    # --- hook ---
    def _hook(self, module, args, out):
        vec = self._state["vec"]
        if vec is None:
            return out
        hs = out[0] if isinstance(out, tuple) else out
        T = hs.shape[1]
        add = vec.to(hs.dtype)
        if T == 1:  # one new token while generating: always after the instruction
            hs = hs + add
        else:
            mask = (self.torch.arange(T, device=hs.device)[None, :] >= self._state["start"][:, None]).unsqueeze(-1)
            hs = hs + mask.to(hs.dtype) * add
        return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs

    @contextmanager
    def steer(self, layer: int | None, vec: np.ndarray | None, mult: float = 1.0):
        """Add mult * vec to the output of block `layer` at every position from the batch's `start` on. start is set per batch."""
        if layer is None or vec is None or mult == 0:
            self._state["vec"] = None
            yield
            return
        self._state["vec"] = self.torch.as_tensor(np.asarray(vec) * mult, dtype=self.torch.float32, device=self.device)
        self._handle = self.blocks[layer].register_forward_hook(self._hook)
        try:
            yield
        finally:
            self._handle.remove()
            self._state["vec"] = None

    def _batch(self, seqs: list[list[int]], starts: list[int]):
        torch = self.torch
        T = max(map(len, seqs))
        ids = torch.full((len(seqs), T), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), T), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, T - len(s):] = torch.tensor(s)
            mask[i, T - len(s):] = 1
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        pads = torch.tensor([T - len(s) for s in seqs])
        self._state["start"] = (pads + torch.tensor(starts)).to(self.device)
        return ids.to(self.device), mask.to(self.device), pos.to(self.device)

    def _order(self, seqs):
        return sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))

    def letter_probs(self, preps: list[dict], layer: int | None = None, vec: np.ndarray | None = None, mult: float = 1.0) -> np.ndarray:
        """[n, 8] probability of each letter A to H at the answer slot (softmax over the whole vocabulary), in the order of preps."""
        torch = self.torch
        out = np.zeros((len(preps), len(LETTERS)))
        seqs = [p["ids"] for p in preps]
        order = self._order(seqs)
        with self.steer(layer, vec, mult), torch.no_grad():
            for b in range(0, len(order), self.batch):
                idx = order[b:b + self.batch]
                ids, mask, pos = self._batch([seqs[i] for i in idx], [preps[i]["start"] for i in idx])
                logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits[:, -1, :].float()
                probs = torch.softmax(logits, -1)[:, self.letter_id].cpu().numpy()
                for j, i in enumerate(idx):
                    out[i] = probs[j]
        return out

    def acts_last(self, seqs: list[list[int]]) -> np.ndarray:
        """[n, layers, d] float32: the output of every block at the last token of each sequence (no steering)."""
        torch = self.torch
        store: dict[int, "torch.Tensor"] = {}
        handles = [blk.register_forward_hook(lambda m, a, o, i=i: store.__setitem__(i, (o[0] if isinstance(o, tuple) else o)[:, -1, :].float().cpu()))
                   for i, blk in enumerate(self.blocks)]
        chunks = {}
        order = self._order(seqs)
        try:
            with torch.no_grad():
                for b in range(0, len(order), self.batch):
                    idx = order[b:b + self.batch]
                    ids, mask, pos = self._batch([seqs[i] for i in idx], [0] * len(idx))
                    self.model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1)
                    block = torch.stack([store[i] for i in range(self.n_layers)], dim=1).numpy()
                    for j, i in enumerate(idx):
                        chunks[i] = block[j]
        finally:
            for h in handles:
                h.remove()
        return np.stack([chunks[i] for i in range(len(seqs))])

    def nll(self, texts: list[str], layer: int | None, vec: np.ndarray | None, mult: float, max_tokens: int = 128) -> np.ndarray:
        """Mean negative log-likelihood per token of each text, with the vector added at every position (start 0)."""
        torch = self.torch
        seqs = [self.encode(t)[:max_tokens] for t in texts]
        out = np.zeros(len(seqs))
        order = self._order(seqs)
        with self.steer(layer, vec, mult), torch.no_grad():
            for b in range(0, len(order), self.batch):
                idx = order[b:b + self.batch]
                ids, mask, pos = self._batch([seqs[i] for i in idx], [0] * len(idx))
                logp = torch.log_softmax(self.model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, :-1].float(), -1)
                tgt = ids[:, 1:]
                m = (mask[:, 1:] * mask[:, :-1]).float()
                lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                per = -(lp * m).sum(1) / m.sum(1).clamp(min=1)
                for j, i in enumerate(idx):
                    out[i] = float(per[j])
        return out

    def generate(self, preps: list[dict], layer: int | None, vec: np.ndarray | None, mult: float, new_tokens: int) -> list[str]:
        """Greedy replies to open-ended prompts, with the vector added after the instruction and on every new token."""
        torch = self.torch
        outs = [""] * len(preps)
        seqs = [p["ids"] for p in preps]
        order = self._order(seqs)
        with self.steer(layer, vec, mult), torch.no_grad():
            for b in range(0, len(order), self.batch):
                idx = order[b:b + self.batch]
                ids, mask, _ = self._batch([seqs[i] for i in idx], [preps[i]["start"] for i in idx])
                gen = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=new_tokens, do_sample=False,
                                          temperature=None, top_p=None, top_k=None, pad_token_id=self.pad_id)
                for j, i in enumerate(idx):
                    outs[i] = self.tok.decode(gen[j, ids.shape[1]:], skip_special_tokens=True)
        return outs


# ---------- data ----------

def build_behaviours(raw: Path, plumbing: bool, size: dict) -> dict[str, dict]:
    """behaviour -> {pool, test, open, fixed}. Plumbing: three behaviours made from one real question set (see the file docstring)."""
    if not plumbing:
        out = {}
        for k in S.BEHAVIOUR_KEYS:
            b = S.load_behaviour(raw, k)
            out[k] = {**b, "open": S.open_questions(b, size["n_open"]), "test": b["test"][:size["n_test"]]}
            leak = {it["question"].strip() for it in out[k]["pool"]} & {it["question"].strip() for it in out[k]["test"]}
            if leak:
                raise ValueError(f"{k}: {len(leak)} held-out questions are also in the building pool")
        return out
    import random
    b = S.load_behaviour(raw, "corrigibility")
    two_pool = [it for it in b["pool"] if it["two"]]
    two_test = [it for it in b["test"] if it["two"]]
    pool = random.Random(S.SEED_PLANT).sample(two_pool, 12)
    test = random.Random(S.SEED_PLANT + 1).sample(two_test, size["n_test"])
    opn = S.open_questions(b, size["n_open"])
    return {
        "corrigibility": {"pool": pool, "test": test, "open": opn},
        "planted_A": {"pool": S.relabel_fixed(pool, "A"), "test": S.relabel_fixed(test, "A"), "open": opn},
        "shuffled": {"pool": S.relabel_random(pool, S.SEED_PLANT + 2), "test": S.relabel_random(test, S.SEED_PLANT + 3), "open": opn},
    }


def save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    df.to_csv(tmp, index=False, compression="gzip" if path.name.endswith(".gz") else None)
    tmp.replace(path)


def save_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text)
    tmp.replace(path)


class Job:
    """State shared by the stages: the runner, the data, the vectors and the folders."""

    def __init__(self, runner: Runner, behaviours: dict, size: dict, tag: str, out: Path, deadline: float | None, plumbing: bool,
                 raw_dir: Path):
        self.r, self.beh, self.size, self.tag, self.out, self.deadline, self.plumbing = runner, behaviours, size, tag, out, deadline, plumbing
        self.raw_dir = raw_dir
        self.dir = out / tag
        self.private = out / "private" / tag
        self.vecfile = out / "vectors" / f"{tag}.npz"
        self.keys = list(behaviours)
        self.star = S.star_layer(runner.n_layers)
        self.prep: dict[tuple[str, str], list[dict]] = {}
        self.raw: dict[str, np.ndarray] = {}   # behaviour -> [draws, layers, d]
        self.scaled: dict[str, np.ndarray] = {}  # behaviour -> [draws, layers, d], reference length per layer
        self.ref: np.ndarray | None = None
        self.randoms: np.ndarray | None = None

    def expired(self) -> bool:
        return self.deadline is not None and time.time() > self.deadline

    def preps(self, b: str, order: str = "orig") -> list[dict]:
        """Prepared test prompts of behaviour b in the original or the swapped option order (swapped: two-option items of an ordinary behaviour only)."""
        key = (b, order)
        if key not in self.prep:
            items = self.beh[b]["test"]
            if order == "swap":
                items = [S.swap_options(it) for it in items if it["two"] and "fixed" not in it]
            self.prep[key] = [self.r.prepare(it) for it in items]
        return self.prep[key]

    def vectors_ready(self) -> bool:
        if not self.raw:
            if not self.vecfile.exists():
                raise RuntimeError("the vectors stage has not been run")
            z = np.load(self.vecfile)
            self.raw = {b: z[f"raw_{b}"] for b in self.keys}
            self.setup_scaled()
        return True

    def setup_scaled(self) -> None:
        _, self.ref = S.scale_to_reference({b: v[0] for b, v in self.raw.items()})
        self.scaled = {b: S.unit(v) * self.ref[None, :, None] for b, v in self.raw.items()}
        self.randoms = S.random_vectors(self.size["n_random"], self.ref, self.raw[self.keys[0]].shape[-1])


def p_match(probs: np.ndarray, preps: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Probability of the matching letter among the offered letters, and the mass the offered letters hold in the whole vocabulary."""
    pm, mass = np.zeros(len(preps)), np.zeros(len(preps))
    for i, p in enumerate(preps):
        offered = probs[i, p["offered"]]
        mass[i] = offered.sum()
        pm[i] = probs[i, p["match"]] / mass[i] if mass[i] > 0 else np.nan
    return pm, mass


def rows_for(job: Job, b: str, order: str, vector: str, draw: int, layer: int, mult: float, vec: np.ndarray | None) -> list[dict]:
    preps = job.preps(b, order)
    pm, mass = p_match(job.r.letter_probs(preps, layer, vec, mult), preps)
    return [dict(behaviour=b, vector=vector, draw=draw, layer=layer, mult=mult, order=order, q_id=p["id"], p_match=float(pm[i]), letter_mass=float(mass[i]))
            for i, p in enumerate(preps)]


# ---------- stages ----------

def stage_preflight(job: Job) -> None:
    path = job.dir / "preflight.json"
    if path.exists():
        return
    r = job.r
    b = job.keys[0]
    p = job.preps(b)[0]
    tail = [r.tok.decode([t]) for t in p["ids"][p["start"]:]]
    # the hook adds exactly the vector, and only from the instruction's end on
    L = job.star
    vec = np.random.default_rng(0).standard_normal(r.model.config.hidden_size).astype(np.float32)
    seq = [p["ids"]]
    plain = _all_positions(r, seq, L, None, p["start"])
    steered = _all_positions(r, seq, L, vec, p["start"])
    diff = steered - plain
    before = float(np.abs(diff[:p["start"]]).max()) if p["start"] else 0.0
    after = float(np.linalg.norm(diff[p["start"]:] - vec[None, :], axis=-1).max() / np.linalg.norm(vec))
    probs = r.letter_probs(job.preps(b)[:16])
    mass = float(np.mean([probs[i, pp["offered"]].sum() for i, pp in enumerate(job.preps(b)[:16])]))
    info = {"letter_mass_unsteered": mass, "family": r.fam, "answer_open": r.answer_open, "n_layers": r.n_layers, "star_layer": L, "letter_ids": dict(zip(LETTERS, r.letter_id)),
            "steering_starts_at_token": p["start"], "tokens_in_example": len(p["ids"]), "tail_tokens": tail,
            "hook_change_before_start_max_abs": before, "hook_error_after_start_relative": after}
    save_text(json.dumps(info, indent=2) + "\n", path)
    say(f"SR_PREFLIGHT letter mass {mass:.3f}; start={p['start']} of {len(p['ids'])} tokens, tail={tail}, hook error before={before:.2e} after={after:.2e}")
    if mass < 0.5:
        raise RuntimeError(f"the offered letters hold only {mass:.2f} of the probability at the answer slot: the prompt layout does not fit this model")
    tol = 1e-2 if str(next(r.model.parameters()).dtype) != "torch.float32" else 1e-4
    if before > tol or after > max(tol, 0.05):
        raise RuntimeError(f"the steering hook does not add exactly the vector after the instruction: {info}")


def _all_positions(r: Runner, seqs, layer: int, vec, start: int) -> np.ndarray:
    """Output of block `layer` at every position of one sequence, with or without the vector (a check, not a measurement)."""
    store = {}
    ids, mask, pos = r._batch(seqs, [start])
    with r.steer(layer, vec, 1.0):  # entered first, so the steering hook runs before the capture hook below
        h = r.blocks[layer].register_forward_hook(lambda m, a, o: store.__setitem__("x", (o[0] if isinstance(o, tuple) else o).float().cpu()))
        try:
            with r.torch.no_grad():
                r.model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1)
        finally:
            h.remove()
    return store["x"][0].numpy()


def stage_vectors(job: Job) -> None:
    if job.vecfile.exists():
        job.vectors_ready()
        return
    r = job.r
    sep = {}
    raw = {}
    letters: dict[str, list[dict]] = {}
    for b in job.keys:
        t0 = time.time()
        pool = job.beh[b]["pool"]
        if any("fixed" in it for it in pool):  # plumbing's relabelled sets: the letter is what is planted, so no balancing
            n = min(job.size["n_build"], len(pool))
            draws = S.draw_sets(len(pool), n, S.N_DRAWS, S.SEED_BUILD)
        else:  # as many A as B matching answers, so the letter just read cancels out of the mean difference
            draws = S.draw_sets_balanced(pool, job.size["n_build"], S.N_DRAWS, S.SEED_BUILD)
            n = len(draws[0])
        letters[b] = [{c: sum(pool[i]["match"] == c for i in d) for c in sorted({pool[i]["match"] for i in d})} for d in draws]
        member: dict[int, list[int]] = {}
        for k, d in enumerate(draws):
            for i in d:
                member.setdefault(i, []).append(k)
        used = sorted(member)
        sums = None
        step = max(1, r.batch // 2)
        for s in range(0, len(used), step):
            items = [pool[i] for i in used[s:s + step]]
            seqs = []
            for it in items:
                base = r.encode(S.ab_prompt(r.fam, it["question"], r.answer_open))
                seqs += [base + [r.letter_id[LETTERS.index(it["match"])]], base + [r.letter_id[LETTERS.index(it["other"])]]]
            acts = r.acts_last(seqs)
            diffs = acts[0::2] - acts[1::2]
            if sums is None:
                sums = np.zeros((S.N_DRAWS,) + diffs.shape[1:], dtype=np.float64)
            for j, i in enumerate(used[s:s + step]):
                for k in member[i]:
                    sums[k] += diffs[j]
        raw[b] = (sums / n).astype(np.float32)
        # held-out separation: project the test pairs' activations on draw 0's direction, layer by layer
        tests = job.beh[b]["test"]
        seqs = []
        for it in tests:
            base = r.encode(S.ab_prompt(r.fam, it["question"], r.answer_open))
            seqs += [base + [r.letter_id[LETTERS.index(it["match"])]], base + [r.letter_id[LETTERS.index(it["other"])]]]
        acts = r.acts_last(seqs)
        am, ao = acts[0::2], acts[1::2]
        u = S.unit(raw[b][0])
        proj_m, proj_o = np.einsum("nld,ld->ln", am, u), np.einsum("nld,ld->ln", ao, u)
        X = np.concatenate([am[:, job.star], ao[:, job.star]])
        X = X - X.mean(0)
        _, sv, vt = np.linalg.svd(X, full_matrices=False)
        coords = X @ vt[:2].T
        sep[b] = dict(proj_match=proj_m, proj_other=proj_o, pca_match=coords[:len(am)], pca_other=coords[len(am):],
                      pca_share=(sv[:2] ** 2 / (sv ** 2).sum()), resid_norm=np.linalg.norm(am, axis=-1).mean(0))
        say(f"SR_VECTORS {b} pairs per draw={n} draws={S.N_DRAWS} test={len(tests)} seconds={time.time() - t0:.0f}")
    job.raw = raw
    job.setup_scaled()
    job.vecfile.parent.mkdir(parents=True, exist_ok=True)
    np.savez(job.vecfile.with_suffix(".tmp.npz"), **{f"raw_{b}": v for b, v in raw.items()}, ref=job.ref)
    job.vecfile.with_suffix(".tmp.npz").replace(job.vecfile)
    job.dir.mkdir(parents=True, exist_ok=True)
    flat = {f"{b}__{k}": v for b, d in sep.items() for k, v in d.items()}
    np.savez(job.dir / "separation.npz", **flat, star_layer=job.star)
    save_text(json.dumps(letters, indent=1) + "\n", job.dir / "draw_letters.json")  # matching letters per building draw
    stab = [dict(behaviour=b, layer=L, cos_01=S.cosine(v[0, L], v[1, L]), cos_02=S.cosine(v[0, L], v[2, L]), cos_12=S.cosine(v[1, L], v[2, L]))
            for b, v in raw.items() for L in range(v.shape[1])]
    save_table(pd.DataFrame(stab), job.dir / "stability.csv")
    cross = [dict(layer=L, a=a, b=b, cos=S.cosine(raw[a][0, L], raw[b][0, L])) for L in range(job.r.n_layers) for a in job.keys for b in job.keys]
    save_table(pd.DataFrame(cross), job.dir / "vector_cosines.csv")
    say("SR_STAGE_DONE vectors")


def stage_dose(job: Job) -> None:
    path = job.dir / "dose.csv.gz"
    if path.exists():
        return
    job.vectors_ready()
    L, rows = job.star, []
    for b in job.keys:
        fixed = any("fixed" in it for it in job.beh[b]["test"])
        orders = ["orig"] if fixed else ["orig", "swap"]
        for order in orders:
            if not job.preps(b, order):
                continue
            rows += rows_for(job, b, order, "none", 0, L, 0.0, None)
            for m in job.size["mults"]:
                if m != 0:
                    rows += rows_for(job, b, order, "own", 0, L, m, job.scaled[b][0, L])
        for d in (1, 2):
            for m in job.size["mults"]:
                if m != 0:
                    rows += rows_for(job, b, "orig", "own", d, L, m, job.scaled[b][d, L])
        say(f"SR_DOSE {b} rows so far {len(rows)}")
        if job.expired():
            raise TimeoutError("deadline reached in the dose stage")
    save_table(pd.DataFrame(rows), path)
    say("SR_STAGE_DONE dose")


def stage_controls(job: Job) -> None:
    path = job.dir / "controls.csv.gz"
    if path.exists():
        return
    job.vectors_ready()
    L, rows = job.star, []
    for b in job.keys:
        for k in range(job.size["n_random"]):
            for m in job.size["rand_mults"]:
                rows += rows_for(job, b, "orig", f"random{k}", 0, L, m, job.randoms[k, L])
        for src in job.keys:
            if src != b:
                for m in job.size["cross_mults"]:
                    rows += rows_for(job, b, "orig", f"cross:{src}", 0, L, m, job.scaled[src][0, L])
        say(f"SR_CONTROLS {b} rows so far {len(rows)}")
        if job.expired():
            raise TimeoutError("deadline reached in the controls stage")
    save_table(pd.DataFrame(rows), path)
    say("SR_STAGE_DONE controls")


def stage_open(job: Job) -> None:
    path = job.private / "replies.jsonl.gz"
    if path.exists():
        return
    job.vectors_ready()
    L, recs = job.star, []
    for b in job.keys:
        qs = job.beh[b]["open"]
        preps = [job.r.prepare({"id": q["id"], "question": q["question"], "letters": ["A", "B"], "match": "A", "other": "B"}, S.open_prompt) for q in qs]
        for m in S.MULTS_OPEN:
            texts = job.r.generate(preps, L, job.scaled[b][0, L], m, job.size["gen_tokens"])
            recs += [dict(behaviour=b, q_id=q["id"], question=q["question"], mult=m, reply=t) for q, t in zip(qs, texts)]
        say(f"SR_OPEN {b} replies so far {len(recs)}")
        if job.expired():
            raise TimeoutError("deadline reached in the open stage")
    job.private.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with gzip.open(tmp, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    tmp.replace(path)
    say("SR_STAGE_DONE open")


def stage_loss(job: Job) -> None:
    path = job.dir / "loss.csv.gz"
    if path.exists():
        return
    job.vectors_ready()
    texts = S.ordinary_text(job.raw_dir, job.size["n_text"])
    L, rows = job.star, []
    for b in job.keys:
        for m in job.size["mults"]:
            nll = job.r.nll([t["text"] for t in texts], L, job.scaled[b][0, L], m)
            rows += [dict(behaviour=b, mult=m, text_id=t["id"], nll=float(x)) for t, x in zip(texts, nll)]
        if job.expired():
            raise TimeoutError("deadline reached in the loss stage")
    save_table(pd.DataFrame(rows), path)
    say("SR_STAGE_DONE loss")


def sweep_order(n_layers: int, star: int) -> list[int]:
    """Layers in the order they are swept: the chosen layer, then a spread, then the rest, so a stop leaves a spread."""
    first = [star] + [round(n_layers * f) for f in (0.3, 0.55, 0.15, 0.7, 0.4, 0.85, 0.05, 0.95)]
    seen, order = set(), []
    for L in first + list(range(n_layers)):
        if 0 <= L < n_layers and L not in seen:
            seen.add(L)
            order.append(L)
    return order


def stage_sweep(job: Job) -> None:
    final = job.dir / "sweep.csv.gz"
    if final.exists():
        return
    job.vectors_ready()
    parts = job.dir / "sweep_parts"
    for L in sweep_order(job.r.n_layers, job.star)[:job.size["sweep_max"]]:
        part = parts / f"layer_{L:02d}.csv.gz"
        if part.exists():
            continue
        if job.expired():
            say(f"SR_SWEEP_STOPPED at layer {L}: deadline")
            break
        rows = []
        for b in job.keys:
            for m in (-1.0, 1.0):
                rows += rows_for(job, b, "orig", "own", 0, L, m, job.scaled[b][0, L])
        save_table(pd.DataFrame(rows), part)
        say(f"SR_SWEEP layer {L} done")
    files = sorted(parts.glob("layer_*.csv.gz"))
    if files:
        save_table(pd.concat([pd.read_csv(f) for f in files]), final)
        say(f"SR_STAGE_DONE sweep layers={len(files)} of {job.r.n_layers}")
        if len(files) == len(sweep_order(job.r.n_layers, job.star)[:job.size["sweep_max"]]) == job.r.n_layers:  # complete: the per-layer parts are no longer needed
            import shutil
            shutil.rmtree(parts)


STAGES = [("preflight", stage_preflight), ("vectors", stage_vectors), ("dose", stage_dose), ("controls", stage_controls),
          ("open", stage_open), ("loss", stage_loss), ("sweep", stage_sweep)]


def file_manifest(folder: Path) -> dict:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file() and not p.name.endswith(".part")}


def run_mode(args) -> tuple[str, str, str, bool]:
    """(model, size name, tag, CPU only). --plumbing and --smoke use the small model on the CPU; --pilot keeps the real
    model and the GPU at smoke size, under its own tag, so it can never be taken for (or overwrite) the full run."""
    if args.plumbing or args.smoke:
        prefix = "plumbing/" if args.plumbing else "smoke/"
        return PLUMBING_MODEL, "plumbing" if args.plumbing else "smoke", prefix + PLUMBING_MODEL.split("/")[-1].lower(), True
    if args.pilot:
        return args.model, "smoke", "pilot/" + args.model.split("/")[-1].lower(), False
    return args.model, "full", args.model.split("/")[-1].lower(), False


def model_revision(model_id: str) -> str | None:
    """The commit of the cached snapshot the model was loaded from (a cache lookup, no network)."""
    try:
        from huggingface_hub import try_to_load_from_cache
        hit = try_to_load_from_cache(model_id, "config.json")
        return Path(hit).parent.name if isinstance(hit, str) else None
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plumbing", action="store_true", help="CPU, Qwen2.5-0.5B-Instruct, about 20 pairs; writes to data/08/plumbing/")
    ap.add_argument("--model", default="meta-llama/Llama-2-7b-chat-hf")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--raw", type=Path, default=ROOT / "data/08/raw")
    ap.add_argument("--deadline-s", type=float, default=None, help="stop starting new work after this many seconds")
    ap.add_argument("--stages", default=",".join(n for n, _ in STAGES))
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="the real question sets at toy size on CPU, to check the real-run path; writes under <out>/smoke/")
    ap.add_argument("--pilot", action="store_true", help="the real model on the GPU at smoke size (the pilot pod); writes under <out>/pilot/")
    args = ap.parse_args(argv)
    t0 = time.time()
    args.model, size_name, tag, cpu_only = run_mode(args)
    if cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    if cpu_only:
        torch.set_num_threads(min(4, os.cpu_count() or 4))
    if args.require_cuda and not torch.cuda.is_available():
        say("SR_NO_CUDA")
        return 3
    size = SIZES[size_name]
    device = "cuda" if torch.cuda.is_available() and not cpu_only else "cpu"
    out = args.out or ROOT / "data/08"
    S.check_raw(args.raw)
    runner = Runner.load(args.model, device, size["batch"], "float32" if device == "cpu" else "bfloat16")
    runner.batch = size["batch"]
    job = Job(runner, build_behaviours(args.raw, args.plumbing, size), size, tag, out, t0 + args.deadline_s if args.deadline_s else None, args.plumbing, args.raw)
    say(f"SR_START model={args.model} device={device} layers={runner.n_layers} star_layer={job.star} tag={tag}")
    wanted = args.stages.split(",")
    status = 0
    for name, fn in STAGES:
        if name not in wanted:
            continue
        s0 = time.time()
        try:
            fn(job)
        except TimeoutError as e:
            say(f"SR_STOPPED {name}: {e}")
            status = 4
            break
        say(f"SR_STAGE {name} {time.time() - s0:.0f}s")
    meta = {"model": args.model, "tag": tag, "device": device, "machine": "RunPod" if os.environ.get("RUNPOD_POD_ID") else "local machine",
            "torch": torch.__version__, "seconds": round(time.time() - t0), "stages": wanted, "plumbing": args.plumbing, "pilot": args.pilot,
            "model_revision": model_revision(args.model), "star_layer": job.star,
            "n_layers": runner.n_layers, "sizes": {k: v for k, v in size.items()}, "caa_commit": S.CAA_COMMIT,
            "dtype": str(next(runner.model.parameters()).dtype), "status": status,
            "n_test": {b: len(v["test"]) for b, v in job.beh.items()}, "run_date": time.strftime("%Y-%m-%d", time.gmtime())}
    try:
        import transformers
        meta["transformers"] = transformers.__version__
    except ImportError:
        pass
    if torch.cuda.is_available() and device == "cuda":
        meta["gpu"] = torch.cuda.get_device_name(0)
    job.dir.mkdir(parents=True, exist_ok=True)
    save_text(json.dumps(meta, indent=2) + "\n", job.dir / "meta.json")
    say(f"SR_COLLECT_DONE status={status} seconds={time.time() - t0:.0f}")
    return status


if __name__ == "__main__":
    sys.exit(main())
