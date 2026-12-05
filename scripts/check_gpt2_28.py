"""Known-answer check for notebook 28's scores: on GPT-2 small, the induction heads people found (5.1, 5.5, 6.9, 7.2, 7.10, from
memory, Check) should rank near the top by prefix matching on repeated random tokens. Writes data/28/gpt2_check.json.

  uv run python -m scripts.check_gpt2_28
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from studies import collect28 as c

ROOT = Path(__file__).resolve().parents[1]
KNOWN = ["5.1", "5.5", "6.9", "7.2", "7.10"]


def main(n_seq: int = 100) -> dict:
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager", dtype=torch.float32).eval()
    seqs = c.load_sequences()
    rep, _ = c.rep_ids(seqs, bos=50256)
    rep = rep[:n_seq]
    n_layers, n_heads, _ = c.head_dims(model)
    parts = [[] for _ in range(n_layers)]
    c.run(model, rep, on_attn=lambda l, w, b: parts[l].append(c.prefix_match_score(w.float())), batch=20)
    score = np.concatenate([torch.cat(p).numpy() for p in parts], 1).mean(0)
    order = np.argsort(-score)
    rank = {f"{i // n_heads}.{i % n_heads}": r + 1 for r, i in enumerate(order)}
    res = {"model": "gpt2", "n_seq": n_seq, "top10": [{"head": f"{i // n_heads}.{i % n_heads}", "score": float(score[i])} for i in order[:10]],
           "known_heads_rank": {h: rank[h] for h in KNOWN}, "known_in_top10": sum(rank[h] <= 10 for h in KNOWN)}
    out = ROOT / "data" / "28"
    out.mkdir(parents=True, exist_ok=True)
    (out / "gpt2_check.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["known_heads_rank"]), res["top10"][:3])
    return res


if __name__ == "__main__":
    main()
