"""Peak GPU memory of notebook 33's scoring on pythia-1.4b in float32, at the collector's own batch rule.

Random weights built from the model's config (memory does not depend on the values, and nothing is downloaded). One T1 batch at
L = 16 and one T2 batch, each at the batch size `collect33.batch_sizes` picks for a model with this hidden size. Prints the peak GPU
memory and FITS or DOES NOT FIT against 10 GB.

  From the worktree root, run: flock /tmp/gpu.lock env OMP_NUM_THREADS=4 uv run --extra model python -m scripts.memtest_33_f32
"""
from __future__ import annotations

import sys

import numpy as np
import torch

LIMIT_GB = 10.0


def main() -> int:
    if not torch.cuda.is_available():
        print("STOPPED: no CUDA device")
        return 1
    from transformers import AutoConfig, AutoModelForCausalLM
    from studies import collect33 as c

    cfg = AutoConfig.from_pretrained("EleutherAI/pythia-1.4b")
    with torch.device("cuda"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="eager").eval()
    b1, b2 = c.batch_sizes(model)
    it = c.load_items()
    torch.cuda.reset_peak_memory_stats()
    weights = torch.cuda.memory_allocated() / 1e9
    with torch.no_grad():
        c.answer_logprobs(model, list(it["t1_prompt_16"][:b1]), list(it["t1_answer_16"][:b1]), batch=b1)
        n2 = b2
        p2 = [it["t2_prompt_ids"][i, :it["t2_prompt_len"][i]] for i in range(n2)]
        a2 = [it["t2_answer_ids"][i, :it["t2_answer_len"][i]] for i in range(n2)]
        c.answer_logprobs(model, p2, a2, batch=b2)
    peak = torch.cuda.max_memory_allocated() / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"batches T1 {b1}, T2 {b2}; weights {weights:.2f} GB; peak {peak:.2f} GB; card {total:.1f} GB; limit {LIMIT_GB:.0f} GB")
    print("FITS" if peak < LIMIT_GB else "DOES NOT FIT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
