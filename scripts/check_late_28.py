"""Check for notebook 28: the random-token losses between step 100,000 and step 143,000, where the grid has no checkpoint.

Loads pythia-70m and pythia-160m at steps 100,000 to 143,000 (every 10,000, plus 143,000) exactly as the collector does
(common.pythia.load_pythia), runs the 200 frozen repeated sequences through the collector's own run(), and records the mean loss on
the first and second copy, and the size (Frobenius norm) of the final layer-norm gain and of the output (unembedding) matrix. It also
confirms that `step143000` and `main` hold the same weights. CPU is enough (about 4 GB of downloads, each checkpoint deleted after use).

  uv run python -m scripts.check_late_28      ->  data/28/late_check.json
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from common.pythia import delete_checkpoint, load_pythia
from studies.collect28 import HALF, load_sequences, rep_ids, run

ROOT = Path(__file__).resolve().parents[1]
STEPS = (100000, 110000, 120000, 130000, 140000, 143000)


def main() -> dict:
    torch.set_num_threads(4)
    rep, _ = rep_ids(load_sequences())
    out: dict = {"n_seq": len(rep), "steps": list(STEPS), "sizes": {}}
    for size in ("70m", "160m"):
        rows = []
        for step in STEPS:
            model, _tok = load_pythia(size, step, "cpu")
            L = run(model, rep, want="loss").numpy()
            rows.append({"step": step, "loss_first": float(L[:, 1:HALF].mean()), "loss_rep": float(L[:, HALF + 1:].mean()),
                         "final_ln_gain_norm": float(model.gpt_neox.final_layer_norm.weight.norm()),
                         "unembed_norm": float(model.lm_head.weight.norm())})
            print(size, rows[-1], flush=True)
            if step == 143000:
                from transformers import AutoModelForCausalLM
                main_model = AutoModelForCausalLM.from_pretrained(f"EleutherAI/pythia-{size}", revision="main", dtype=torch.float32)
                a, b = model.state_dict(), main_model.state_dict()
                out.setdefault("step143000_equals_main", {})[size] = max(float((a[k] - b[k]).abs().max()) for k in a if k in b) == 0.0
                del main_model
            del model
            delete_checkpoint(size, step)
        out["sizes"][size] = rows
    (ROOT / "data" / "28" / "late_check.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    main()
