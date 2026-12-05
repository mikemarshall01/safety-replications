"""Peak GPU memory of 33's scoring on pythia-2.8b in fp16 (random weights; memory does not depend on the values).

Run on the PC under the GPU lock:  flock /tmp/gpu.lock uv run pytest tests/test_33_memory.py -m gpu -s
"""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.gpu


def test_t1_l16_batch50_and_t3_fit_the_3080():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from transformers import AutoConfig, AutoModelForCausalLM
    from studies import collect33 as c

    cfg = AutoConfig.from_pretrained("EleutherAI/pythia-2.8b")
    with torch.device("cuda"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float16, attn_implementation="eager").eval()
    it = c.load_items()
    torch.cuda.reset_peak_memory_stats()
    w = torch.cuda.memory_allocated() / 1e9
    with torch.no_grad():
        c.answer_logprobs(model, list(it["t1_prompt_16"][:100]), list(it["t1_answer_16"][:100]), batch=c.batch_sizes(model)[0])
        p3 = [it["t3_prompt_ids"][i, :it["t3_prompt_len"][i]] for i in range(50)]
        c.answer_logprobs(model, p3, [np.array([int(it["t3_letter_ids"][0])])] * 50, batch=c.batch_sizes(model)[1], with_logp_all=True)
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"weights {w:.2f} GB, peak {peak:.2f} GB, total {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    assert peak < 7.5
