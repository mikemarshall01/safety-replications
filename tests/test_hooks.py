"""Known-answer tests for common/hooks.py on a tiny random model built here (4 blocks, width 32, 50 words; no download).

Two tests marked `gpu` load cached real models on the CPU and are run by hand:
  uv run --extra model pytest -q -m gpu tests/test_hooks.py -k qwen05
  uv run --extra model pytest -q -m gpu tests/test_hooks.py -k gemma
"""
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from common import hooks as H  # noqa: E402

LAYERS, WIDTH, VOCAB = 4, 32, 50
TEXTS = ["w1 w2 w3 w4 w5 w6 w7", "w8 w9", "w10 w11 w12 w13"]   # three lengths, so every batch is padded
ATOL = 1e-5


def _tiny_tokenizer():
    """A 50-word word-level tokenizer that puts a start token [BOS] in front of a text, as Gemma's does."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    words = ["[PAD]", "[BOS]", "[UNK]", "."] + [f"w{i}" for i in range(VOCAB - 4)]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()   # splits "w5." into "w5" and "."
    t.post_processor = processors.TemplateProcessing(single="[BOS] $A", special_tokens=[("[BOS]", 1)])
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="[BOS]", pad_token="[PAD]", unk_token="[UNK]")
    tok.padding_side = "left"
    return tok


def _tiny_model():
    """A random Qwen2-style causal model. initializer_range 0.1 keeps float32 error near 1e-7 while the outputs
    still depend on context and position."""
    from transformers import AutoModelForCausalLM, Qwen2Config
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=WIDTH, intermediate_size=64, num_hidden_layers=LAYERS, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64, initializer_range=0.1, pad_token_id=0, bos_token_id=1,
                      eos_token_id=None)
    return AutoModelForCausalLM.from_config(cfg).eval()


@pytest.fixture(scope="module")
def tiny():
    return _tiny_model(), _tiny_tokenizer()


@pytest.fixture(scope="module")
def e():
    return np.random.default_rng(1).normal(size=WIDTH)


def _alone(model, tok, text: str):
    """Hidden states of one text run alone, with no padding: the reference every batched read must match."""
    with torch.no_grad():
        return model(input_ids=torch.tensor([H._encode(tok, text)]), output_hidden_states=True).hidden_states


def _check_reads_match_hidden_states(model, tok, texts, atol, rtol=0.0):
    """read_last against output_hidden_states[l + 1] at each row's last token, each row run alone. transformers returns
    the last entry after the final norm, so the last block is compared with the block's own output, read by a hook."""
    acts = H.read_last(model, tok, texts, batch=2)   # batches of 2 and 1: padded and unpadded
    n_layers = len(H.blocks(model))
    assert acts.shape == (len(texts), n_layers, H._width(model)) and acts.dtype == np.float32
    for i, text in enumerate(texts):
        hs = _alone(model, tok, text)
        for layer in range(n_layers - 1):
            np.testing.assert_allclose(acts[i, layer], hs[layer + 1][0, -1].float().numpy(), rtol=rtol, atol=atol)
        last = _full_outputs(model, H._encode(tok, text))[-1, -1]
        np.testing.assert_allclose(acts[i, -1], last, rtol=rtol, atol=atol)


def _check_add_vector_shifts_layer_2(model, tok, texts, e, atol, rtol=0.0):
    base = H.read_last(model, tok, texts)
    expected = base[:, 2] + e
    with H.add_vector(model, 2, e):
        steered = H.read_last(model, tok, texts)
    np.testing.assert_allclose(steered[:, 2], expected, rtol=rtol, atol=atol)
    np.testing.assert_allclose(steered[:, :2], base[:, :2], rtol=rtol, atol=atol)


def test_read_last_matches_hidden_states_for_rows_of_different_lengths(tiny):
    """Catches a layer off by one, right padding (the last position would be a pad) and padding that changes a row."""
    model, tok = tiny
    _check_reads_match_hidden_states(model, tok, TEXTS, ATOL)


def test_add_vector_shifts_its_layer_and_leaves_earlier_ones(tiny, e):
    """Catches the vector added at the wrong block, or read from the block before it."""
    model, tok = tiny
    _check_add_vector_shifts_layer_2(model, tok, TEXTS, e, ATOL)


def test_hook_is_removed_on_close_and_after_an_exception(tiny, e):
    """Catches a hook left registered, which would steer every later read."""
    model, tok = tiny
    expected = H.read_last(model, tok, TEXTS)
    with H.add_vector(model, 2, e):
        pass
    np.testing.assert_allclose(H.read_last(model, tok, TEXTS), expected, rtol=0, atol=ATOL)
    with pytest.raises(RuntimeError, match="inside"):
        with H.add_vector(model, 2, e):
            raise RuntimeError("raised inside the context")
    np.testing.assert_allclose(H.read_last(model, tok, TEXTS), expected, rtol=0, atol=ATOL)


def test_start_leaves_earlier_positions_and_shifts_later_ones(tiny, e):
    """Catches `start` ignored: positions 0 to 2 must be untouched, positions 3 on shifted by e."""
    model, tok = tiny
    ids = torch.tensor([H._encode(tok, "w1 w2 w3 w4 w5"), H._encode(tok, "w6 w7 w8 w9 w10")])
    with torch.no_grad():
        base = model(input_ids=ids, output_hidden_states=True).hidden_states[3].numpy()   # block 2's output
    expected = base.copy()
    expected[:, 3:] += e
    with H.add_vector(model, 2, e, start=3), torch.no_grad():
        got = model(input_ids=ids, output_hidden_states=True).hidden_states[3].numpy()
    np.testing.assert_allclose(got, expected, rtol=0, atol=ATOL)


def test_start_with_rows_of_unequal_length_raises(tiny, e):
    """Catches `start` placed by padded index, which would steer a different token in each row."""
    model, tok = tiny
    with pytest.raises(ValueError, match="same length"):
        with H.add_vector(model, 2, e, start=3):
            H.read_last(model, tok, TEXTS)


def test_greedy_generation_with_a_cache_is_steered_at_every_new_token(tiny, e):
    """Catches a vector dropped from the tokens generated one at a time on top of a key-value cache: the cached
    run must match a run that recomputes every position, and a large vector must change the tokens."""
    model, tok = tiny
    ids = torch.tensor([H._encode(tok, "w1 w2 w3 w4")])

    def greedy(cache: bool):
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=8, do_sample=False,
                                 use_cache=cache, pad_token_id=0)
        return out[0, ids.shape[1]:].tolist()

    base = greedy(True)
    with H.add_vector(model, 2, np.zeros(WIDTH)):
        assert greedy(True) == base
    with H.add_vector(model, 2, 20 * e):
        steered, recomputed = greedy(True), greedy(False)
    assert steered != base
    assert steered == recomputed


def test_positions_steered_into_a_cache_stay_steered(tiny, e):
    """Catches a cache that forgets the vector once the context closes: a passage fed while the vector was open must
    still change what comes after it."""
    model, tok = tiny
    ids = H._encode(tok, "w1 w2 w3 w4 w5 w6 w7 w8")
    _, plain_cache = H.step(model, ids[:5])
    with H.add_vector(model, 2, 5 * e):
        _, steered_cache = H.step(model, ids[:5])
    plain, _ = H.step(model, ids[5:], plain_cache)
    after, _ = H.step(model, ids[5:], steered_cache)
    assert np.abs(after - plain).max() > 1e-3


def _full_outputs(model, ids: list[int]) -> np.ndarray:
    """[positions, layers, d]: every block's output at every position, recorded by the test's own hooks."""
    store = {}
    handles = [b.register_forward_hook(lambda m, a, o, i=i: store.__setitem__(i, H._out(o)[0].float().numpy()))
               for i, b in enumerate(H.blocks(model))]
    try:
        with torch.no_grad():
            model(input_ids=torch.tensor([ids]))
    finally:
        for h in handles:
            h.remove()
    return np.stack([store[i] for i in range(len(store))], axis=1)


def test_read_mean_averages_over_the_reply_only(tiny):
    """Catches the mean taken over prompt and reply together, and `max_reply_tokens` ignored."""
    model, tok = tiny
    prompts, replies = ["w1 w2 w3", "w4 w5"], ["w6 w7 w8 w9", "w10 w11 w12"]
    expected_all, expected_two = [], []
    for p, r in zip(prompts, replies):
        head, tail = H._encode(tok, p), tok(r, add_special_tokens=False)["input_ids"]
        full = _full_outputs(model, head + tail)
        expected_all.append(full[len(head):].mean(0))
        expected_two.append(full[len(head):len(head) + 2].mean(0))
    np.testing.assert_allclose(H.read_mean(model, tok, prompts, replies), np.stack(expected_all), rtol=0, atol=ATOL)
    np.testing.assert_allclose(H.read_mean(model, tok, prompts, replies, max_reply_tokens=2), np.stack(expected_two),
                               rtol=0, atol=ATOL)


def test_next_token_logits_equal_a_plain_forward_pass(tiny):
    """Catches logits read at a pad or at the wrong position, and the wrong token columns."""
    model, tok = tiny
    token_ids = [5, 9, 3]
    expected = []
    for text in TEXTS:
        with torch.no_grad():
            expected.append(model(input_ids=torch.tensor([H._encode(tok, text)])).logits[0, -1, token_ids].double().numpy())
    got = H.next_token_logits(model, tok, TEXTS, token_ids, batch=2)
    assert got.shape == (3, 3) and got.dtype == np.float64
    np.testing.assert_allclose(got, np.stack(expected), rtol=0, atol=ATOL)


def test_single_token_id_and_a_word_split_in_two(tiny):
    """Catches a word read by its first piece when the tokenizer splits it."""
    _, tok = tiny
    expected = tok.convert_tokens_to_ids("w5")
    assert H.single_token_id(tok, "w1 ", "w5") == expected
    with pytest.raises(ValueError):
        H.single_token_id(tok, "w1 ", "w5.")   # "w5" and "."


def test_a_text_that_starts_with_the_start_token_gets_no_second_one(tiny):
    """Catches a doubled start token on a string whose chat template already wrote one."""
    _, tok = tiny
    expected = [1, 5, 6]
    assert H._encode(tok, "[BOS] w1 w2") == expected
    assert H._encode(tok, "w1 w2") == expected


@pytest.mark.parametrize("layer, width", [(4, WIDTH), (-1, WIDTH), (2, WIDTH - 1)])
def test_bad_layer_or_vector_raises_before_any_pass(tiny, layer, width):
    """Catches a layer outside the model, or a vector of the wrong width, found only after a forward pass."""
    model, tok = tiny
    passes = []
    h = model.register_forward_pre_hook(lambda m, a: passes.append(1))
    try:
        with pytest.raises(ValueError):
            with H.add_vector(model, layer, np.ones(width)):
                H.read_last(model, tok, TEXTS)
    finally:
        h.remove()
    assert passes == []


def test_step_in_two_parts_equals_one_and_leaves_the_cache_it_was_given(tiny):
    """Catches `step` extending the caller's cache in place, which would break two continuations from one point."""
    model, tok = tiny
    ids = H._encode(tok, "w1 w2 w3 w4 w5 w6 w7 w8 w9")
    expected, _ = H.step(model, ids)
    _, first = H.step(model, ids[:5])
    two, _ = H.step(model, ids[5:], first)
    np.testing.assert_allclose(two, expected, rtol=0, atol=1e-4)
    again, _ = H.step(model, ids[5:], copy.deepcopy(first))
    np.testing.assert_allclose(again, two, rtol=0, atol=0)
    assert first.get_seq_length() == 5


def _recorder(store: list):
    return lambda m, a, o: store.append(H._out(o)[0].detach().clone())


def test_sample_is_seeded_feeds_every_token_and_steers_each_one(tiny, e):
    """Catches the last sampled token not fed, a vector missing from sampled tokens, and `sample` changing the cache
    it was given."""
    model, tok = tiny
    prompt = H._encode(tok, "w1 w2 w3 w4")
    logits, cache = H.step(model, prompt)
    a, _, _ = H.sample(model, logits, cache, n=6, seed=3, stop=())
    b, _, _ = H.sample(model, logits, cache, n=6, seed=3, stop=())
    assert len(a) == 6 and a == b
    pre, post = [], []   # block 2's output before and after the vector's hook, at each position it computes
    blk = H.blocks(model)[2]
    with H.add_vector(model, 2, e, start=len(prompt)):
        handles = [blk.register_forward_hook(_recorder(pre), prepend=True), blk.register_forward_hook(_recorder(post))]
        try:
            ids, last, own = H.sample(model, logits, cache, n=6, seed=3, stop=())
        finally:
            for h in handles:
                h.remove()
        next_logits, _ = H.step(model, [7], own)
        with torch.no_grad():   # the same positions steered: those from len(prompt) on
            expected = model(input_ids=torch.tensor([prompt + ids + [7]])).logits[0, -1].double().numpy()
    diffs = [(q - p).numpy()[t] for p, q in zip(pre, post) for t in range(p.shape[0])]
    assert len(diffs) == 6 and all(np.allclose(d, e, rtol=0, atol=ATOL) for d in diffs)
    assert own.get_seq_length() == len(prompt) + 6
    np.testing.assert_allclose(next_logits, expected, rtol=0, atol=1e-4)
    after, _ = H.step(model, [7], cache)
    before, _ = H.step(model, [7], H.step(model, prompt)[1])
    np.testing.assert_allclose(after, before, rtol=0, atol=0)


def test_sample_never_feeds_or_returns_a_stop_token(tiny):
    """Catches a stop token returned, or fed into the cache."""
    model, tok = tiny
    prompt = H._encode(tok, "w1 w2 w3")
    _, cache = H.step(model, prompt)
    expected, _ = H.step(model, [7], cache)
    logits = np.full(VOCAB, -1e9)
    logits[3] = 0.0   # all the weight on the stop token
    ids, out_logits, out_cache = H.sample(model, logits, cache, n=6, seed=0, stop=(3,))
    assert ids == []
    np.testing.assert_array_equal(out_logits, logits)
    assert out_cache.get_seq_length() == len(prompt) and out_cache is not cache
    np.testing.assert_allclose(H.step(model, [7], out_cache)[0], expected, rtol=0, atol=0)
    np.testing.assert_allclose(H.step(model, [7], cache)[0], expected, rtol=0, atol=0)


def test_a_peft_wrapped_model_is_read_and_steered(tiny, e):
    """Catches `blocks` failing on, or missing the adapter of, a LoRA-wrapped model."""
    peft = pytest.importorskip("peft")
    base, tok = _tiny_model(), tiny[1]
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
    model = peft.get_peft_model(base, cfg).eval()   # random adapter weights, so the adapter changes every output
    _check_reads_match_hidden_states(model, tok, TEXTS, ATOL)
    _check_add_vector_shifts_layer_2(model, tok, TEXTS, e, ATOL)


QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
GEMMA = "google/gemma-2-2b-it"


@pytest.mark.gpu
def test_qwen05_reads_and_steering_on_the_real_model():
    """On the cached Qwen2.5 0.5B (CPU, float32): reads match the hidden states, and the vector shifts block 2 only.
    Catches anything the tiny model's config hides, such as a block that returns a tuple."""
    torch.set_num_threads(4)
    model, tok = H.load(QWEN, dtype="float32", device="cpu")
    texts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
             for q in ("Name a colour.", "What is the capital city of France, in one word?")]
    width = H._width(model)
    # Real activations reach the tens and hundreds, where float32 itself differs by more than 1e-5 between a padded
    # batch and a row alone; so 1e-5 is applied relative to each value as well as absolutely.
    _check_reads_match_hidden_states(model, tok, texts, 1e-5, rtol=1e-5)
    _check_add_vector_shifts_layer_2(model, tok, texts, np.random.default_rng(1).normal(size=width), 1e-5, rtol=1e-5)


@pytest.mark.gpu
def test_gemma_cache_continues_in_two_parts_and_copies_independently():
    """On the cached Gemma 2 2B (CPU, float32) with made-up ids: two `step` calls equal one, and a deep copy of the
    cache continues on its own. Catches a cache class that `step` or `copy.deepcopy` mishandles."""
    torch.set_num_threads(4)
    model, tok = H.load(GEMMA, dtype="float32", device="cpu")
    ids = [tok.bos_token_id] + list(range(1000, 1011))
    expected, _ = H.step(model, ids)
    _, first = H.step(model, ids[:5])
    other, _ = H.step(model, list(range(2000, 2004)), copy.deepcopy(first))
    two, _ = H.step(model, ids[5:], first)
    np.testing.assert_allclose(two, expected, rtol=0, atol=1e-3)
    assert np.abs(other - two).max() > 1e-3
