"""The paper's four word forms, mapped to a vocabulary with a leading-space marker (needs the `concepts` extra)."""
import pytest

pytest.importorskip("inflect")
from studies.wordnet30 import lemma_token_fn, word_forms  # noqa: E402


def test_four_forms_and_only_single_tokens_count():
    import inflect
    assert word_forms("Dog", inflect.engine()) == ["dog", "Dog", "dogs", "Dogs"]
    vocab = {"▁dog": 5, "▁Dog": 6, "▁dogs": 7, "▁Dogs": 8, "▁fox": 9, "▁foxes": 10}      # "Foxes" is not one token here
    f = lemma_token_fn(vocab, "▁")
    assert f("dog") == [5, 6, 7, 8]
    assert f("fox") == [9, 10]
    assert f("cat") == []
    assert lemma_token_fn({"Ġdog": 1}, "Ġ")("dog") == [1]
