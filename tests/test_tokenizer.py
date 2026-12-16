import pytest

from researchiq.ingestion.tokenizer import (
    WordTokenizer,
    get_default_tokenizer,
)


def test_word_tokenizer_counts_splits_and_joins() -> None:
    tokenizer = WordTokenizer()
    text = "  Alpha beta\n gamma "

    assert tokenizer.count(text) == 3
    assert tokenizer.count("   ") == 0
    tokens = tokenizer.split(text)
    assert tokens == ["Alpha", "beta", "gamma"]
    assert tokenizer.join(tokens) == "Alpha beta gamma"


def test_get_default_tokenizer_resolves_words_alias() -> None:
    tokenizer = get_default_tokenizer("words")
    assert isinstance(tokenizer, WordTokenizer)
    assert get_default_tokenizer("whitespace") is tokenizer


def test_get_default_tokenizer_returns_cached_hf_tokenizer() -> None:
    first = get_default_tokenizer("fake/model-name")
    second = get_default_tokenizer("fake/model-name")

    # Same cached wrapper; the underlying model is loaded lazily.
    assert first is second
    assert first.name == "fake/model-name"


def test_word_tokenizer_raises_nothing_on_empty_join() -> None:
    assert WordTokenizer().join([]) == ""
