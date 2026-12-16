from __future__ import annotations

from functools import lru_cache
from typing import Any, Protocol


class Tokenizer(Protocol):
    """Minimal tokenizer contract needed for token-aware chunking."""

    name: str

    def count(self, text: str) -> int:
        """Return the number of tokens in ``text``."""
        ...

    def split(self, text: str) -> list[str]:
        """Split ``text`` into ordered token strings."""
        ...

    def join(self, tokens: list[str]) -> str:
        """Rebuild readable text from token strings."""
        ...


class WordTokenizer:
    """Deterministic whitespace tokenizer for offline runs and tests."""

    name = "words"

    def count(self, text: str) -> int:
        return len(text.split())

    def split(self, text: str) -> list[str]:
        return text.split()

    def join(self, tokens: list[str]) -> str:
        return " ".join(tokens)


class HuggingFaceTokenizer:
    """Tokenizer of the embedding model, so chunk tokens match embed tokens."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.name = model_name
        self._tokenizer: Any = None

    def _get(self) -> Any:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            candidates = [self.model_name]
            if "/" not in self.model_name:
                candidates.append(f"sentence-transformers/{self.model_name}")
            last_error: Exception | None = None
            for candidate in candidates:
                try:
                    self._tokenizer = AutoTokenizer.from_pretrained(candidate)
                    break
                except Exception as error:  # noqa: BLE001 - try next candidate
                    last_error = error
            if self._tokenizer is None:
                raise RuntimeError(
                    f"Could not load tokenizer for '{self.model_name}': "
                    f"{last_error}"
                )
        return self._tokenizer

    def count(self, text: str) -> int:
        if not text.strip():
            return 0
        return len(self.split(text))

    def split(self, text: str) -> list[str]:
        if not text.strip():
            return []
        return list(self._get().tokenize(text))

    def join(self, tokens: list[str]) -> str:
        if not tokens:
            return ""
        return self._get().convert_tokens_to_string(tokens).strip()


WORD_TOKENIZER = WordTokenizer()


@lru_cache(maxsize=4)
def _cached_hf_tokenizer(model_name: str) -> HuggingFaceTokenizer:
    return HuggingFaceTokenizer(model_name)


def get_default_tokenizer(kind: str | None = None) -> Tokenizer:
    """
    Resolve a tokenizer from configuration.

    ``words`` keeps CI and offline runs dependency-free; anything else is
    treated as a Hugging Face model name, with ``embedding`` meaning the
    embedding model configured for the index.
    """
    if kind is None:
        from researchiq.config import settings

        kind = settings.chunk_tokenizer

    value = kind.strip()
    lowered = value.lower()
    if lowered in {"words", "word", "whitespace"}:
        return WORD_TOKENIZER
    if lowered in {"", "embedding", "hf", "auto"}:
        from researchiq.config import settings

        value = settings.embedding_model_name
    return _cached_hf_tokenizer(value)
