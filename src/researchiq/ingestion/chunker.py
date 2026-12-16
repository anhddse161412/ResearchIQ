from __future__ import annotations

import hashlib
import re
from typing import Any

from researchiq.ingestion.tokenizer import Tokenizer

CHUNKER_VERSION = 2

DEFAULT_TARGET_TOKENS = 350
DEFAULT_MAX_TOKENS = 500
DEFAULT_OVERLAP_TOKENS = 50

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def make_chunk_id(document_id: str, chunk_index: int, text: str) -> str:
    """Hash includes the chunker version so algorithm changes invalidate ids."""
    payload = (
        f"v{CHUNKER_VERSION}|{document_id}|{chunk_index}|{text}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def chunker_config(
    tokenizer: Tokenizer,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> dict[str, Any]:
    return {
        "chunker_version": CHUNKER_VERSION,
        "tokenizer": tokenizer.name,
        "target_tokens": target_tokens,
        "max_tokens": max_tokens,
        "overlap_tokens": overlap_tokens,
    }


def split_into_paragraphs(text: str) -> list[str]:
    paragraphs = re.split(r"\n\s*\n", text)
    return [paragraph.strip() for paragraph in paragraphs if paragraph.strip()]


def _split_long_sentence(
    sentence: str, tokenizer: Tokenizer, max_tokens: int
) -> list[str]:
    tokens = tokenizer.split(sentence)
    return [
        tokenizer.join(tokens[start : start + max_tokens])
        for start in range(0, len(tokens), max_tokens)
    ]


def _units_for_paragraph(
    paragraph: str,
    tokenizer: Tokenizer,
    target_tokens: int,
    max_tokens: int,
) -> list[str]:
    """
    Turn a paragraph into chunk units.

    Short paragraphs stay intact (never cut mid-paragraph). Long paragraphs are
    split at sentence boundaries, and only an over-long single sentence is cut
    by tokens as a last resort.
    """
    if tokenizer.count(paragraph) <= target_tokens:
        return [paragraph]

    sentences = [
        sentence.strip()
        for sentence in _SENTENCE_BOUNDARY.split(paragraph)
        if sentence.strip()
    ]
    if len(sentences) <= 1:
        return _split_long_sentence(paragraph, tokenizer, max_tokens)

    units: list[str] = []
    for sentence in sentences:
        if tokenizer.count(sentence) > max_tokens:
            units.extend(_split_long_sentence(sentence, tokenizer, max_tokens))
        else:
            units.append(sentence)
    return units


def _tail_overlap(
    units: list[str],
    pages: list[int],
    tokenizer: Tokenizer,
    overlap_tokens: int,
) -> tuple[list[str], list[int], int]:
    """Select trailing whole units that fit inside the overlap budget."""
    if overlap_tokens <= 0:
        return [], [], 0

    selected: list[str] = []
    selected_pages: list[int] = []
    total = 0
    for unit, page in zip(reversed(units), reversed(pages)):
        unit_tokens = tokenizer.count(unit)
        if total + unit_tokens > overlap_tokens:
            break
        selected.insert(0, unit)
        selected_pages.insert(0, page)
        total += unit_tokens
    return selected, selected_pages, total


def chunk_document(
    document: dict[str, Any],
    tokenizer: Tokenizer,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[dict[str, Any]]:
    """
    Create token-budgeted chunks that may span page boundaries.

    ``target_tokens`` decides when a paragraph is split, ``max_tokens`` is the
    hard cap, and ``overlap_tokens`` carries trailing units into the next chunk.
    """
    if target_tokens <= 0:
        raise ValueError("target_tokens must be greater than zero")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero")
    if target_tokens > max_tokens:
        raise ValueError("target_tokens must not exceed max_tokens")
    if overlap_tokens < 0:
        raise ValueError("overlap_tokens must not be negative")
    if overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must be smaller than target_tokens")

    chunks: list[dict[str, Any]] = []
    document_id = document["document_id"]

    buffer: list[str] = []
    buffer_pages: list[int] = []
    buffer_tokens = 0
    new_units = 0

    def flush() -> None:
        nonlocal buffer, buffer_pages, buffer_tokens, new_units

        if not buffer or new_units == 0:
            buffer, buffer_pages, buffer_tokens, new_units = [], [], 0, 0
            return

        chunk_text = "\n\n".join(buffer)
        chunks.append(
            {
                "chunk_id": make_chunk_id(
                    document_id, len(chunks), chunk_text
                ),
                "document_id": document_id,
                "chunk_index": len(chunks),
                "page_start": min(buffer_pages),
                "page_end": max(buffer_pages),
                "section": None,
                "token_count": tokenizer.count(chunk_text),
                "character_count": len(chunk_text),
                "text": chunk_text,
            }
        )

        buffer, buffer_pages, buffer_tokens = _tail_overlap(
            buffer, buffer_pages, tokenizer, overlap_tokens
        )
        new_units = 0

    for page in document["pages"]:
        if page.get("is_empty"):
            continue

        page_number = page["page_number"]
        text = page.get("normalized_text") or page.get("text") or ""
        if not text.strip():
            continue

        for paragraph in split_into_paragraphs(text):
            for unit in _units_for_paragraph(
                paragraph, tokenizer, target_tokens, max_tokens
            ):
                unit_tokens = tokenizer.count(unit)
                if buffer and buffer_tokens + unit_tokens > max_tokens:
                    flush()

                # The overlap seed may leave no room for this unit; drop it
                # rather than emitting a near-duplicate chunk.
                if buffer and buffer_tokens + unit_tokens > max_tokens:
                    buffer, buffer_pages, buffer_tokens = [], [], 0

                buffer.append(unit)
                buffer_pages.append(page_number)
                buffer_tokens += unit_tokens
                new_units += 1

    flush()
    return chunks
