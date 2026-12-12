from __future__ import annotations

import hashlib
import re
from typing import Any


def make_chunk_id(document_id: str, chunk_index: int, text: str) -> str:
    payload = f"{document_id}|{chunk_index}|{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def split_into_paragraphs(text: str) -> list[str]:
    paragraphs = re.split(r"\n\s*\n", text)
    return [paragraph.strip() for paragraph in paragraphs if paragraph.strip()]


def chunk_document(
    document: dict[str, Any],
    max_chars: int = 1800,
) -> list[dict[str, Any]]:
    """
    Create paragraph-aware chunks within each page.

    This initial implementation does not merge text across page boundaries.
    That makes page provenance straightforward, at the cost of occasionally
    producing smaller chunks near page boundaries.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")

    chunks: list[dict[str, Any]] = []
    document_id = document["document_id"]

    for page in document["pages"]:
        page_number = page["page_number"]
        text = page["normalized_text"]
        paragraphs = split_into_paragraphs(text)

        current_parts: list[str] = []
        current_length = 0

        def flush() -> None:
            nonlocal current_parts, current_length

            if not current_parts:
                return

            chunk_text = "\n\n".join(current_parts)
            chunk_index = len(chunks)

            chunks.append(
                {
                    "chunk_id": make_chunk_id(document_id, chunk_index, chunk_text),
                    "document_id": document_id,
                    "chunk_index": chunk_index,
                    "page_start": page_number,
                    "page_end": page_number,
                    "text": chunk_text,
                    "character_count": len(chunk_text),
                }
            )

            current_parts = []
            current_length = 0

        for paragraph in paragraphs:
            # Very long paragraphs need a fallback split.
            if len(paragraph) > max_chars:
                flush()

                for start in range(0, len(paragraph), max_chars):
                    fragment = paragraph[start : start + max_chars]
                    chunk_index = len(chunks)

                    chunks.append(
                        {
                            "chunk_id": make_chunk_id(
                                document_id, chunk_index, fragment
                            ),
                            "document_id": document_id,
                            "chunk_index": chunk_index,
                            "page_start": page_number,
                            "page_end": page_number,
                            "text": fragment,
                            "character_count": len(fragment),
                        }
                    )
                continue

            additional_length = len(paragraph) + (2 if current_parts else 0)

            if current_length + additional_length > max_chars:
                flush()

            current_parts.append(paragraph)
            current_length += len(paragraph) + (2 if len(current_parts) > 1 else 0)

        flush()

    return chunks
