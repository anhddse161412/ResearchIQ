from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pymupdf

# Heuristic extraction-quality thresholds (word counts per page).
NEEDS_REVIEW_MAX_WORDS = 5
LOW_TEXT_MIN_WORDS = 5
NORMAL_MIN_WORDS = 25


def classify_page_quality(word_count: int) -> str:
    """Classify a page by how much selectable text it contains."""
    if word_count == 0:
        return "empty"
    if word_count < NEEDS_REVIEW_MAX_WORDS:
        return "needs_review"
    if word_count < NORMAL_MIN_WORDS:
        return "low_text"
    return "normal"


def sha256_file(path: Path) -> str:
    """Return a stable content-based identifier for a file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def extract_pdf(path: Path) -> dict[str, Any]:
    """
    Extract metadata and page-level text from a PDF.

    Page numbers in the output are 1-based for human-readable citations.
    The original PDF is opened read-only and is never modified.
    """
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got:{path.name}")

    pages: list[dict[str, Any]] = []
    warnings: list[str] = []

    with pymupdf.open(path) as pdf:
        metadata = pdf.metadata or {}

        for index, page in enumerate(pdf):
            text = page.get_text("text")
            word_count = len(text.split())
            quality = classify_page_quality(word_count)

            pages.append(
                {
                    "page_number": index + 1,
                    "text": text,
                    "character_count": len(text.strip()),
                    "word_count": word_count,
                    "is_empty": quality == "empty",
                    "extraction_quality": quality,
                }
            )

        page_count = len(pdf)

    nonempty_pages = sum(
        1 for page in pages if page["character_count"] > 0
    )
    low_quality_pages = [
        page["page_number"]
        for page in pages
        if page["extraction_quality"] != "normal"
    ]

    if page_count == 0:
        status = "failed"
        warnings.append("PDF contains no pages.")
    elif nonempty_pages == 0:
        status = "needs_ocr"
        warnings.append(
            "No extractable text found. The PDF may be scanned or image-only."
        )
    elif low_quality_pages:
        status = "partial"
        warnings.append(
            "Pages with low or missing text (inspect for OCR): "
            + ", ".join(str(number) for number in low_quality_pages)
        )
    else:
        status = "success"

    return {
        "document_id": f"sha256:{sha256_file(path)}",
        "source_file": path.name,
        "metadata": {
            "title": metadata.get("title") or None,
            "author": metadata.get("author") or None,
            "subject": metadata.get("subject") or None,
            "creator": metadata.get("creator") or None,
            "producer": metadata.get("producer") or None,
        },
        "page_count": page_count,
        "pages": pages,
        "extraction": {
            "parser": "pymupdf",
            "status": status,
            "nonempty_pages": nonempty_pages,
            "low_quality_pages": low_quality_pages,
            "warnings": warnings,
        },
    }