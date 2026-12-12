from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF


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

    with fitz.open(path) as pdf:
        metadata = pdf.metadata or {}

        for index, page in enumerate(pdf):
            text = page.get_text("text")

            pages.append(
                {
                    "page_number": index + 1,
                    "text": text,
                    "character_count": len(text.strip()),
                }
            )

        page_count = len(pdf)

    nonempty_pages = sum(
        1 for page in pages if page["character_count"] > 0
    )

    if page_count == 0:
        status = "failed"
        warnings.append("PDF contains no pages.")
    elif nonempty_pages == 0:
        status = "needs_ocr"
        warnings.append(
            "No extractable text found. The PDF may be scanned or image-only."
        )
    elif nonempty_pages < page_count:
        status = "partial"
        warnings.append(
            "Some pages contain no extractable text; inspect them for OCR needs."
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
            "warnings": warnings,
        },
    }