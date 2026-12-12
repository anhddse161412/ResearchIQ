from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from researchiq.ingestion.chunker import chunk_document
from researchiq.ingestion.normalize import normalize_page_text
from researchiq.ingestion.pdf_parser import extract_pdf


def process_pdf(pdf_path: Path) -> dict[str, Any]:
    document = extract_pdf(pdf_path)

    for page in document["pages"]:
        page["normalized_text"] = normalize_page_text(page["text"])

    chunks = chunk_document(document)

    return {
        "document": document,
        "chunks": chunks,
    }


def write_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def process_directory(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    pdf_paths = sorted(input_dir.glob("*.pdf"))

    documents: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for pdf_path in pdf_paths:
        try:
            result = process_pdf(pdf_path)
            documents.append(result["document"])
            chunks.extend(result["chunks"])
        except Exception as error:
            failures.append(
                {
                    "source_file": pdf_path.name,
                    "error": str(error),
                }
            )

    write_jsonl(documents, output_dir / "documents.jsonl")
    write_jsonl(chunks, output_dir / "chunks.jsonl")

    report = {
        "files_discovered": len(pdf_paths),
        "documents_processed": len(documents),
        "chunks_created": len(chunks),
        "failures": failures,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ingestion_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return report
