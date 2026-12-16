from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from researchiq.config import settings
from researchiq.ingestion.chunker import CHUNKER_VERSION, chunk_document
from researchiq.ingestion.manifest import (
    PARSER_STATUS_TO_MANIFEST,
    load_manifest,
    save_manifest,
    sync_with_pdfs,
    utc_now,
)
from researchiq.ingestion.normalize import normalize_page_text
from researchiq.ingestion.pdf_parser import extract_pdf, sha256_file
from researchiq.ingestion.tokenizer import Tokenizer, get_default_tokenizer

SETTLED_STATUSES = {"completed", "partial", "needs_ocr"}


def _resolve_tokenizer(tokenizer: Tokenizer | None) -> Tokenizer:
    return tokenizer if tokenizer is not None else get_default_tokenizer()


def process_pdf(
    pdf_path: Path,
    tokenizer: Tokenizer | None = None,
    target_tokens: int | None = None,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> dict[str, Any]:
    document = extract_pdf(pdf_path)

    for page in document["pages"]:
        page["normalized_text"] = normalize_page_text(page["text"])

    active_tokenizer = _resolve_tokenizer(tokenizer)
    chunks = chunk_document(
        document,
        active_tokenizer,
        target_tokens=(
            target_tokens
            if target_tokens is not None
            else settings.chunk_target_tokens
        ),
        max_tokens=(
            max_tokens if max_tokens is not None else settings.chunk_max_tokens
        ),
        overlap_tokens=(
            overlap_tokens
            if overlap_tokens is not None
            else settings.chunk_overlap_tokens
        ),
    )

    return {
        "document": document,
        "chunks": chunks,
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []

    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def write_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    """Write JSONL atomically so a crash cannot leave a half-written index."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    os.replace(temporary, output_path)


def _mark(
    record: dict[str, str],
    status: str,
    error: str = "",
) -> None:
    record["status"] = status
    record["error"] = error
    record["updated_at"] = utc_now()


def process_directory(
    input_dir: Path,
    output_dir: Path,
    manifest_path: Path | None = None,
    incremental: bool = True,
    force: bool = False,
    tokenizer: Tokenizer | None = None,
    target_tokens: int | None = None,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> dict[str, Any]:
    """
    Ingest every PDF tracked by the manifest.

    The manifest is the source of truth: new PDFs are registered, missing PDFs
    are marked ``failed``, unchanged PDFs are skipped, and changed PDFs have
    their previous chunks replaced rather than duplicated.

    A change in ``CHUNKER_VERSION`` also forces reprocessing so chunks never
    silently keep an old chunker's output.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    manifest_path = (
        Path(manifest_path)
        if manifest_path is not None
        else output_dir / "manifest.csv"
    )
    resolved_tokenizer = _resolve_tokenizer(tokenizer)
    resolved_target = (
        target_tokens
        if target_tokens is not None
        else settings.chunk_target_tokens
    )
    resolved_max = (
        max_tokens if max_tokens is not None else settings.chunk_max_tokens
    )
    resolved_overlap = (
        overlap_tokens
        if overlap_tokens is not None
        else settings.chunk_overlap_tokens
    )

    records = load_manifest(manifest_path)
    records, added, missing = sync_with_pdfs(records, input_dir)
    save_manifest(manifest_path, records)

    documents: dict[str, dict[str, Any]] = {
        document["source_file"]: document
        for document in read_jsonl(output_dir / "documents.jsonl")
    }
    chunks_by_document: dict[str, list[dict[str, Any]]] = {}
    for chunk in read_jsonl(output_dir / "chunks.jsonl"):
        chunks_by_document.setdefault(chunk["document_id"], []).append(chunk)

    skipped = 0
    reprocessed = 0
    failures: list[dict[str, str]] = []

    for record in records:
        source_file = record["source_file"]
        pdf_path = input_dir / source_file

        if not pdf_path.exists():
            _mark(record, "failed", "missing_file")
            previous = documents.pop(source_file, None)
            if previous is not None:
                chunks_by_document.pop(previous["document_id"], None)
            record["document_id"] = ""
            record["chunk_count"] = "0"
            continue

        content_hash = sha256_file(pdf_path)
        previous = documents.get(source_file)
        unchanged = (
            not force
            and incremental
            and record["status"] in SETTLED_STATUSES
            and record["content_hash"] == content_hash
            and record["chunker_version"] == str(CHUNKER_VERSION)
            and previous is not None
        )
        if unchanged:
            skipped += 1
            continue

        _mark(record, "processing")
        save_manifest(manifest_path, records)

        try:
            result = process_pdf(
                pdf_path,
                tokenizer=resolved_tokenizer,
                target_tokens=resolved_target,
                max_tokens=resolved_max,
                overlap_tokens=resolved_overlap,
            )
        except Exception as error:  # noqa: BLE001 - surfaced through the report
            _mark(record, "failed", str(error))
            failures.append(
                {"source_file": source_file, "error": str(error)}
            )
            continue

        document = result["document"]
        document_chunks = result["chunks"]
        document_id = document["document_id"]

        if previous is not None:
            chunks_by_document.pop(previous["document_id"], None)
        chunks_by_document[document_id] = document_chunks
        documents[source_file] = document

        record["document_id"] = document_id
        record["content_hash"] = content_hash
        record["page_count"] = str(document["page_count"])
        record["chunk_count"] = str(len(document_chunks))
        record["chunker_version"] = str(CHUNKER_VERSION)
        if not record["title"]:
            record["title"] = document["metadata"].get("title") or ""
        _mark(
            record,
            PARSER_STATUS_TO_MANIFEST.get(
                document["extraction"]["status"], "failed"
            ),
        )
        reprocessed += 1

    active_files = {record["source_file"] for record in records}
    kept_documents = [
        documents[name] for name in sorted(documents) if name in active_files
    ]

    kept_chunks: list[dict[str, Any]] = []
    seen_documents: set[str] = set()
    for record in records:
        document_id = record["document_id"]
        if not document_id or document_id in seen_documents:
            continue
        seen_documents.add(document_id)
        kept_chunks.extend(chunks_by_document.get(document_id, []))

    write_jsonl(kept_documents, output_dir / "documents.jsonl")
    write_jsonl(kept_chunks, output_dir / "chunks.jsonl")
    save_manifest(manifest_path, records)

    report = {
        "files_discovered": len(sorted(input_dir.glob("*.pdf"))),
        "documents_processed": len(kept_documents),
        "chunks_created": len(kept_chunks),
        "skipped": skipped,
        "reprocessed": reprocessed,
        "added": added,
        "missing_files": missing,
        "failures": failures,
        "manifest_path": str(manifest_path),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ingestion_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return report
