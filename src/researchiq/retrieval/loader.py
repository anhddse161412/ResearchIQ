from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from researchiq.retrieval.bm25 import BM25Index
from researchiq.retrieval.dense import DenseIndex, Embedder
from researchiq.retrieval.embeddings import (
    REBUILD_HINT,
    EmbeddingValidationError,
    load_embedding_manifest,
    validate_embeddings,
)
from researchiq.retrieval.hybrid import HybridRetriever, Reranker

logger = logging.getLogger("researchiq.retrieval.loader")

STATUS_OK = "ok"
STATUS_EMPTY = "empty"
STATUS_INVALID = "invalid"


@dataclass
class IndexBundle:
    """Everything the API needs, plus an explicit health status."""

    chunks: list[dict[str, Any]] = field(default_factory=list)
    bm25: BM25Index | None = None
    dense: DenseIndex | None = None
    hybrid: HybridRetriever | None = None
    status: str = STATUS_OK
    error: str | None = None
    documents: dict[str, dict[str, Any]] = field(default_factory=dict)


def read_chunks(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []

    chunks: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            chunks.append(json.loads(line))
    return chunks


def read_documents(path: Path) -> dict[str, dict[str, Any]]:
    """Read documents.jsonl and key it by document_id for source enrichment."""
    documents: dict[str, dict[str, Any]] = {}
    for record in read_chunks(path):
        document_id = record.get("document_id")
        if not document_id:
            continue
        metadata = record.get("metadata") or {}
        documents[document_id] = {
            "document_id": document_id,
            "source_file": record.get("source_file", ""),
            "title": metadata.get("title") or "",
            "page_count": record.get("page_count", 0),
        }
    return documents


def load_index(
    chunks_path: Path,
    embeddings_path: Path,
    embedding_manifest_path: Path,
    embedder: Embedder,
    reranker: Reranker | None = None,
    documents_path: Path | None = None,
) -> IndexBundle:
    """
    Load the search index, refusing to serve vectors that cannot be verified.

    Any mismatch yields ``status="invalid"`` so callers can fail closed instead
    of returning results with the wrong provenance.
    """
    chunks = read_chunks(chunks_path)
    if not chunks:
        return IndexBundle(
            status=STATUS_EMPTY,
            error="No chunks found. Run: uv run researchiq ingest",
        )

    embeddings_path = Path(embeddings_path)
    embedding_manifest_path = Path(embedding_manifest_path)

    if not embeddings_path.exists():
        return IndexBundle(
            chunks=chunks,
            status=STATUS_INVALID,
            error=f"Embeddings not found at {embeddings_path}. {REBUILD_HINT}",
        )

    if not embedding_manifest_path.exists():
        return IndexBundle(
            chunks=chunks,
            status=STATUS_INVALID,
            error=(
                "Embedding manifest not found at "
                f"{embedding_manifest_path}. {REBUILD_HINT}"
            ),
        )

    try:
        metadata = load_embedding_manifest(embedding_manifest_path)
        embeddings = np.load(embeddings_path)
        validate_embeddings(chunks, embeddings, metadata)
    except (EmbeddingValidationError, OSError, ValueError, KeyError) as error:
        logger.warning("Embedding index rejected: %s", error)
        return IndexBundle(
            chunks=chunks,
            status=STATUS_INVALID,
            error=str(error),
        )

    bm25 = BM25Index(chunks)
    dense = DenseIndex(chunks, embedder=embedder, embeddings=embeddings)
    hybrid = HybridRetriever(bm25=bm25, dense=dense, reranker=reranker)
    docs_file = (
        Path(documents_path)
        if documents_path is not None
        else Path(chunks_path).with_name("documents.jsonl")
    )

    return IndexBundle(
        chunks=chunks,
        bm25=bm25,
        dense=dense,
        hybrid=hybrid,
        status=STATUS_OK,
        documents=read_documents(docs_file),
    )
