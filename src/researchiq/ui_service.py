from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from researchiq.config import settings
from researchiq.retrieval.bm25 import BM25Index
from researchiq.retrieval.dense import DenseIndex, SentenceTransformerEmbedder
from researchiq.retrieval.hybrid import CrossEncoderReranker, HybridRetriever


def load_retrievers(
    chunks_path: Path = settings.chunks_path,
    embeddings_path: Path = settings.embeddings_path,
) -> dict[str, Any]:
    """Load processed chunks and initialize BM25, Dense, and Hybrid retrievers."""
    chunks: list[dict[str, Any]] = []
    if chunks_path.exists():
        chunks = [
            json.loads(line)
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    bm25 = BM25Index(chunks)
    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model_name
    )
    dense = (
        DenseIndex.load(embeddings_path, chunks=chunks, embedder=embedder)
        if chunks and embeddings_path.exists()
        else DenseIndex(chunks, embedder=embedder)
    )
    hybrid = HybridRetriever(
        bm25=bm25,
        dense=dense,
        reranker=CrossEncoderReranker(
            model_name=settings.reranker_model_name
        ),
    )
    return {
        "chunks": chunks,
        "bm25": bm25,
        "dense": dense,
        "hybrid": hybrid,
    }
