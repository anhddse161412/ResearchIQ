from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from researchiq.config import settings
from researchiq.llm.factory import build_llm_client
from researchiq.rag.engine import RAGEngine
from researchiq.retrieval.bm25 import BM25Index
from researchiq.retrieval.dense import DenseIndex, SentenceTransformerEmbedder
from researchiq.retrieval.hybrid import CrossEncoderReranker, HybridRetriever

logger = logging.getLogger("researchiq.api")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


def create_app(
    bm25: Any = None,
    dense: Any = None,
    hybrid: Any = None,
    rag: RAGEngine | None = None,
    chunk_count: int = 0,
) -> FastAPI:
    """Create a FastAPI application with injected retrieval and RAG components."""
    app = FastAPI(title="ResearchIQ API", version="0.1.0")
    retrievers = {"bm25": bm25, "dense": dense, "hybrid": hybrid}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "chunks_loaded": chunk_count,
            "rag_enabled": rag is not None,
        }

    @app.post("/search")
    def search(req: SearchRequest) -> dict[str, Any]:
        retriever = retrievers.get(req.mode)
        if retriever is None:
            raise HTTPException(
                status_code=503,
                detail=f"Retriever mode '{req.mode}' is not initialized.",
            )
        t0 = time.perf_counter()
        results = retriever.search(req.query, top_k=req.top_k)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(
            "search mode=%s top_k=%d results=%d latency_ms=%.2f",
            req.mode,
            req.top_k,
            len(results),
            latency_ms,
        )
        return {
            "query": req.query,
            "mode": req.mode,
            "latency_ms": latency_ms,
            "results": results,
        }

    @app.post("/ask")
    def ask(req: AskRequest) -> dict[str, Any]:
        if rag is None:
            raise HTTPException(
                status_code=503,
                detail="LLM client is not configured.",
            )
        t0 = time.perf_counter()
        response = rag.answer(req.question, top_k=req.top_k)
        response["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return response

    return app


def create_default_app(
    chunks_path: Path = settings.chunks_path,
    embeddings_path: Path = settings.embeddings_path,
) -> FastAPI:
    """Load processed chunks/embeddings and configure RAG from settings."""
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

    llm = build_llm_client(settings)
    rag = (
        RAGEngine(
            retriever=hybrid,
            llm=llm,
            max_context_chars=settings.rag_max_context_chars,
        )
        if llm is not None
        else None
    )

    return create_app(
        bm25=bm25,
        dense=dense,
        hybrid=hybrid,
        rag=rag,
        chunk_count=len(chunks),
    )


app = create_default_app()
