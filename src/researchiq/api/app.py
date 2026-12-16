from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from researchiq.analysis.extractor import (
    ResearchAnalyzer,
    compare_paper_analyses,
)
from researchiq.config import settings
from researchiq.ingestion.tokenizer import get_default_tokenizer
from researchiq.llm.factory import build_llm_client
from researchiq.logging_config import configure_logging, request_id_var
from researchiq.rag.engine import RAGEngine
from researchiq.retrieval.dense import SentenceTransformerEmbedder
from researchiq.retrieval.hybrid import CrossEncoderReranker
from researchiq.retrieval.loader import STATUS_OK, IndexBundle, load_index

logger = logging.getLogger("researchiq.api")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class CompareRequest(BaseModel):
    document_ids: list[str] = Field(min_length=2, max_length=5)

    @field_validator("document_ids")
    @classmethod
    def document_ids_must_be_unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("document_ids must be unique")
        return value


@dataclass
class AppState:
    """Mutable runtime state so the lifespan can populate the app after startup."""

    bm25: Any = None
    dense: Any = None
    hybrid: Any = None
    rag: RAGEngine | None = None
    documents: dict[str, dict[str, Any]] = field(default_factory=dict)
    chunk_count: int = 0
    index_status: str = STATUS_OK
    index_error: str | None = None
    analyzer: Any = None


def _build_rag(bundle: IndexBundle) -> RAGEngine | None:
    if bundle.status != STATUS_OK or bundle.hybrid is None:
        return None

    llm = build_llm_client(settings)
    if llm is None:
        return None

    return RAGEngine(
        retriever=bundle.hybrid,
        llm=llm,
        max_context_chars=settings.rag_max_context_chars,
        max_context_tokens=settings.rag_max_context_tokens,
        max_chunks=settings.rag_max_chunks,
        tokenizer=get_default_tokenizer(),
        documents=bundle.documents,
        min_top_score=settings.rag_min_top_score,
        min_sources=settings.rag_min_sources,
    )


def _build_analyzer(bundle: IndexBundle) -> ResearchAnalyzer | None:
    if bundle.status != STATUS_OK:
        return None
    llm = build_llm_client(settings)
    if llm is None:
        return None
    return ResearchAnalyzer(
        llm=llm,
        max_context_chars=settings.rag_max_context_chars,
        max_context_tokens=settings.rag_max_context_tokens,
        max_chunks=5,
        tokenizer=get_default_tokenizer(),
        chunks=bundle.chunks,
        dense=bundle.dense,
        documents=bundle.documents,
    )


def create_app(
    bm25: Any = None,
    dense: Any = None,
    hybrid: Any = None,
    rag: RAGEngine | None = None,
    chunk_count: int = 0,
    index_status: str = STATUS_OK,
    index_error: str | None = None,
    documents: dict[str, dict[str, Any]] | None = None,
    analyzer: Any = None,
    loader: Callable[[], IndexBundle] | None = None,
) -> FastAPI:
    """
    Create a FastAPI application with injected retrieval and RAG components.

    ``loader`` is optional and is executed inside the lifespan hook, which keeps
    the expensive index/model loading out of module import and guarantees a
    clear log line (and a degraded 503 state) when it fails.
    """
    state = AppState(
        bm25=bm25,
        dense=dense,
        hybrid=hybrid,
        rag=rag,
        documents=documents or {},
        chunk_count=chunk_count,
        index_status=index_status,
        index_error=index_error,
        analyzer=analyzer,
    )

    configure_logging(settings.log_level, settings.log_format)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if loader is not None:
            try:
                bundle = loader()
            except Exception as error:  # noqa: BLE001 - degrade instead of crash
                logger.exception("Failed to initialize the search index: %s", error)
                state.index_status = "invalid"
                state.index_error = f"Startup failed: {error}"
            else:
                state.bm25 = bundle.bm25
                state.dense = bundle.dense
                state.hybrid = bundle.hybrid
                state.documents = bundle.documents
                state.chunk_count = len(bundle.chunks)
                state.index_status = bundle.status
                state.index_error = bundle.error
                state.rag = _build_rag(bundle)
                state.analyzer = _build_analyzer(bundle)

        logger.info(
            "startup index_status=%s chunks=%d rag_enabled=%s",
            state.index_status,
            state.chunk_count,
            state.rag is not None,
        )
        if state.index_error:
            logger.warning("search index unavailable: %s", state.index_error)

        yield

    app = FastAPI(
        title="ResearchIQ API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-Ms"] = (
            f"{(time.perf_counter() - started) * 1000:.2f}"
        )
        return response

    def ensure_index() -> None:
        if state.index_status != STATUS_OK:
            raise HTTPException(
                status_code=503,
                detail=state.index_error or "Search index is not available.",
            )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok" if state.index_status == STATUS_OK else "degraded",
            "chunks_loaded": state.chunk_count,
            "rag_enabled": state.rag is not None,
            "index_status": state.index_status,
            "index_error": state.index_error,
        }

    @app.post("/search")
    def search(req: SearchRequest, request: Request) -> dict[str, Any]:
        ensure_index()

        retriever = {
            "bm25": state.bm25,
            "dense": state.dense,
            "hybrid": state.hybrid,
        }.get(req.mode)
        if retriever is None:
            raise HTTPException(
                status_code=503,
                detail=f"Retriever mode '{req.mode}' is not initialized.",
            )

        t0 = time.perf_counter()
        results = retriever.search(req.query, top_k=req.top_k)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(
            "search request_id=%s mode=%s top_k=%d results=%d latency_ms=%.2f",
            getattr(request.state, "request_id", "-"),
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
    def ask(req: AskRequest, request: Request) -> dict[str, Any]:
        ensure_index()

        if state.rag is None:
            raise HTTPException(
                status_code=503,
                detail="LLM client is not configured.",
            )

        request_id = getattr(request.state, "request_id", "-")
        t0 = time.perf_counter()
        try:
            response = state.rag.answer(req.question, top_k=req.top_k)
        except RuntimeError as error:
            logger.error(
                "ask request_id=%s top_k=%d error_category=llm_provider_error error=%s",
                request_id,
                req.top_k,
                error,
            )
            raise HTTPException(
                status_code=502,
                detail=f"LLM provider error: {error}",
            ) from error

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        response["latency_ms"] = latency_ms
        logger.info(
            "ask request_id=%s top_k=%d candidates=%d sources=%d cited=%d "
            "retrieval_ms=%.2f rerank_ms=%.2f llm_ms=%.2f abstained=%s "
            "abstention_reason=%s latency_ms=%.2f",
            request_id,
            req.top_k,
            response.get("candidate_count", 0),
            len(response.get("sources", [])),
            len(response.get("cited_sources", [])),
            response.get("retrieval_ms", 0.0),
            response.get("rerank_ms", 0.0),
            response.get("llm_ms", 0.0),
            response.get("abstained", False),
            response.get("abstention_reason"),
            latency_ms,
        )
        return response

    def _require_document(document_id: str) -> None:
        if document_id not in state.documents:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown document_id: {document_id}",
            )

    @app.get("/papers")
    def list_papers() -> dict[str, Any]:
        ensure_index()
        papers = [
            {
                "document_id": document_id,
                "source_file": info.get("source_file", ""),
                "title": info.get("title", ""),
                "page_count": info.get("page_count", 0),
            }
            for document_id, info in sorted(
                state.documents.items(),
                key=lambda item: item[1].get("source_file", ""),
            )
        ]
        return {"papers": papers}

    @app.post("/papers/{document_id}/analyze")
    def analyze_paper(document_id: str, request: Request) -> dict[str, Any]:
        ensure_index()
        _require_document(document_id)
        if state.analyzer is None:
            raise HTTPException(
                status_code=503,
                detail="LLM client is not configured.",
            )
        request_id = getattr(request.state, "request_id", "-")
        t0 = time.perf_counter()
        try:
            analysis = state.analyzer.analyze_paper(document_id)
        except RuntimeError as error:
            logger.error(
                "analyze request_id=%s document_id=%s "
                "error_category=llm_provider_error error=%s",
                request_id,
                document_id,
                error,
            )
            raise HTTPException(
                status_code=502,
                detail=f"LLM provider error: {error}",
            ) from error
        logger.info(
            "analyze request_id=%s document_id=%s missing_fields=%s "
            "latency_ms=%.2f",
            request_id,
            document_id,
            analysis.missing_fields,
            (time.perf_counter() - t0) * 1000,
        )
        return analysis.model_dump()

    @app.post("/papers/compare")
    def compare_papers(
        req: CompareRequest, request: Request
    ) -> dict[str, Any]:
        ensure_index()
        for document_id in req.document_ids:
            _require_document(document_id)
        if state.analyzer is None:
            raise HTTPException(
                status_code=503,
                detail="LLM client is not configured.",
            )
        request_id = getattr(request.state, "request_id", "-")
        t0 = time.perf_counter()
        analyses = []
        try:
            for document_id in req.document_ids:
                analyses.append(state.analyzer.analyze_paper(document_id))
        except RuntimeError as error:
            logger.error(
                "compare request_id=%s error_category=llm_provider_error "
                "error=%s",
                request_id,
                error,
            )
            raise HTTPException(
                status_code=502,
                detail=f"LLM provider error: {error}",
            ) from error
        payload = compare_paper_analyses(analyses, state.documents)
        logger.info(
            "compare request_id=%s documents=%d latency_ms=%.2f",
            request_id,
            len(req.document_ids),
            (time.perf_counter() - t0) * 1000,
        )
        return payload

    return app


def _load_default_bundle(
    chunks_path: Path | None = None,
    embeddings_path: Path | None = None,
    embedding_manifest_path: Path | None = None,
) -> IndexBundle:
    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model_name
    )
    reranker = CrossEncoderReranker(
        model_name=settings.reranker_model_name
    )
    return load_index(
        chunks_path=chunks_path or settings.chunks_path,
        embeddings_path=embeddings_path or settings.embeddings_path,
        embedding_manifest_path=(
            embedding_manifest_path or settings.embedding_manifest_path
        ),
        embedder=embedder,
        reranker=reranker,
    )


def create_default_app(
    chunks_path: Path | None = None,
    embeddings_path: Path | None = None,
    embedding_manifest_path: Path | None = None,
) -> FastAPI:
    """Load processed chunks/embeddings and configure RAG from settings."""
    bundle = _load_default_bundle(
        chunks_path=chunks_path,
        embeddings_path=embeddings_path,
        embedding_manifest_path=embedding_manifest_path,
    )

    return create_app(
        bm25=bundle.bm25,
        dense=bundle.dense,
        hybrid=bundle.hybrid,
        rag=_build_rag(bundle),
        chunk_count=len(bundle.chunks),
        index_status=bundle.status,
        index_error=bundle.error,
        documents=bundle.documents,
        analyzer=_build_analyzer(bundle),
    )


# uvicorn imports this symbol; the actual index is loaded in the lifespan hook
# above so failures are logged instead of crashing the import.
app = create_app(loader=_load_default_bundle)
