from __future__ import annotations

import time
from typing import Any, Protocol

from researchiq.retrieval.bm25 import BM25Index
from researchiq.retrieval.dense import DenseIndex


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]:
        """Score (query, text) pairs; higher means more relevant."""
        ...


class CrossEncoderReranker:
    """Wrapper around sentence-transformers CrossEncoder for second-stage reranking."""

    def __init__(
        self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ) -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        model = self._get_model()
        pairs = [(query, text) for text in texts]
        scores = model.predict(pairs, show_progress_bar=False)
        return [float(s) for s in scores]


def reciprocal_rank_fusion(
    rankings: list[list[dict[str, Any]]],
    k: int = 60,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF)."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    fused_scores: dict[str, float] = {}
    records: dict[str, dict[str, Any]] = {}

    for results in rankings:
        for rank, item in enumerate(results, start=1):
            cid = item["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in records:
                records[cid] = item

    sorted_ids = sorted(
        fused_scores.keys(),
        key=lambda cid: fused_scores[cid],
        reverse=True,
    )

    fused: list[dict[str, Any]] = []
    for cid in sorted_ids[:top_k]:
        base = records[cid]
        fused.append(
            {
                "score": round(fused_scores[cid], 6),
                "chunk_id": base["chunk_id"],
                "document_id": base["document_id"],
                "page_start": base["page_start"],
                "page_end": base["page_end"],
                "text": base["text"],
            }
        )
    return fused


class HybridRetriever:
    """Two-stage retriever: BM25 + Dense (RRF) followed by optional Cross-Encoder reranking."""

    def __init__(
        self,
        bm25: BM25Index,
        dense: DenseIndex,
        reranker: Reranker | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker
        self.rrf_k = rrf_k

    def search_with_timings(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Search and return per-stage timings for observability."""
        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("top_k and candidate_k must be greater than zero")

        started = time.perf_counter()
        bm25_results = self.bm25.search(query, top_k=candidate_k)
        dense_results = (
            self.dense.search(query, top_k=candidate_k)
            if self.dense is not None
            else []
        )
        candidates = reciprocal_rank_fusion(
            [bm25_results, dense_results],
            k=self.rrf_k,
            top_k=candidate_k,
        )
        retrieval_ms = (time.perf_counter() - started) * 1000

        if not candidates or self.reranker is None:
            return candidates[:top_k], {
                "retrieval_ms": round(retrieval_ms, 3),
                "rerank_ms": 0.0,
            }

        rerank_started = time.perf_counter()
        rerank_scores = self.reranker.score(
            query, [c["text"] for c in candidates]
        )
        reranked = []
        for item, s in zip(candidates, rerank_scores):
            reranked.append({**item, "score": round(float(s), 4)})

        reranked.sort(key=lambda item: item["score"], reverse=True)
        rerank_ms = (time.perf_counter() - rerank_started) * 1000
        return reranked[:top_k], {
            "retrieval_ms": round(retrieval_ms, 3),
            "rerank_ms": round(rerank_ms, 3),
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[dict[str, Any]]:
        results, _ = self.search_with_timings(
            query, top_k=top_k, candidate_k=candidate_k
        )
        return results
