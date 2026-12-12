import numpy as np
import pytest

from researchiq.retrieval.bm25 import BM25Index
from researchiq.retrieval.dense import DenseIndex
from researchiq.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion


class FakeEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            [
                [
                    float("anomaly" in t.lower() or "delay" in t.lower()),
                    float("gaming" in t.lower()),
                ]
                for t in texts
            ],
            dtype=np.float32,
        )


class FakeReranker:
    def score(self, query: str, texts: list[str]) -> list[float]:
        return [10.0 if "exact answer" in t.lower() else 1.0 for t in texts]


def _chunk(cid: str, text: str) -> dict:
    return {
        "chunk_id": cid,
        "document_id": "d1",
        "page_start": 1,
        "page_end": 1,
        "text": text,
    }


def test_rrf_boosts_chunk_appearing_in_both_rankings() -> None:
    list_a = [_chunk("c1", "A"), _chunk("c2", "B")]
    list_b = [_chunk("c2", "B"), _chunk("c3", "C")]

    fused = reciprocal_rank_fusion([list_a, list_b], k=60, top_k=3)

    # c2 appears in both (rank 2 + rank 1), so it must beat c1 and c3 (each in 1 list).
    assert fused[0]["chunk_id"] == "c2"
    assert fused[0]["score"] == pytest.approx(1 / 62 + 1 / 61, abs=1e-6)


def test_hybrid_retriever_combines_and_reranks() -> None:
    chunks = [
        _chunk("c1", "Network delay measurement using probes."),
        _chunk("c2", "Network anomaly detection: exact answer for delay."),
        _chunk("c3", "Distributed online gaming architecture."),
    ]
    bm25 = BM25Index(chunks)
    dense = DenseIndex(chunks, embedder=FakeEmbedder())

    hybrid_only = HybridRetriever(bm25=bm25, dense=dense, reranker=None)
    assert len(hybrid_only.search("network delay", top_k=2)) == 2

    hybrid_reranked = HybridRetriever(
        bm25=bm25, dense=dense, reranker=FakeReranker()
    )
    results = hybrid_reranked.search("network delay", top_k=2, candidate_k=3)
    assert results[0]["chunk_id"] == "c2"
    assert results[0]["score"] == 10.0


def test_rrf_validates_parameters() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], top_k=0)
