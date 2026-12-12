import math

import pytest

from researchiq.evaluation.metrics import (
    EvalSample,
    evaluate_retriever,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    run_ablation,
)


class StaticRetriever:
    def __init__(self, mapping: dict[str, list[str]]) -> None:
        self.mapping = mapping

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        return [{"chunk_id": cid} for cid in self.mapping.get(query, [])[:top_k]]


def test_recall_at_k() -> None:
    assert recall_at_k(["c1", "c2", "c3"], {"c2", "c4"}, k=2) == pytest.approx(0.5)
    assert recall_at_k(["c1", "c2", "c3"], {"c2", "c4"}, k=1) == pytest.approx(0.0)
    assert recall_at_k(["c1"], set(), k=1) == 0.0


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["c1", "c2", "c3"], {"c2", "c3"}) == pytest.approx(0.5)
    assert reciprocal_rank(["c1", "c2"], {"c9"}) == 0.0


def test_ndcg_at_k() -> None:
    # Perfect ranking: relevant at rank 1 and 2 -> NDCG == 1.0
    assert ndcg_at_k(["c1", "c2", "c3"], {"c1", "c2"}, k=3) == pytest.approx(1.0)
    # Relevant at rank 2 only when 1 relevant exists: (1/log2(3)) / (1/log2(2))
    expected = (1.0 / math.log2(3)) / 1.0
    assert ndcg_at_k(["c9", "c1"], {"c1"}, k=2) == pytest.approx(expected)


def test_run_ablation_compares_retrievers_and_tracks_per_query() -> None:
    samples = [
        EvalSample(query="q1", relevant_ids={"c1"}),
        EvalSample(query="q2", relevant_ids={"c2"}),
    ]
    baseline = StaticRetriever({"q1": ["c1", "c9"], "q2": ["c9", "c2"]})
    improved = StaticRetriever({"q1": ["c9", "c1"], "q2": ["c2", "c9"]})

    report = run_ablation({"baseline": baseline, "improved": improved}, samples, k=2)

    assert report["baseline"]["recall@k"] == 1.0
    assert report["baseline"]["mrr"] == pytest.approx(0.75)
    # Per-query breakdown reveals q1 regressed in 'improved' even if average is equal.
    assert report["improved"]["per_query"][0]["rr"] == 0.5
    assert report["improved"]["per_query"][1]["rr"] == 1.0


def test_evaluate_retriever_handles_empty_samples() -> None:
    res = evaluate_retriever(StaticRetriever({}), [], k=5)
    assert res["recall@k"] == 0.0
    assert res["mrr"] == 0.0
    assert res["ndcg@k"] == 0.0
