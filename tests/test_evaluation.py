import json
import math
from pathlib import Path

import pytest

from researchiq.evaluation.benchmark import (
    evaluate_retriever_at_ks,
    render_markdown,
    run_benchmark,
)
from researchiq.evaluation.metrics import (
    EvalSample,
    evaluate_retriever,
    load_eval_dataset,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    run_ablation,
)
from researchiq.evaluation.console import (
    render_rag_table,
    render_retrieval_table,
)
from researchiq.evaluation.rag_eval import (
    RagEvalSample,
    evaluate_rag,
    load_rag_eval_dataset,
    render_rag_markdown,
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
    assert res["latency_ms_mean"] == 0.0


def test_evaluate_retriever_reports_latency_and_metadata() -> None:
    samples = [
        EvalSample(
            query="q1",
            relevant_ids={"c1"},
            query_id="q001",
            category="concept",
        )
    ]
    res = evaluate_retriever(StaticRetriever({"q1": ["c1"]}), samples, k=5)

    assert res["latency_ms_mean"] >= 0.0
    assert res["latency_ms_p95"] >= 0.0
    assert res["per_query"][0]["query_id"] == "q001"
    assert res["per_query"][0]["category"] == "concept"
    assert res["per_query"][0]["latency_ms"] >= 0.0


def test_load_eval_dataset_reads_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "queries.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "query_id": "q001",
                        "query": "How does BM25 work?",
                        "relevant_chunk_ids": ["c1", "c2"],
                        "category": "conceptual",
                        "rationale": "Explains scoring.",
                    }
                ),
                "",
                json.dumps(
                    {
                        "query_id": "q002",
                        "query": "What is RRF?",
                        "relevant_chunk_ids": ["c3"],
                        "category": "acronym",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    samples = load_eval_dataset(path)

    assert [sample.query_id for sample in samples] == ["q001", "q002"]
    assert samples[0].relevant_ids == {"c1", "c2"}
    assert samples[0].category == "conceptual"


def test_load_eval_dataset_rejects_missing_relevance(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps({"query": "No labels", "relevant_chunk_ids": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_eval_dataset(path)


def test_benchmark_tracks_multiple_k_categories_and_failures() -> None:
    samples = [
        EvalSample(
            query="q1",
            relevant_ids={"c1"},
            query_id="q001",
            category="exact_keyword",
        ),
        EvalSample(
            query="q2",
            relevant_ids={"c2"},
            query_id="q002",
            category="conceptual",
        ),
    ]
    retriever = StaticRetriever(
        {"q1": ["c1"], "q2": ["c9", "c8", "c7", "c6", "c5", "c4"]}
    )

    report = run_benchmark({"bm25": retriever}, samples, ks=(1, 5))

    assert report["num_queries"] == 2
    assert report["retrievers"]["bm25"]["metrics"]["5"]["recall@5"] == 0.5
    assert report["retrievers"]["bm25"]["metrics"]["1"]["recall@1"] == 0.5
    assert report["retrievers"]["bm25"]["by_category"]["conceptual"]["5"][
        "recall@5"
    ] == 0.0
    assert len(report["retrievers"]["bm25"]["failure_cases"]) == 1
    assert report["retrievers"]["bm25"]["failure_cases"][0]["query_id"] == "q002"

    markdown = render_markdown(report, {"generated_at": "now"})
    assert "Retrieval Benchmark" in markdown
    assert "bm25" in markdown
    assert "q002" in markdown


class FakeRagEngine:
    def __init__(self, answers: dict[str, dict]) -> None:
        self.answers = answers

    def answer(self, question: str, top_k: int = 5) -> dict:
        return self.answers.get(question, {"answer": "", "abstained": True})


def test_rag_eval_scores_abstention_and_citations(tmp_path: Path) -> None:
    path = tmp_path / "rag_eval.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "r1",
                        "question": "Answerable?",
                        "expected_chunk_ids": ["c1", "c2"],
                        "answerable": True,
                    }
                ),
                json.dumps(
                    {
                        "id": "r2",
                        "question": "Unanswerable?",
                        "expected_chunk_ids": [],
                        "answerable": False,
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    samples = load_rag_eval_dataset(path)

    engine = FakeRagEngine(
        {
            "Answerable?": {
                "answer": "Yes [Source 1]",
                "abstained": False,
                "sources": [{"chunk_id": "c1"}, {"chunk_id": "c3"}],
                "cited_sources": [
                    {"chunk_id": "c1"},
                    {"chunk_id": "c3"},
                ],
            },
            "Unanswerable?": {
                "answer": "Not enough evidence.",
                "abstained": True,
                "sources": [],
                "cited_sources": [],
            },
        }
    )

    report = evaluate_rag(engine, samples)

    assert report["abstention_accuracy"] == 1.0
    assert report["citation_precision"] == 0.5
    assert report["citation_recall"] == 0.5
    assert report["sources_coverage"] == 0.5
    assert "RAG Evaluation" in render_rag_markdown(report)


def test_console_tables_render_metrics() -> None:
    samples = [
        EvalSample(
            query="q1",
            relevant_ids={"c1"},
            query_id="q001",
            category="exact_keyword",
        )
    ]
    report = run_benchmark(
        {"bm25": StaticRetriever({"q1": ["c1"]})}, samples, ks=(5, 10)
    )
    retrieval_text = render_retrieval_table(
        report, {"chunk_count": 2, "embedding_model": "mini"}
    )

    assert "Retrieval benchmark" in retrieval_text
    assert "Recall@5" in retrieval_text
    assert "Recall@10 by category" in retrieval_text
    assert "exact_keyword" in retrieval_text
    assert "bm25" in retrieval_text

    rag_report = {
        "num_questions": 2,
        "abstention_accuracy": 0.5,
        "citation_precision": 0.7143,
        "citation_recall": 0.3846,
        "sources_coverage": 0.6154,
        "latency_ms_mean": 10.0,
        "latency_ms_p95": 20.0,
        "rows": [{"abstained": False}, {"abstained": True}],
    }
    rag_text = render_rag_table(
        rag_report, {"provider": "ollama", "model": "qwen2.5:3b"}
    )

    assert "RAG evaluation" in rag_text
    assert "abstention_accuracy" in rag_text
    assert "0.7143" in rag_text
    assert "Abstained: 1/2" in rag_text


class FlakyRagEngine:
    def __init__(self) -> None:
        self.calls = 0

    def answer(self, question: str, top_k: int = 5) -> dict:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("provider down")
        return {
            "answer": "ok",
            "abstained": False,
            "sources": [],
            "cited_sources": [],
        }


def test_rag_eval_records_provider_errors_without_aborting() -> None:
    samples = [
        RagEvalSample(
            sample_id="r1",
            question="q1",
            expected_chunk_ids=set(),
            answerable=False,
        ),
        RagEvalSample(
            sample_id="r2",
            question="q2",
            expected_chunk_ids=set(),
            answerable=True,
        ),
    ]
    report = evaluate_rag(FlakyRagEngine(), samples)

    assert report["num_questions"] == 2
    assert report["errors"] == 1
    assert report["abstention_accuracy"] == 0.5
    assert report["rows"][0]["error"] == "provider down"
    assert report["rows"][1]["error"] is None
