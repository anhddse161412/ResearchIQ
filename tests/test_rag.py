import pytest

from researchiq.ingestion.tokenizer import WordTokenizer
from researchiq.rag.engine import (
    ABSTENTION_MESSAGE,
    RAGEngine,
    build_context,
    extract_cited_indices,
)


class FakeRetriever:
    def __init__(self, results: list[dict]) -> None:
        self.results = results

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        return self.results[:top_k]


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.reply


def _chunk(cid: str, page: int, text: str, score: float = 1.0) -> dict:
    return {
        "chunk_id": cid,
        "document_id": "sha256:doc1",
        "page_start": page,
        "page_end": page,
        "score": score,
        "text": text,
    }


def test_build_context_deduplicates_and_respects_budget() -> None:
    chunks = [
        _chunk("c1", 1, "First evidence."),
        _chunk("c1", 1, "Duplicate id should be skipped."),
        _chunk("c2", 2, "Second evidence."),
    ]
    context, sources = build_context(chunks, max_context_chars=120)

    assert len(sources) == 2
    assert "[Source 1]" in context
    assert "[Source 2]" in context
    assert "Duplicate id" not in context

    # Tight budget only fits Source 1
    tight_context, tight_sources = build_context(chunks, max_context_chars=70)
    assert len(tight_sources) == 1
    assert "[Source 2]" not in tight_context


def test_rag_engine_abstains_without_calling_llm_when_no_evidence() -> None:
    llm = FakeLLM("Should never be called")
    engine = RAGEngine(retriever=FakeRetriever([]), llm=llm)

    result = engine.answer("Unknown topic?")
    assert result["abstained"] is True
    assert result["answer"] == ABSTENTION_MESSAGE
    assert llm.calls == []


def test_rag_engine_abstains_when_below_min_score() -> None:
    llm = FakeLLM("Should never be called")
    engine = RAGEngine(
        retriever=FakeRetriever([_chunk("c1", 1, "Weak match", score=0.1)]),
        llm=llm,
        min_score=0.5,
    )
    result = engine.answer("Something")
    assert result["abstained"] is True
    assert llm.calls == []


def test_rag_engine_returns_answer_and_cited_sources() -> None:
    llm = FakeLLM("Anomalies are detected via active probes [Source 1].")
    chunks = [
        _chunk("c1", 2, "Active probes measure end-to-end delay.", score=0.9),
        _chunk("c2", 5, "Unrelated background.", score=0.4),
    ]
    engine = RAGEngine(retriever=FakeRetriever(chunks), llm=llm)

    result = engine.answer("How are anomalies detected?", top_k=2)
    assert result["abstained"] is False
    assert len(result["sources"]) == 2
    assert len(result["cited_sources"]) == 1
    assert result["cited_sources"][0]["chunk_id"] == "c1"
    assert result["cited_sources"][0]["page_start"] == 2


def test_extract_cited_indices_filters_out_of_range_and_duplicates() -> None:
    text = "See [Source 2], [Source 1], [Source 2], and invalid [Source 99]."
    assert extract_cited_indices(text, max_index=2) == [2, 1]


def test_rag_engine_rejects_empty_question() -> None:
    engine = RAGEngine(retriever=FakeRetriever([]), llm=FakeLLM(""))
    with pytest.raises(ValueError):
        engine.answer("   ")


def test_build_context_token_budget_skips_large_chunk_for_smaller_one() -> None:
    tokenizer = WordTokenizer()
    chunks = [
        _chunk("big", 1, " ".join(["huge"] * 30)),
        _chunk("small", 2, "tiny evidence"),
    ]
    context, sources = build_context(
        chunks,
        max_context_tokens=20,
        tokenizer=tokenizer,
        max_chunks=5,
    )

    # First chunk alone exceeds the budget: it is truncated to fit, and the
    # second chunk is skipped (continuing would exceed the budget too).
    assert len(sources) == 1
    assert sources[0]["chunk_id"] == "big"
    assert sources[0]["truncated"] is True
    assert tokenizer.count(context) <= 20
    assert "[Source 1]" in context


def test_build_context_token_budget_uses_later_small_chunk() -> None:
    tokenizer = WordTokenizer()
    chunks = [
        _chunk("first", 1, "alpha beta gamma delta"),
        _chunk("big", 2, " ".join(["huge"] * 30)),
        _chunk("small", 3, "tiny evidence"),
    ]
    context, sources = build_context(
        chunks,
        max_context_tokens=15,
        tokenizer=tokenizer,
        max_chunks=5,
    )

    ids = [source["chunk_id"] for source in sources]
    assert ids == ["first", "small"]
    assert tokenizer.count(context) <= 15


def test_build_context_sources_include_snippet_and_document_info() -> None:
    chunks = [_chunk("c1", 2, "A" * 700, score=0.9)]
    documents = {
        "sha256:doc1": {
            "source_file": "paper.pdf",
            "title": "Test Paper",
        }
    }
    _, sources = build_context(
        chunks,
        max_context_chars=2000,
        documents=documents,
    )

    assert sources[0]["source_file"] == "paper.pdf"
    assert sources[0]["title"] == "Test Paper"
    assert len(sources[0]["text"]) <= 601
    assert sources[0]["text"].endswith("…")
    assert sources[0]["truncated"] is False


def test_rag_engine_returns_timings_and_abstention_reason() -> None:
    llm = FakeLLM("Answer [Source 1].")
    chunk = _chunk("c1", 1, "Evidence.", score=0.9)
    engine = RAGEngine(retriever=FakeRetriever([chunk]), llm=llm)

    result = engine.answer("Question?")
    assert result["abstained"] is False
    assert result["candidate_count"] == 1
    assert "retrieval_ms" in result
    assert "llm_ms" in result
    assert result["abstention_reason"] is None

    empty = RAGEngine(retriever=FakeRetriever([]), llm=llm).answer("Q?")
    assert empty["abstention_reason"] == "no_sources"

    weak = RAGEngine(
        retriever=FakeRetriever([_chunk("c1", 1, "Weak", score=0.1)]),
        llm=llm,
        min_score=0.5,
    ).answer("Q?")
    assert weak["abstention_reason"] == "low_evidence"


def test_rag_engine_min_sources_abstains_without_llm_call() -> None:
    llm = FakeLLM("Should not be called")
    engine = RAGEngine(
        retriever=FakeRetriever([_chunk("c1", 1, "Only one source")]),
        llm=llm,
        min_sources=2,
    )
    result = engine.answer("Question?")

    assert result["abstained"] is True
    assert result["abstention_reason"] == "low_evidence"
    assert len(result["sources"]) == 1
    assert llm.calls == []


def test_rag_engine_uses_search_with_timings_when_available() -> None:
    class TimedRetriever:
        def search(self, query: str, top_k: int = 5) -> list[dict]:
            raise AssertionError("search should not be called")

        def search_with_timings(self, query: str, top_k: int = 5):
            return [_chunk("c1", 1, "Evidence.")], {
                "retrieval_ms": 1.5,
                "rerank_ms": 2.5,
            }

    result = RAGEngine(
        retriever=TimedRetriever(), llm=FakeLLM("Answer [Source 1].")
    ).answer("Question?")

    assert result["retrieval_ms"] == 1.5
    assert result["rerank_ms"] == 2.5
