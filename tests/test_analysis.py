import json
import pytest

from researchiq.analysis.extractor import (
    PaperSummary,
    ResearchAnalyzer,
    parse_json_response,
)


class FakeExtractionLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.called = False

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.called = True
        return self.reply


def _chunk(doc_id: str, page: int, text: str) -> dict:
    return {
        "chunk_id": f"{doc_id}-p{page}",
        "document_id": doc_id,
        "page_start": page,
        "page_end": page,
        "text": text,
    }


def test_parse_json_response_strips_markdown_fences() -> None:
    raw = '```json\n{"methodology": "CNN", "dataset": null}\n```'
    assert parse_json_response(raw) == {"methodology": "CNN", "dataset": None}


def test_parse_json_response_rejects_invalid_json() -> None:
    with pytest.raises(json.JSONDecodeError):
        parse_json_response("not json at all")


def test_extract_paper_summary_populates_fields_and_missing_list() -> None:
    reply = json.dumps(
        {
            "methodology": "Active end-to-end probe measurements",
            "dataset": None,
            "key_findings": ["Localizes anomalies within 5 hops"],
            "limitations": [],
        }
    )
    llm = FakeExtractionLLM(reply)
    analyzer = ResearchAnalyzer(llm=llm)
    chunks = [
        _chunk("docA", 1, "We use active probes."),
        _chunk("docB", 1, "Unrelated paper."),
    ]

    summary = analyzer.extract_paper_summary("docA", chunks)

    assert llm.called is True
    assert summary.methodology == "Active end-to-end probe measurements"
    assert summary.dataset is None
    assert summary.key_findings == ["Localizes anomalies within 5 hops"]
    assert summary.missing_fields == ["dataset", "limitations"]
    assert summary.cited_pages == [1]


def test_extract_paper_summary_handles_no_chunks_without_llm_call() -> None:
    llm = FakeExtractionLLM("{}")
    analyzer = ResearchAnalyzer(llm=llm)
    summary = analyzer.extract_paper_summary("missing_doc", [])

    assert llm.called is False
    assert set(summary.missing_fields) == {
        "methodology",
        "dataset",
        "key_findings",
        "limitations",
    }


def test_compare_papers_renders_markdown_table() -> None:
    s1 = PaperSummary(
        document_id="doc1",
        methodology="BM25 + RRF",
        dataset="100 arXiv papers",
        limitations=["No OCR"],
        missing_fields=["key_findings"],
    )
    s2 = PaperSummary(
        document_id="doc2",
        methodology="Dense bi-encoder",
        missing_fields=["dataset", "key_findings", "limitations"],
    )
    table = ResearchAnalyzer.compare_papers([s1, s2])
    assert "| `doc1` | BM25 + RRF | 100 arXiv papers | No OCR | key_findings |" in table
    assert "| `doc2` | Dense bi-encoder | N/A | N/A |" in table
