import json
import pytest

from researchiq.analysis.extractor import (
    PaperSummary,
    ResearchAnalyzer,
    compare_paper_analyses,
    parse_json_response,
)
from researchiq.ingestion.tokenizer import WordTokenizer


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


class FakeFieldLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts.append(user_prompt)
        if "Field: methodology" in user_prompt:
            return json.dumps(
                {
                    "value": "Active probes",
                    "sources": [
                        {"source_index": 1, "quote": "active probes"},
                        {"source_index": 1, "quote": "not in the chunk"},
                    ],
                }
            )
        if "Field: dataset" in user_prompt:
            return json.dumps({"value": None, "sources": []})
        if "Field: key_findings" in user_prompt:
            return json.dumps(
                {
                    "items": [
                        {
                            "text": "Latency is lower",
                            "sources": [
                                {
                                    "source_index": 1,
                                    "quote": "latency is lower",
                                }
                            ],
                        }
                    ]
                }
            )
        return json.dumps(
            {
                "items": [
                    {
                        "text": "No OCR",
                        "sources": [
                            {"source_index": 1, "quote": "no OCR"}
                        ],
                    }
                ]
            }
        )


def test_analyze_paper_returns_field_sources_and_verifies_quotes() -> None:
    llm = FakeFieldLLM()
    chunks = [
        _chunk(
            "docA",
            2,
            "We use active probes as our methodology on the dataset and report "
            "findings that latency is lower, with limitations due to no OCR.",
        ),
        _chunk("docB", 1, "Unrelated paper."),
    ]
    analyzer = ResearchAnalyzer(
        llm=llm,
        chunks=chunks,
        tokenizer=WordTokenizer(),
        max_context_tokens=500,
    )

    analysis = analyzer.analyze_paper("docA")

    assert len(llm.prompts) == 4
    assert all("docB" not in prompt for prompt in llm.prompts)
    assert analysis.methodology.value == "Active probes"
    assert analysis.methodology.sources[0].chunk_id == "docA-p2"
    assert analysis.methodology.sources[0].page == 2
    assert analysis.methodology.sources[0].quote == "active probes"
    assert any("dropped quote" in warning for warning in analysis.warnings)
    assert analysis.dataset.value is None
    assert analysis.dataset.sources == []
    assert analysis.key_findings[0].text == "Latency is lower"
    assert analysis.key_findings[0].sources[0].quote == "latency is lower"
    assert analysis.limitations[0].sources[0].quote == "no OCR"
    assert analysis.missing_fields == ["dataset"]
    assert analysis.cited_pages == [2]


def test_analyze_paper_without_document_chunks_skips_llm() -> None:
    llm = FakeFieldLLM()
    analyzer = ResearchAnalyzer(llm=llm, chunks=[])

    analysis = analyzer.analyze_paper("missing")

    assert llm.prompts == []
    assert set(analysis.missing_fields) == {
        "methodology",
        "dataset",
        "key_findings",
        "limitations",
    }


def test_compare_paper_analyses_includes_sources_per_dimension() -> None:
    llm = FakeFieldLLM()
    chunks = [
        _chunk(
            "docA",
            2,
            "We use active probes as our methodology on the dataset and report "
            "findings that latency is lower, with limitations due to no OCR.",
        )
    ]
    analyzer = ResearchAnalyzer(
        llm=llm,
        chunks=chunks,
        tokenizer=WordTokenizer(),
        max_context_tokens=500,
    )
    analysis = analyzer.analyze_paper("docA")

    payload = compare_paper_analyses(
        [analysis],
        {"docA": {"source_file": "a.pdf"}},
    )

    assert payload["papers"][0]["document_id"] == "docA"
    methodology = payload["dimensions"][0]
    assert methodology["name"] == "methodology"
    entry = methodology["entries"][0]
    assert entry["source_file"] == "a.pdf"
    assert entry["value"] == "Active probes"
    assert entry["sources"][0]["chunk_id"] == "docA-p2"
