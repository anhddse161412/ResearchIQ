from fastapi.testclient import TestClient

from researchiq.analysis.extractor import (
    EvidenceField,
    FieldSource,
    FindingItem,
    PaperAnalysis,
)
from researchiq.api.app import create_app
from researchiq.rag.engine import RAGEngine


class StubRetriever:
    def __init__(self, tag: str) -> None:
        self.tag = tag

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        return [
            {
                "score": 1.0,
                "chunk_id": f"{self.tag}-c1",
                "document_id": "sha256:doc1",
                "page_start": 1,
                "page_end": 1,
                "text": f"{self.tag} match for {query}",
            }
        ][:top_k]


class StubLLM:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "Grounded answer [Source 1]."


def test_health_endpoint() -> None:
    app = create_app(chunk_count=89, rag=None)
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {
        "status": "ok",
        "chunks_loaded": 89,
        "rag_enabled": False,
        "index_status": "ok",
        "index_error": None,
    }


def test_search_endpoint_routes_to_requested_mode() -> None:
    bm25 = StubRetriever("bm25")
    hybrid = StubRetriever("hybrid")
    app = create_app(bm25=bm25, hybrid=hybrid, chunk_count=10)
    client = TestClient(app)

    res = client.post("/search", json={"query": "latency", "top_k": 3, "mode": "bm25"})
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "bm25"
    assert body["results"][0]["chunk_id"] == "bm25-c1"
    assert "latency_ms" in body


def test_search_endpoint_returns_503_when_mode_uninitialized() -> None:
    app = create_app()
    client = TestClient(app)
    res = client.post("/search", json={"query": "latency", "mode": "dense"})
    assert res.status_code == 503


def test_ask_endpoint_returns_cited_answer_and_503_when_unconfigured() -> None:
    client_no_rag = TestClient(create_app())
    assert client_no_rag.post("/ask", json={"question": "What?"}).status_code == 503

    rag = RAGEngine(retriever=StubRetriever("hybrid"), llm=StubLLM())
    client = TestClient(create_app(rag=rag, chunk_count=1))
    res = client.post("/ask", json={"question": "What?", "top_k": 2})
    assert res.status_code == 200
    body = res.json()
    assert body["abstained"] is False
    assert len(body["cited_sources"]) == 1
    assert "latency_ms" in body


def test_ask_rejects_blank_question() -> None:
    client = TestClient(create_app())
    res = client.post("/ask", json={"question": "   "})
    assert res.status_code == 422


def test_ask_returns_502_with_request_id_when_provider_fails() -> None:
    class FailingLLM:
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            raise RuntimeError("Ollama is down")

    rag = RAGEngine(retriever=StubRetriever("hybrid"), llm=FailingLLM())
    client = TestClient(create_app(rag=rag, chunk_count=1))
    res = client.post(
        "/ask",
        json={"question": "What?"},
        headers={"X-Request-ID": "req-123"},
    )
    assert res.status_code == 502
    assert "LLM provider error" in res.json()["detail"]
    assert res.headers["X-Request-ID"] == "req-123"


class StubAnalyzer:
    def analyze_paper(self, document_id: str) -> PaperAnalysis:
        source = FieldSource(chunk_id="c1", page=2, quote="evidence")
        return PaperAnalysis(
            document_id=document_id,
            methodology=EvidenceField(value="Active probes", sources=[source]),
            dataset=EvidenceField(value=None),
            key_findings=[FindingItem(text="Finds faults", sources=[source])],
            limitations=[],
            missing_fields=["dataset", "limitations"],
            cited_pages=[2],
        )


DOCUMENTS = {
    "doc1": {
        "document_id": "doc1",
        "source_file": "a.pdf",
        "title": "Paper A",
        "page_count": 3,
    },
    "doc2": {
        "document_id": "doc2",
        "source_file": "b.pdf",
        "title": "Paper B",
        "page_count": 2,
    },
}


def test_papers_endpoints_list_analyze_and_compare() -> None:
    app = create_app(
        chunk_count=2,
        documents=DOCUMENTS,
        analyzer=StubAnalyzer(),
    )
    client = TestClient(app)

    listing = client.get("/papers")
    assert listing.status_code == 200
    assert [paper["document_id"] for paper in listing.json()["papers"]] == [
        "doc1",
        "doc2",
    ]

    analysis = client.post("/papers/doc1/analyze")
    assert analysis.status_code == 200
    body = analysis.json()
    assert body["document_id"] == "doc1"
    assert body["methodology"]["value"] == "Active probes"
    assert body["methodology"]["sources"][0]["page"] == 2

    compared = client.post(
        "/papers/compare", json={"document_ids": ["doc1", "doc2"]}
    )
    assert compared.status_code == 200
    payload = compared.json()
    assert len(payload["papers"]) == 2
    assert [dimension["name"] for dimension in payload["dimensions"]] == [
        "methodology",
        "dataset",
        "key_findings",
        "limitations",
    ]


def test_papers_endpoints_validate_unknown_and_missing_analyzer() -> None:
    client = TestClient(
        create_app(chunk_count=2, documents=DOCUMENTS, analyzer=None)
    )
    assert client.post("/papers/unknown/analyze").status_code == 404
    assert client.post("/papers/doc1/analyze").status_code == 503

    duplicate = client.post(
        "/papers/compare", json={"document_ids": ["doc1", "doc1"]}
    )
    assert duplicate.status_code == 422
