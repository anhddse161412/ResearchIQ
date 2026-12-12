from fastapi.testclient import TestClient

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
    assert res.json() == {"status": "ok", "chunks_loaded": 89, "rag_enabled": False}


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
