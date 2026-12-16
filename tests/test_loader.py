import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from researchiq.api.app import create_app
from researchiq.retrieval.embeddings import build_index_files
from researchiq.retrieval.loader import STATUS_EMPTY, STATUS_INVALID, STATUS_OK, load_index


class FakeEmbedder:
    model_name = "fake-embedder"
    model_revision = "test-revision"
    normalized = True

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            [[float(len(text)), 1.0, 0.5] for text in texts],
            dtype=np.float32,
        )


def _chunks() -> list[dict]:
    return [
        {
            "chunk_id": "c1",
            "document_id": "sha256:d1",
            "page_start": 1,
            "page_end": 1,
            "text": "Network anomaly detection.",
        },
        {
            "chunk_id": "c2",
            "document_id": "sha256:d2",
            "page_start": 3,
            "page_end": 3,
            "text": "Gaming latency evaluation.",
        },
    ]


def _prepare(tmp_path: Path) -> tuple[Path, Path, Path]:
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        "\n".join(json.dumps(chunk) for chunk in _chunks()) + "\n",
        encoding="utf-8",
    )
    embeddings_path = tmp_path / "embeddings.npy"
    manifest_path = tmp_path / "embedding_manifest.json"
    build_index_files(
        _chunks(),
        embeddings_path=embeddings_path,
        manifest_path=manifest_path,
        embedder=FakeEmbedder(),
    )
    return chunks_path, embeddings_path, manifest_path


def _load(tmp_path: Path):
    chunks_path, embeddings_path, manifest_path = _prepare(tmp_path)
    return load_index(
        chunks_path=chunks_path,
        embeddings_path=embeddings_path,
        embedding_manifest_path=manifest_path,
        embedder=FakeEmbedder(),
    )


def test_load_index_ok_builds_all_retrievers(tmp_path: Path) -> None:
    bundle = _load(tmp_path)

    assert bundle.status == STATUS_OK
    assert bundle.error is None
    assert len(bundle.chunks) == 2
    assert bundle.bm25 is not None
    assert bundle.dense is not None
    assert bundle.hybrid is not None
    assert bundle.bm25.search("latency", top_k=1)[0]["chunk_id"] == "c2"


def test_load_index_reads_documents_for_source_enrichment(
    tmp_path: Path,
) -> None:
    chunks_path, embeddings_path, manifest_path = _prepare(tmp_path)
    documents_path = tmp_path / "documents.jsonl"
    documents_path.write_text(
        json.dumps(
            {
                "document_id": "sha256:d1",
                "source_file": "paper.pdf",
                "page_count": 4,
                "metadata": {"title": "Paper One"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    bundle = load_index(
        chunks_path=chunks_path,
        embeddings_path=embeddings_path,
        embedding_manifest_path=manifest_path,
        embedder=FakeEmbedder(),
        documents_path=documents_path,
    )

    assert bundle.documents["sha256:d1"]["source_file"] == "paper.pdf"
    assert bundle.documents["sha256:d1"]["title"] == "Paper One"
    assert bundle.documents["sha256:d1"]["page_count"] == 4


def test_load_index_is_empty_without_chunks(tmp_path: Path) -> None:
    bundle = load_index(
        chunks_path=tmp_path / "missing.jsonl",
        embeddings_path=tmp_path / "embeddings.npy",
        embedding_manifest_path=tmp_path / "embedding_manifest.json",
        embedder=FakeEmbedder(),
    )

    assert bundle.status == STATUS_EMPTY
    assert "researchiq ingest" in (bundle.error or "")


def test_load_index_fails_closed_without_embedding_manifest(tmp_path: Path) -> None:
    chunks_path, embeddings_path, manifest_path = _prepare(tmp_path)
    manifest_path.unlink()

    bundle = load_index(
        chunks_path=chunks_path,
        embeddings_path=embeddings_path,
        embedding_manifest_path=manifest_path,
        embedder=FakeEmbedder(),
    )

    assert bundle.status == STATUS_INVALID
    assert "researchiq index" in (bundle.error or "")
    assert bundle.hybrid is None


def test_load_index_fails_closed_when_chunks_change(tmp_path: Path) -> None:
    chunks_path, embeddings_path, manifest_path = _prepare(tmp_path)
    extra = {
        "chunk_id": "c3",
        "document_id": "sha256:d3",
        "page_start": 4,
        "page_end": 4,
        "text": "A brand new chunk that has no stored vector.",
    }
    with chunks_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(extra) + "\n")

    bundle = load_index(
        chunks_path=chunks_path,
        embeddings_path=embeddings_path,
        embedding_manifest_path=manifest_path,
        embedder=FakeEmbedder(),
    )

    assert bundle.status == STATUS_INVALID
    assert "count mismatch" in (bundle.error or "")
    assert bundle.hybrid is None


def test_api_returns_503_and_degraded_health_for_invalid_index() -> None:
    app = create_app(
        index_status=STATUS_INVALID,
        index_error="Embedding index is stale. Run: uv run researchiq index",
    )
    client = TestClient(app)

    health = client.get("/health").json()
    assert health["status"] == "degraded"
    assert health["index_status"] == STATUS_INVALID

    search = client.post("/search", json={"query": "latency", "mode": "hybrid"})
    assert search.status_code == 503
    assert "researchiq index" in search.json()["detail"]

    ask = client.post("/ask", json={"question": "What?"})
    assert ask.status_code == 503
