import numpy as np
import pytest

from researchiq.retrieval.dense import DenseIndex, cosine_similarity_matrix


class FakeEmbedder:
    """Deterministic bag-of-concepts embedder for fast offline unit tests."""

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            t = text.lower()
            vectors.append(
                [
                    float("traffic" in t or "pedestrian" in t or "collision" in t),
                    float("network" in t or "latency" in t or "gaming" in t),
                    float("cooking" in t or "recipe" in t),
                ]
            )
        return np.asarray(vectors, dtype=np.float32)


def test_cosine_similarity_handles_zero_and_orthogonal_vectors() -> None:
    docs = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    sims = cosine_similarity_matrix(np.asarray([2.0, 0.0], dtype=np.float32), docs)
    assert np.allclose(sims, [1.0, 0.0, 0.0])


def test_dense_index_ranks_semantically_closest_chunk_first() -> None:
    chunks = [
        {
            "chunk_id": "c1",
            "document_id": "d1",
            "page_start": 1,
            "page_end": 1,
            "text": "Distributed multi-party online gaming latency evaluation.",
        },
        {
            "chunk_id": "c2",
            "document_id": "d2",
            "page_start": 3,
            "page_end": 3,
            "text": "Pedestrian safety analysis at urban intersections.",
        },
    ]
    index = DenseIndex(chunks, embedder=FakeEmbedder())
    # Notice "traffic collision" shares no exact keyword with "pedestrian", yet matches concept dim 0.
    results = index.search("traffic collision", top_k=1)

    assert len(results) == 1
    assert results[0]["chunk_id"] == "c2"
    assert results[0]["score"] == pytest.approx(1.0)


def test_dense_index_save_and_load(tmp_path) -> None:
    chunks = [
        {
            "chunk_id": "c1",
            "document_id": "d1",
            "page_start": 1,
            "page_end": 1,
            "text": "Network anomaly detection.",
        }
    ]
    embedder = FakeEmbedder()
    index = DenseIndex(chunks, embedder=embedder)
    save_path = tmp_path / "embeddings.npy"
    index.save(save_path)

    loaded = DenseIndex.load(save_path, chunks=chunks, embedder=embedder)
    assert np.allclose(loaded.embeddings, index.embeddings)
    assert loaded.search("network", top_k=1)[0]["chunk_id"] == "c1"


def test_dense_index_empty_and_invalid_top_k() -> None:
    index = DenseIndex([], embedder=FakeEmbedder())
    assert index.search("anything") == []
    with pytest.raises(ValueError):
        index.search("anything", top_k=0)
