import json
from pathlib import Path

import numpy as np
import pytest

from researchiq.retrieval.embeddings import (
    EmbeddingValidationError,
    build_embeddings,
    build_index_files,
    chunk_dataset_hash,
    load_embedding_manifest,
    validate_embeddings,
    write_embedding_manifest,
)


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
            "document_id": "sha256:d1",
            "page_start": 2,
            "page_end": 2,
            "text": "Gaming latency evaluation.",
        },
    ]


def _write(tmp_path: Path) -> tuple[list[dict], np.ndarray, dict, Path]:
    chunks = _chunks()
    embeddings_path = tmp_path / "embeddings.npy"
    manifest_path = tmp_path / "embedding_manifest.json"
    metadata = build_index_files(
        chunks,
        embeddings_path=embeddings_path,
        manifest_path=manifest_path,
        embedder=FakeEmbedder(),
        chunker_config={"max_chars": 1800},
    )
    return chunks, np.load(embeddings_path), metadata, manifest_path


def test_build_index_files_writes_npy_and_manifest(tmp_path: Path) -> None:
    chunks, embeddings, metadata, manifest_path = _write(tmp_path)

    assert embeddings.shape == (2, 3)
    assert embeddings.dtype == np.float32
    assert manifest_path.exists()

    on_disk = load_embedding_manifest(manifest_path)
    assert on_disk["model_name"] == "fake-embedder"
    assert on_disk["model_revision"] == "test-revision"
    assert on_disk["dimension"] == 3
    assert on_disk["normalized"] is True
    assert on_disk["chunk_count"] == 2
    assert on_disk["chunk_ids"] == ["c1", "c2"]
    assert on_disk["chunker_config"] == {"max_chars": 1800}
    assert on_disk["chunk_dataset_hash"] == chunk_dataset_hash(chunks)
    assert on_disk["created_at"]

    # The freshly written index must validate against its own chunks.
    validate_embeddings(chunks, embeddings, metadata)


def test_build_embeddings_handles_empty_chunk_list() -> None:
    embeddings = build_embeddings([], FakeEmbedder())
    assert embeddings.shape == (0, 0)


def test_validate_rejects_chunk_vector_count_mismatch(tmp_path: Path) -> None:
    chunks, embeddings, metadata, _ = _write(tmp_path)

    with pytest.raises(EmbeddingValidationError, match="count mismatch"):
        validate_embeddings(chunks[:1], embeddings, metadata)


def test_validate_rejects_dimension_mismatch(tmp_path: Path) -> None:
    chunks, embeddings, metadata, _ = _write(tmp_path)
    metadata["dimension"] = 99

    with pytest.raises(EmbeddingValidationError, match="dimension mismatch"):
        validate_embeddings(chunks, embeddings, metadata)


def test_validate_rejects_chunk_order_mismatch(tmp_path: Path) -> None:
    chunks, embeddings, metadata, _ = _write(tmp_path)
    metadata["chunk_ids"] = list(reversed(metadata["chunk_ids"]))

    with pytest.raises(EmbeddingValidationError, match="ordering mismatch"):
        validate_embeddings(chunks, embeddings, metadata)


def test_validate_rejects_dtype_mismatch(tmp_path: Path) -> None:
    chunks, embeddings, metadata, _ = _write(tmp_path)
    metadata["dtype"] = "float64"

    with pytest.raises(EmbeddingValidationError, match="dtype mismatch"):
        validate_embeddings(chunks, embeddings, metadata)


def test_validate_rejects_nan_or_inf(tmp_path: Path) -> None:
    chunks, embeddings, metadata, _ = _write(tmp_path)
    embeddings = embeddings.copy()
    embeddings[0, 0] = np.nan

    with pytest.raises(EmbeddingValidationError, match="NaN or Inf"):
        validate_embeddings(chunks, embeddings, metadata)


def test_validate_rejects_stale_chunk_dataset(tmp_path: Path) -> None:
    chunks, embeddings, metadata, _ = _write(tmp_path)
    chunks[0]["text"] = "Completely different text after re-chunking."

    with pytest.raises(EmbeddingValidationError, match="stale"):
        validate_embeddings(chunks, embeddings, metadata)


def test_manifest_errors_include_rebuild_hint(tmp_path: Path) -> None:
    chunks, embeddings, metadata, _ = _write(tmp_path)
    metadata["chunk_ids"] = []

    with pytest.raises(EmbeddingValidationError) as excinfo:
        validate_embeddings(chunks, embeddings, metadata)

    assert "researchiq index" in str(excinfo.value)


def test_write_embedding_manifest_is_valid_json(tmp_path: Path) -> None:
    chunks = _chunks()
    embeddings = build_embeddings(chunks, FakeEmbedder())
    manifest_path = tmp_path / "nested" / "embedding_manifest.json"

    write_embedding_manifest(manifest_path, chunks, embeddings, FakeEmbedder())

    assert json.loads(manifest_path.read_text(encoding="utf-8"))["chunk_count"] == 2
