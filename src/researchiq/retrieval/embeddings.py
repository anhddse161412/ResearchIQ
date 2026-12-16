from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np

REBUILD_HINT = "Run: uv run researchiq index"


class EmbeddingValidationError(ValueError):
    """Raised when stored vectors cannot be trusted for the current chunks."""


class SupportsEncode(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        ...


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def chunk_dataset_hash(chunks: list[dict[str, Any]]) -> str:
    """Fingerprint chunk ids and text so a changed chunk set invalidates vectors."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(str(chunk.get("chunk_id", "")).encode("utf-8"))
        digest.update(b"\x1f")
        digest.update(str(chunk.get("text", "")).encode("utf-8"))
        digest.update(b"\x1e")
    return digest.hexdigest()


def build_embeddings(
    chunks: list[dict[str, Any]], embedder: SupportsEncode
) -> np.ndarray:
    """Encode chunk text into a float32 matrix of shape (len(chunks), dimension)."""
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)
    vectors = embedder.encode([chunk["text"] for chunk in chunks])
    return np.asarray(vectors, dtype=np.float32)


def write_embedding_manifest(
    path: Path,
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    embedder: SupportsEncode,
    chunker_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist the metadata that ties vectors to their source chunks."""
    embeddings = np.asarray(embeddings)
    dimension = int(embeddings.shape[1]) if embeddings.ndim == 2 else 0

    metadata: dict[str, Any] = {
        "model_name": getattr(embedder, "model_name", "unknown"),
        "model_revision": getattr(embedder, "model_revision", "unknown"),
        "dimension": dimension,
        "normalized": bool(getattr(embedder, "normalized", True)),
        "dtype": str(embeddings.dtype),
        "chunk_count": len(chunks),
        "chunk_ids": [chunk["chunk_id"] for chunk in chunks],
        "chunk_dataset_hash": chunk_dataset_hash(chunks),
        "chunker_config": chunker_config or {},
        "created_at": utc_now(),
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return metadata


def build_index_files(
    chunks: list[dict[str, Any]],
    embeddings_path: Path,
    manifest_path: Path,
    embedder: SupportsEncode,
    chunker_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rebuild embeddings.npy and embedding_manifest.json from chunks."""
    embeddings = build_embeddings(chunks, embedder)

    embeddings_path = Path(embeddings_path)
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, embeddings)

    return write_embedding_manifest(
        manifest_path,
        chunks,
        embeddings,
        embedder,
        chunker_config=chunker_config,
    )


def load_embedding_manifest(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_embeddings(
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    """
    Fail loudly when vectors and chunks disagree.

    Order matters: the cheapest and most common failures come first so the
    error message points at the real cause.
    """
    embeddings = np.asarray(embeddings)

    if len(chunks) != embeddings.shape[0]:
        raise EmbeddingValidationError(
            "Chunk/vector count mismatch: "
            f"{len(chunks)} chunks vs {embeddings.shape[0]} vectors. "
            f"{REBUILD_HINT}"
        )

    expected_dimension = int(metadata.get("dimension") or 0)
    actual_dimension = int(embeddings.shape[1]) if embeddings.ndim == 2 else 0
    if actual_dimension != expected_dimension:
        raise EmbeddingValidationError(
            "Embedding dimension mismatch: "
            f"manifest expects {expected_dimension}, vectors have "
            f"{actual_dimension}. {REBUILD_HINT}"
        )

    current_ids = [chunk["chunk_id"] for chunk in chunks]
    if current_ids != list(metadata.get("chunk_ids") or []):
        raise EmbeddingValidationError(
            "Chunk ordering mismatch: stored vectors were built for a "
            f"different chunk set. {REBUILD_HINT}"
        )

    expected_dtype = metadata.get("dtype")
    if expected_dtype and str(embeddings.dtype) != str(np.dtype(expected_dtype)):
        raise EmbeddingValidationError(
            "Embedding dtype mismatch: "
            f"manifest expects {expected_dtype}, vectors have {embeddings.dtype}. "
            f"{REBUILD_HINT}"
        )

    if not np.isfinite(embeddings).all():
        raise EmbeddingValidationError(
            f"Embeddings contain NaN or Inf values. {REBUILD_HINT}"
        )

    if chunk_dataset_hash(chunks) != metadata.get("chunk_dataset_hash"):
        raise EmbeddingValidationError(
            "Embedding index is stale: chunk text changed after vectors were "
            f"built. {REBUILD_HINT}"
        )
