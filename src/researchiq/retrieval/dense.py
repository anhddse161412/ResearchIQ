from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into a 2D float32 array of shape (N, D)."""
        ...


class SentenceTransformerEmbedder:
    """Wrapper around sentence-transformers for dense text embeddings."""

    # Stored in embedding_manifest.json so a stale index can be detected.
    model_revision = "unknown"
    normalized = True

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def cosine_similarity_matrix(
    query_vec: np.ndarray,
    doc_matrix: np.ndarray,
) -> np.ndarray:
    """Compute cosine similarity between a 1D query vector and 2D doc matrix."""
    if doc_matrix.size == 0:
        return np.empty((0,), dtype=np.float32)

    q_norm = float(np.linalg.norm(query_vec))
    if q_norm == 0.0:
        return np.zeros((doc_matrix.shape[0],), dtype=np.float32)

    doc_norms = np.linalg.norm(doc_matrix, axis=1)
    safe_norms = np.where(doc_norms == 0.0, 1.0, doc_norms)
    sims = (doc_matrix @ query_vec) / (safe_norms * q_norm)
    return np.where(doc_norms == 0.0, 0.0, sims).astype(np.float32)


class DenseIndex:
    """In-memory semantic vector index using cosine similarity."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        embedder: Embedder,
        embeddings: np.ndarray | None = None,
    ) -> None:
        self.chunks = chunks
        self.embedder = embedder
        if embeddings is not None:
            self.embeddings = np.asarray(embeddings, dtype=np.float32)
        elif chunks:
            self.embeddings = embedder.encode([c["text"] for c in chunks])
        else:
            self.embeddings = np.empty((0, 0), dtype=np.float32)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.embeddings)

    @classmethod
    def load(
        cls,
        path: Path,
        chunks: list[dict[str, Any]],
        embedder: Embedder,
    ) -> DenseIndex:
        embeddings = np.load(path)
        return cls(chunks=chunks, embedder=embedder, embeddings=embeddings)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not query.strip() or not self.chunks:
            return []

        query_vec = self.embedder.encode([query])[0]
        scores = cosine_similarity_matrix(query_vec, self.embeddings)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: list[dict[str, Any]] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "score": round(float(scores[int(idx)]), 4),
                    "chunk_id": chunk["chunk_id"],
                    "document_id": chunk["document_id"],
                    "page_start": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "text": chunk["text"],
                }
            )
        return results
