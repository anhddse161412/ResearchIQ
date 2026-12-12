from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization suitable for keyword matching."""
    return re.findall(r"\b\w+\b", text.lower())


class BM25Index:
    """In-memory Okapi BM25 retriever built from scratch with Python stdlib."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.n_docs = len(chunks)

        self.doc_term_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        doc_freqs: Counter[str] = Counter()

        for chunk in chunks:
            tokens = tokenize(chunk["text"])
            tf = Counter(tokens)
            self.doc_term_freqs.append(tf)
            self.doc_lens.append(len(tokens))
            for term in tf:
                doc_freqs[term] += 1

        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 0.0
        # +1 inside log keeps IDF non-negative on small corpora (Lucene/BM25+ convention).
        self.idf: dict[str, float] = {
            term: math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in doc_freqs.items()
        }

    def score_chunk(self, query_tokens: list[str], idx: int) -> float:
        if self.n_docs == 0 or self.avgdl == 0.0:
            return 0.0

        tf_map = self.doc_term_freqs[idx]
        dl = self.doc_lens[idx]
        norm = 1.0 - self.b + self.b * (dl / self.avgdl)

        score = 0.0
        for term in query_tokens:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            idf = self.idf.get(term, 0.0)
            score += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
        return score

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_tokens = tokenize(query)
        if not query_tokens or self.n_docs == 0:
            return []

        scored: list[tuple[float, int]] = []
        for idx in range(self.n_docs):
            s = self.score_chunk(query_tokens, idx)
            if s > 0.0:
                scored.append((s, idx))

        scored.sort(key=lambda item: item[0], reverse=True)

        results: list[dict[str, Any]] = []
        for s, idx in scored[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                {
                    "score": round(s, 4),
                    "chunk_id": chunk["chunk_id"],
                    "document_id": chunk["document_id"],
                    "page_start": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "text": chunk["text"],
                }
            )
        return results
