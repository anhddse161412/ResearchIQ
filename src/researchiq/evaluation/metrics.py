from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvalSample:
    query: str
    relevant_ids: set[str]


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not relevant_ids:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> float:
    if not relevant_ids:
        return 0.0
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not relevant_ids:
        return 0.0

    dcg = 0.0
    seen: set[str] = set()
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids and cid not in seen:
            seen.add(cid)
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def evaluate_retriever(
    retriever: Any,
    samples: list[EvalSample],
    k: int = 5,
) -> dict[str, Any]:
    """Compute Recall@K, MRR, NDCG@K and per-query breakdown for one retriever."""
    if not samples:
        return {"recall@k": 0.0, "mrr": 0.0, "ndcg@k": 0.0, "per_query": []}

    per_query: list[dict[str, Any]] = []
    for sample in samples:
        results = retriever.search(sample.query, top_k=k)
        retrieved_ids = [r["chunk_id"] for r in results]
        per_query.append(
            {
                "query": sample.query,
                "recall@k": round(
                    recall_at_k(retrieved_ids, sample.relevant_ids, k), 4
                ),
                "rr": round(
                    reciprocal_rank(retrieved_ids, sample.relevant_ids), 4
                ),
                "ndcg@k": round(
                    ndcg_at_k(retrieved_ids, sample.relevant_ids, k), 4
                ),
            }
        )

    n = len(per_query)
    return {
        "k": k,
        "num_queries": n,
        "recall@k": round(sum(q["recall@k"] for q in per_query) / n, 4),
        "mrr": round(sum(q["rr"] for q in per_query) / n, 4),
        "ndcg@k": round(sum(q["ndcg@k"] for q in per_query) / n, 4),
        "per_query": per_query,
    }


def run_ablation(
    retrievers: dict[str, Any],
    samples: list[EvalSample],
    k: int = 5,
) -> dict[str, dict[str, Any]]:
    """Run the same evaluation set across multiple retriever configurations."""
    return {
        name: evaluate_retriever(retriever, samples, k=k)
        for name, retriever in retrievers.items()
    }
