from __future__ import annotations

import math
import time
from typing import Any, Iterable

from researchiq.evaluation.metrics import (
    EvalSample,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

DEFAULT_KS = (5, 10)


def _normalize_ks(ks: Iterable[int]) -> list[int]:
    values = sorted({int(k) for k in ks})
    if not values:
        raise ValueError("ks must not be empty")
    if any(k <= 0 for k in values):
        raise ValueError("ks must contain positive integers")
    return values


def _aggregate(
    rows: list[dict[str, Any]], ks: list[int]
) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for k in ks:
        key = str(k)
        n = len(rows)
        if n == 0:
            metrics[key] = {
                f"recall@{k}": 0.0,
                "mrr": 0.0,
                f"ndcg@{k}": 0.0,
            }
            continue
        metrics[key] = {
            f"recall@{k}": round(
                sum(row["metrics"][key][f"recall@{k}"] for row in rows) / n, 4
            ),
            "mrr": round(
                sum(row["metrics"][key]["rr"] for row in rows) / n, 4
            ),
            f"ndcg@{k}": round(
                sum(row["metrics"][key][f"ndcg@{k}"] for row in rows) / n, 4
            ),
        }
    return metrics


def evaluate_retriever_at_ks(
    retriever: Any,
    samples: list[EvalSample],
    ks: Iterable[int] = DEFAULT_KS,
) -> dict[str, Any]:
    """Evaluate one retriever once per query at max(ks), then report all cuts."""
    ks_list = _normalize_ks(ks)
    max_k = max(ks_list)

    per_query: list[dict[str, Any]] = []
    latencies: list[float] = []
    for sample in samples:
        started = time.perf_counter()
        results = retriever.search(sample.query, top_k=max_k)
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        latencies.append(latency_ms)
        retrieved_ids = [item["chunk_id"] for item in results]

        query_metrics: dict[str, dict[str, float]] = {}
        for k in ks_list:
            query_metrics[str(k)] = {
                f"recall@{k}": round(
                    recall_at_k(retrieved_ids, sample.relevant_ids, k), 4
                ),
                "rr": round(
                    reciprocal_rank(retrieved_ids[:k], sample.relevant_ids), 4
                ),
                f"ndcg@{k}": round(
                    ndcg_at_k(retrieved_ids, sample.relevant_ids, k), 4
                ),
            }
        per_query.append(
            {
                "query_id": sample.query_id,
                "query": sample.query,
                "category": sample.category,
                "latency_ms": latency_ms,
                "retrieved_ids": retrieved_ids,
                "metrics": query_metrics,
            }
        )

    metrics = _aggregate(per_query, ks_list)
    categories = sorted({sample.category for sample in samples})
    by_category: dict[str, dict[str, dict[str, float]]] = {}
    for category in categories:
        rows = [row for row in per_query if row["category"] == category]
        by_category[category] = _aggregate(rows, ks_list)

    failure_cases = []
    for sample, row in zip(samples, per_query):
        recall = row["metrics"][str(max_k)][f"recall@{max_k}"]
        rr = row["metrics"][str(max_k)]["rr"]
        if recall < 1.0 or rr == 0.0:
            failure_cases.append(
                {
                    "query_id": sample.query_id,
                    "query": sample.query,
                    "category": sample.category,
                    f"recall@{max_k}": recall,
                    "rr": rr,
                    "rationale": sample.rationale,
                }
            )

    ordered = sorted(latencies)
    p95_index = (
        min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
        if ordered
        else 0
    )
    return {
        "metrics": metrics,
        "latency_ms_mean": round(sum(latencies) / len(latencies), 3)
        if latencies
        else 0.0,
        "latency_ms_p95": round(ordered[p95_index], 3) if ordered else 0.0,
        "by_category": by_category,
        "failure_cases": failure_cases,
        "per_query": per_query,
    }


def run_benchmark(
    retrievers: dict[str, Any],
    samples: list[EvalSample],
    ks: Iterable[int] = DEFAULT_KS,
) -> dict[str, Any]:
    """Run every retriever configuration over the same labelled queries."""
    ks_list = _normalize_ks(ks)
    return {
        "ks": ks_list,
        "num_queries": len(samples),
        "categories": sorted({sample.category for sample in samples}),
        "retrievers": {
            name: evaluate_retriever_at_ks(retriever, samples, ks_list)
            for name, retriever in retrievers.items()
        },
    }


def render_markdown(
    report: dict[str, Any], meta: dict[str, Any] | None = None
) -> str:
    """Render a benchmark report as a readable Markdown document."""
    ks = [int(k) for k in report.get("ks", DEFAULT_KS)]
    max_k = max(ks)
    lines: list[str] = ["# Retrieval Benchmark", ""]

    if meta:
        lines.append("## Run metadata")
        lines.append("")
        lines.append(f"- Generated at: `{meta.get('generated_at', 'unknown')}`")
        lines.append(f"- Queries: {report.get('num_queries', 0)}")
        lines.append(f"- Categories: {', '.join(report.get('categories', []))}")
        if "chunk_count" in meta:
            lines.append(f"- Indexed chunks: {meta['chunk_count']}")
        if "embedding_model" in meta:
            lines.append(f"- Embedding model: `{meta['embedding_model']}`")
        if "reranker_model" in meta:
            lines.append(f"- Reranker model: `{meta['reranker_model']}`")
        lines.append("")

    lines.append("## Overall metrics")
    lines.append("")
    header = ["Retriever"]
    for k in ks:
        header.extend([f"Recall@{k}", f"MRR@{k}", f"NDCG@{k}"])
    header.extend(["Latency mean (ms)", "P95 (ms)"])
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for name, data in report.get("retrievers", {}).items():
        metrics = data.get("metrics", {})
        row = [name]
        for k in ks:
            stats = metrics.get(str(k), {})
            row.extend(
                [
                    f"{stats.get(f'recall@{k}', 0.0):.4f}",
                    f"{stats.get('mrr', 0.0):.4f}",
                    f"{stats.get(f'ndcg@{k}', 0.0):.4f}",
                ]
            )
        row.extend(
            [
                f"{data.get('latency_ms_mean', 0.0):.3f}",
                f"{data.get('latency_ms_p95', 0.0):.3f}",
            ]
        )
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    categories = report.get("categories", [])
    if categories:
        lines.append(f"## Breakdown by category (Recall@{max_k})")
        lines.append("")
        lines.append(
            "| Retriever | " + " | ".join(categories) + " |"
        )
        lines.append(
            "|" + "|".join(["---"] * (len(categories) + 1)) + "|"
        )
        for name, data in report.get("retrievers", {}).items():
            by_category = data.get("by_category", {})
            row = [name]
            for category in categories:
                stats = by_category.get(category, {}).get(str(max_k), {})
                row.append(f"{stats.get(f'recall@{max_k}', 0.0):.4f}")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    lines.append("## Failure cases")
    lines.append("")
    any_failures = False
    for name, data in report.get("retrievers", {}).items():
        failures = data.get("failure_cases", [])
        if not failures:
            continue
        any_failures = True
        lines.append(f"### {name} ({len(failures)})")
        lines.append("")
        for failure in failures:
            lines.append(
                f"- `{failure.get('query_id', '')}` "
                f"[{failure.get('category', '')}] "
                f"Recall@{max_k}={failure.get(f'recall@{max_k}', 0.0):.2f}, "
                f"RR={failure.get('rr', 0.0):.2f} — {failure.get('query', '')}"
            )
        lines.append("")
    if not any_failures:
        lines.append("No failures under the current labels.")
        lines.append("")

    return "\n".join(lines)
