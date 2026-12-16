from __future__ import annotations

from typing import Any


def _format_table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Render a compact fixed-width text table."""
    widths = [len(cell) for cell in header]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def render(row: list[str]) -> str:
        return "  ".join(
            cell.ljust(widths[index]) for index, cell in enumerate(row)
        ).rstrip()

    lines = [render(header), "  ".join("-" * width for width in widths)]
    lines.extend(render(row) for row in rows)
    return lines


def render_retrieval_table(
    report: dict[str, Any], meta: dict[str, Any] | None = None
) -> str:
    """Render retrieval benchmark metrics as console-friendly text."""
    ks = [int(k) for k in report.get("ks", (5, 10))]
    lines: list[str] = []

    title = "Retrieval benchmark"
    details: list[str] = []
    if meta:
        if "chunk_count" in meta:
            details.append(f"{meta['chunk_count']} chunks")
        if "embedding_model" in meta:
            details.append(f"embedding={meta['embedding_model']}")
        if "reranker_model" in meta:
            details.append(f"reranker={meta['reranker_model']}")
    if details:
        title += f" ({', '.join(details)})"
    lines.append(title)
    lines.append(f"Queries: {report.get('num_queries', 0)}")
    lines.append("")

    header = ["Retriever"]
    for k in ks:
        header.extend([f"Recall@{k}", f"MRR@{k}", f"NDCG@{k}"])
    header.extend(["Mean ms", "P95 ms"])

    rows: list[list[str]] = []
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
                f"{data.get('latency_ms_mean', 0.0):.1f}",
                f"{data.get('latency_ms_p95', 0.0):.1f}",
            ]
        )
        rows.append(row)
    lines.extend(_format_table(header, rows))

    categories = report.get("categories", [])
    if categories:
        max_k = max(ks)
        lines.append("")
        lines.append(f"Recall@{max_k} by category")
        category_rows: list[list[str]] = []
        for name, data in report.get("retrievers", {}).items():
            by_category = data.get("by_category", {})
            row = [name]
            for category in categories:
                stats = by_category.get(category, {}).get(str(max_k), {})
                row.append(f"{stats.get(f'recall@{max_k}', 0.0):.4f}")
            category_rows.append(row)
        lines.extend(
            _format_table(["Retriever", *categories], category_rows)
        )

    failure_counts = [
        f"{name}={len(data.get('failure_cases', []))}"
        for name, data in report.get("retrievers", {}).items()
    ]
    lines.append("")
    lines.append(f"Failure cases (max k): {', '.join(failure_counts)}")
    return "\n".join(lines)


def render_rag_table(
    report: dict[str, Any], meta: dict[str, Any] | None = None
) -> str:
    """Render RAG evaluation metrics as console-friendly text."""
    lines = ["RAG evaluation"]
    details: list[str] = []
    if meta:
        if meta.get("provider"):
            details.append(f"provider={meta['provider']}")
        if meta.get("model"):
            details.append(f"model={meta['model']}")
    if details:
        lines[0] += f" ({', '.join(details)})"
    lines.append("")

    rows: list[list[str]] = []
    for key in (
        "num_questions",
        "errors",
        "abstention_accuracy",
        "citation_precision",
        "citation_recall",
        "sources_coverage",
        "latency_ms_mean",
        "latency_ms_p95",
    ):
        value = report.get(key, 0)
        if isinstance(value, float):
            rendered = f"{value:.4f}"
        else:
            rendered = str(value)
        rows.append([key, rendered])
    lines.extend(_format_table(["Metric", "Value"], rows))

    abstained = sum(1 for row in report.get("rows", []) if row.get("abstained"))
    total = len(report.get("rows", []))
    if total:
        lines.append("")
        lines.append(f"Abstained: {abstained}/{total}")
    return "\n".join(lines)
