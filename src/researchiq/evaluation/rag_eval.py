from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("researchiq.evaluation.rag_eval")


@dataclass(frozen=True)
class RagEvalSample:
    sample_id: str
    question: str
    expected_chunk_ids: set[str]
    answerable: bool


def load_rag_eval_dataset(path: Path) -> list[RagEvalSample]:
    """Load answerable/unanswerable RAG evaluation questions from JSONL."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"RAG evaluation dataset not found: {path}")

    samples: list[RagEvalSample] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        record = json.loads(line)
        question = (record.get("question") or "").strip()
        if not question:
            raise ValueError(
                f"Missing question at line {line_number} in {path}"
            )
        samples.append(
            RagEvalSample(
                sample_id=str(record.get("id") or f"r{line_number:03d}"),
                question=question,
                expected_chunk_ids={
                    str(cid)
                    for cid in record.get("expected_chunk_ids", [])
                    if str(cid).strip()
                },
                answerable=bool(record.get("answerable", True)),
            )
        )
    return samples


def evaluate_rag(
    engine: Any,
    samples: list[RagEvalSample],
    top_k: int = 5,
) -> dict[str, Any]:
    """Score abstention, citations and latency of a RAG engine."""
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    cited_total = 0
    cited_expected = 0
    expected_total = 0
    expected_in_citation = 0
    expected_in_sources = 0
    abstention_correct = 0
    errors = 0

    for index, sample in enumerate(samples, start=1):
        expected = sample.expected_chunk_ids if sample.answerable else set()
        expected_total += len(expected)

        started = time.perf_counter()
        error: str | None = None
        try:
            response = engine.answer(sample.question, top_k=top_k)
        except RuntimeError as exc:
            error = str(exc)
            errors += 1
            response = {
                "answer": "",
                "abstained": False,
                "sources": [],
                "cited_sources": [],
            }
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        latencies.append(latency_ms)
        if error:
            logger.warning(
                "RAG eval %d/%d id=%s failed latency_ms=%.1f error=%s",
                index,
                len(samples),
                sample.sample_id,
                latency_ms,
                error,
            )
        else:
            logger.info(
                "RAG eval %d/%d id=%s answerable=%s abstained=%s latency_ms=%.1f",
                index,
                len(samples),
                sample.sample_id,
                sample.answerable,
                bool(response.get("abstained")),
                latency_ms,
            )

        abstained = bool(response.get("abstained"))
        cited_ids = {
            source["chunk_id"]
            for source in response.get("cited_sources", [])
            if source.get("chunk_id")
        }
        source_ids = {
            source["chunk_id"]
            for source in response.get("sources", [])
            if source.get("chunk_id")
        }

        correct = (
            abstained if not sample.answerable else not abstained
        )
        if error:
            correct = False
        if correct:
            abstention_correct += 1

        if sample.answerable:
            cited_total += len(cited_ids)
            cited_expected += len(cited_ids & expected)
            expected_in_citation += len(cited_ids & sample.expected_chunk_ids)
            expected_in_sources += len(source_ids & sample.expected_chunk_ids)

        rows.append(
            {
                "id": sample.sample_id,
                "question": sample.question,
                "answerable": sample.answerable,
                "abstained": abstained,
                "abstention_correct": correct,
                "answer": response.get("answer", ""),
                "cited_chunk_ids": sorted(cited_ids),
                "source_chunk_ids": sorted(source_ids),
                "latency_ms": latency_ms,
                "error": error,
            }
        )

    n = len(rows)
    ordered = sorted(latencies)
    p95_index = (
        min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
        if ordered
        else 0
    )
    return {
        "num_questions": n,
        "errors": errors,
        "abstention_accuracy": round(abstention_correct / n, 4)
        if n
        else 0.0,
        "citation_precision": round(cited_expected / cited_total, 4)
        if cited_total
        else 0.0,
        "citation_recall": round(expected_in_citation / expected_total, 4)
        if expected_total
        else 0.0,
        "sources_coverage": round(expected_in_sources / expected_total, 4)
        if expected_total
        else 0.0,
        "latency_ms_mean": round(sum(latencies) / n, 3) if n else 0.0,
        "latency_ms_p95": round(ordered[p95_index], 3) if ordered else 0.0,
        "rows": rows,
    }


def render_rag_markdown(
    report: dict[str, Any], meta: dict[str, Any] | None = None
) -> str:
    """Render RAG evaluation metrics plus a table for manual review."""
    lines: list[str] = ["# RAG Evaluation", ""]
    if meta:
        lines.append(f"- Generated at: `{meta.get('generated_at', 'unknown')}`")
        if "provider" in meta:
            lines.append(f"- LLM provider: `{meta['provider']}`")
        if "model" in meta:
            lines.append(f"- LLM model: `{meta['model']}`")
        lines.append("")

    lines.append("## Automatic metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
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
            value = f"{value:.4f}"
        lines.append(f"| {key} | {value} |")
    lines.append("")

    lines.append("## Manual review table")
    lines.append("")
    lines.append("Rate answer relevance and faithfulness from 1 (poor) to 5 (excellent).")
    lines.append("")
    lines.append(
        "| ID | Answerable | Abstained | Relevance (1-5) | Faithfulness (1-5) | Question |"
    )
    lines.append("|---|---|---|---|---|---|")
    for row in report.get("rows", []):
        question = row["question"]
        if row.get("error"):
            question = f"{question} ⚠ {row['error']}"
        lines.append(
            f"| {row['id']} | {row['answerable']} | {row['abstained']} |  |  | "
            f"{question} |"
        )
    lines.append("")
    return "\n".join(lines)
