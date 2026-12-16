"""Inspect retrieval score distributions to calibrate RAG abstention thresholds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from researchiq.config import settings
from researchiq.evaluation.rag_eval import load_rag_eval_dataset
from researchiq.retrieval.dense import SentenceTransformerEmbedder
from researchiq.retrieval.hybrid import CrossEncoderReranker
from researchiq.retrieval.loader import STATUS_OK, load_index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rag-queries",
        type=Path,
        default=settings.eval_rag_path,
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model_name
    )
    reranker = CrossEncoderReranker(
        model_name=settings.reranker_model_name
    )
    bundle = load_index(
        chunks_path=settings.chunks_path,
        embeddings_path=settings.embeddings_path,
        embedding_manifest_path=settings.embedding_manifest_path,
        embedder=embedder,
        reranker=reranker,
    )
    if bundle.status != STATUS_OK or bundle.hybrid is None:
        raise RuntimeError(bundle.error or "Index unavailable")

    samples = load_rag_eval_dataset(args.rag_queries)
    rows = []
    for sample in samples:
        results = bundle.hybrid.search(sample.question, top_k=args.top_k)
        scores = [float(item.get("score") or 0.0) for item in results]
        rows.append(
            {
                "id": sample.sample_id,
                "answerable": sample.answerable,
                "question": sample.question,
                "top_score": max(scores) if scores else None,
                "scores": scores,
            }
        )

    answerable = [
        row["top_score"]
        for row in rows
        if row["answerable"] and row["top_score"] is not None
    ]
    unanswerable = [
        row["top_score"]
        for row in rows
        if not row["answerable"] and row["top_score"] is not None
    ]

    print(json.dumps(rows, indent=2, ensure_ascii=False))
    print("answerable top_score:", answerable)
    print("unanswerable top_score:", unanswerable)

    if answerable and unanswerable:
        min_answerable = min(answerable)
        max_unanswerable = max(unanswerable)
        if min_answerable > max_unanswerable:
            threshold = round((min_answerable + max_unanswerable) / 2, 4)
            print(
                f"Separating threshold available: "
                f"RAG_MIN_TOP_SCORE={threshold} "
                f"(min answerable={min_answerable}, "
                f"max unanswerable={max_unanswerable})"
            )
        else:
            print(
                "Score distributions overlap: "
                f"min answerable={min_answerable}, "
                f"max unanswerable={max_unanswerable}. "
                "A single top-score threshold cannot separate the sets; "
                "keep RAG_MIN_TOP_SCORE unset or choose a conservative value."
            )


if __name__ == "__main__":
    main()
