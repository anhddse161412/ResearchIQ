from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from researchiq.config import settings
from researchiq.evaluation.benchmark import render_markdown, run_benchmark
from researchiq.evaluation.console import (
    render_rag_table,
    render_retrieval_table,
)
from researchiq.evaluation.metrics import load_eval_dataset
from researchiq.evaluation.rag_eval import (
    evaluate_rag,
    load_rag_eval_dataset,
    render_rag_markdown,
)
from researchiq.ingestion.chunker import chunker_config
from researchiq.ingestion.pipeline import process_directory
from researchiq.ingestion.tokenizer import Tokenizer, get_default_tokenizer
from researchiq.llm.factory import build_llm_client
from researchiq.logging_config import configure_logging
from researchiq.rag.engine import RAGEngine
from researchiq.retrieval.dense import SentenceTransformerEmbedder
from researchiq.retrieval.embeddings import build_index_files
from researchiq.retrieval.hybrid import CrossEncoderReranker, HybridRetriever
from researchiq.retrieval.loader import STATUS_OK, load_index, read_chunks

DEFAULT_INPUT = Path("data/raw/papers")
DEFAULT_OUTPUT = Path("data/processed")

logger = logging.getLogger("researchiq.cli")


def _build_index(
    output_dir: Path,
    chunks_path: Path | None = None,
    tokenizer: Tokenizer | None = None,
) -> dict[str, object]:
    """Rebuild embeddings.npy plus embedding_manifest.json for current chunks."""
    chunks_file = Path(chunks_path) if chunks_path else output_dir / "chunks.jsonl"
    chunks = read_chunks(chunks_file)
    active_tokenizer = tokenizer or get_default_tokenizer()

    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model_name
    )
    metadata = build_index_files(
        chunks=chunks,
        embeddings_path=output_dir / "embeddings.npy",
        manifest_path=output_dir / "embedding_manifest.json",
        embedder=embedder,
        chunker_config=chunker_config(
            active_tokenizer,
            target_tokens=settings.chunk_target_tokens,
            max_tokens=settings.chunk_max_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
        ),
    )

    return {
        "chunks": metadata["chunk_count"],
        "dimension": metadata["dimension"],
        "model_name": metadata["model_name"],
        "manifest": str(output_dir / "embedding_manifest.json"),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="researchiq",
        description="ResearchIQ ingestion, indexing, and evaluation CLI",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Directory containing input PDF files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for processed JSONL outputs and report",
    )

    subparsers = parser.add_subparsers(dest="command")

    ingest = subparsers.add_parser(
        "ingest", help="Ingest PDFs listed in the manifest"
    )
    ingest.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ingest.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ingest.add_argument(
        "--manifest",
        type=Path,
        default=settings.manifest_path,
        help="Manifest CSV path (default: data/manifest.csv)",
    )
    ingest.add_argument(
        "--no-incremental",
        dest="incremental",
        action="store_false",
        default=True,
        help="Reprocess every PDF even when its content hash is unchanged",
    )
    ingest.add_argument(
        "--force",
        action="store_true",
        help="Reprocess even when the manifest says the PDF is completed",
    )
    ingest.add_argument(
        "--index",
        dest="build_index",
        action="store_true",
        help="Rebuild embeddings and embedding_manifest.json afterwards",
    )

    index = subparsers.add_parser(
        "index", help="Rebuild embeddings and embedding manifest"
    )
    index.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    index.add_argument(
        "--chunks",
        type=Path,
        default=None,
        help="Chunks JSONL path (default: <output>/chunks.jsonl)",
    )

    evaluate = subparsers.add_parser(
        "evaluate", help="Benchmark retrievers and optionally evaluate RAG"
    )
    evaluate.add_argument(
        "--queries",
        type=Path,
        default=settings.eval_queries_path,
        help="Retrieval evaluation queries JSONL",
    )
    evaluate.add_argument(
        "--rag",
        action="store_true",
        help="Also run the RAG evaluation (requires a configured LLM)",
    )
    evaluate.add_argument(
        "--rag-queries",
        type=Path,
        default=settings.eval_rag_path,
        help="RAG evaluation queries JSONL",
    )
    evaluate.add_argument(
        "--output-dir",
        type=Path,
        default=settings.reports_dir,
        help="Directory for reports",
    )
    evaluate.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="top_k used for RAG evaluation",
    )
    evaluate.add_argument(
        "--json",
        action="store_true",
        help="Print the raw JSON summary instead of the score table",
    )

    return parser


def _write_report(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _run_evaluate(
    args: argparse.Namespace,
) -> tuple[dict[str, object], str]:
    logger.info("Loading index and models for evaluation...")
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
    if bundle.status != STATUS_OK:
        raise RuntimeError(
            bundle.error or "Search index is not available."
        )

    samples = load_eval_dataset(args.queries)
    logger.info(
        "Benchmarking 4 retrievers on %d labelled queries (%d chunks)...",
        len(samples),
        len(bundle.chunks),
    )
    hybrid_no_rerank = HybridRetriever(
        bm25=bundle.bm25, dense=bundle.dense, reranker=None
    )
    retrievers = {
        "bm25": bundle.bm25,
        "dense": bundle.dense,
        "hybrid": hybrid_no_rerank,
        "hybrid_rerank": bundle.hybrid,
    }
    report = run_benchmark(retrievers, samples, ks=(5, 10))
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "chunk_count": len(bundle.chunks),
        "embedding_model": settings.embedding_model_name,
        "reranker_model": settings.reranker_model_name,
    }
    output_dir = Path(args.output_dir)
    _write_report(
        output_dir / "retrieval-benchmark.json",
        json.dumps({"meta": meta, **report}, indent=2, ensure_ascii=False),
    )
    _write_report(
        output_dir / "retrieval-benchmark.md",
        render_markdown(report, meta),
    )
    logger.info(
        "Retrieval benchmark written to %s",
        output_dir / "retrieval-benchmark.md",
    )

    report_paths = [
        str(output_dir / "retrieval-benchmark.md"),
        str(output_dir / "retrieval-benchmark.json"),
    ]
    summary: dict[str, object] = {
        "retrieval_report": str(output_dir / "retrieval-benchmark.md"),
        "num_queries": report["num_queries"],
        "metrics": {
            name: data["metrics"]
            for name, data in report["retrievers"].items()
        },
    }
    console_sections = [render_retrieval_table(report, meta)]

    if args.rag:
        llm = build_llm_client(settings)
        if llm is None:
            raise RuntimeError(
                "No LLM provider is configured for RAG evaluation."
            )
        rag_samples = load_rag_eval_dataset(args.rag_queries)
        engine = RAGEngine(
            retriever=bundle.hybrid,
            llm=llm,
            max_context_chars=settings.rag_max_context_chars,
            max_context_tokens=settings.rag_max_context_tokens,
            max_chunks=settings.rag_max_chunks,
            tokenizer=get_default_tokenizer(),
            documents=bundle.documents,
            min_top_score=settings.rag_min_top_score,
            min_sources=settings.rag_min_sources,
        )
        logger.info(
            "Running RAG evaluation on %d questions (provider=%s, model=%s)...",
            len(rag_samples),
            settings.llm_provider,
            settings.ollama_model
            or settings.openai_model
            or settings.gemini_model,
        )
        rag_report = evaluate_rag(engine, rag_samples, top_k=args.top_k)
        rag_meta = {
            "generated_at": meta["generated_at"],
            "provider": settings.llm_provider,
            "model": (
                settings.ollama_model
                or settings.openai_model
                or settings.gemini_model
            ),
        }
        _write_report(
            output_dir / "rag-eval.json",
            json.dumps(
                {"meta": rag_meta, **rag_report},
                indent=2,
                ensure_ascii=False,
            ),
        )
        _write_report(
            output_dir / "rag-eval.md",
            render_rag_markdown(rag_report, rag_meta),
        )
        logger.info(
            "RAG evaluation written to %s",
            output_dir / "rag-eval.md",
        )
        report_paths.extend(
            [
                str(output_dir / "rag-eval.md"),
                str(output_dir / "rag-eval.json"),
            ]
        )
        summary["rag_report"] = str(output_dir / "rag-eval.md")
        summary["rag_metrics"] = {
            key: value
            for key, value in rag_report.items()
            if key != "rows"
        }
        console_sections.append(render_rag_table(rag_report, rag_meta))

    console_sections.append(
        "Reports written:\n"
        + "\n".join(f"  - {path}" for path in report_paths)
    )
    return summary, "\n\n".join(console_sections)


def main(argv: list[str] | None = None) -> None:
    configure_logging(settings.log_level, settings.log_format)
    args = _build_parser().parse_args(argv)

    if args.command == "index":
        tokenizer = get_default_tokenizer()
        print(
            json.dumps(
                _build_index(args.output, args.chunks, tokenizer=tokenizer),
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    if args.command == "evaluate":
        summary, console = _run_evaluate(args)
        if args.json:
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        else:
            print()
            print(console)
        return

    if args.command == "ingest":
        tokenizer = get_default_tokenizer()
        report = process_directory(
            args.input,
            args.output,
            manifest_path=args.manifest,
            incremental=args.incremental,
            force=args.force,
            tokenizer=tokenizer,
        )
        if args.build_index:
            report["embeddings"] = _build_index(
                args.output, tokenizer=tokenizer
            )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    # Legacy behaviour: `researchiq --input ... --output ...`
    tokenizer = get_default_tokenizer()
    report = process_directory(
        args.input,
        args.output,
        manifest_path=settings.manifest_path,
        tokenizer=tokenizer,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
