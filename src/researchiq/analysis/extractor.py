from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from researchiq.ingestion.tokenizer import Tokenizer, get_default_tokenizer
from researchiq.rag.engine import LLMClient, build_context
from researchiq.retrieval.bm25 import BM25Index
from researchiq.retrieval.dense import DenseIndex
from researchiq.retrieval.hybrid import HybridRetriever

FIELD_QUERIES = {
    "methodology": (
        "What research methodology, measurement setup, or system design was used?"
    ),
    "dataset": (
        "What dataset, measurement traces, testbed, or data collection was used?"
    ),
    "key_findings": (
        "What are the key findings, results, and reported outcomes?"
    ),
    "limitations": (
        "What limitations, caveats, or threats to validity are discussed?"
    ),
}


class PaperSummary(BaseModel):
    document_id: str
    methodology: str | None = None
    dataset: str | None = None
    key_findings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    cited_pages: list[int] = Field(default_factory=list)


class FieldSource(BaseModel):
    chunk_id: str
    page: int
    quote: str | None = None


class EvidenceField(BaseModel):
    value: str | None = None
    sources: list[FieldSource] = Field(default_factory=list)


class FindingItem(BaseModel):
    text: str
    sources: list[FieldSource] = Field(default_factory=list)


class PaperAnalysis(BaseModel):
    document_id: str
    methodology: EvidenceField = Field(default_factory=EvidenceField)
    dataset: EvidenceField = Field(default_factory=EvidenceField)
    key_findings: list[FindingItem] = Field(default_factory=list)
    limitations: list[FindingItem] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    cited_pages: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def parse_json_response(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM output, stripping optional markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.match(
        r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()

    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from LLM extraction.")
    return data


def _compute_missing_fields(summary: PaperSummary) -> list[str]:
    missing: list[str] = []
    if not summary.methodology:
        missing.append("methodology")
    if not summary.dataset:
        missing.append("dataset")
    if not summary.key_findings:
        missing.append("key_findings")
    if not summary.limitations:
        missing.append("limitations")
    return missing


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _verify_quote(quote: Any, chunk_text: str) -> str | None:
    if not isinstance(quote, str) or not quote.strip():
        return None
    if _normalize_ws(quote) in _normalize_ws(chunk_text):
        return quote.strip()
    return None


def _resolve_sources(
    raw_sources: Any,
    context_sources: list[dict[str, Any]],
    chunk_text_by_id: dict[str, str],
    warnings: list[str],
    field_name: str,
) -> list[FieldSource]:
    resolved: list[FieldSource] = []
    seen: set[tuple[str, int, str | None]] = set()
    if not isinstance(raw_sources, list):
        return resolved

    for raw in raw_sources:
        if isinstance(raw, dict):
            source_index = raw.get("source_index")
            quote = raw.get("quote")
        else:
            source_index = raw
            quote = None
        if not isinstance(source_index, int) or not (
            1 <= source_index <= len(context_sources)
        ):
            warnings.append(
                f"{field_name}: ignored invalid source index {source_index!r}"
            )
            continue
        base = context_sources[source_index - 1]
        chunk_text = chunk_text_by_id.get(base["chunk_id"], base.get("text", ""))
        verified = _verify_quote(quote, chunk_text)
        if quote and verified is None:
            warnings.append(
                f"{field_name}: dropped quote not found in chunk {base['chunk_id']}"
            )
        source = FieldSource(
            chunk_id=base["chunk_id"],
            page=int(base["page_start"]),
            quote=verified,
        )
        key = (source.chunk_id, source.page, source.quote)
        if key not in seen:
            seen.add(key)
            resolved.append(source)
    return resolved


class ResearchAnalyzer:
    """Structured information extraction and multi-paper comparison engine."""

    def __init__(
        self,
        llm: LLMClient,
        max_context_chars: int = 6000,
        max_context_tokens: int | None = None,
        max_chunks: int = 5,
        tokenizer: Tokenizer | None = None,
        chunks: list[dict[str, Any]] | None = None,
        dense: DenseIndex | None = None,
        documents: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.llm = llm
        self.max_context_chars = max_context_chars
        self.max_context_tokens = max_context_tokens
        self.max_chunks = max_chunks
        self.tokenizer = tokenizer
        self.chunks = chunks or []
        self.dense = dense
        self.documents = documents or {}
        self._retrievers: dict[str, HybridRetriever] = {}

    def _document_retriever(self, document_id: str) -> HybridRetriever | None:
        cached = self._retrievers.get(document_id)
        if cached is not None:
            return cached

        doc_chunks = [
            chunk
            for chunk in self.chunks
            if chunk.get("document_id") == document_id
        ]
        if not doc_chunks:
            return None

        bm25 = BM25Index(doc_chunks)
        dense: DenseIndex | None = None
        if self.dense is not None:
            position = {
                chunk["chunk_id"]: index
                for index, chunk in enumerate(self.dense.chunks)
            }
            indices = [
                position[chunk["chunk_id"]]
                for chunk in doc_chunks
                if chunk["chunk_id"] in position
            ]
            if len(indices) == len(doc_chunks):
                dense = DenseIndex(
                    chunks=doc_chunks,
                    embedder=self.dense.embedder,
                    embeddings=self.dense.embeddings[indices],
                )
        retriever = HybridRetriever(bm25=bm25, dense=dense, reranker=None)
        self._retrievers[document_id] = retriever
        return retriever

    def _build_field_context(
        self, retriever: HybridRetriever, query: str
    ) -> tuple[str, list[dict[str, Any]]]:
        retrieved = retriever.search(query, top_k=self.max_chunks)
        tokenizer = self.tokenizer
        if self.max_context_tokens is not None and tokenizer is None:
            tokenizer = get_default_tokenizer()
        return build_context(
            retrieved,
            max_context_chars=self.max_context_chars,
            max_context_tokens=self.max_context_tokens,
            max_chunks=self.max_chunks,
            tokenizer=tokenizer,
            documents=self.documents,
        )

    def _extract_field(
        self,
        document_id: str,
        retriever: HybridRetriever,
        field_name: str,
        warnings: list[str],
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[FieldSource]]:
        query = FIELD_QUERIES[field_name]
        context, context_sources = self._build_field_context(retriever, query)
        if not context_sources:
            return {
                "value": None,
                "items": [],
            }, context_sources, []

        if field_name in {"methodology", "dataset"}:
            schema_hint = (
                '{"value": string|null, '
                '"sources": [{"source_index": int, "quote": string|null}]}'
            )
            instruction = (
                f"Extract the {field_name} of the paper. "
                "Return ONLY valid JSON matching: " + schema_hint
            )
        else:
            schema_hint = (
                '{"items": [{"text": string, '
                '"sources": [{"source_index": int, "quote": string|null}]}]}'
            )
            instruction = (
                f"Extract the {field_name} of the paper as a list. "
                "Return ONLY valid JSON matching: " + schema_hint
            )

        system_prompt = (
            "You are ResearchIQ's structured extraction engine.\n"
            "Extract ONLY facts explicitly present in <sources>. "
            "If the field is not mentioned, return null or an empty list.\n"
            + instruction
        )
        user_prompt = (
            f"<sources>\n{context}\n</sources>\n\n"
            f"Field: {field_name}\nQuestion: {query}"
        )
        raw = self.llm.generate(system_prompt, user_prompt)
        chunk_text_by_id = {
            chunk["chunk_id"]: chunk["text"]
            for chunk in self.chunks
            if chunk.get("document_id") == document_id
        }
        # Ensure context sources have chunk text fallback available.
        for source in context_sources:
            chunk_text_by_id.setdefault(
                source["chunk_id"], source.get("text", "")
            )

        try:
            parsed = parse_json_response(raw)
        except (json.JSONDecodeError, ValueError) as error:
            warnings.append(f"{field_name}: invalid JSON response ({error})")
            return {"value": None, "items": []}, context_sources, []

        used_sources: list[FieldSource] = []
        if field_name in {"methodology", "dataset"}:
            sources = _resolve_sources(
                parsed.get("sources"),
                context_sources,
                chunk_text_by_id,
                warnings,
                field_name,
            )
            used_sources.extend(sources)
            value = parsed.get("value")
            if not isinstance(value, str) or not value.strip():
                value = None
            return {
                "value": value.strip() if value else None,
                "sources": [s.model_dump() for s in sources],
            }, context_sources, used_sources

        items: list[dict[str, Any]] = []
        raw_items = parsed.get("items") or []
        if isinstance(raw_items, list):
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                text = item.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                sources = _resolve_sources(
                    item.get("sources"),
                    context_sources,
                    chunk_text_by_id,
                    warnings,
                    field_name,
                )
                used_sources.extend(sources)
                items.append(
                    {
                        "text": text.strip(),
                        "sources": [s.model_dump() for s in sources],
                    }
                )
        return {
            "value": None,
            "items": items,
        }, context_sources, used_sources

    def analyze_paper(
        self,
        document_id: str,
        chunks: list[dict[str, Any]] | None = None,
    ) -> PaperAnalysis:
        """Analyze one paper with one retrieval query and one LLM call per field."""
        if chunks is not None:
            self.chunks = chunks
            self._retrievers.clear()
        if self.dense is not None and chunks is not None:
            self.dense = None

        retriever = self._document_retriever(document_id)
        if retriever is None:
            return PaperAnalysis(
                document_id=document_id,
                missing_fields=[
                    "methodology",
                    "dataset",
                    "key_findings",
                    "limitations",
                ],
            )

        warnings: list[str] = []
        analysis = PaperAnalysis(document_id=document_id)
        all_sources: list[FieldSource] = []

        for field_name in ("methodology", "dataset"):
            extracted, _, used = self._extract_field(
                document_id, retriever, field_name, warnings
            )
            setattr(
                analysis,
                field_name,
                EvidenceField(
                    value=extracted.get("value"),
                    sources=used,
                ),
            )
            all_sources.extend(used)

        for field_name in ("key_findings", "limitations"):
            extracted, _, used = self._extract_field(
                document_id, retriever, field_name, warnings
            )
            setattr(
                analysis,
                field_name,
                [
                    FindingItem(
                        text=item["text"],
                        sources=_sources_from_dicts(
                            item.get("sources", [])
                        ),
                    )
                    for item in extracted.get("items", [])
                ],
            )
            all_sources.extend(used)

        missing: list[str] = []
        if not analysis.methodology.value:
            missing.append("methodology")
        if not analysis.dataset.value:
            missing.append("dataset")
        if not analysis.key_findings:
            missing.append("key_findings")
        if not analysis.limitations:
            missing.append("limitations")
        analysis.missing_fields = missing
        analysis.cited_pages = sorted({source.page for source in all_sources})
        analysis.warnings = warnings
        return analysis

    def extract_paper_summary(
        self,
        document_id: str,
        chunks: list[dict[str, Any]],
    ) -> PaperSummary:
        """Legacy single-call summary extraction kept for backward compatibility."""
        doc_chunks = [c for c in chunks if c["document_id"] == document_id]
        context, sources = build_context(
            doc_chunks, max_context_chars=self.max_context_chars
        )
        if not sources:
            summary = PaperSummary(document_id=document_id)
            summary.missing_fields = _compute_missing_fields(summary)
            return summary

        system_prompt = (
            "You are ResearchIQ's structured extraction engine.\n"
            "Extract ONLY facts explicitly present in <sources>. "
            "If a field is not mentioned, return null or [].\n"
            "Return ONLY valid JSON with keys: "
            "methodology (string|null), dataset (string|null), "
            "key_findings (list[string]), limitations (list[string])."
        )
        user_prompt = f"<sources>\n{context}\n</sources>"

        raw = self.llm.generate(system_prompt, user_prompt)
        parsed = parse_json_response(raw)

        cited_pages = sorted({s["page_start"] for s in sources})
        summary = PaperSummary(
            document_id=document_id,
            methodology=parsed.get("methodology"),
            dataset=parsed.get("dataset"),
            key_findings=parsed.get("key_findings") or [],
            limitations=parsed.get("limitations") or [],
            cited_pages=cited_pages,
        )
        summary.missing_fields = _compute_missing_fields(summary)
        return summary

    @staticmethod
    def compare_papers(summaries: list[PaperSummary]) -> str:
        """Render a Markdown comparison table across multiple papers."""
        if not summaries:
            return "No papers to compare."

        lines = [
            "| Document | Methodology | Dataset | Limitations | Missing |",
            "|---|---|---|---|---|",
        ]
        for s in summaries:
            meth = s.methodology or "N/A"
            data = s.dataset or "N/A"
            lims = "; ".join(s.limitations) if s.limitations else "N/A"
            miss = ", ".join(s.missing_fields) if s.missing_fields else "None"
            lines.append(f"| `{s.document_id}` | {meth} | {data} | {lims} | {miss} |")
        return "\n".join(lines)


def _sources_from_dicts(raw_sources: list[Any]) -> list[FieldSource]:
    return [
        source
        if isinstance(source, FieldSource)
        else FieldSource(**source)
        for source in raw_sources
    ]


def compare_paper_analyses(
    analyses: list[PaperAnalysis],
    documents: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the comparison payload with provenance for every dimension."""
    documents = documents or {}
    dimensions: list[dict[str, Any]] = []
    for name in ("methodology", "dataset", "key_findings", "limitations"):
        entries: list[dict[str, Any]] = []
        for analysis in analyses:
            if name in {"methodology", "dataset"}:
                field: EvidenceField = getattr(analysis, name)
                entries.append(
                    {
                        "document_id": analysis.document_id,
                        "source_file": documents.get(
                            analysis.document_id, {}
                        ).get("source_file"),
                        "value": field.value,
                        "sources": [s.model_dump() for s in field.sources],
                    }
                )
            else:
                items: list[FindingItem] = getattr(analysis, name)
                entries.append(
                    {
                        "document_id": analysis.document_id,
                        "source_file": documents.get(
                            analysis.document_id, {}
                        ).get("source_file"),
                        "items": [item.model_dump() for item in items],
                    }
                )
        dimensions.append({"name": name, "entries": entries})

    return {
        "papers": [analysis.model_dump() for analysis in analyses],
        "dimensions": dimensions,
    }
