from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from researchiq.rag.engine import LLMClient, build_context


class PaperSummary(BaseModel):
    document_id: str
    methodology: str | None = None
    dataset: str | None = None
    key_findings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    cited_pages: list[int] = Field(default_factory=list)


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


class ResearchAnalyzer:
    """Structured information extraction and multi-paper comparison engine."""

    def __init__(self, llm: LLMClient, max_context_chars: int = 6000) -> None:
        self.llm = llm
        self.max_context_chars = max_context_chars

    def extract_paper_summary(
        self,
        document_id: str,
        chunks: list[dict[str, Any]],
    ) -> PaperSummary:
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
