from __future__ import annotations

import httpx
import streamlit as st

from researchiq.api_client import (
    fetch_health,
    list_papers,
    post_analyze,
    post_ask,
    post_compare,
    post_search,
)
from researchiq.config import settings

st.set_page_config(
    page_title="ResearchIQ — Scientific paper intelligence",
    page_icon=":material/science:",
    layout="wide",
)

api_url = settings.api_base_url

st.session_state.setdefault("query_result", None)
st.session_state.setdefault("analyze_result", None)

st.title("ResearchIQ")
st.caption("Evidence-grounded RAG and search via FastAPI backend")

with st.sidebar:
    st.header("Backend status")
    try:
        health = fetch_health(api_url)
        st.metric("Indexed chunks", health.get("chunks_loaded", 0), border=True)
        rag_ok = health.get("rag_enabled", False)
        st.caption(f"RAG LLM: {'enabled' if rag_ok else 'disabled'}")
    except httpx.HTTPError:
        st.error(
            f"Cannot reach FastAPI at {api_url}. "
            "Run: uv run uvicorn researchiq.api.app:app --reload",
            title="Backend offline",
        )

    action = st.segmented_control(
        "Workflow",
        options=["Ask (RAG)", "Search", "Analyze"],
        default="Ask (RAG)",
        key="workflow_mode",
    )
    retrieval_mode = st.segmented_control(
        "Retrieval mode (Search)",
        options=["hybrid", "bm25", "dense"],
        default="hybrid",
        key="retrieval_mode",
    )
    top_k = st.slider("Top results", min_value=1, max_value=20, value=5, key="top_k")

with st.form("query_form", border=False):
    with st.container(horizontal=True, vertical_alignment="bottom"):
        query = st.text_input(
            "Research question",
            placeholder="e.g., How are network delays or anomalies measured?",
            key="search_query",
        )
        submitted = st.form_submit_button(
            "Submit",
            icon=":material/search:",
            type="primary",
        )

def _render_search_result(data: dict) -> None:
    results = data.get("results", [])
    st.caption(f"Mode: {data.get('mode')} • Latency: {data.get('latency_ms')} ms")
    if not results:
        st.info("No matching passages found.", title="No results")
    for idx, item in enumerate(results, start=1):
        with st.container(border=True):
            page_label = (
                f"p.{item['page_start']}"
                if item["page_start"] == item["page_end"]
                else f"pp.{item['page_start']}-{item['page_end']}"
            )
            st.caption(
                f"Rank #{idx} • Score: {item['score']} • "
                f"Document: `{item['document_id'][:18]}...` • {page_label}"
            )
            st.markdown(item["text"])


def _render_ask_result(data: dict) -> None:
    st.caption(f"Latency: {data.get('latency_ms')} ms")
    if data.get("abstained"):
        st.warning(data.get("answer", ""), title="Insufficient evidence")
        return

    st.subheader("Answer")
    st.markdown(data.get("answer", ""))

    cited = data.get("cited_sources") or []
    if cited:
        st.subheader("Cited sources")
        for src in cited:
            page_label = (
                f"p.{src['page_start']}"
                if src["page_start"] == src["page_end"]
                else f"pp.{src['page_start']}-{src['page_end']}"
            )
            label = (
                f"[Source {src['source_index']}] {page_label} — "
                f"{src.get('source_file') or src.get('title') or src['document_id'][:18]}"
            )
            with st.expander(label):
                st.caption(
                    f"Document: `{src['document_id']}` • {page_label}"
                )
                if src.get("source_file"):
                    st.caption(f"File: {src['source_file']}")
                if src.get("text"):
                    st.markdown(src["text"])

    sources = data.get("sources") or []
    if sources:
        details = st.expander("All retrieved context sources", on_change="rerun")
        if details.open:
            with details:
                for src in sources:
                    st.json(src)


result_slot = st.container()
rendered_query_result = False

if submitted:
    if not query.strip():
        st.warning("Enter a question or search query first.", title="Empty input")
    elif action == "Search":
        try:
            data = post_search(
                api_url,
                query=query,
                top_k=top_k,
                mode=retrieval_mode or "hybrid",
            )
        except httpx.HTTPError as exc:
            st.session_state["query_result"] = {
                "action": "Search",
                "error": f"Search request failed: {exc}",
            }
        else:
            st.session_state["query_result"] = {
                "action": "Search",
                "data": data,
            }
    elif action == "Ask (RAG)":
        with result_slot.skeleton(height=320):
            try:
                data = post_ask(api_url, question=query, top_k=top_k)
            except httpx.HTTPStatusError as exc:
                try:
                    detail = exc.response.json().get("detail", str(exc))
                except ValueError:
                    detail = str(exc)
                st.session_state["query_result"] = {
                    "action": "Ask (RAG)",
                    "error": detail,
                }
                st.error(detail, title="API error")
            except httpx.HTTPError as exc:
                message = f"RAG request failed: {exc}"
                st.session_state["query_result"] = {
                    "action": "Ask (RAG)",
                    "error": message,
                }
                st.error(message, title="API error")
            else:
                st.session_state["query_result"] = {
                    "action": "Ask (RAG)",
                    "data": data,
                }
                _render_ask_result(data)
            rendered_query_result = True

query_result = st.session_state.get("query_result")
if (
    not rendered_query_result
    and query_result
    and query_result.get("action") == action
):
    with result_slot:
        if query_result.get("error"):
            st.error(query_result["error"], title="API error")
        elif action == "Search":
            _render_search_result(query_result["data"])
        else:
            _render_ask_result(query_result["data"])


def _render_analysis(analysis: dict) -> None:
    for field_name in ("methodology", "dataset"):
        field = analysis.get(field_name) or {}
        st.subheader(field_name.title())
        value = field.get("value")
        if not value:
            st.caption("Not found in this paper.")
            continue
        st.markdown(value)
        for source in field.get("sources", []):
            with st.expander(
                f"Source p.{source.get('page')} — chunk {source.get('chunk_id', '')[:12]}"
            ):
                st.caption(f"Document: `{analysis.get('document_id')}`")
                if source.get("quote"):
                    st.markdown(f"> {source['quote']}")
    for field_name in ("key_findings", "limitations"):
        st.subheader(field_name.replace("_", " ").title())
        items = analysis.get(field_name) or []
        if not items:
            st.caption("Not found in this paper.")
            continue
        for item in items:
            st.markdown(f"- {item.get('text', '')}")
            for source in item.get("sources", []):
                st.caption(
                    f"↳ p.{source.get('page')} — chunk "
                    f"`{source.get('chunk_id', '')[:12]}`"
                )
                if source.get("quote"):
                    st.markdown(f"> {source['quote']}")
    warnings = analysis.get("warnings") or []
    if warnings:
        with st.expander("Extraction warnings"):
            for warning in warnings:
                st.caption(warning)


if action == "Analyze":
    st.subheader("Analyze papers")
    try:
        papers = list_papers(api_url)
    except httpx.HTTPError as exc:
        st.error(f"Could not list papers: {exc}", title="API error")
        papers = []

    if not papers:
        st.info("No indexed papers available.", title="No papers")
    else:
        labels = {
            f"{paper.get('source_file') or paper['document_id']} — "
            f"{paper.get('title') or 'Untitled'}": paper["document_id"]
            for paper in papers
        }
        selected_labels = st.multiselect(
            "Select one paper to analyze or 2-5 papers to compare",
            options=list(labels),
            key="analyze_papers",
        )
        if st.button("Run analysis", key="analyze_button", type="primary"):
            selected_ids = [labels[label] for label in selected_labels]
            if not selected_ids:
                st.warning("Select at least one paper.")
            elif len(selected_ids) > 5:
                st.warning("Select at most five papers for comparison.")
            elif len(selected_ids) == 1:
                try:
                    analysis = post_analyze(api_url, selected_ids[0])
                except httpx.HTTPStatusError as exc:
                    try:
                        detail = exc.response.json().get("detail", str(exc))
                    except ValueError:
                        detail = str(exc)
                    st.session_state["analyze_result"] = {"error": detail}
                except httpx.HTTPError as exc:
                    st.session_state["analyze_result"] = {
                        "error": f"Analysis request failed: {exc}"
                    }
                else:
                    st.session_state["analyze_result"] = {
                        "analysis": analysis
                    }
            else:
                try:
                    comparison = post_compare(api_url, selected_ids)
                except httpx.HTTPStatusError as exc:
                    try:
                        detail = exc.response.json().get("detail", str(exc))
                    except ValueError:
                        detail = str(exc)
                    st.session_state["analyze_result"] = {"error": detail}
                except httpx.HTTPError as exc:
                    st.session_state["analyze_result"] = {
                        "error": f"Comparison request failed: {exc}"
                    }
                else:
                    st.session_state["analyze_result"] = {
                        "comparison": comparison
                    }

        analyze_result = st.session_state.get("analyze_result")
        if analyze_result:
            if analyze_result.get("error"):
                st.error(analyze_result["error"], title="API error")
            elif "analysis" in analyze_result:
                _render_analysis(analyze_result["analysis"])
            else:
                comparison = analyze_result.get("comparison") or {}
                for dimension in comparison.get("dimensions", []):
                    st.subheader(
                        str(dimension.get("name", "")).replace("_", " ").title()
                    )
                    for entry in dimension.get("entries", []):
                        with st.container(border=True):
                            st.caption(
                                entry.get("source_file")
                                or entry.get("document_id", "")
                            )
                            if "value" in entry:
                                st.markdown(entry.get("value") or "Not found")
                                for source in entry.get("sources", []):
                                    st.caption(
                                        f"p.{source.get('page')} — chunk "
                                        f"`{source.get('chunk_id', '')[:12]}`"
                                    )
                            else:
                                items = entry.get("items") or []
                                if not items:
                                    st.caption("Not found")
                                for item in items:
                                    st.markdown(f"- {item.get('text', '')}")
                                    for source in item.get("sources", []):
                                        st.caption(
                                            f"↳ p.{source.get('page')} — chunk "
                                            f"`{source.get('chunk_id', '')[:12]}`"
                                        )
