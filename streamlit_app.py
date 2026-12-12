from __future__ import annotations

import httpx
import streamlit as st

from researchiq.api_client import fetch_health, post_ask, post_search
from researchiq.config import settings

st.set_page_config(
    page_title="ResearchIQ — Scientific paper intelligence",
    page_icon=":material/science:",
    layout="wide",
)

api_url = settings.api_base_url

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
        options=["Ask (RAG)", "Search"],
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
        except httpx.HTTPError as exc:
            st.error(f"Search request failed: {exc}", title="API error")
    else:
        try:
            data = post_ask(api_url, question=query, top_k=top_k)
            st.caption(f"Latency: {data.get('latency_ms')} ms")
            if data.get("abstained"):
                st.warning(data.get("answer", ""), title="Insufficient evidence")
            else:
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
                        st.markdown(
                            f"- **[Source {src['source_index']}]** "
                            f"`{src['document_id'][:18]}...` ({page_label})"
                        )

                sources = data.get("sources") or []
                if sources:
                    details = st.expander("All retrieved context sources", on_change="rerun")
                    if details.open:
                        with details:
                            for src in sources:
                                st.json(src)
        except httpx.HTTPError as exc:
            st.error(f"RAG request failed: {exc}", title="API error")
