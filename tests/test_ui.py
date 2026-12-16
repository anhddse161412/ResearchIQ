from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_streamlit_app_calls_fastapi_ask_and_search() -> None:
    health_payload = {"status": "ok", "chunks_loaded": 89, "rag_enabled": True}
    ask_payload = {
        "question": "network anomalies",
        "answer": "Measured via active probes [Source 1].",
        "abstained": False,
        "latency_ms": 120.5,
        "sources": [{"source_index": 1, "document_id": "sha256:abc", "page_start": 1, "page_end": 1}],
        "cited_sources": [{"source_index": 1, "document_id": "sha256:abc", "page_start": 1, "page_end": 1}],
    }

    with (
        patch("researchiq.api_client.fetch_health", return_value=health_payload),
        patch("researchiq.api_client.post_ask", return_value=ask_payload),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        assert not at.exception
        assert at.metric[0].value == "89"

        at.text_input(key="search_query").set_value("network anomalies")
        at.form_submit_button[0].click().run()

        assert not at.exception
        assert any("Measured via active probes [Source 1]." in m.value for m in at.markdown)

        # Any rerun (e.g. opening an expander) must keep the previous response.
        at.run()
        assert not at.exception
        assert any("Measured via active probes [Source 1]." in m.value for m in at.markdown)


def test_streamlit_app_analyze_mode_renders_field_sources() -> None:
    health_payload = {"status": "ok", "chunks_loaded": 74, "rag_enabled": True}
    papers = [
        {
            "document_id": "doc1",
            "source_file": "paper.pdf",
            "title": "Paper One",
            "page_count": 3,
        }
    ]
    analysis = {
        "document_id": "doc1",
        "methodology": {
            "value": "Active probes",
            "sources": [
                {"chunk_id": "c1", "page": 2, "quote": "active probes"}
            ],
        },
        "dataset": {"value": None, "sources": []},
        "key_findings": [],
        "limitations": [],
        "missing_fields": ["dataset", "key_findings", "limitations"],
        "warnings": [],
    }

    with (
        patch("researchiq.api_client.fetch_health", return_value=health_payload),
        patch("researchiq.api_client.list_papers", return_value=papers),
        patch("researchiq.api_client.post_analyze", return_value=analysis),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.segmented_control(key="workflow_mode").set_value("Analyze").run()
        at.multiselect(key="analyze_papers").set_value(
            ["paper.pdf — Paper One"]
        ).run()
        at.button(key="analyze_button").click().run()

        assert not at.exception
        assert any("Active probes" in m.value for m in at.markdown)
        assert any("Not found in this paper." in c.value for c in at.caption)

        # Rerun (e.g. opening a source expander) must keep the analysis visible.
        at.run()
        assert not at.exception
        assert any("Active probes" in m.value for m in at.markdown)
