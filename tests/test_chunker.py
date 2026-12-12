import pytest

from researchiq.ingestion.chunker import chunk_document


def _make_doc(pages: list[dict]) -> dict:
    return {
        "document_id": "sha256:testdoc",
        "pages": pages,
    }


def test_chunk_document_preserves_provenance_and_respects_max_chars() -> None:
    doc = _make_doc(
        [
            {"page_number": 1, "normalized_text": "Para A.\n\nPara B."},
            {"page_number": 2, "normalized_text": "Para C."},
        ]
    )
    chunks = chunk_document(doc, max_chars=12)

    assert len(chunks) == 3
    assert [c["text"] for c in chunks] == ["Para A.", "Para B.", "Para C."]
    assert [c["chunk_index"] for c in chunks] == [0, 1, 2]
    assert chunks[0]["page_start"] == 1 and chunks[0]["page_end"] == 1
    assert chunks[2]["page_start"] == 2 and chunks[2]["page_end"] == 2
    assert all(c["document_id"] == "sha256:testdoc" for c in chunks)
    assert all(c["character_count"] <= 12 for c in chunks)


def test_chunk_document_splits_long_paragraph_fallback() -> None:
    doc = _make_doc([{"page_number": 1, "normalized_text": "A" * 25}])
    chunks = chunk_document(doc, max_chars=10)

    assert [c["text"] for c in chunks] == ["A" * 10, "A" * 10, "A" * 5]
    assert all(c["character_count"] <= 10 for c in chunks)


def test_chunk_document_is_deterministic() -> None:
    doc = _make_doc([{"page_number": 1, "normalized_text": "Alpha.\n\nBeta."}])
    assert chunk_document(doc, max_chars=50) == chunk_document(doc, max_chars=50)


def test_chunk_document_rejects_non_positive_max_chars() -> None:
    doc = _make_doc([{"page_number": 1, "normalized_text": "Hello"}])
    with pytest.raises(ValueError):
        chunk_document(doc, max_chars=0)
