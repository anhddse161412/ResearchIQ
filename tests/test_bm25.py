import pytest

from researchiq.retrieval.bm25 import BM25Index, tokenize


def test_tokenize_lowercases_and_splits() -> None:
    assert tokenize("Time-to-Collision (TTC) < 1.5s!") == [
        "time",
        "to",
        "collision",
        "ttc",
        "1",
        "5s",
    ]


def test_bm25_ranks_relevant_chunk_first() -> None:
    chunks = [
        {
            "chunk_id": "c1",
            "document_id": "d1",
            "page_start": 1,
            "page_end": 1,
            "text": "Deep learning for image classification using convolutional networks.",
        },
        {
            "chunk_id": "c2",
            "document_id": "d1",
            "page_start": 2,
            "page_end": 2,
            "text": "Traffic conflict detection with Time-to-Collision TTC and camera tracking.",
        },
        {
            "chunk_id": "c3",
            "document_id": "d2",
            "page_start": 1,
            "page_end": 1,
            "text": "Camera calibration improves tracking accuracy.",
        },
    ]
    index = BM25Index(chunks)
    results = index.search("traffic conflict TTC", top_k=2)

    assert len(results) == 1
    assert results[0]["chunk_id"] == "c2"
    assert results[0]["score"] > 0


def test_bm25_handles_empty_corpus_and_no_match() -> None:
    empty_index = BM25Index([])
    assert empty_index.search("anything") == []

    index = BM25Index(
        [
            {
                "chunk_id": "c1",
                "document_id": "d1",
                "page_start": 1,
                "page_end": 1,
                "text": "Hello world",
            }
        ]
    )
    assert index.search("nonexistent") == []


def test_bm25_rejects_non_positive_top_k() -> None:
    index = BM25Index([])
    with pytest.raises(ValueError):
        index.search("hello", top_k=0)
