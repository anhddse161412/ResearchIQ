import pytest

from researchiq.ingestion.chunker import (
    CHUNKER_VERSION,
    chunk_document,
    chunker_config,
    make_chunk_id,
)
from researchiq.ingestion.tokenizer import WordTokenizer

TOKENIZER = WordTokenizer()


def _make_doc(pages: list[dict]) -> dict:
    return {
        "document_id": "sha256:testdoc",
        "pages": pages,
    }


def _words(count: int, prefix: str = "word") -> str:
    return " ".join(f"{prefix}{index}" for index in range(count))


def test_short_paragraphs_stay_intact_and_keep_provenance() -> None:
    doc = _make_doc(
        [
            {"page_number": 1, "normalized_text": _words(30, "a")},
            {"page_number": 2, "normalized_text": _words(30, "b")},
        ]
    )
    chunks = chunk_document(
        doc, TOKENIZER, target_tokens=50, max_tokens=50, overlap_tokens=0
    )

    assert len(chunks) == 2
    assert chunks[0]["text"] == _words(30, "a")
    assert chunks[1]["text"] == _words(30, "b")
    assert [c["chunk_index"] for c in chunks] == [0, 1]
    assert chunks[0]["page_start"] == 1 and chunks[0]["page_end"] == 1
    assert chunks[1]["page_start"] == 2 and chunks[1]["page_end"] == 2
    assert all(c["document_id"] == "sha256:testdoc" for c in chunks)
    assert all(c["token_count"] == TOKENIZER.count(c["text"]) for c in chunks)
    assert all(c["section"] is None for c in chunks)


def test_long_paragraph_is_split_at_sentence_boundaries() -> None:
    sentences = [
        f"This is sentence number {i} with several words." for i in range(12)
    ]
    paragraph = " ".join(sentences)
    doc = _make_doc([{"page_number": 1, "normalized_text": paragraph}])

    chunks = chunk_document(
        doc, TOKENIZER, target_tokens=25, max_tokens=40, overlap_tokens=0
    )

    assert len(chunks) > 1
    assert all(chunk["token_count"] <= 40 for chunk in chunks)
    assert all(chunk["text"].endswith(".") for chunk in chunks)
    joined = "\n\n".join(chunk["text"] for chunk in chunks)
    for sentence in sentences:
        assert sentence in joined


def test_single_overlong_sentence_is_cut_by_tokens() -> None:
    doc = _make_doc([{"page_number": 1, "normalized_text": _words(30)}])

    chunks = chunk_document(
        doc, TOKENIZER, target_tokens=10, max_tokens=12, overlap_tokens=0
    )

    assert len(chunks) == 3
    assert [chunk["token_count"] for chunk in chunks] == [12, 12, 6]
    assert all(chunk["token_count"] <= 12 for chunk in chunks)
    assert chunks[0]["text"] == _words(12)


def test_every_chunk_respects_max_tokens() -> None:
    paragraphs = "\n\n".join(_words(30, f"p{p}_") for p in range(6))
    doc = _make_doc([{"page_number": 1, "normalized_text": paragraphs}])

    chunks = chunk_document(
        doc, TOKENIZER, target_tokens=25, max_tokens=50, overlap_tokens=10
    )

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk["token_count"] <= 50
        assert chunk["token_count"] == TOKENIZER.count(chunk["text"])


def test_chunks_can_span_page_boundaries() -> None:
    doc = _make_doc(
        [
            {"page_number": 1, "normalized_text": _words(20, "a")},
            {"page_number": 2, "normalized_text": _words(20, "b")},
        ]
    )

    chunks = chunk_document(
        doc, TOKENIZER, target_tokens=20, max_tokens=40, overlap_tokens=0
    )

    assert len(chunks) == 1
    assert chunks[0]["page_start"] == 1
    assert chunks[0]["page_end"] == 2


def test_overlap_repeats_tail_without_duplicate_chunks() -> None:
    paragraphs = "\n\n".join(
        _words(4, f"p{index}_") for index in range(4)
    )
    doc = _make_doc([{"page_number": 1, "normalized_text": paragraphs}])

    chunks = chunk_document(
        doc, TOKENIZER, target_tokens=6, max_tokens=10, overlap_tokens=4
    )

    texts = [chunk["text"] for chunk in chunks]
    assert len(texts) == len(set(texts)), "duplicate chunk text emitted"
    assert len(texts) == 3

    # Each chunk after the first carries the last unit of the previous chunk.
    previous_units = texts[0].split("\n\n")
    assert texts[1].split("\n\n")[0] == previous_units[-1]
    assert texts[2].split("\n\n")[0] == texts[1].split("\n\n")[-1]
    assert all(chunk["token_count"] <= 10 for chunk in chunks)


def test_overlap_seed_is_dropped_when_it_does_not_fit() -> None:
    # Units are 8 tokens; overlap=9 carries the tail unit (8 tokens), but the
    # next 8-token unit plus the seed (16) exceeds max_tokens=10, so the seed
    # is dropped instead of producing an over-budget or duplicate chunk.
    paragraphs = "\n\n".join(_words(8, f"u{i}_") for i in range(3))
    doc = _make_doc([{"page_number": 1, "normalized_text": paragraphs}])

    chunks = chunk_document(
        doc, TOKENIZER, target_tokens=10, max_tokens=10, overlap_tokens=9
    )

    assert len(chunks) == 3
    assert len({chunk["text"] for chunk in chunks}) == 3
    assert all(chunk["token_count"] <= 10 for chunk in chunks)


def test_empty_pages_are_skipped() -> None:
    doc = _make_doc(
        [
            {"page_number": 1, "normalized_text": "Alpha.", "is_empty": False},
            {"page_number": 2, "normalized_text": "", "is_empty": True},
        ]
    )
    chunks = chunk_document(doc, TOKENIZER)

    assert len(chunks) == 1
    assert chunks[0]["text"] == "Alpha."


def test_chunk_document_is_deterministic() -> None:
    doc = _make_doc([{"page_number": 1, "normalized_text": "Alpha.\n\nBeta."}])
    first = chunk_document(
        doc, TOKENIZER, target_tokens=50, max_tokens=80, overlap_tokens=0
    )
    second = chunk_document(
        doc, TOKENIZER, target_tokens=50, max_tokens=80, overlap_tokens=0
    )
    assert first == second


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_tokens": 0},
        {"max_tokens": 0},
        {"target_tokens": 50, "max_tokens": 40},
        {"target_tokens": 20, "max_tokens": 30, "overlap_tokens": -1},
        {"target_tokens": 20, "max_tokens": 30, "overlap_tokens": 20},
    ],
)
def test_chunk_document_rejects_invalid_token_budgets(
    kwargs: dict[int, int],
) -> None:
    doc = _make_doc([{"page_number": 1, "normalized_text": "Hello world."}])
    with pytest.raises(ValueError):
        chunk_document(doc, TOKENIZER, **kwargs)


def test_chunk_id_includes_chunker_version() -> None:
    assert make_chunk_id("sha256:x", 0, "text") == make_chunk_id(
        "sha256:x", 0, "text"
    )
    assert CHUNKER_VERSION >= 2
    assert make_chunk_id("sha256:x", 0, "text") != make_chunk_id(
        "sha256:y", 0, "text"
    )


def test_chunker_config_records_budgets_and_tokenizer() -> None:
    config = chunker_config(TOKENIZER, 25, 40, 5)
    assert config == {
        "chunker_version": CHUNKER_VERSION,
        "tokenizer": "words",
        "target_tokens": 25,
        "max_tokens": 40,
        "overlap_tokens": 5,
    }
