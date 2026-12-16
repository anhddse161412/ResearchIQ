from pathlib import Path

import pymupdf
import pytest

from researchiq.ingestion.pdf_parser import classify_page_quality, extract_pdf

LONG_TEXT = (
    "This page contains a sufficiently long extractable text layer for the "
    "quality heuristic because it includes many distinct words across the "
    "paragraph and therefore should be classified as a normal page with "
    "reliable text content for downstream chunking and retrieval evaluation."
)


def _create_pdf(path: Path, page_texts: list[str]) -> Path:
    with pymupdf.open() as pdf:
        for text in page_texts:
            page = pdf.new_page()
            if text:
                page.insert_textbox(
                    pymupdf.Rect(72, 72, 540, 760), text, fontsize=8
                )
        pdf.save(path)
    return path


def test_extract_pdf_text_success(tmp_path: Path) -> None:
    pdf_path = _create_pdf(
        tmp_path / "paper.pdf", [LONG_TEXT, LONG_TEXT]
    )
    result = extract_pdf(pdf_path)

    assert result["source_file"] == "paper.pdf"
    assert result["document_id"].startswith("sha256:")
    assert result["page_count"] == 2
    assert result["extraction"]["status"] == "success"
    assert result["extraction"]["nonempty_pages"] == 2
    assert result["pages"][0]["page_number"] == 1
    assert "page" in result["pages"][0]["text"].lower()
    assert result["pages"][0]["extraction_quality"] == "normal"
    assert result["pages"][0]["is_empty"] is False
    assert result["pages"][0]["word_count"] >= 25
    assert result["extraction"]["low_quality_pages"] == []


def test_extract_pdf_needs_ocr_when_no_text(tmp_path: Path) -> None:
    pdf_path = _create_pdf(tmp_path / "scanned.pdf", ["", ""])
    result = extract_pdf(pdf_path)

    assert result["extraction"]["status"] == "needs_ocr"
    assert result["extraction"]["nonempty_pages"] == 0
    assert all(page["is_empty"] for page in result["pages"])
    assert all(
        page["extraction_quality"] == "empty" for page in result["pages"]
    )


def test_extract_pdf_partial_when_some_pages_empty(tmp_path: Path) -> None:
    pdf_path = _create_pdf(tmp_path / "partial.pdf", [LONG_TEXT, ""])
    result = extract_pdf(pdf_path)

    assert result["extraction"]["status"] == "partial"
    assert result["extraction"]["nonempty_pages"] == 1
    assert result["extraction"]["low_quality_pages"] == [2]


def test_extract_pdf_marks_low_text_and_needs_review_pages(
    tmp_path: Path,
) -> None:
    # Page with two words is needs_review; page with ten words is low_text.
    pdf_path = _create_pdf(
        tmp_path / "mixed.pdf",
        [LONG_TEXT, "Only two", "one two three four five six seven eight nine ten"],
    )
    result = extract_pdf(pdf_path)

    qualities = [page["extraction_quality"] for page in result["pages"]]
    assert qualities == ["normal", "needs_review", "low_text"]

    short_page = result["pages"][1]
    assert short_page["word_count"] == 2
    assert short_page["is_empty"] is False

    assert result["extraction"]["status"] == "partial"
    assert result["extraction"]["low_quality_pages"] == [2, 3]
    assert any(
        "2, 3" in warning for warning in result["extraction"]["warnings"]
    )


def test_classify_page_quality_boundaries() -> None:
    assert classify_page_quality(0) == "empty"
    assert classify_page_quality(1) == "needs_review"
    assert classify_page_quality(4) == "needs_review"
    assert classify_page_quality(5) == "low_text"
    assert classify_page_quality(24) == "low_text"
    assert classify_page_quality(25) == "normal"


def test_extract_pdf_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_pdf(tmp_path / "missing.pdf")


def test_extract_pdf_non_pdf_raises(tmp_path: Path) -> None:
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("not a pdf", encoding="utf-8")

    with pytest.raises(ValueError):
        extract_pdf(txt_path)
