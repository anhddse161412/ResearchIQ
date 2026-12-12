from pathlib import Path

import fitz
import pytest

from researchiq.ingestion.pdf_parser import extract_pdf


def _create_pdf(path: Path, page_texts: list[str]) -> Path:
    with fitz.open() as pdf:
        for text in page_texts:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        pdf.save(path)
    return path


def test_extract_pdf_text_success(tmp_path: Path) -> None:
    pdf_path = _create_pdf(tmp_path / "paper.pdf", ["Page 1 hello", "Page 2 world"])
    result = extract_pdf(pdf_path)

    assert result["source_file"] == "paper.pdf"
    assert result["document_id"].startswith("sha256:")
    assert result["page_count"] == 2
    assert result["extraction"]["status"] == "success"
    assert result["extraction"]["nonempty_pages"] == 2
    assert result["pages"][0]["page_number"] == 1
    assert "Page 1 hello" in result["pages"][0]["text"]


def test_extract_pdf_needs_ocr_when_no_text(tmp_path: Path) -> None:
    pdf_path = _create_pdf(tmp_path / "scanned.pdf", ["", ""])
    result = extract_pdf(pdf_path)

    assert result["extraction"]["status"] == "needs_ocr"
    assert result["extraction"]["nonempty_pages"] == 0


def test_extract_pdf_partial_when_some_pages_empty(tmp_path: Path) -> None:
    pdf_path = _create_pdf(tmp_path / "partial.pdf", ["Has text", ""])
    result = extract_pdf(pdf_path)

    assert result["extraction"]["status"] == "partial"
    assert result["extraction"]["nonempty_pages"] == 1


def test_extract_pdf_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_pdf(tmp_path / "missing.pdf")


def test_extract_pdf_non_pdf_raises(tmp_path: Path) -> None:
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("not a pdf", encoding="utf-8")

    with pytest.raises(ValueError):
        extract_pdf(txt_path)
