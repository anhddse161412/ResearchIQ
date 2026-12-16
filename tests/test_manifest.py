import csv
from pathlib import Path

import pytest

from researchiq.ingestion.manifest import (
    MANIFEST_FIELDS,
    empty_record,
    load_manifest,
    save_manifest,
    sync_with_pdfs,
    update_record,
)


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.csv"
    records = [
        empty_record("a.pdf", status="pending"),
        empty_record("b.pdf", status="completed"),
    ]
    records[0]["title"] = "Paper A, with comma"
    records[0]["year"] = "2024"

    save_manifest(manifest_path, records)
    loaded = load_manifest(manifest_path)

    assert [record["source_file"] for record in loaded] == ["a.pdf", "b.pdf"]
    assert loaded[0]["title"] == "Paper A, with comma"
    assert loaded[0]["year"] == "2024"
    assert loaded[1]["status"] == "completed"


def test_save_manifest_writes_declared_header(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.csv"
    save_manifest(manifest_path, [empty_record("a.pdf")])

    with manifest_path.open(encoding="utf-8", newline="") as file:
        header = next(csv.reader(file))

    assert header == MANIFEST_FIELDS


def test_load_manifest_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_manifest(tmp_path / "missing.csv") == []


def test_load_manifest_ignores_blank_rows_and_old_schema(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text(
        "source_file,title,year,doi,source_url,license,status\n"
        "paper_001.pdf,,,,,,pending\n"
        "\n",
        encoding="utf-8",
    )

    records = load_manifest(manifest_path)

    assert len(records) == 1
    assert records[0]["source_file"] == "paper_001.pdf"
    # Columns added in Phase 1 are normalised to empty strings.
    assert records[0]["content_hash"] == ""
    assert records[0]["chunk_count"] == ""


def test_sync_with_pdfs_adds_new_and_marks_missing(tmp_path: Path) -> None:
    input_dir = tmp_path / "papers"
    input_dir.mkdir()
    (input_dir / "new.pdf").write_bytes(b"%PDF-1.4")

    records = [empty_record("gone.pdf", status="completed")]
    records[0]["content_hash"] = "abc"

    records, added, missing = sync_with_pdfs(records, input_dir)

    assert added == ["new.pdf"]
    assert missing == ["gone.pdf"]

    by_name = {record["source_file"]: record for record in records}
    assert by_name["new.pdf"]["status"] == "pending"
    assert by_name["gone.pdf"]["status"] == "failed"
    assert by_name["gone.pdf"]["error"] == "missing_file"


def test_sync_with_pdfs_is_idempotent(tmp_path: Path) -> None:
    input_dir = tmp_path / "papers"
    input_dir.mkdir()
    (input_dir / "a.pdf").write_bytes(b"%PDF-1.4")

    records = []
    records, added, missing = sync_with_pdfs(records, input_dir)
    assert added == ["a.pdf"]
    assert missing == []

    records, added, missing = sync_with_pdfs(records, input_dir)
    assert added == []
    assert missing == []
    assert len(records) == 1


def test_update_record_validates_fields_and_stamps_time() -> None:
    records = [empty_record("a.pdf")]

    update_record(records, "a.pdf", status="completed", chunk_count=3)

    assert records[0]["status"] == "completed"
    assert records[0]["chunk_count"] == "3"
    assert records[0]["updated_at"]

    with pytest.raises(KeyError):
        update_record(records, "a.pdf", not_a_field="x")

    with pytest.raises(KeyError):
        update_record(records, "missing.pdf", status="completed")
