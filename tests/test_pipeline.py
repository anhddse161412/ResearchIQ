from pathlib import Path

import pymupdf

from researchiq.ingestion.chunker import CHUNKER_VERSION
from researchiq.ingestion.manifest import load_manifest
from researchiq.ingestion.pipeline import process_directory, read_jsonl
from researchiq.ingestion.tokenizer import WORD_TOKENIZER

LONG_A = (
    "This study evaluates network anomaly detection methods using end to end "
    "active measurements collected from several operational backbone links and "
    "compares localization accuracy across multiple statistical detectors."
)
LONG_B = (
    "This paper measures distributed multiplayer online gaming latency under "
    "multi access edge computing deployments and reports how offloading game "
    "state improves responsiveness for mobile players in crowded networks."
)
LONG_A_REVISED = (
    "This revised study evaluates network anomaly detection and localization "
    "from end to end active measurements using a new statistical detector and "
    "reports substantially improved accuracy on every evaluated backbone link."
)


def _create_pdf(path: Path, page_texts: list[str]) -> Path:
    if path.exists():
        path.unlink()
    with pymupdf.open() as pdf:
        for text in page_texts:
            page = pdf.new_page()
            if text:
                page.insert_textbox(
                    pymupdf.Rect(72, 72, 540, 760), text, fontsize=8
                )
        pdf.save(path)
    return path


def _manifest_by_name(output_dir: Path) -> dict[str, dict[str, str]]:
    return {
        record["source_file"]: record
        for record in load_manifest(output_dir / "manifest.csv")
    }


def _process(input_dir: Path, output_dir: Path, **kwargs):
    return process_directory(
        input_dir, output_dir, tokenizer=WORD_TOKENIZER, **kwargs
    )


def test_first_run_registers_manifest_and_chunks(tmp_path: Path) -> None:
    input_dir = tmp_path / "papers"
    input_dir.mkdir()
    output_dir = tmp_path / "processed"

    _create_pdf(input_dir / "a.pdf", [LONG_A, LONG_B])
    _create_pdf(input_dir / "b.pdf", [LONG_B])

    report = _process(input_dir, output_dir)

    records = _manifest_by_name(output_dir)
    assert set(records) == {"a.pdf", "b.pdf"}
    assert all(record["status"] == "completed" for record in records.values())
    assert all(record["document_id"].startswith("sha256:") for record in records.values())
    assert all(record["content_hash"] for record in records.values())
    assert all(int(record["chunk_count"]) > 0 for record in records.values())
    assert all(
        record["chunker_version"] == str(CHUNKER_VERSION)
        for record in records.values()
    )

    assert report["files_discovered"] == 2
    assert report["reprocessed"] == 2
    assert report["skipped"] == 0
    assert report["failures"] == []
    assert report["chunks_created"] == len(
        read_jsonl(output_dir / "chunks.jsonl")
    )

    chunks = read_jsonl(output_dir / "chunks.jsonl")
    assert all(chunk["token_count"] > 0 for chunk in chunks)
    assert all(chunk["token_count"] <= 500 for chunk in chunks)


def test_rerun_skips_unchanged_documents(tmp_path: Path) -> None:
    input_dir = tmp_path / "papers"
    input_dir.mkdir()
    output_dir = tmp_path / "processed"
    _create_pdf(input_dir / "a.pdf", [LONG_A])
    _create_pdf(input_dir / "b.pdf", [LONG_B])

    first = _process(input_dir, output_dir)
    second = _process(input_dir, output_dir)

    assert second["skipped"] == 2
    assert second["reprocessed"] == 0
    assert second["chunks_created"] == first["chunks_created"]


def test_changed_chunker_version_forces_reprocessing(tmp_path: Path) -> None:
    input_dir = tmp_path / "papers"
    input_dir.mkdir()
    output_dir = tmp_path / "processed"
    _create_pdf(input_dir / "a.pdf", [LONG_A])

    _process(input_dir, output_dir)

    # Simulate an index produced by an older chunker version.
    manifest_path = output_dir / "manifest.csv"
    text = manifest_path.read_text(encoding="utf-8")
    manifest_text = text.replace(
        f",{CHUNKER_VERSION},", ",1,"
    )
    assert manifest_text != text
    manifest_path.write_text(manifest_text, encoding="utf-8")

    report = _process(input_dir, output_dir)

    assert report["skipped"] == 0
    assert report["reprocessed"] == 1
    assert (
        _manifest_by_name(output_dir)["a.pdf"]["chunker_version"]
        == str(CHUNKER_VERSION)
    )


def test_changed_pdf_replaces_only_its_own_chunks(tmp_path: Path) -> None:
    input_dir = tmp_path / "papers"
    input_dir.mkdir()
    output_dir = tmp_path / "processed"
    _create_pdf(input_dir / "a.pdf", [LONG_A])
    _create_pdf(input_dir / "b.pdf", [LONG_B])

    _process(input_dir, output_dir)
    before = read_jsonl(output_dir / "chunks.jsonl")
    b_chunk_ids_before = {
        chunk["chunk_id"]
        for chunk in before
        if chunk["document_id"] != _doc_id(output_dir, "a.pdf")
    }
    a_document_id_before = _doc_id(output_dir, "a.pdf")

    _create_pdf(input_dir / "a.pdf", [LONG_A_REVISED, LONG_B])
    report = _process(input_dir, output_dir)

    assert report["skipped"] == 1
    assert report["reprocessed"] == 1

    after = read_jsonl(output_dir / "chunks.jsonl")
    chunk_ids = [chunk["chunk_id"] for chunk in after]
    assert len(chunk_ids) == len(set(chunk_ids)), "duplicate chunks after re-ingest"

    assert _doc_id(output_dir, "a.pdf") != a_document_id_before
    b_chunk_ids_after = {
        chunk["chunk_id"]
        for chunk in after
        if chunk["document_id"] != _doc_id(output_dir, "a.pdf")
    }
    assert b_chunk_ids_after == b_chunk_ids_before


def test_missing_pdf_is_marked_failed_and_removed(tmp_path: Path) -> None:
    input_dir = tmp_path / "papers"
    input_dir.mkdir()
    output_dir = tmp_path / "processed"
    _create_pdf(input_dir / "a.pdf", [LONG_A])
    _create_pdf(input_dir / "b.pdf", [LONG_B])
    _process(input_dir, output_dir)

    (input_dir / "b.pdf").unlink()
    report = _process(input_dir, output_dir)

    records = _manifest_by_name(output_dir)
    assert records["b.pdf"]["status"] == "failed"
    assert records["b.pdf"]["error"] == "missing_file"
    assert report["missing_files"] == ["b.pdf"]

    remaining_documents = {
        document["source_file"]
        for document in read_jsonl(output_dir / "documents.jsonl")
    }
    assert remaining_documents == {"a.pdf"}


def test_force_reprocesses_unchanged_documents(tmp_path: Path) -> None:
    input_dir = tmp_path / "papers"
    input_dir.mkdir()
    output_dir = tmp_path / "processed"
    _create_pdf(input_dir / "a.pdf", [LONG_A])

    _process(input_dir, output_dir)
    report = _process(input_dir, output_dir, force=True)

    assert report["skipped"] == 0
    assert report["reprocessed"] == 1


def test_no_incremental_reprocesses_everything(tmp_path: Path) -> None:
    input_dir = tmp_path / "papers"
    input_dir.mkdir()
    output_dir = tmp_path / "processed"
    _create_pdf(input_dir / "a.pdf", [LONG_A])

    _process(input_dir, output_dir)
    report = _process(input_dir, output_dir, incremental=False)

    assert report["skipped"] == 0
    assert report["reprocessed"] == 1


def _doc_id(output_dir: Path, source_file: str) -> str:
    for document in read_jsonl(output_dir / "documents.jsonl"):
        if document["source_file"] == source_file:
            return document["document_id"]
    raise AssertionError(f"missing document: {source_file}")
