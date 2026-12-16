from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MANIFEST_FIELDS = [
    "source_file",
    "title",
    "year",
    "doi",
    "source_url",
    "license",
    "status",
    "document_id",
    "content_hash",
    "page_count",
    "chunk_count",
    "chunker_version",
    "error",
    "updated_at",
]

VALID_STATUSES = {
    "pending",
    "processing",
    "completed",
    "partial",
    "failed",
    "needs_ocr",
}

PARSER_STATUS_TO_MANIFEST = {
    "success": "completed",
    "partial": "partial",
    "needs_ocr": "needs_ocr",
    "failed": "failed",
}


def utc_now() -> str:
    """Return a stable ISO-8601 UTC timestamp for manifest bookkeeping."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def empty_record(source_file: str = "", status: str = "pending") -> dict[str, str]:
    record = {field: "" for field in MANIFEST_FIELDS}
    record["source_file"] = source_file
    record["status"] = status
    record["updated_at"] = utc_now()
    return record


def load_manifest(path: Path) -> list[dict[str, str]]:
    """Read manifest rows, normalising missing columns to empty strings."""
    path = Path(path)
    if not path.exists():
        return []

    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            values = {(key or "").strip(): (value or "").strip() for key, value in row.items()}
            if not any(values.values()):
                continue
            record = {field: values.get(field, "") for field in MANIFEST_FIELDS}
            records.append(record)
    return records


def save_manifest(path: Path, records: list[dict[str, str]]) -> None:
    """Write the manifest atomically so a crash cannot truncate it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=MANIFEST_FIELDS,
            extrasaction="ignore",
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {field: record.get(field, "") for field in MANIFEST_FIELDS}
            )

    os.replace(temporary, path)


def find_record(
    records: list[dict[str, str]], source_file: str
) -> dict[str, str] | None:
    for record in records:
        if record["source_file"] == source_file:
            return record
    return None


def update_record(
    records: list[dict[str, str]], source_file: str, **fields: Any
) -> dict[str, str]:
    """Update one record in place, rejecting unknown fields."""
    record = find_record(records, source_file)
    if record is None:
        raise KeyError(f"Unknown source_file in manifest: {source_file}")

    for key, value in fields.items():
        if key not in MANIFEST_FIELDS:
            raise KeyError(f"Unknown manifest field: {key}")
        record[key] = "" if value is None else str(value)

    record["updated_at"] = utc_now()
    return record


def sync_with_pdfs(
    records: list[dict[str, str]], input_dir: Path
) -> tuple[list[dict[str, str]], list[str], list[str]]:
    """
    Align the manifest with the PDFs that actually exist on disk.

    Returns the (mutated) records plus the names of newly added records and
    the names of tracked PDFs that are no longer present.
    """
    input_dir = Path(input_dir)
    pdf_names = sorted(path.name for path in input_dir.glob("*.pdf"))
    present = set(pdf_names)
    tracked = {record["source_file"] for record in records}

    added: list[str] = []
    for name in pdf_names:
        if name in tracked:
            continue
        records.append(empty_record(source_file=name, status="pending"))
        tracked.add(name)
        added.append(name)

    missing: list[str] = []
    for record in records:
        source_file = record["source_file"]
        if not source_file or source_file in present:
            continue
        if record["status"] == "failed" and record["error"] == "missing_file":
            continue
        record["status"] = "failed"
        record["error"] = "missing_file"
        record["updated_at"] = utc_now()
        missing.append(source_file)

    return records, added, missing
