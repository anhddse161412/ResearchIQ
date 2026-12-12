from __future__ import annotations

import argparse
import json
from pathlib import Path

from researchiq.ingestion.pipeline import process_directory


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="researchiq",
        description="ResearchIQ document ingestion CLI",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/papers"),
        help="Directory containing input PDF files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed"),
        help="Directory for processed JSONL outputs and report",
    )
    args = parser.parse_args()

    report = process_directory(args.input, args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
