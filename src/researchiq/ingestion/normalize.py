from __future__ import annotations

import re
import unicodedata


def normalize_page_text(text: str) -> str:
    """
    Apply conservative text normalization.

    Preserve paragraph boundaries and punctuation.
    This is not a layout reconstruction algorithm.
    """
    text = unicodedata.normalize("NFKC", text)

    # Normalize Windows and old Mac line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove trailing spaces while preserving line boundaries.
    lines = [line.rstrip() for line in text.split("\n")]

    # Collapse runs of 3+ newlines to a paragraph boundary.
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
