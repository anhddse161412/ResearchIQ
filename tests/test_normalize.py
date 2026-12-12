from researchiq.ingestion.normalize import normalize_page_text


def test_normalize_empty_string() -> None:
    assert normalize_page_text("") == ""
    assert normalize_page_text("   \n\n  ") == ""


def test_normalize_collapses_excess_blank_lines_and_trailing_spaces() -> None:
    raw = "Line one   \r\nLine two\t \r\n\r\n\r\n\r\nParagraph two  "
    expected = "Line one\nLine two\n\nParagraph two"
    assert normalize_page_text(raw) == expected


def test_normalize_preserves_scientific_notation_and_punctuation() -> None:
    raw = "Mean TTC = 2.4 s (p < 0.05), speed 12.5 m/s², 10–20 s."
    # NFKC normalizes compatibility superscripts (² -> 2) while keeping punctuation and symbols.
    expected = "Mean TTC = 2.4 s (p < 0.05), speed 12.5 m/s2, 10–20 s."
    assert normalize_page_text(raw) == expected


def test_normalize_is_deterministic() -> None:
    raw = "Hello   \n\n\nWorld!  "
    assert normalize_page_text(raw) == normalize_page_text(raw)
    