import unicodedata

from pipeline.clean import clean_text


def test_dehyphenates_line_break():
    assert clean_text("pje-\nsë") == "pjesë"


def test_keeps_real_hyphen_before_uppercase():
    assert clean_text("RSFJ-\nSë") == "RSFJ-\nSë"


def test_fixes_euro_misread():
    assert clean_text("Kosov€s") == "Kosovës"


def test_collapses_whitespace_keeps_paragraphs():
    assert clean_text("a   b\n\n\n\nc") == "a b\n\nc"


def test_output_is_nfc():
    decomposed = "ë"  # e + combining diaeresis
    assert clean_text(decomposed) == unicodedata.normalize("NFC", decomposed) == "ë"
