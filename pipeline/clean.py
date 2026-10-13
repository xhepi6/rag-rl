"""Text cleaning: de-hyphenation, character fixes, Unicode normalization."""

import re
import unicodedata


def dehyphenate(text: str) -> str:
    """Merge words split by line-ending hyphens.

    'pje-\nsë' → 'pjesë', but keeps real hyphens like 'RSFJ-së'.
    Only merges when the next line starts lowercase.
    """
    return re.sub(r"(\w)-\s*\n\s*([a-zëçé])", r"\1\2", text)


def fix_characters(text: str) -> str:
    """Fix common OCR character substitutions."""
    # € is a common misread of ë in these PDFs
    return text.replace("€", "ë")


def normalize_whitespace(text: str) -> str:
    """Collapse excessive whitespace while preserving paragraph breaks."""
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def clean_text(raw: str) -> str:
    """Apply all cleaning steps in order."""
    text = fix_characters(raw)
    text = dehyphenate(text)
    text = normalize_whitespace(text)
    return unicodedata.normalize("NFC", text)
