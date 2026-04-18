"""
Post-process extracted text chunks: de-hyphenation, character fixes,
Unicode normalization. Reads from data/extracted/, writes to data/processed/.

Adds a 'text_clean' field alongside the original 'text_raw'.
"""

import json
import re
import unicodedata
from pathlib import Path

EXTRACTED_DIR = Path(__file__).resolve().parent.parent / "data" / "extracted"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def dehyphenate(text: str) -> str:
    """Merge words split by line-ending hyphens.

    'pje-\\nsë' → 'pjesë', but keeps real hyphens like 'RSFJ-së'.
    Only merges when the next line starts lowercase.
    """
    return re.sub(r"(\w)-\s*\n\s*([a-zëçé])", r"\1\2", text)


def fix_characters(text: str) -> str:
    """Fix common OCR character substitutions."""
    # € is a common misread of ë in these PDFs
    text = text.replace("€", "ë")
    return text


def normalize_whitespace(text: str) -> str:
    """Collapse excessive whitespace while preserving paragraph breaks."""
    # Collapse multiple spaces to one
    text = re.sub(r"[^\S\n]+", " ", text)
    # Collapse 3+ newlines to 2 (paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove leading/trailing whitespace per line
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def clean_text(raw: str) -> str:
    """Apply all cleaning steps in order."""
    text = raw
    text = fix_characters(text)
    text = dehyphenate(text)
    text = normalize_whitespace(text)
    text = unicodedata.normalize("NFC", text)
    return text


def process_file(input_path: Path) -> list[dict]:
    """Process all chunks in a single extracted JSON file."""
    chunks = json.loads(input_path.read_text())
    for chunk in chunks:
        chunk["text_clean"] = clean_text(chunk["text_raw"])
    return chunks


def main():
    input_files = sorted(EXTRACTED_DIR.glob("*.json"))
    if not input_files:
        print(f"No JSON files found in {EXTRACTED_DIR}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Post-processing {len(input_files)} files\n")

    total = 0
    for path in input_files:
        print(f"  {path.name} ...", end=" ", flush=True)
        chunks = process_file(path)
        total += len(chunks)

        out_path = OUTPUT_DIR / path.name
        out_path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
        print(f"{len(chunks)} chunks")

    print(f"\nTotal: {total} chunks")
    print(f"Output: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
