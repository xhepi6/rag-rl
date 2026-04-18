"""
Extract text from all PDFs in data/raw/ as column-sorted blocks.

For each page, detects column layout from block x-coordinates,
sorts blocks left-to-right by column then top-to-bottom,
and outputs structured JSON chunks with metadata.
"""

import json
import re
from pathlib import Path

import fitz

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "extracted"

# Blocks with fewer chars than this are filtered as noise.
MIN_BLOCK_CHARS = 50

# Two blocks whose x0 values differ by less than this fraction of page width
# are considered to be in the same column.
COLUMN_MERGE_RATIO = 0.08


def parse_issue_date(filename: str) -> str | None:
    m = re.match(r"RV-(\d{4})(\d{2})(\d{2})\.pdf", filename)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None


def detect_columns(x_values: list[float], page_width: float) -> list[list[float]]:
    """Cluster x0 values into columns using a merge threshold."""
    if not x_values:
        return []
    threshold = page_width * COLUMN_MERGE_RATIO
    sorted_xs = sorted(set(x_values))
    clusters: list[list[float]] = [[sorted_xs[0]]]
    for x in sorted_xs[1:]:
        if x - clusters[-1][-1] < threshold:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    return clusters


def assign_column(x0: float, clusters: list[list[float]]) -> int:
    """Return the column index for a given x0 value."""
    for i, cluster in enumerate(clusters):
        if cluster[0] <= x0 <= cluster[-1]:
            return i
        # Also check if x0 is closest to this cluster
        if i < len(clusters) - 1:
            mid = (cluster[-1] + clusters[i + 1][0]) / 2
            if x0 < mid:
                return i
    return len(clusters) - 1


def extract_page(page: fitz.Page) -> list[dict]:
    """Extract column-sorted text blocks from a single page."""
    raw_blocks = page.get_text("blocks")
    # Format: (x0, y0, x1, y1, text, block_no, block_type)
    text_blocks = []
    for x0, y0, x1, y1, text, block_no, block_type in raw_blocks:
        if block_type != 0:  # skip image blocks
            continue
        text = text.strip()
        if len(text) < MIN_BLOCK_CHARS:
            continue
        text_blocks.append({
            "bbox": [round(x0), round(y0), round(x1), round(y1)],
            "text_raw": text,
            "char_count": len(text),
        })

    if not text_blocks:
        return []

    # Detect columns and sort
    page_width = page.rect.width
    x_values = [b["bbox"][0] for b in text_blocks]
    columns = detect_columns(x_values, page_width)

    for block in text_blocks:
        block["column"] = assign_column(block["bbox"][0], columns)

    # Sort: by column (left to right), then by y0 (top to bottom)
    text_blocks.sort(key=lambda b: (b["column"], b["bbox"][1]))

    return text_blocks


def extract_pdf(pdf_path: Path) -> list[dict]:
    """Extract all chunks from a PDF, with metadata."""
    doc = fitz.open(pdf_path)
    issue_date = parse_issue_date(pdf_path.name)
    chunks = []

    for page in doc:
        page_num = page.number + 1
        blocks = extract_page(page)
        for i, block in enumerate(blocks):
            chunks.append({
                "chunk_id": f"{issue_date}-p{page_num}-b{i:03d}",
                "issue_date": issue_date,
                "page": page_num,
                "block_index": i,
                "column": block["column"],
                "bbox": block["bbox"],
                "text_raw": block["text_raw"],
                "char_count": block["char_count"],
            })

    doc.close()
    return chunks


def main():
    pdfs = sorted(RAW_DIR.glob("RV-*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {RAW_DIR}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Extracting text from {len(pdfs)} PDFs\n")

    total_chunks = 0
    for pdf_path in pdfs:
        print(f"  {pdf_path.name} ...", end=" ", flush=True)
        chunks = extract_pdf(pdf_path)
        total_chunks += len(chunks)

        issue_date = parse_issue_date(pdf_path.name)
        out_path = OUTPUT_DIR / f"{issue_date}.json"
        out_path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
        print(f"{len(chunks)} chunks")

    print(f"\nTotal: {total_chunks} chunks across {len(pdfs)} issues")
    print(f"Output: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
