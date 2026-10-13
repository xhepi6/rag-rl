"""Column-aware text block extraction and per-issue text-layer check."""

from dataclasses import dataclass, field

import fitz

# Blocks with fewer chars than this are filtered as noise.
MIN_BLOCK_CHARS = 50

# Two blocks whose x0 values differ by less than this fraction of page width
# are considered to be in the same column.
COLUMN_MERGE_RATIO = 0.08

# Below this many characters per page on average, treat the PDF as having
# no usable text layer (it would need OCR).
TEXT_DENSITY_THRESHOLD = 200


@dataclass
class IssueResult:
    issue_date: str
    status: str  # "ok" | "empty_file" | "no_text_layer" | "error"
    pages: int = 0
    chars: int = 0
    images: int = 0
    chunks: list[dict] = field(default_factory=list)
    error: str | None = None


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
        if i < len(clusters) - 1:
            mid = (cluster[-1] + clusters[i + 1][0]) / 2
            if x0 < mid:
                return i
    return len(clusters) - 1


def page_text_blocks(page: fitz.Page) -> list[tuple[list[float], str]]:
    """All non-empty text blocks on a page as (bbox, stripped text)."""
    blocks = []
    for x0, y0, x1, y1, text, _block_no, block_type in page.get_text("blocks"):
        if block_type != 0:  # skip image blocks
            continue
        text = text.strip()
        if text:
            blocks.append(([x0, y0, x1, y1], text))
    return blocks


def page_sized_blocks(page: fitz.Page) -> list[dict]:
    """All non-empty text blocks with their char-weighted font size (for v2 chunking)."""
    blocks = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        lines, weight, size_sum = [], 0, 0.0
        for line in block["lines"]:
            spans = line["spans"]
            lines.append("".join(span["text"] for span in spans))
            for span in spans:
                n = len(span["text"].strip())
                weight += n
                size_sum += span["size"] * n
        text = "\n".join(lines).strip()
        if text:
            blocks.append({"bbox": list(block["bbox"]), "text": text,
                           "size": round(size_sum / weight, 1) if weight else 0.0})
    return blocks


def layout_blocks(
    blocks: list[tuple[list[float], str]], page_width: float
) -> list[dict]:
    """Filter noise, assign columns, sort left-to-right then top-to-bottom."""
    text_blocks = [
        {
            "bbox": [round(v) for v in bbox],
            "text_raw": text,
            "char_count": len(text),
        }
        for bbox, text in blocks
        if len(text) >= MIN_BLOCK_CHARS
    ]
    if not text_blocks:
        return []

    columns = detect_columns([b["bbox"][0] for b in text_blocks], page_width)
    for block in text_blocks:
        block["column"] = assign_column(block["bbox"][0], columns)

    text_blocks.sort(key=lambda b: (b["column"], b["bbox"][1]))
    return text_blocks


def extract_issue(data: bytes, issue_date: str, chunking: str = "v1") -> IssueResult:
    """Extract chunks and page stats from one issue's PDF bytes. Never raises.

    v1: one chunk per text block of 50+ chars. v2: article-sized chunks with headlines
    (pipeline.chunk), every block kept.
    """
    from pipeline.chunk import build_chunks
    if not data:
        return IssueResult(issue_date, "empty_file")

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as e:
        return IssueResult(issue_date, "error", error=f"open: {e}")

    try:
        pages = len(doc)
        chars = 0
        images = 0
        chunks: list[dict] = []
        for page in doc:
            page_num = page.number + 1
            images += len(page.get_images())
            if chunking == "v2":
                sized = page_sized_blocks(page)
                chars += sum(len(b["text"]) for b in sized)
                chunks.extend(build_chunks(sized, issue_date, page_num, page.rect.width))
                continue
            blocks = page_text_blocks(page)
            chars += sum(len(text) for _, text in blocks)
            for i, block in enumerate(layout_blocks(blocks, page.rect.width)):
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
    except Exception as e:
        return IssueResult(issue_date, "error", error=f"extract: {e}")
    finally:
        doc.close()

    if pages == 0:
        return IssueResult(issue_date, "error", error="no pages")
    if chars / pages <= TEXT_DENSITY_THRESHOLD:
        return IssueResult(issue_date, "no_text_layer", pages, chars, images)
    return IssueResult(issue_date, "ok", pages, chars, images, chunks)
