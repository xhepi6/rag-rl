"""v2 chunking: merge a page's text blocks, in column reading order, into article-sized
chunks. A block set in a clearly larger font starts a new chunk and is kept as the headline
of every chunk of its article. Short fragments are merged into their neighbours, not dropped."""

import re

from pipeline.clean import clean_text
from pipeline.extract import assign_column, detect_columns

TARGET_CHARS = 1200
MAX_CHARS = 2000
HEADLINE_RATIO = 1.3
HEADLINE_MAX_CHARS = 200
MIN_TAIL_CHARS = 200
MIN_ALNUM = 20
COLUMN_ANCHOR_CHARS = 50  # same as v1's MIN_BLOCK_CHARS


def body_size(blocks: list[dict]) -> float:
    """Char-weighted median font size: the size most of the page's text is set in."""
    weighted = sorted((b["size"], len(b["text"])) for b in blocks if b["text"].strip())
    total = sum(w for _, w in weighted)
    seen = 0
    for size, w in weighted:
        seen += w
        if seen * 2 >= total:
            return size
    return 0.0


def _is_headline(block: dict, body: float) -> bool:
    text = block["text"].strip()
    return body > 0 and block["size"] >= HEADLINE_RATIO * body and 3 <= len(text) <= HEADLINE_MAX_CHARS


def _split(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    pieces, current = [], ""
    for word in re.split(r"(\s+)", text):
        if current and len(current) + len(word) > limit:
            pieces.append(current.strip())
            current = ""
        current += word
    if current.strip():
        pieces.append(current.strip())
    return pieces


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", clean_text(text)).strip()


def _union(boxes: list[list[float]]) -> list[int]:
    return [round(min(b[0] for b in boxes)), round(min(b[1] for b in boxes)),
            round(max(b[2] for b in boxes)), round(max(b[3] for b in boxes))]


def build_chunks(blocks: list[dict], issue_date: str, page: int, page_width: float,
                 target: int = TARGET_CHARS, max_chars: int = MAX_CHARS) -> list[dict]:
    blocks = [b for b in blocks if b["text"].strip()]
    if not blocks:
        return []
    # Columns come from body-length blocks only: short fragments sit at odd x positions and
    # would chain neighbouring column clusters into one.
    anchors = [b["bbox"][0] for b in blocks if len(b["text"].strip()) >= COLUMN_ANCHOR_CHARS]
    columns = detect_columns(anchors or [b["bbox"][0] for b in blocks], page_width)
    ordered = sorted(blocks, key=lambda b: (assign_column(b["bbox"][0], columns), b["bbox"][1]))
    body = body_size(blocks)

    out: list[dict] = []  # dicts with headline, parts, boxes
    state = {"headline": None, "head_boxes": [], "parts": [], "boxes": []}

    def flush():
        parts, boxes, headline = state["parts"], state["boxes"], state["headline"]
        if not parts and not headline:
            return
        if not parts and headline and state["head_boxes"] == []:
            return
        length = sum(len(p) for p in parts)
        prev = out[-1] if out else None
        if (parts and prev and prev["headline"] == headline and length < MIN_TAIL_CHARS
                and sum(len(p) for p in prev["parts"]) + length <= max_chars):
            prev["parts"].extend(parts)
            prev["boxes"].extend(boxes)
        else:
            out.append({"headline": headline, "parts": list(parts),
                        "boxes": state["head_boxes"] + list(boxes)})
        state["head_boxes"] = []
        state["parts"], state["boxes"] = [], []

    last_was_headline = False
    for block in ordered:
        text = block["text"].strip()
        if _is_headline(block, body):
            if last_was_headline and not state["parts"]:
                state["headline"] = f"{state['headline']} {text}"
                state["head_boxes"].append(block["bbox"])
            else:
                flush()
                state["headline"] = text
                state["head_boxes"] = [block["bbox"]]
            last_was_headline = True
            continue
        last_was_headline = False
        for piece in _split(text, target):
            length = sum(len(p) for p in state["parts"])
            if length and length + len(piece) > max_chars:
                flush()
            state["parts"].append(piece)
            state["boxes"].append(block["bbox"])
            if sum(len(p) for p in state["parts"]) >= target:
                flush()
    flush()

    chunks = []
    for item in out:
        headline = _clean(item["headline"]) if item["headline"] else None
        body_text = _clean("\n".join(item["parts"]))
        text = f"{headline}\n{body_text}" if headline and body_text else (headline or body_text)
        if sum(ch.isalnum() for ch in text) < MIN_ALNUM:
            continue
        chunks.append({
            "chunk_id": f"{issue_date}-p{page}-c{len(chunks):03d}",
            "issue_date": issue_date,
            "page": page,
            "bbox": _union(item["boxes"]),
            "headline": headline,
            "text_clean": text,
        })
    return chunks
