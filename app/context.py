"""Page context for the LLM: the text around the matched chunks on the same newspaper page."""

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from app.retrieval import Hit
from pipeline import fts

log = logging.getLogger(__name__)

GAP = " […] "


@dataclass
class PageContext:
    issue_date: str
    page: int
    ranks: list[int]  # 1-based ranks of the hits on this page
    text: str


@dataclass
class SourceImage:
    rank: int
    issue_date: str
    page: int
    jpeg: bytes


def _window(chunks: list[dict], hit_ids: set[str], max_chars: int) -> str:
    idx = [i for i, c in enumerate(chunks) if c["chunk_id"] in hit_ids]
    if not idx:
        return ""

    def size(a: int, b: int) -> int:
        return sum(len(c["text"]) for c in chunks[a:b + 1])

    lo, hi = min(idx), max(idx)
    if size(lo, hi) > max_chars:
        # Hits far apart on a big page: only the hit chunks themselves.
        return GAP.join(chunks[i]["text"] for i in idx)
    grew = True
    while grew:
        grew = False
        if lo > 0 and size(lo - 1, hi) <= max_chars:
            lo, grew = lo - 1, True
        if hi < len(chunks) - 1 and size(lo, hi + 1) <= max_chars:
            hi, grew = hi + 1, True
    text = "\n\n".join(c["text"] for c in chunks[lo:hi + 1])
    return ("[…] " if lo > 0 else "") + text + (" […]" if hi < len(chunks) - 1 else "")


def page_contexts(hits: list[Hit], fts_path: Path | None, max_pages: int,
                  max_chars: int) -> list[PageContext]:
    """One text window per matched page, best-ranked pages first. Never raises: without
    the keyword index the answer falls back to the matched chunks alone."""
    if max_pages <= 0 or fts_path is None or not Path(fts_path).is_file():
        return []
    groups: dict[tuple[str, int], list[int]] = {}
    for rank, hit in enumerate(hits, 1):
        key = (hit.issue_date, hit.page)
        if key in groups or len(groups) < max_pages:
            groups.setdefault(key, []).append(rank)
    out = []
    for (date, page), ranks in groups.items():
        try:
            chunks = fts.page_chunks(fts_path, date, page)
        except sqlite3.Error as e:
            log.warning("page context failed: %s", e)
            return []
        text = _window(chunks, {hits[r - 1].chunk_id for r in ranks}, max_chars)
        if text:
            out.append(PageContext(date, page, ranks, text))
    return out
