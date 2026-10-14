"""Retrieval: dense hits from S3 Vectors, keyword hits from SQLite FTS5, fused with RRF."""

import asyncio
import logging
import sqlite3
from dataclasses import dataclass

from botocore.exceptions import BotoCoreError, ClientError

from app.config import Settings
from app.embedding import embed_query
from app.errors import ServiceError
from pipeline import fts, vectors

log = logging.getLogger(__name__)

MAX_TOP_K = 30  # S3 Vectors QueryVectors limit
RRF_K = 60
CANDIDATES_PER_RESULT = 3


@dataclass
class Hit:
    chunk_id: str
    issue_date: str
    page: int
    text: str
    score: float
    bbox: list[float] | None = None  # PDF points on the page; used to crop the scan


def rrf(lists: list[list[Hit]], limit: int, k: int = RRF_K) -> list[Hit]:
    scores: dict[str, float] = {}
    first: dict[str, Hit] = {}
    for hits in lists:
        for rank, hit in enumerate(hits, 1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            first.setdefault(hit.chunk_id, hit)
    ordered = sorted(scores, key=lambda cid: -scores[cid])[:limit]
    return [Hit(**{**first[cid].__dict__, "score": scores[cid]}) for cid in ordered]


def dense_search(client, settings: Settings, vector: list[float], year_from: int | None,
                 year_to: int | None, top_k: int) -> list[Hit]:
    try:
        rows = vectors.query(client, settings.vector_bucket, settings.vector_index, vector,
                             min(top_k, MAX_TOP_K), vectors.year_filter(year_from, year_to))
    except (ClientError, BotoCoreError) as e:
        log.warning("vector search failed: %s", e)
        raise ServiceError(502, "vector search failed") from None
    hits = []
    for row in rows:
        meta = row["metadata"]
        distance = row["distance"] if row["distance"] is not None else 1.0
        hits.append(Hit(chunk_id=row["key"], issue_date=meta.get("issue_date", ""),
                        page=int(meta.get("page", 0)), text=meta.get("text", ""),
                        score=1.0 - distance, bbox=meta.get("bbox")))
    return hits


def keyword_search(settings: Settings, query: str, year_from: int | None, year_to: int | None,
                   limit: int) -> list[Hit]:
    path = settings.fts_path
    if path is None or not path.is_file():  # sqlite3.connect would create an empty file
        return []
    try:
        rows = fts.search(path, query, year_from, year_to, limit)
    except sqlite3.Error as e:
        log.warning("keyword search failed: %s", e)
        return []
    return [Hit(chunk_id=r["chunk_id"], issue_date=r["issue_date"], page=r["page"],
                text=r["text"], score=-r["score"], bbox=r.get("bbox")) for r in rows]


async def retrieve(query: str, *, mode: str, limit: int, year_from: int | None,
                   year_to: int | None, settings: Settings, client,
                   embed=embed_query) -> list[Hit]:
    candidates = limit * CANDIDATES_PER_RESULT if mode == "hybrid" else limit
    if mode == "keyword":
        return await asyncio.to_thread(keyword_search, settings, query, year_from, year_to, limit)
    vector = await embed(query, settings)
    dense = await asyncio.to_thread(dense_search, client, settings, vector, year_from, year_to,
                                    candidates)
    if mode == "dense":
        return dense[:limit]
    keyword = await asyncio.to_thread(keyword_search, settings, query, year_from, year_to,
                                      candidates)
    return rrf([dense, keyword], limit=limit)
