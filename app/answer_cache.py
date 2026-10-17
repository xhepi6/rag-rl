"""Answers to repeated questions, kept on disk for a day: no embedding, S3 Vectors or LLM call.

The file lives on a Docker volume, so answers survive deploys. Any SQLite error is logged and
the question is answered normally: the cache only ever saves money, it never fails a search."""

import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path

from app.config import Settings
from app.models import SearchRequest

log = logging.getLogger(__name__)

MAX_ENTRIES = 2000


def cache_key(body: SearchRequest, settings: Settings) -> str:
    # Everything that changes the answer: the search itself and the settings that shape it.
    parts = [" ".join(body.query.casefold().split()), body.mode, body.limit, body.year_from, body.year_to,
             settings.llm_model, settings.vector_index, settings.page_context_pages, settings.llm_image_crops]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


class AnswerCache:
    def __init__(self, path: Path, ttl_hours: float, max_entries: int = MAX_ENTRIES, clock=time.time):
        self.path = path
        self.ttl = ttl_hours * 3600
        self.max_entries = max_entries
        self.clock = clock

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path, timeout=5)
        con.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, stored REAL, value TEXT)")
        return con

    def get(self, key: str) -> dict | None:
        try:
            with self._connect() as con:
                row = con.execute("SELECT value FROM answers WHERE key = ? AND stored > ?",
                                  (key, self.clock() - self.ttl)).fetchone()
        except (sqlite3.Error, OSError) as e:
            log.warning("answer cache unreadable: %s", e)
            return None
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict) -> None:
        now = self.clock()
        try:
            with self._connect() as con:
                con.execute("INSERT OR REPLACE INTO answers VALUES (?, ?, ?)",
                            (key, now, json.dumps(value, ensure_ascii=False)))
                con.execute("DELETE FROM answers WHERE stored <= ? OR key NOT IN "
                            "(SELECT key FROM answers ORDER BY stored DESC LIMIT ?)",
                            (now - self.ttl, self.max_entries))
        except (sqlite3.Error, OSError) as e:
            log.warning("answer cache not written: %s", e)
