"""Saved search results behind shareable links, kept on disk for share_days.

The file lives on a Docker volume, so links survive deploys. Unlike the answer cache, a failed
write fails the request: the UI must not copy a link that leads nowhere."""

import json
import logging
import secrets
import sqlite3
import time
from pathlib import Path

from app.errors import ServiceError

log = logging.getLogger(__name__)

MAX_ENTRIES = 5000


class ShareStore:
    def __init__(self, path: Path, ttl_days: float, max_entries: int = MAX_ENTRIES, clock=time.time):
        self.path = path
        self.ttl = ttl_days * 86400
        self.max_entries = max_entries
        self.clock = clock

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path, timeout=5)
        con.execute("CREATE TABLE IF NOT EXISTS shares (id TEXT PRIMARY KEY, stored REAL, value TEXT)")
        return con

    def create(self, value: dict) -> str:
        now = self.clock()
        for _ in range(3):
            share_id = secrets.token_urlsafe(9)
            try:
                with self._connect() as con:
                    con.execute("INSERT INTO shares VALUES (?, ?, ?)",
                                (share_id, now, json.dumps(value, ensure_ascii=False)))
                    con.execute("DELETE FROM shares WHERE stored <= ? OR id NOT IN "
                                "(SELECT id FROM shares ORDER BY stored DESC LIMIT ?)",
                                (now - self.ttl, self.max_entries))
                return share_id
            except sqlite3.IntegrityError:
                continue
            except (sqlite3.Error, OSError) as e:
                log.warning("share not written: %s", e)
                raise ServiceError(503, "sharing is not available") from None
        raise ServiceError(503, "sharing is not available")

    def get(self, share_id: str) -> dict | None:
        try:
            with self._connect() as con:
                row = con.execute("SELECT value FROM shares WHERE id = ? AND stored > ?",
                                  (share_id, self.clock() - self.ttl)).fetchone()
        except (sqlite3.Error, OSError) as e:
            log.warning("share store unreadable: %s", e)
            raise ServiceError(503, "sharing is not available") from None
        return json.loads(row[0]) if row else None
