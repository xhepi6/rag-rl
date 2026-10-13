"""SQLite FTS5 keyword index over chunk text (exact names, phrases)."""

import re
import sqlite3
from pathlib import Path

from pipeline.store import issue_path, read_issue

_WORD = re.compile(r"\w{2,}")

SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
    chunk_id UNINDEXED,
    issue_date UNINDEXED,
    page UNINDEXED,
    text,
    tokenize = 'unicode61 remove_diacritics 2'
)
"""


def fts_path(out_dir: Path) -> Path:
    return out_dir / "fts.sqlite"


def build(out_dir: Path, issue_dates: list[str], db_path: Path | None = None) -> int:
    db_path = db_path or fts_path(out_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        con.execute(SCHEMA)
        written = 0
        for date in issue_dates:
            chunks = read_issue(issue_path(out_dir, date))
            with con:
                con.execute("DELETE FROM chunks WHERE issue_date = ?", (date,))
                con.executemany(
                    "INSERT INTO chunks (chunk_id, issue_date, page, text) VALUES (?, ?, ?, ?)",
                    [(c["chunk_id"], c["issue_date"], c["page"], c["text_clean"]) for c in chunks],
                )
            written += len(chunks)
        return written
    finally:
        con.close()


def match_query(text: str) -> str | None:
    words = _WORD.findall(text)
    if not words:
        return None
    return " OR ".join(f'"{w}"' for w in words)


def search(db_path: Path, text: str, year_from: int | None = None,
           year_to: int | None = None, limit: int = 10) -> list[dict]:
    query = match_query(text)
    if query is None:
        return []
    sql = ("SELECT chunk_id, issue_date, page, text, bm25(chunks) AS score "
           "FROM chunks WHERE chunks MATCH ?")
    params: list = [query]
    if year_from is not None:
        sql += " AND issue_date >= ?"
        params.append(f"{year_from:04d}-01-01")
    if year_to is not None:
        sql += " AND issue_date <= ?"
        params.append(f"{year_to:04d}-12-31")
    sql += " ORDER BY score LIMIT ?"
    params.append(limit)
    con = sqlite3.connect(db_path)
    try:
        rows = con.execute(sql, params).fetchall()
    finally:
        con.close()
    return [{"chunk_id": r[0], "issue_date": r[1], "page": int(r[2]), "text": r[3], "score": r[4]}
            for r in rows]
