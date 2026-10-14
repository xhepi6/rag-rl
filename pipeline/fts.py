"""SQLite FTS5 keyword index over chunk text (exact names, phrases).

Format 2 keeps the file small enough for the VPS: a contentless FTS5 index (no copy of the
text) plus a `docs` table with the text zlib-compressed.
"""

import re
import sqlite3
import zlib
from pathlib import Path

from pipeline.store import issue_path, read_issue

_WORD = re.compile(r"\w{2,}")

FORMAT_VERSION = 2
# "full" keeps term frequencies, which bm25 ranking needs ("column" made every match tie:
# keyword hit@5 0.00 vs 0.84 on the golden set) and costs only ~8% more space.
DETAIL = "full"


class FtsVersionError(sqlite3.DatabaseError):
    """The file was built by another version of this module: rebuild it with `fts`."""


def _schema(detail: str) -> list[str]:
    return [
        "CREATE TABLE IF NOT EXISTS docs ("
        " id INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL, issue_date TEXT NOT NULL,"
        " page INTEGER NOT NULL, ztext BLOB NOT NULL)",
        "CREATE INDEX IF NOT EXISTS docs_issue ON docs(issue_date)",
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
        f" text, content='', contentless_delete=1, detail={detail},"
        " tokenize='unicode61 remove_diacritics 2')",
    ]


def fts_path(out_dir: Path) -> Path:
    return out_dir / "fts.sqlite"


def build(out_dir: Path, issue_dates: list[str], db_path: Path | None = None,
          detail: str = DETAIL) -> int:
    """(Re)index the given issues; other issues already in the file stay."""
    db_path = db_path or fts_path(out_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        version = con.execute("PRAGMA user_version").fetchone()[0]
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master")}
        if tables and version != FORMAT_VERSION:
            raise FtsVersionError(f"{db_path} is format {version}; delete it and rebuild")
        for stmt in _schema(detail):
            con.execute(stmt)
        con.execute(f"PRAGMA user_version = {FORMAT_VERSION}")
        written = 0
        for date in issue_dates:
            chunks = read_issue(issue_path(out_dir, date))
            with con:
                old = [r[0] for r in con.execute("SELECT id FROM docs WHERE issue_date = ?", (date,))]
                con.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(i,) for i in old])
                con.execute("DELETE FROM docs WHERE issue_date = ?", (date,))
                for c in chunks:
                    cur = con.execute(
                        "INSERT INTO docs (chunk_id, issue_date, page, ztext) VALUES (?, ?, ?, ?)",
                        (c["chunk_id"], c["issue_date"], c["page"],
                         zlib.compress(c["text_clean"].encode("utf-8"), 6)))
                    con.execute("INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)",
                                (cur.lastrowid, c["text_clean"]))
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
    sql = ("SELECT d.chunk_id, d.issue_date, d.page, d.ztext, f.rank "
           "FROM chunks_fts f JOIN docs d ON d.id = f.rowid WHERE chunks_fts MATCH ?")
    params: list = [query]
    if year_from is not None:
        sql += " AND d.issue_date >= ?"
        params.append(f"{year_from:04d}-01-01")
    if year_to is not None:
        sql += " AND d.issue_date <= ?"
        params.append(f"{year_to:04d}-12-31")
    sql += " ORDER BY f.rank LIMIT ?"
    params.append(limit)
    # Read-only: never creates or changes the file (the server mounts it read-only too).
    con = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if version != FORMAT_VERSION:
            raise FtsVersionError(f"{db_path} is format {version}, expected {FORMAT_VERSION}")
        rows = con.execute(sql, params).fetchall()
    finally:
        con.close()
    return [{"chunk_id": r[0], "issue_date": r[1], "page": int(r[2]),
             "text": zlib.decompress(r[3]).decode("utf-8"), "score": r[4]} for r in rows]
