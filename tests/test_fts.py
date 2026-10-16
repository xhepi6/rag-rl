import sqlite3

import pytest

from pipeline.fts import FtsVersionError, build, fts_path, match_query, page_chunks, search
from pipeline.store import issue_path, write_issue


def _issue(out, date, texts):
    write_issue(issue_path(out, date), [
        {"chunk_id": f"{date}-p1-b{i:03d}", "issue_date": date, "page": i + 1,
         "bbox": [0, 0, 1, 1], "text_clean": t}
        for i, t in enumerate(texts)
    ])


def test_match_query_quotes_words():
    assert match_query('Tito "Kosovë"') == '"Tito" OR "Kosovë"'
    assert match_query("a ! ?") is None
    assert match_query("RSFJ-së") == '"RSFJ" OR "së"'


def test_build_and_search_ranks_matches(tmp_path):
    _issue(tmp_path, "1981-04-01", ["Kuvendi i Kosovës mblodhi", "Tito vizitoi Prishtinën"])
    _issue(tmp_path, "1987-01-03", ["Tito Tito Tito në Beograd"])
    assert build(tmp_path, ["1981-04-01", "1987-01-03"]) == 3

    hits = search(fts_path(tmp_path), "Tito")
    assert [h["chunk_id"] for h in hits] == ["1987-01-03-p1-b000", "1981-04-01-p1-b001"]
    assert hits[0]["page"] == 1
    assert hits[0]["text"].startswith("Tito")


def test_diacritics_are_folded(tmp_path):
    _issue(tmp_path, "1981-04-01", ["Kuvendi i Kosovës"])
    build(tmp_path, ["1981-04-01"])
    assert len(search(fts_path(tmp_path), "Kosoves")) == 1


def test_year_filter_and_limit(tmp_path):
    _issue(tmp_path, "1981-04-01", ["Tito"])
    _issue(tmp_path, "1987-01-03", ["Tito"])
    build(tmp_path, ["1981-04-01", "1987-01-03"])
    db = fts_path(tmp_path)
    assert [h["issue_date"] for h in search(db, "Tito", year_from=1985)] == ["1987-01-03"]
    assert [h["issue_date"] for h in search(db, "Tito", year_to=1985)] == ["1981-04-01"]
    assert len(search(db, "Tito", limit=1)) == 1


def test_rebuild_replaces_issue_rows(tmp_path):
    _issue(tmp_path, "1981-04-01", ["Tito", "Tito"])
    build(tmp_path, ["1981-04-01"])
    _issue(tmp_path, "1981-04-01", ["Kardelj"])
    build(tmp_path, ["1981-04-01"])
    db = fts_path(tmp_path)
    assert search(db, "Tito") == []
    assert len(search(db, "Kardelj")) == 1


def test_unusable_query_returns_nothing(tmp_path):
    _issue(tmp_path, "1981-04-01", ["Tito"])
    build(tmp_path, ["1981-04-01"])
    assert search(fts_path(tmp_path), "?!") == []


def test_text_is_stored_compressed(tmp_path):
    import sqlite3

    _issue(tmp_path, "1981-04-01", ["Kuvendi i Kosovës mblodhi " * 20])
    build(tmp_path, ["1981-04-01"])
    con = sqlite3.connect(fts_path(tmp_path))
    (blob,) = con.execute("SELECT ztext FROM docs").fetchone()
    con.close()
    assert isinstance(blob, bytes) and len(blob) < 200
    assert search(fts_path(tmp_path), "Kuvendi")[0]["text"].startswith("Kuvendi i Kosovës")


def test_old_format_file_raises_version_error(tmp_path):
    import sqlite3

    import pytest

    from pipeline.fts import FtsVersionError

    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE VIRTUAL TABLE chunks USING fts5(chunk_id UNINDEXED, issue_date UNINDEXED, page UNINDEXED, text)")
    con.close()
    with pytest.raises(FtsVersionError):
        search(db, "Tito")
    assert issubclass(FtsVersionError, sqlite3.Error)  # the app's sqlite3.Error handler covers it


def test_search_never_creates_a_file(tmp_path):
    import sqlite3

    import pytest

    with pytest.raises(sqlite3.Error):
        search(tmp_path / "missing.sqlite", "Tito")
    assert not (tmp_path / "missing.sqlite").exists()


def test_rebuild_after_build_of_other_year_keeps_it(tmp_path):
    _issue(tmp_path, "1981-04-01", ["Tito"])
    _issue(tmp_path, "1987-01-03", ["Tito"])
    build(tmp_path, ["1981-04-01", "1987-01-03"])
    build(tmp_path, ["1981-04-01"])
    assert len(search(fts_path(tmp_path), "Tito")) == 2


def test_page_chunks_in_reading_order_with_bbox(tmp_path):
    write_issue(issue_path(tmp_path, "1981-04-01"), [
        {"chunk_id": "1981-04-01-p2-c000", "issue_date": "1981-04-01", "page": 2,
         "bbox": [10, 20, 300, 400], "text_clean": "Titulli\nFillimi"},
        {"chunk_id": "1981-04-01-p2-c001", "issue_date": "1981-04-01", "page": 2,
         "bbox": [10, 400, 300, 700], "text_clean": "Vazhdimi"},
        {"chunk_id": "1981-04-01-p3-c000", "issue_date": "1981-04-01", "page": 3,
         "bbox": [0, 0, 1, 1], "text_clean": "Faqe tjetër"},
    ])
    build(tmp_path, ["1981-04-01"])
    rows = page_chunks(fts_path(tmp_path), "1981-04-01", 2)
    assert [r["chunk_id"] for r in rows] == ["1981-04-01-p2-c000", "1981-04-01-p2-c001"]
    assert rows[0]["bbox"] == [10, 20, 300, 400]
    assert rows[1]["text"] == "Vazhdimi"
    assert page_chunks(fts_path(tmp_path), "1981-04-01", 9) == []


def test_search_returns_bbox(tmp_path):
    _issue(tmp_path, "1981-04-01", ["Tito"])
    build(tmp_path, ["1981-04-01"])
    assert search(fts_path(tmp_path), "Tito")[0]["bbox"] == [0, 0, 1, 1]


def test_format_2_file_is_rejected(tmp_path):
    db = fts_path(tmp_path)
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE docs (id INTEGER)")
    con.execute("PRAGMA user_version = 2")
    con.commit()
    con.close()
    with pytest.raises(FtsVersionError):
        page_chunks(db, "1981-04-01", 1)
    with pytest.raises(FtsVersionError):
        build(tmp_path, [])


def _issues(out, pages_by_date):
    """Issues whose pages each hold one chunk: {date: [page, ...]}."""
    for date, pages in pages_by_date.items():
        write_issue(issue_path(out, date), [
            {"chunk_id": f"{date}-p{p}-c000", "issue_date": date, "page": p,
             "bbox": [0, 0, 1, 1], "text_clean": f"Faqja {p}"} for p in pages])
    build(out, sorted(pages_by_date))
    return fts_path(out)


def test_issue_pages_is_the_last_page_with_text(tmp_path):
    from pipeline.fts import issue_pages

    db = _issues(tmp_path, {"1981-04-01": [1, 2, 5], "1981-04-02": [1]})
    assert issue_pages(db, "1981-04-01") == 5  # page 3 and 4 had no text but are scanned
    assert issue_pages(db, "1981-04-03") == 0


def test_adjacent_issues_skip_days_without_an_issue(tmp_path):
    from pipeline.fts import adjacent_issues

    db = _issues(tmp_path, {"1981-03-30": [1], "1981-04-01": [1], "1981-04-05": [1]})
    assert adjacent_issues(db, "1981-04-01") == ("1981-03-30", "1981-04-05")
    assert adjacent_issues(db, "1981-04-03") == ("1981-04-01", "1981-04-05")
    assert adjacent_issues(db, "1981-03-30") == (None, "1981-04-01")
    assert adjacent_issues(db, "1981-04-05") == ("1981-04-01", None)


def test_issues_on_day_across_years(tmp_path):
    from pipeline.fts import issues_on_day

    db = _issues(tmp_path, {"1965-10-16": [1, 2], "1981-10-16": [1], "1981-10-17": [1],
                            "1955-10-16": [2]})  # 1955: no text on page 1, still an issue
    assert issues_on_day(db, 10, 16) == ["1955-10-16", "1965-10-16", "1981-10-16"]
    assert issues_on_day(db, 2, 29) == []

