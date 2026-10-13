from pipeline.report import format_table, summarize


def _rec(date, status, pages=0, chunks=0, seconds=1.0):
    return {"issue_date": date, "status": status, "pages": pages, "chunks": chunks, "seconds": seconds}


def test_summarize_per_year_and_total():
    manifest = {
        "1981-04-01": _rec("1981-04-01", "ok", pages=20, chunks=800),
        "1981-04-02": _rec("1981-04-02", "error"),
        "1987-01-03": _rec("1987-01-03", "empty_file"),
        "1987-01-04": _rec("1987-01-04", "no_text_layer", pages=12),
    }
    rows = summarize(manifest)
    assert [r["year"] for r in rows] == [1981, 1987, "total"]
    assert rows[0] == {
        "year": 1981, "issues": 2, "ok": 1, "empty_file": 0, "no_text_layer": 0,
        "error": 1, "pages": 20, "chunks": 800, "seconds": 2.0,
    }
    assert rows[2]["issues"] == 4
    assert rows[2]["pages"] == 32


def test_format_table_has_header_and_rows():
    rows = summarize({"1981-04-01": _rec("1981-04-01", "ok", pages=20, chunks=800)})
    table = format_table(rows)
    assert "year" in table.splitlines()[0]
    assert "1981" in table
    assert "total" in table
