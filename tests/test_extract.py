from pipeline.extract import MIN_BLOCK_CHARS, extract_issue, layout_blocks
from tests.conftest import LOREM, make_pdf, two_column_page


def test_layout_drops_short_blocks():
    blocks = [([50, 100, 200, 120], "x" * (MIN_BLOCK_CHARS - 1))]
    assert layout_blocks(blocks, 595) == []


def test_layout_orders_by_column_then_top():
    long = "y" * MIN_BLOCK_CHARS
    blocks = [
        ([320, 100, 500, 120], "R1" + long),
        ([50, 400, 250, 420], "L2" + long),
        ([50, 100, 250, 120], "L1" + long),
    ]
    out = layout_blocks(blocks, 595)
    assert [b["text_raw"][:2] for b in out] == ["L1", "L2", "R1"]
    assert [b["column"] for b in out] == [0, 0, 1]
    assert out[0]["bbox"] == [50, 100, 250, 120]
    assert out[0]["char_count"] == len("L1" + long)


def test_empty_bytes_is_empty_file():
    result = extract_issue(b"", "1987-01-03")
    assert result.status == "empty_file"
    assert result.chunks == []


def test_garbage_bytes_is_error():
    result = extract_issue(b"not a pdf at all", "1981-04-01")
    assert result.status == "error"
    assert result.error


def test_blank_pages_have_no_text_layer():
    result = extract_issue(make_pdf([[], []]), "1981-04-01")
    assert result.status == "no_text_layer"
    assert result.pages == 2
    assert result.chunks == []


def test_extracts_chunks_in_reading_order():
    data = make_pdf([two_column_page(), two_column_page()])
    result = extract_issue(data, "1981-04-01")

    assert result.status == "ok"
    assert result.pages == 2
    assert result.chars > 0
    labels = [c["text_raw"].split()[0] for c in result.chunks if c["page"] == 1]
    assert labels == ["LEFT-TOP", "LEFT-BOTTOM", "RIGHT-TOP", "RIGHT-BOTTOM"]

    first = result.chunks[0]
    assert first["chunk_id"] == "1981-04-01-p1-b000"
    assert first["issue_date"] == "1981-04-01"
    assert first["page"] == 1
    assert first["block_index"] == 0
    assert set(first) == {
        "chunk_id", "issue_date", "page", "block_index",
        "column", "bbox", "text_raw", "char_count",
    }
    assert result.chunks[-1]["chunk_id"] == "1981-04-01-p2-b003"


def test_sparse_text_counts_as_no_text_layer():
    # One short line per page: well under 200 chars/page on average.
    data = make_pdf([[(50, 100, LOREM[:60])]])
    assert extract_issue(data, "1981-04-01").status == "no_text_layer"


def test_v2_chunks_articles_with_headlines():
    page = [
        (50, 80, "KUVENDI MBLODHI", 18),
        (50, 110, "LEFT " + LOREM),
        (50, 400, "TREPCA REKORD", 18),
        (50, 430, "BOTTOM " + LOREM),
        (320, 110, "RIGHT " + LOREM),
    ]
    result = extract_issue(make_pdf([page]), "1981-04-01", chunking="v2")
    assert result.status == "ok"
    heads = [c["headline"] for c in result.chunks]
    assert heads[:2] == ["KUVENDI MBLODHI", "TREPCA REKORD"]
    assert result.chunks[0]["chunk_id"] == "1981-04-01-p1-c000"
    assert "Kuvendi i Krahines" in result.chunks[0]["text_clean"]
    assert set(result.chunks[0]) == {"chunk_id", "issue_date", "page", "bbox", "headline", "text_clean"}


def test_v2_keeps_short_blocks():
    page = [(50, 110, LOREM), (50, 300, "Prishtine, 6 prill"), (50, 330, LOREM)]
    result = extract_issue(make_pdf([page]), "1981-04-01", chunking="v2")
    assert any("Prishtine, 6 prill" in c["text_clean"] for c in result.chunks)
