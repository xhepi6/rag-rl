from app.context import GAP, page_contexts
from app.retrieval import Hit
from pipeline.fts import build, fts_path
from pipeline.store import issue_path, write_issue

DATE = "1981-04-01"


def _write(tmp_path, pages: dict[int, list[str]]):
    chunks = [{"chunk_id": f"{DATE}-p{p}-c{i:03d}", "issue_date": DATE, "page": p,
               "bbox": [0, i, 1, i + 1], "text_clean": t}
              for p, texts in pages.items() for i, t in enumerate(texts)]
    write_issue(issue_path(tmp_path, DATE), chunks)
    build(tmp_path, [DATE])
    return fts_path(tmp_path)


def _hit(i, page=2):
    return Hit(f"{DATE}-p{page}-c{i:03d}", DATE, page, "x", 1.0)


TEN = [f"C{i} " + "a" * 96 for i in range(10)]  # 100 chars each


def test_window_grows_around_the_hit_within_budget(tmp_path):
    db = _write(tmp_path, {2: TEN})
    [ctx] = page_contexts([_hit(5)], db, max_pages=3, max_chars=350)
    assert (ctx.issue_date, ctx.page, ctx.ranks) == (DATE, 2, [1])
    assert [i for i in range(10) if f"C{i} " in ctx.text] == [4, 5, 6]
    assert ctx.text.startswith("[…] ") and ctx.text.endswith(" […]")


def test_whole_small_page_has_no_ellipsis(tmp_path):
    db = _write(tmp_path, {2: ["Titulli", "Teksti i plotë"]})
    [ctx] = page_contexts([_hit(1)], db, 3, 6000)
    assert ctx.text == "Titulli\n\nTeksti i plotë"


def test_far_apart_hits_keep_only_the_hit_chunks(tmp_path):
    db = _write(tmp_path, {2: TEN})
    [ctx] = page_contexts([_hit(0), _hit(9)], db, 3, 250)
    assert ctx.ranks == [1, 2]
    assert ctx.text == TEN[0] + GAP + TEN[9]


def test_pages_follow_best_rank_and_are_capped(tmp_path):
    db = _write(tmp_path, {1: ["Një"], 2: ["Dy", "Dy b"], 3: ["Tre"]})
    hits = [_hit(0, 2), _hit(0, 1), _hit(1, 2), _hit(0, 3)]
    ctxs = page_contexts(hits, db, max_pages=2, max_chars=6000)
    assert [(c.page, c.ranks) for c in ctxs] == [(2, [1, 3]), (1, [2])]


def test_missing_index_or_unknown_chunk_gives_no_context(tmp_path):
    assert page_contexts([_hit(0)], tmp_path / "none.sqlite", 3, 6000) == []
    db = _write(tmp_path, {2: ["a"]})
    assert page_contexts([_hit(7)], db, 3, 6000) == []
    assert page_contexts([_hit(0)], db, 0, 6000) == []
    assert page_contexts([_hit(0)], None, 3, 6000) == []
