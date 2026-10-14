import json

import pytest

from app.retrieval import Hit
from pipeline.embed import embed_issues
from pipeline.evaluate import LocalIndex, evaluate, load_golden, run_modes
from pipeline.fts import build as build_fts
from pipeline.store import issue_path, write_issue
from tests.fakes import FakeEmbedder


def _hit(date, page):
    return Hit(chunk_id=f"{date}-{page}", issue_date=date, page=page, text="", score=0.0)


GOLDEN = [
    {"id": "q1", "question": "a", "type": "entity", "answers": [{"issue_date": "1981-04-01", "page": 2}]},
    {"id": "q2", "question": "b", "type": "event",
     "answers": [{"issue_date": "1981-04-02", "page": 1}, {"issue_date": "1981-04-03", "page": 5}]},
    {"id": "q3", "question": "c", "type": "event", "answers": [{"issue_date": "1981-04-09", "page": 9}]},
]


def test_metrics_page_level():
    results = {
        "a": [_hit("1981-04-01", 2)],                                  # rank 1
        "b": [_hit("1981-04-01", 1), _hit("1981-04-03", 5)],           # rank 2 (second answer)
        "c": [_hit("1981-04-09", 8)] * 12,                             # miss
    }
    m = evaluate(GOLDEN, lambda q: results[q], ks=(1, 5, 10))
    assert m["n"] == 3
    assert m["hit@1"] == pytest.approx(1 / 3)
    assert m["hit@5"] == pytest.approx(2 / 3)
    assert m["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert m["per_type"]["event"]["hit@5"] == pytest.approx(0.5)
    assert m["misses"] == ["q3"]


def test_rank_beyond_max_k_counts_as_miss():
    hits = [_hit("x", 0)] * 10 + [_hit("1981-04-01", 2)]
    m = evaluate(GOLDEN[:1], lambda q: hits, ks=(1, 10))
    assert m["mrr"] == 0 and m["misses"] == ["q1"]


def test_load_golden_validates(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps(GOLDEN), encoding="utf-8")
    assert len(load_golden(p)) == 3
    p.write_text(json.dumps([{"id": "x", "question": "q", "type": "entity", "answers": []}]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_golden(p)
    p.write_text(json.dumps([GOLDEN[0], GOLDEN[0]]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_golden(p)


TEXTS = {
    "1981-04-01": ["Kuvendi i Krahinës mbajti mbledhjen", "Studentët e Prishtinës"],
    "1981-04-02": ["Tito vizitoi Kosovën", "Minatorët e Trepçës"],
}


@pytest.fixture
def local(tmp_path):
    for date, texts in TEXTS.items():
        write_issue(issue_path(tmp_path, date), [
            {"chunk_id": f"{date}-p{i + 1}-b000", "issue_date": date, "page": i + 1,
             "bbox": [0, 0, 1, 1], "text_clean": t} for i, t in enumerate(texts)])
    emb = FakeEmbedder()
    embed_issues(list(TEXTS), tmp_path, emb)
    build_fts(tmp_path, list(TEXTS))
    return tmp_path, emb


def test_local_index_dense_finds_exact_text(local):
    out, emb = local
    idx = LocalIndex(out, emb.name, list(TEXTS))
    hits = idx.dense(emb.encode(["Minatorët e Trepçës"])[0], k=2)
    assert (hits[0].issue_date, hits[0].page) == ("1981-04-02", 2)
    assert len(hits) == 2


def test_run_modes_and_keyword_never_embeds(local):
    out, emb = local
    golden = [{"id": "t", "question": "Trepçës", "type": "entity",
               "answers": [{"issue_date": "1981-04-02", "page": 2}]}]
    idx = LocalIndex(out, emb.name, list(TEXTS))
    calls_before = len(emb.calls)
    res = run_modes(golden, idx, emb, modes=["keyword"], k=5)
    assert len(emb.calls) == calls_before
    assert res["keyword"]["hit@1"] == 1.0
    res = run_modes(golden, idx, emb, modes=["dense", "hybrid"], k=5)
    assert set(res) == {"dense", "hybrid"}


def test_local_index_hits_carry_bbox(tmp_path):
    from pipeline.cli import main
    from pipeline.evaluate import LocalIndex, hybrid_search
    from pipeline.store import issue_path, write_issue
    from tests.fakes import FakeEmbedder

    write_issue(issue_path(tmp_path, "1981-04-01"), [
        {"chunk_id": "1981-04-01-p1-c000", "issue_date": "1981-04-01", "page": 1,
         "bbox": [5, 6, 7, 8], "text_clean": "Tito"}])
    emb = FakeEmbedder()
    main(["embed", "--out", str(tmp_path)], embedder_factory=lambda kind: emb)
    main(["fts", "--out", str(tmp_path)])
    index = LocalIndex(tmp_path, emb.name, ["1981-04-01"])
    assert index.dense(emb.encode(["Tito"])[0], 1)[0].bbox == [5, 6, 7, 8]
    assert index.keyword("Tito", 1)[0].bbox == [5, 6, 7, 8]
    assert hybrid_search(index, emb, 3)("Tito")[0].bbox == [5, 6, 7, 8]
