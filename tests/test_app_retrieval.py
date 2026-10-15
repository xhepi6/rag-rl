import asyncio

import pytest

from app.config import Settings
from app.errors import ServiceError
from app.retrieval import MAX_TOP_K, Hit, dense_search, keyword_search, retrieve, rrf
from pipeline.fts import build as build_fts
from pipeline.store import issue_path, write_issue
from pipeline.vectors import chunk_metadata, create_index, put_vectors
from tests.fakes import FakeEmbedder, FakeS3Vectors, client_error

BUCKET, INDEX = "rilindja-vectors", "rilindja-bge-m3-v2"
EMB = FakeEmbedder()

CHUNKS = [
    ("1981-04-01", "Kuvendi i Krahinës mbajti mbledhjen e rregullt"),
    ("1981-04-02", "Studentët e Universitetit të Prishtinës"),
    ("1975-06-10", "Tito vizitoi Prishtinën dhe Kosovën"),
]


def _chunk(i, date, text):
    return {"chunk_id": f"{date}-p1-b{i:03d}", "issue_date": date, "page": 1,
            "bbox": [0, 0, 1, 1], "text_clean": text}


@pytest.fixture
def world(tmp_path):
    client = FakeS3Vectors()
    create_index(client, BUCKET, INDEX)
    chunks = [_chunk(i, d, t) for i, (d, t) in enumerate(CHUNKS)]
    vectors = EMB.encode([c["text_clean"] for c in chunks])
    put_vectors(client, BUCKET, INDEX, [(c["chunk_id"], v.tolist(), chunk_metadata(c))
                                        for c, v in zip(chunks, vectors)])
    for c in chunks:
        write_issue(issue_path(tmp_path, c["issue_date"]), [c])
    build_fts(tmp_path, sorted({c["issue_date"] for c in chunks}))
    settings = Settings(_env_file=None, openrouter_api_key="k", fts_path=tmp_path / "fts.sqlite")
    return client, settings, chunks


async def fake_embed(text, settings):
    return EMB.encode([text])[0].tolist()


def _hit(cid, score=0.0):
    return Hit(chunk_id=cid, issue_date="1981-01-01", page=1, text=cid, score=score)


def test_rrf_fuses_and_dedups():
    a = [_hit("x"), _hit("y"), _hit("z")]
    b = [_hit("y"), _hit("w")]
    fused = rrf([a, b], limit=3)
    assert [h.chunk_id for h in fused] == ["y", "x", "w"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_dense_search_maps_metadata(world):
    client, settings, chunks = world
    vec = EMB.encode([chunks[1]["text_clean"]])[0].tolist()
    hits = dense_search(client, settings, vec, None, None, top_k=2)
    assert hits[0].chunk_id == chunks[1]["chunk_id"]
    assert hits[0].issue_date == "1981-04-02" and hits[0].page == 1
    assert hits[0].text == chunks[1]["text_clean"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)


def test_dense_search_filters_years_and_caps_top_k(world):
    client, settings, chunks = world
    vec = EMB.encode([chunks[2]["text_clean"]])[0].tolist()
    hits = dense_search(client, settings, vec, 1980, 1990, top_k=500)
    assert {h.issue_date[:4] for h in hits} == {"1981"}
    name, kwargs = client.calls[-1]
    assert name == "query_vectors"
    assert kwargs["topK"] == MAX_TOP_K
    assert kwargs["filter"] == {"year": {"$gte": 1980, "$lte": 1990}}


def test_dense_search_aws_error_is_502(world):
    client, settings, _ = world

    def boom(**kwargs):
        raise client_error("AccessDeniedException", "QueryVectors")

    client.query_vectors = boom
    with pytest.raises(ServiceError) as e:
        dense_search(client, settings, [1.0] + [0.0] * 1023, None, None, 5)
    assert e.value.status == 502


def test_keyword_search_ignores_diacritics_and_filters(world):
    _, settings, chunks = world
    hits = keyword_search(settings, "Krahines", None, None, 5)
    assert [h.chunk_id for h in hits] == [chunks[0]["chunk_id"]]
    assert keyword_search(settings, "Kosoven", 1970, 1979, 5)[0].issue_date == "1975-06-10"
    assert keyword_search(settings, "Kosoven", 1980, 1990, 5) == []


def test_keyword_search_without_index_is_empty(world, tmp_path):
    _, settings, _ = world
    for path in (tmp_path / "missing.sqlite", None):
        assert keyword_search(settings.model_copy(update={"fts_path": path}), "Tito", None, None, 5) == []


def test_keyword_search_only_punctuation(world):
    _, settings, _ = world
    assert keyword_search(settings, "?? ! a", None, None, 5) == []


def test_hybrid_uses_both(world):
    client, settings, chunks = world
    hits = asyncio.run(retrieve("Tito Kosovën", mode="hybrid", limit=3, year_from=None,
                                year_to=None, settings=settings, client=client, embed=fake_embed))
    assert hits[0].chunk_id == chunks[2]["chunk_id"]  # top of both lists
    assert len(hits) == 3


def test_keyword_mode_never_embeds(world):
    client, settings, chunks = world

    async def no_embed(text, settings):
        raise AssertionError("keyword mode must not embed")

    hits = asyncio.run(retrieve("Tito", mode="keyword", limit=5, year_from=None, year_to=None,
                                settings=settings, client=client, embed=no_embed))
    assert [h.chunk_id for h in hits] == [chunks[2]["chunk_id"]]
    assert not any(name == "query_vectors" for name, _ in client.calls)


def test_dense_mode_limit(world):
    client, settings, _ = world
    hits = asyncio.run(retrieve("Tito", mode="dense", limit=2, year_from=None, year_to=None,
                                settings=settings, client=client, embed=fake_embed))
    assert len(hits) == 2


def test_dense_and_keyword_hits_carry_bbox(tmp_path):
    from app.config import Settings
    from app.retrieval import dense_search, keyword_search
    from pipeline.fts import build
    from pipeline.store import issue_path, write_issue
    from pipeline.vectors import chunk_metadata, create_index, put_vectors
    from tests.fakes import FakeS3Vectors

    chunk = {"chunk_id": "1981-04-01-p2-c000", "issue_date": "1981-04-01", "page": 2,
             "bbox": [1, 2, 3, 4], "text_clean": "Tito vizitoi Prishtinën"}
    write_issue(issue_path(tmp_path, "1981-04-01"), [chunk])
    build(tmp_path, ["1981-04-01"])
    client = FakeS3Vectors()
    create_index(client, "b", "i")
    vec = [1.0] + [0.0] * 1023
    put_vectors(client, "b", "i", [(chunk["chunk_id"], vec, chunk_metadata(chunk))])
    s = Settings(_env_file=None, vector_bucket="b", vector_index="i", fts_path=tmp_path / "fts.sqlite")
    assert dense_search(client, s, vec, None, None, 5)[0].bbox == [1, 2, 3, 4]
    assert keyword_search(s, "Tito", None, None, 5)[0].bbox == [1, 2, 3, 4]
