"""Share links: a stored search result is served again, free and without a search call."""

import io
import re
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.shares import ShareStore
from pipeline.pages import page_key
from pipeline.vectors import chunk_metadata, create_index, put_vectors
from tests.fakes import FakeS3, FakeS3Vectors
from tests.test_app_api import Spy, _ask
from tests.test_app_retrieval import world  # noqa: F401  (fixture)


@pytest.fixture
def shared(world, tmp_path):  # noqa: F811
    client, settings, _ = world
    path = tmp_path / "shares" / "shares.sqlite"
    settings = settings.model_copy(update={"share_path": path, "daily_question_cap": 1})
    spy = Spy()

    def make(**kw):
        s = settings.model_copy(update=kw)
        return TestClient(create_app(settings=s, client_factory=lambda: client, embed=spy.embed,
                                     llm_transport=spy.transport()))

    return make, spy, path


def _share_body(result, **search):
    body = {"query": "Tito Kosovën", "year_from": None, "year_to": None, "limit": 5, "mode": "hybrid"}
    body.update(search)
    return {**body, "answer": result["answer"], "sources": result["sources"]}


def test_a_share_round_trip_makes_no_paid_call_and_survives_a_restart(shared):
    make, spy, _ = shared
    tc = make()
    result = _ask(tc, limit=2).json()
    r = tc.post("/share", json=_share_body(result, limit=2))
    assert r.status_code == 200, r.text
    share_id = r.json()["id"]
    assert re.fullmatch(r"[A-Za-z0-9_-]{12}", share_id)
    embeds, llm = spy.embeds, spy.llm

    got = tc.get(f"/result/{share_id}")
    assert got.status_code == 200 and got.json() == result
    assert spy.embeds == embeds and spy.llm == llm
    assert tc.get("/health").json()["questions_today"] == 1
    # The /api/ prefix works too, for clients that use the site's naming.
    assert tc.get(f"/api/result/{share_id}").json() == result

    assert make().get(f"/result/{share_id}").json() == result  # a new app, as after a deploy


@pytest.mark.parametrize("body", [
    {"query": "q"},
    {"query": "q", "answer": "a"},
    {"query": "q", "answer": "a", "sources": "not a list"},
    {"query": "", "answer": "a", "sources": []},
])
def test_malformed_share_bodies_are_422(shared, body):
    make, _, _ = shared
    assert make().post("/share", json=body).status_code == 422


def test_without_a_share_path_both_endpoints_are_503(shared):
    make, _, _ = shared
    tc = make(share_path=None)
    assert tc.post("/share", json={"query": "q", "answer": "a", "sources": []}).status_code == 503
    assert tc.get("/result/abcdefghijkl").status_code == 503


def test_an_unknown_or_expired_share_is_404(shared):
    make, _, path = shared
    tc = make(daily_question_cap=5)
    result = _ask(tc).json()
    share_id = tc.post("/share", json=_share_body(result)).json()["id"]
    assert tc.get("/result/abcdefghijkl").status_code == 404
    con = sqlite3.connect(path)
    con.execute("UPDATE shares SET stored = stored - ?", (31 * 86400,))
    con.commit()
    con.close()
    assert tc.get(f"/result/{share_id}").status_code == 404


def test_the_store_expires_and_caps_entries(tmp_path):
    now = [0.0]
    store = ShareStore(tmp_path / "shares.sqlite", ttl_days=30, max_entries=2, clock=lambda: now[0])
    ids = []
    for i in range(3):
        now[0] = i
        ids.append(store.create({"i": i}))
    assert store.get(ids[0]) is None
    assert store.get(ids[1]) == {"i": 1} and store.get(ids[2]) == {"i": 2}
    now[0] = 31 * 86400
    assert store.get(ids[2]) is None


def test_shared_results_get_freshly_signed_scan_urls(tmp_path):
    chunk = {"chunk_id": "1981-04-01-p2-c000", "issue_date": "1981-04-01", "page": 2,
             "bbox": [10, 10, 200, 200], "text_clean": "Kuvendi mbajti mbledhjen"}
    vec = [1.0] + [0.0] * 1023
    vclient = FakeS3Vectors()
    create_index(vclient, "rilindja-vectors", "idx")
    put_vectors(vclient, "rilindja-vectors", "idx", [(chunk["chunk_id"], vec, chunk_metadata(chunk))])
    buf = io.BytesIO()
    Image.new("L", (100, 100), 255).save(buf, "WEBP")
    s3 = FakeS3()
    s3.buckets["pages"] = {page_key("1981-04-01", 2): buf.getvalue()}

    async def embed(text, settings):
        return vec

    settings = Settings(_env_file=None, openrouter_api_key="k", vector_index="idx", fts_path=None,
                        pages_bucket="pages", share_path=tmp_path / "shares.sqlite")
    llm = httpx.MockTransport(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}))
    tc = TestClient(create_app(settings, client_factory=lambda: vclient, embed=embed,
                               llm_transport=llm, s3_factory=lambda: s3))
    result = tc.post("/search", json={"query": "Kuvendi", "mode": "dense"}).json()
    assert "X-Amz-Signature" in result["sources"][0]["page_image_url"]
    share_id = tc.post("/share", json={"query": "Kuvendi", "mode": "dense",
                                       "answer": result["answer"], "sources": result["sources"]}).json()["id"]
    stored = sqlite3.connect(tmp_path / "shares.sqlite").execute("SELECT value FROM shares").fetchone()[0]
    assert "X-Amz-Signature" not in stored  # a signed URL expires; it is never stored
    heads = len(s3.calls)
    url = tc.get(f"/result/{share_id}").json()["sources"][0]["page_image_url"]
    assert page_key("1981-04-01", 2) in url and "X-Amz-Signature" in url
    assert len(s3.calls) == heads  # signed locally, no S3 request
