"""Answer cache: a repeated question is answered from disk, free and outside the daily cap."""

import io
import json
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.answer_cache import AnswerCache
from app.config import Settings
from app.main import create_app
from pipeline.pages import page_key
from pipeline.vectors import chunk_metadata, create_index, put_vectors
from tests.fakes import FakeS3, FakeS3Vectors
from tests.test_app_api import Spy, _ask
from tests.test_app_retrieval import world  # noqa: F401  (fixture)


@pytest.fixture
def cached(world, tmp_path):  # noqa: F811
    client, settings, _ = world
    settings = settings.model_copy(update={"answer_cache_path": tmp_path / "cache" / "answers.sqlite",
                                           "daily_question_cap": 1})
    spy = Spy()

    def make(**kw):
        s = settings.model_copy(update=kw)
        return TestClient(create_app(settings=s, client_factory=lambda: client, embed=spy.embed,
                                     llm_transport=spy.transport()))

    return make, spy, settings


def test_a_repeated_question_is_free_and_outside_the_daily_cap(cached):
    make, spy, _ = cached
    tc = make()
    first = _ask(tc, ip="1.1.1.1")
    again = _ask(tc, ip="2.2.2.2")  # the cap is 1: a paid question here would be 429
    assert first.status_code == again.status_code == 200
    assert again.json() == first.json()
    assert spy.embeds == 1 and spy.llm == 1
    assert tc.get("/health").json()["questions_today"] == 1


def test_case_and_spacing_do_not_matter(cached):
    make, spy, _ = cached
    tc = make(daily_question_cap=5)
    _ask(tc, query="Tito Kosovën")
    r = _ask(tc, query="  tito   KOSOVËN ")
    assert r.status_code == 200 and r.json()["query"] == "  tito   KOSOVËN "
    assert spy.llm == 1


@pytest.mark.parametrize("change", [{"year_from": 1981}, {"mode": "keyword"}, {"limit": 3},
                                    {"query": "Tito Kosovën sot"}])
def test_a_different_search_is_not_a_cache_hit(cached, change):
    make, spy, _ = cached
    tc = make(daily_question_cap=5)
    _ask(tc)
    assert _ask(tc, **change).status_code == 200
    assert spy.llm == 2


def test_another_model_or_index_does_not_reuse_answers(cached):
    make, spy, _ = cached
    _ask(make(daily_question_cap=5))
    _ask(make(daily_question_cap=5, llm_model="other/model"))
    assert spy.llm == 2


def test_answers_survive_a_restart(cached):
    make, spy, _ = cached
    _ask(make())
    assert _ask(make()).status_code == 200  # a new app, as after a deploy
    assert spy.llm == 1


def test_failed_answers_are_not_cached(world, tmp_path):  # noqa: F811
    client, settings, _ = world
    settings = settings.model_copy(update={"answer_cache_path": tmp_path / "answers.sqlite"})
    status = [502]

    def handler(request):
        return httpx.Response(status[0], json={"choices": [{"message": {"content": "ok"}}]})

    tc = TestClient(create_app(settings=settings, client_factory=lambda: client,
                               embed=Spy().embed, llm_transport=httpx.MockTransport(handler)))
    assert _ask(tc).status_code == 502
    status[0] = 200
    assert _ask(tc).status_code == 200


def test_without_a_cache_path_nothing_is_cached(cached):
    make, spy, _ = cached
    tc = make(answer_cache_path=None, daily_question_cap=5)
    _ask(tc)
    _ask(tc)
    assert spy.llm == 2


def test_a_broken_cache_does_not_break_search(cached, tmp_path):
    make, spy, _ = cached
    tc = make(answer_cache_path=tmp_path, daily_question_cap=5)  # a directory: sqlite cannot open it
    assert _ask(tc).status_code == 200
    assert _ask(tc).status_code == 200
    assert spy.llm == 2


def test_cached_answers_get_freshly_signed_scan_urls(tmp_path):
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
                        pages_bucket="pages", answer_cache_path=tmp_path / "answers.sqlite")
    llm = httpx.MockTransport(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}))
    tc = TestClient(create_app(settings, client_factory=lambda: vclient, embed=embed,
                               llm_transport=llm, s3_factory=lambda: s3))
    body = {"query": "Kuvendi", "mode": "dense"}
    tc.post("/search", json=body)
    stored = sqlite3.connect(tmp_path / "answers.sqlite").execute("SELECT value FROM answers").fetchone()[0]
    assert "X-Amz-Signature" not in stored  # a signed URL expires; it is never stored
    heads = len(s3.calls)
    url = tc.post("/search", json=body).json()["sources"][0]["page_image_url"]
    assert page_key("1981-04-01", 2) in url and "X-Amz-Signature" in url
    assert len(s3.calls) == heads  # signed locally, no S3 request


def test_entries_expire(tmp_path):
    now = [0.0]
    cache = AnswerCache(tmp_path / "a.sqlite", ttl_hours=24, clock=lambda: now[0])
    cache.put("k", {"answer": "x"})
    now[0] = 23 * 3600
    assert cache.get("k") == {"answer": "x"}
    now[0] = 25 * 3600
    assert cache.get("k") is None


def test_the_cache_keeps_only_the_newest_entries(tmp_path):
    now = [0.0]
    cache = AnswerCache(tmp_path / "a.sqlite", ttl_hours=24, max_entries=3, clock=lambda: now[0])
    for i in range(5):
        now[0] = i
        cache.put(f"k{i}", {"i": i})
    assert [cache.get(f"k{i}") for i in range(5)] == [None, None, {"i": 2}, {"i": 3}, {"i": 4}]
    assert json.loads(json.dumps(cache.get("k4"))) == {"i": 4}
