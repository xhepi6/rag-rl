import json
from datetime import date

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.limits import DailyCap, RateLimiter
from app.main import create_app
from tests.fakes import FakeEmbedder
from tests.test_app_retrieval import B, I, world  # noqa: F401  (fixture)

EMB = FakeEmbedder()


class Spy:
    def __init__(self):
        self.embeds = 0
        self.llm = 0

    async def embed(self, text, settings):
        self.embeds += 1
        return EMB.encode([text])[0].tolist()

    def transport(self):
        def handler(request):
            self.llm += 1
            json.loads(request.content)
            return httpx.Response(200, json={"choices": [{"message": {"content": "Përgjigje"}}]})
        return httpx.MockTransport(handler)


@pytest.fixture
def api(world):  # noqa: F811
    client, settings, chunks = world
    spy = Spy()
    app = create_app(settings=settings, client_factory=lambda: client, embed=spy.embed,
                     llm_transport=spy.transport())
    return TestClient(app), spy, client, settings


def _ask(tc, ip="1.2.3.4", **body):
    body.setdefault("query", "Tito Kosovën")
    return tc.post("/search", json=body, headers={"X-Forwarded-For": f"9.9.9.9, {ip}"})


def test_happy_path(api):
    tc, spy, _, _ = api
    r = _ask(tc, limit=2)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["answer"] == "Përgjigje"
    assert [s["rank"] for s in data["sources"]] == [1, 2]
    assert spy.embeds == 1 and spy.llm == 1


@pytest.mark.parametrize("body", [{"limit": 0}, {"limit": 21}, {"query": ""}, {"query": "   "},
                                  {"query": "x" * 501}, {"year_from": 1990, "year_to": 1950},
                                  {"year_from": 1900}, {"mode": "sparse"}])
def test_invalid_requests_are_422_and_free(api, body):
    tc, spy, client, _ = api
    assert _ask(tc, **body).status_code == 422
    assert spy.embeds == 0 and spy.llm == 0


def test_health_makes_no_paid_calls(api):
    tc, spy, client, settings = api
    calls_before = len(client.calls)
    r = tc.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "vector_index": I, "keyword_index": True,
                        "llm_configured": True, "questions_today": 0,
                        "daily_cap": settings.daily_question_cap}
    assert len(client.calls) == calls_before and spy.embeds == 0


def test_health_without_key_or_fts(world):  # noqa: F811
    client, settings, _ = world
    settings = settings.model_copy(update={"openrouter_api_key": None, "fts_path": None})
    tc = TestClient(create_app(settings=settings, client_factory=lambda: client))
    body = tc.get("/health").json()
    assert body["llm_configured"] is False and body["keyword_index"] is False
    r = _ask(tc)
    assert r.status_code == 503 and "OpenRouter" in r.json()["detail"]


def test_rate_limit_per_client_ip(api):
    tc, spy, _, settings = api
    for _ in range(settings.rate_limit_per_minute):
        assert _ask(tc, ip="5.5.5.5").status_code == 200
    assert _ask(tc, ip="5.5.5.5").status_code == 429
    assert _ask(tc, ip="6.6.6.6").status_code == 200  # other clients unaffected
    assert spy.embeds == settings.rate_limit_per_minute + 1


def test_daily_cap_stops_before_paid_calls(world):  # noqa: F811
    client, settings, _ = world
    settings = settings.model_copy(update={"daily_question_cap": 2})
    spy = Spy()
    tc = TestClient(create_app(settings=settings, client_factory=lambda: client,
                               embed=spy.embed, llm_transport=spy.transport()))
    assert _ask(tc, ip="1.1.1.1").status_code == 200
    assert _ask(tc, ip="2.2.2.2").status_code == 200
    r = _ask(tc, ip="3.3.3.3")
    assert r.status_code == 429 and "daily" in r.json()["detail"]
    assert spy.embeds == 2 and spy.llm == 2
    assert tc.get("/health").json()["questions_today"] == 2


def test_upstream_error_is_clean_json(api):
    tc, spy, client, _ = api
    from tests.fakes import client_error

    def boom(**kwargs):
        raise client_error("ThrottlingException", "QueryVectors")

    client.query_vectors = boom
    r = _ask(tc)
    assert r.status_code == 502 and r.json() == {"detail": "vector search failed"}


def test_rate_limiter_window():
    now = [0.0]
    rl = RateLimiter(2, clock=lambda: now[0])
    assert rl.allow("a") and rl.allow("a") and not rl.allow("a")
    now[0] = 61.0
    assert rl.allow("a")


def test_daily_cap_resets_next_day():
    day = [date(2026, 10, 13)]
    cap = DailyCap(1, today=lambda: day[0])
    assert cap.take() and not cap.take()
    day[0] = date(2026, 10, 14)
    assert cap.count == 0 and cap.take()


def test_s3_client_is_built_off_the_event_loop(world):  # noqa: F811
    import asyncio

    client, settings, _ = world
    on_loop = []

    def factory():
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return client

    spy = Spy()
    tc = TestClient(create_app(settings=settings, client_factory=factory, embed=spy.embed,
                               llm_transport=spy.transport()))
    assert _ask(tc).status_code == 200
    assert _ask(tc).status_code == 200
    assert on_loop == [False]  # built once, in a worker thread


def test_real_http_is_blocked_in_tests():
    import asyncio

    async def go():
        async with httpx.AsyncClient() as c:
            await c.get("https://openrouter.ai/api/v1/models")

    with pytest.raises(RuntimeError, match="real HTTP blocked"):
        asyncio.run(go())
