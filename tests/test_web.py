import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.web import DESIGNS, MAX_BODY, create_app


@pytest.fixture
def api():
    """A fake rilindja-api: records what reached it and answers what the test sets."""
    seen = []
    reply = {"status": 200, "json": {"query": "q", "answer": "a", "sources": []}}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(reply["status"], json=reply["json"])

    app = create_app(api_url="http://rilindja-api:8000", transport=httpx.MockTransport(handler))
    return TestClient(app), seen, reply


def test_each_design_is_served_and_talks_to_the_real_api(api):
    tc, _, _ = api
    for name in DESIGNS:
        r = tc.get(f"/v/{name}/")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
        assert "const MOCK = false" in r.text.replace("MOCK=false", "MOCK = false")
        assert "/v/api/search" in r.text


def test_the_index_links_every_design(api):
    tc, _, _ = api
    r = tc.get("/v/")
    assert r.status_code == 200
    for name in DESIGNS:
        assert f'href="/v/{name}/"' in r.text


def test_search_is_forwarded_with_the_client_address(api):
    tc, seen, _ = api
    body = {"query": "Kur u hap Universiteti?", "year_from": None, "year_to": None,
            "limit": 5, "mode": "hybrid"}
    r = tc.post("/v/api/search", json=body, headers={"X-Forwarded-For": "203.0.113.7"})
    assert r.status_code == 200 and r.json()["answer"] == "a"
    [req] = seen
    assert str(req.url) == "http://rilindja-api:8000/search"
    assert json.loads(req.content) == body
    assert req.headers["x-forwarded-for"] == "203.0.113.7"


def test_api_errors_reach_the_page_unchanged(api):
    tc, _, reply = api
    reply.update(status=429, json={"detail": "too many questions, try again in a minute"})
    r = tc.post("/v/api/search", json={"query": "q"})
    assert r.status_code == 429 and r.json()["detail"].startswith("too many")


def test_an_unreachable_api_is_a_502():
    def down(request):
        raise httpx.ConnectError("refused")

    tc = TestClient(create_app(api_url="http://rilindja-api:8000", transport=httpx.MockTransport(down)))
    assert tc.post("/v/api/search", json={"query": "q"}).status_code == 502


def test_only_search_is_forwarded(api):
    tc, seen, _ = api
    assert tc.get("/v/api/health").status_code in (404, 405)
    assert tc.post("/v/api/health", json={}).status_code == 404
    assert seen == []


def test_oversized_bodies_never_reach_the_api(api):
    tc, seen, _ = api
    r = tc.post("/v/api/search", content=b"x" * (MAX_BODY + 1),
                headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and seen == []


def test_every_design_loads_the_shared_answer_formatter(api):
    tc, _, _ = api
    r = tc.get("/v/answer.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert "formatAnswer" in r.text
    for name in DESIGNS:
        page = tc.get(f"/v/{name}/").text
        assert '<script src="/v/answer.js"></script>' in page and "formatAnswer(" in page
