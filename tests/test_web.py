import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.web import MAX_BODY, create_app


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


def test_the_site_is_served_at_the_root_and_talks_to_the_real_api(api):
    tc, _, _ = api
    r = tc.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "MOCK" not in r.text and 'id="review"' not in r.text  # no prototype demo mode left
    assert "'/api/search'" in r.text
    assert '<script src="/answer.js"></script>' in r.text and "formatAnswer(" in r.text


@pytest.mark.parametrize("script,name", [("answer.js", "formatAnswer"), ("dates.js", "albanianDate")])
def test_the_page_scripts_are_served(api, script, name):
    tc, _, _ = api
    r = tc.get(f"/{script}")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert name in r.text
    assert f'<script src="/{script}"></script>' in tc.get("/").text


@pytest.mark.parametrize("old", ["/v", "/v/", "/v/faqja/", "/v/salla/", "/v/redaksia"])
def test_old_prototype_links_lead_to_the_site(api, old):
    tc, _, _ = api
    r = tc.get(old, follow_redirects=False)
    assert r.status_code in (301, 307, 308) and r.headers["location"] == "/"


def test_search_is_forwarded_with_the_client_address(api):
    tc, seen, _ = api
    body = {"query": "Kur u hap Universiteti?", "year_from": None, "year_to": None,
            "limit": 5, "mode": "hybrid"}
    r = tc.post("/api/search", json=body, headers={"X-Forwarded-For": "203.0.113.7"})
    assert r.status_code == 200 and r.json()["answer"] == "a"
    [req] = seen
    assert str(req.url) == "http://rilindja-api:8000/search"
    assert json.loads(req.content) == body
    assert req.headers["x-forwarded-for"] == "203.0.113.7"


def test_share_and_shared_result_are_forwarded(api):
    tc, seen, reply = api
    body = {"query": "q", "answer": "a", "sources": []}
    reply.update(json={"id": "abcdefghijkl"})
    r = tc.post("/api/share", json=body, headers={"X-Forwarded-For": "203.0.113.7"})
    assert r.status_code == 200 and r.json() == {"id": "abcdefghijkl"}
    reply.update(json={"query": "q", "answer": "a", "sources": []})
    assert tc.get("/api/result/abcdefghijkl").status_code == 200
    assert [str(r.url) for r in seen] == ["http://rilindja-api:8000/share",
                                          "http://rilindja-api:8000/result/abcdefghijkl"]
    assert seen[0].method == "POST" and json.loads(seen[0].content) == body
    assert seen[0].headers["x-forwarded-for"] == "203.0.113.7"
    assert seen[1].method == "GET"


def test_api_errors_reach_the_page_unchanged(api):
    tc, _, reply = api
    reply.update(status=429, json={"detail": "too many questions, try again in a minute"})
    r = tc.post("/api/search", json={"query": "q"})
    assert r.status_code == 429 and r.json()["detail"].startswith("too many")


def test_an_unreachable_api_is_a_502():
    def down(request):
        raise httpx.ConnectError("refused")

    tc = TestClient(create_app(api_url="http://rilindja-api:8000", transport=httpx.MockTransport(down)))
    assert tc.post("/api/search", json={"query": "q"}).status_code == 502


def test_only_search_is_forwarded(api):
    tc, seen, _ = api
    assert tc.get("/api/health").status_code in (404, 405)
    assert tc.post("/api/health", json={}).status_code in (404, 405)
    assert tc.get("/health").status_code == 404
    assert seen == []


def test_oversized_bodies_never_reach_the_api(api):
    tc, seen, _ = api
    r = tc.post("/api/search", content=b"x" * (MAX_BODY + 1),
                headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and seen == []


def test_the_archive_endpoints_are_forwarded(api):
    tc, seen, reply = api
    reply.update(json={"issues": []})
    assert tc.get("/api/today", params={"month": 10, "day": 16}).json() == {"issues": []}
    assert tc.get("/api/issue/1981-10-16").status_code == 200
    assert [str(r.url) for r in seen] == ["http://rilindja-api:8000/today?month=10&day=16",
                                          "http://rilindja-api:8000/issue/1981-10-16"]
    assert all(r.method == "GET" for r in seen)


def test_a_scan_redirect_reaches_the_browser():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(307, headers={"Location": "https://pages.s3.amazonaws.com/p001.webp?sig",
                                            "Cache-Control": "private, max-age=600"})

    tc = TestClient(create_app(api_url="http://rilindja-api:8000", transport=httpx.MockTransport(handler)),
                    follow_redirects=False)
    r = tc.get("/api/scan/1981-10-16/3", headers={"X-Forwarded-For": "203.0.113.7"})
    assert r.status_code == 307
    assert r.headers["location"] == "https://pages.s3.amazonaws.com/p001.webp?sig"
    assert r.headers["cache-control"] == "private, max-age=600"
    assert str(seen[0].url) == "http://rilindja-api:8000/scan/1981-10-16/3"
    assert seen[0].headers["x-forwarded-for"] == "203.0.113.7"


@pytest.mark.parametrize("path", ["/api/issue/..%2Fhealth", "/api/issue/1981-10-16/x", "/api/scan/1981-10-16/x",
                                  "/api/scan/..%2F..%2Fhealth/1", "/api/today/x",
                                  "/api/result/..%2Fhealth", "/api/result/abcdefghijkl/x"])
def test_other_paths_never_reach_the_api(api, path):
    tc, seen, _ = api
    assert tc.get(path).status_code in (404, 422)
    assert seen == []
