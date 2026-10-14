from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

UI = str(Path(__file__).resolve().parent.parent / "app" / "ui.py")


@pytest.fixture
def posts(monkeypatch):
    calls = []
    responses = []

    def fake_post(url, json, headers, timeout):
        calls.append({"url": url, "json": json, "headers": headers})
        return responses.pop(0)

    monkeypatch.setattr(httpx, "post", fake_post)
    return calls, responses


def _ask(text="Kuvendi"):
    at = AppTest.from_file(UI, default_timeout=10).run()
    at.text_input[0].input(text)
    at.button[0].click().run()
    return at


def test_shows_answer_and_ranked_sources(posts):
    calls, responses = posts
    responses.append(httpx.Response(200, json={
        "answer": "Përgjigje", "query": "Kuvendi",
        "sources": [{"rank": 1, "date": "1981-04-27", "page": 7, "text_excerpt": "teksti", "score": 0.03}]}))
    at = _ask()
    assert calls[0]["json"] == {"query": "Kuvendi", "year_from": None, "year_to": None,
                                "limit": 5, "mode": "hybrid"}
    assert at.markdown[0].value == "Përgjigje" or any(m.value == "Përgjigje" for m in at.markdown)
    assert at.expander[0].label == "[1] 1981-04-27 — faqja 7"
    assert not at.exception


@pytest.mark.parametrize("status,needle", [(429, "Shumë pyetje"), (503, "konfiguruar"), (502, "502")])
def test_api_errors_are_readable(posts, status, needle):
    _, responses = posts
    responses.append(httpx.Response(status, json={"detail": "x"}))
    at = _ask()
    assert needle in at.error[0].value
    assert not at.exception


def test_source_shows_page_scan_link(posts):
    calls, responses = posts
    url = "https://b.s3.amazonaws.com/pages/1981/1981-04-27/p007.webp?X-Amz-Signature=x"
    responses.append(httpx.Response(200, json={
        "answer": "Përgjigje", "query": "Kuvendi",
        "sources": [{"rank": 1, "date": "1981-04-27", "page": 7, "text_excerpt": "teksti",
                     "score": 0.03, "page_image_url": url},
                    {"rank": 2, "date": "1981-04-28", "page": 1, "text_excerpt": "tjetër",
                     "score": 0.02, "page_image_url": None}]}))
    at = _ask()
    links = [m.value for m in at.markdown if "Hap faqen e plotë" in m.value]
    assert links == [f"[Hap faqen e plotë]({url})"]
    assert not at.exception
