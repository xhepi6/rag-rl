import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.errors import ServiceError
from app.generation import NO_SOURCES, generate
from app.retrieval import Hit

KEY = "sk-or-secret-123"
HITS = [Hit("a", "1981-04-01", 2, "Kuvendi mbajti mbledhjen", 0.03),
        Hit("b", "1981-04-02", 1, "Studentët protestuan", 0.02)]


def _settings(**kw):
    return Settings(_env_file=None, openrouter_api_key=KEY, **kw)


def test_no_hits_answers_without_llm():
    def handler(request):
        raise AssertionError("no LLM call expected")

    resp = asyncio.run(generate("q", [], _settings(), transport=httpx.MockTransport(handler)))
    assert resp.answer == NO_SOURCES and resp.sources == []


def test_sends_sources_and_returns_ranked_sources():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"choices": [{"message": {"content": "Përgjigje (1981-04-01, f.2)"}}]})

    resp = asyncio.run(generate("Çfarë ndodhi?", HITS, _settings(llm_max_tokens=300),
                                transport=httpx.MockTransport(handler)))
    body = seen["body"]
    assert seen["auth"] == f"Bearer {KEY}"
    assert body["model"] == "google/gemini-3.5-flash-lite" and body["max_tokens"] == 300
    user = body["messages"][1]["content"]
    assert "[1] Date: 1981-04-01 | Page: 2" in user and "Studentët protestuan" in user
    assert user.endswith("QUESTION: Çfarë ndodhi?")
    assert resp.answer.startswith("Përgjigje")
    assert [(s.rank, s.date, s.page) for s in resp.sources] == [(1, "1981-04-01", 2), (2, "1981-04-02", 1)]


def test_missing_key_is_503():
    with pytest.raises(ServiceError) as e:
        asyncio.run(generate("q", HITS, Settings(_env_file=None, openrouter_api_key=None)))
    assert e.value.status == 503


@pytest.mark.parametrize("response", [httpx.Response(402, text=f"no credits {KEY}"),
                                      httpx.Response(200, json={"choices": []})])
def test_llm_failures_are_502_without_leaks(response):
    with pytest.raises(ServiceError) as e:
        asyncio.run(generate("q", HITS, _settings(),
                             transport=httpx.MockTransport(lambda r: response)))
    assert e.value.status == 502 and KEY not in e.value.detail


@pytest.mark.parametrize("content", [None, "", "   "])
def test_empty_llm_content_is_502(content):
    transport = httpx.MockTransport(lambda r: httpx.Response(
        200, json={"choices": [{"message": {"content": content}, "finish_reason": "length"}]}))
    with pytest.raises(ServiceError) as e:
        asyncio.run(generate("q", HITS, _settings(), transport=transport))
    assert e.value.status == 502


def test_each_source_is_truncated_in_the_prompt():
    from app.generation import MAX_SOURCE_CHARS

    seen = {}

    def handler(request):
        seen["user"] = json.loads(request.content)["messages"][1]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    long_hits = [Hit(str(i), "1981-04-01", 1, "x" * 50_000, 0.0) for i in range(20)]
    asyncio.run(generate("q", long_hits, _settings(), transport=httpx.MockTransport(handler)))
    assert len(seen["user"]) < 20 * (MAX_SOURCE_CHARS + 100)


def test_page_context_and_images_are_sent():
    import base64

    from app.context import PageContext, SourceImage

    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    ctx = [PageContext("1981-04-01", 2, [1], "Titulli\n\nKuvendi mbajti mbledhjen dhe vendosi")]
    img = [SourceImage(1, "1981-04-01", 2, b"\xff\xd8jpeg")]
    asyncio.run(generate("q", HITS, _settings(), transport=httpx.MockTransport(handler),
                         contexts=ctx, images=img))
    parts = seen["body"]["messages"][1]["content"]
    assert parts[0]["type"] == "text"
    assert "PAGE CONTEXT:" in parts[0]["text"]
    assert "[page of sources 1] Date: 1981-04-01 | Page: 2" in parts[0]["text"]
    assert parts[0]["text"].endswith("QUESTION: q")
    assert parts[1] == {"type": "text", "text": "Scan of source [1] (1981-04-01, p.2):"}
    assert parts[2]["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8jpeg").decode()


def test_without_context_the_message_is_unchanged_text():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    asyncio.run(generate("q", HITS, _settings(), transport=httpx.MockTransport(handler)))
    user = seen["body"]["messages"][1]["content"]
    assert isinstance(user, str) and "PAGE CONTEXT" not in user
    assert user.endswith("---\n\nQUESTION: q")
