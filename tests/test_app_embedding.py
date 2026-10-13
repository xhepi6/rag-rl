import asyncio
import json
import math

import httpx
import pytest

from app.config import Settings
from app.embedding import embed_query
from app.errors import ServiceError

KEY = "sk-or-secret-123"


def _settings(key=KEY):
    return Settings(_env_file=None, openrouter_api_key=key)


def _run(coro):
    return asyncio.run(coro)


def test_embeds_with_bge_m3_and_normalizes():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [3.0, 4.0] + [0.0] * 1022}]})

    vec = _run(embed_query("Tito", _settings(), transport=httpx.MockTransport(handler)))
    assert seen["url"].endswith("/embeddings")
    assert seen["auth"] == f"Bearer {KEY}"
    assert seen["body"] == {"model": "baai/bge-m3", "input": ["Tito"]}
    assert len(vec) == 1024
    assert math.isclose(vec[0], 0.6) and math.isclose(vec[1], 0.8)


def test_missing_key_is_503_without_a_call():
    def handler(request):
        raise AssertionError("no call expected")

    with pytest.raises(ServiceError) as e:
        _run(embed_query("Tito", _settings(key=None), transport=httpx.MockTransport(handler)))
    assert e.value.status == 503


def test_http_error_is_502_without_leaking_key_or_body():
    def handler(request):
        return httpx.Response(500, text=f"internal {KEY}")

    with pytest.raises(ServiceError) as e:
        _run(embed_query("Tito", _settings(), transport=httpx.MockTransport(handler)))
    assert e.value.status == 502
    assert KEY not in e.value.detail


@pytest.mark.parametrize("payload", [{"data": []}, {"error": "x"},
                                     {"data": [{"embedding": [1.0, 2.0]}]},
                                     {"data": [{"embedding": [0.0] * 1024}]}])
def test_bad_shapes_are_502(payload):
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json=payload))
    with pytest.raises(ServiceError) as e:
        _run(embed_query("Tito", _settings(), transport=transport))
    assert e.value.status == 502


def test_connection_error_is_502():
    def handler(request):
        raise httpx.ConnectError("down")

    with pytest.raises(ServiceError) as e:
        _run(embed_query("Tito", _settings(), transport=httpx.MockTransport(handler)))
    assert e.value.status == 502
