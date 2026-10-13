import json

import httpx
import numpy as np
import pytest

from pipeline.compat import PASS_THRESHOLD, compare, sample_texts
from pipeline.embed import OpenRouterBgeM3
from pipeline.store import issue_path, write_issue
from tests.fakes import FakeEmbedder, is_unit


def _mock_openrouter(requests_seen, status_codes=None):
    status_codes = list(status_codes or [])

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests_seen.append((request, body))
        if status_codes:
            return httpx.Response(status_codes.pop(0), json={"error": "busy"})
        vectors = FakeEmbedder().encode(body["input"])
        # Return out of order with explicit indexes, as some providers do.
        data = [{"index": i, "embedding": (v * 3).tolist()} for i, v in enumerate(vectors)][::-1]
        return httpx.Response(200, json={"data": data})

    return httpx.MockTransport(handler)


def test_openrouter_request_and_order():
    seen = []
    emb = OpenRouterBgeM3("sk-test", transport=_mock_openrouter(seen), batch_size=2)
    out = emb.encode(["a", "b", "c"])

    assert out.shape == (3, 1024)
    assert all(is_unit(v) for v in out)
    assert np.allclose(out, FakeEmbedder().encode(["a", "b", "c"]), atol=1e-5)
    assert [body["input"] for _, body in seen] == [["a", "b"], ["c"]]
    request, body = seen[0]
    assert request.url == "https://openrouter.ai/api/v1/embeddings"
    assert request.headers["Authorization"] == "Bearer sk-test"
    assert body["model"] == "baai/bge-m3"


def test_openrouter_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr("pipeline.embed.time.sleep", lambda s: None)
    seen = []
    emb = OpenRouterBgeM3("sk-test", transport=_mock_openrouter(seen, [429, 503]))
    assert emb.encode(["a"]).shape == (1, 1024)
    assert len(seen) == 3


def test_openrouter_gives_up(monkeypatch):
    monkeypatch.setattr("pipeline.embed.time.sleep", lambda s: None)
    emb = OpenRouterBgeM3("sk-test", transport=_mock_openrouter([], [500] * 10))
    with pytest.raises(httpx.HTTPStatusError):
        emb.encode(["a"])


def test_sample_texts_is_deterministic(tmp_path):
    for day in (1, 2, 3):
        date = f"1981-04-0{day}"
        write_issue(issue_path(tmp_path, date), [
            {"chunk_id": f"{date}-a", "text_clean": "short"},
            {"chunk_id": f"{date}-b", "text_clean": f"long text {day} " * 30},
        ])
    texts = sample_texts(tmp_path, n=2)
    assert len(texts) == 2
    assert texts[0].startswith("long text 1")
    assert sample_texts(tmp_path, n=2) == texts


def test_compare_identical_and_different():
    texts = ["Kosova", "Tito", "Prishtina"]
    same = compare(FakeEmbedder(), FakeEmbedder(), texts)
    assert same["n"] == 3
    assert same["min"] >= PASS_THRESHOLD

    class Shifted(FakeEmbedder):
        def encode(self, texts):
            return super().encode([t + "!" for t in texts])

    assert compare(FakeEmbedder(), Shifted(), texts)["min"] < PASS_THRESHOLD
