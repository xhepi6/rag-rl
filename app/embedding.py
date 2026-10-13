"""Question embedding through OpenRouter's bge-m3 (same model as the local pipeline)."""

import math

import httpx

from app.config import Settings
from app.errors import ServiceError

DIM = 1024


async def embed_query(text: str, settings: Settings,
                      transport: httpx.AsyncBaseTransport | None = None) -> list[float]:
    if not settings.openrouter_api_key:
        raise ServiceError(503, "search is not configured (missing OpenRouter key)")
    try:
        async with httpx.AsyncClient(base_url=settings.openrouter_base_url, timeout=settings.embed_timeout,
                                     transport=transport) as client:
            resp = await client.post(
                "/embeddings",
                headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
                json={"model": settings.embed_model, "input": [text]},
            )
    except httpx.HTTPError:
        raise ServiceError(502, "embedding service unreachable") from None
    if resp.status_code != 200:
        raise ServiceError(502, f"embedding service error ({resp.status_code})")
    try:
        vector = [float(x) for x in resp.json()["data"][0]["embedding"]]
    except (ValueError, KeyError, IndexError, TypeError):
        raise ServiceError(502, "embedding service returned an unexpected response") from None
    norm = math.sqrt(sum(x * x for x in vector))
    if len(vector) != DIM or norm == 0:
        raise ServiceError(502, "embedding service returned an unexpected response")
    return [x / norm for x in vector]
