"""LLM generation layer using OpenRouter (OpenAI-compatible API)."""

import httpx
from fastapi import HTTPException

from app.config import Settings
from app.models import SearchResponse, Source
from app.retrieval import RetrievalResult

SYSTEM_PROMPT = """\
You are a research assistant for the Rilindja newspaper archive (1945-1990), \
a historical Albanian-language newspaper from Kosovo.

RULES:
1. Answer ONLY based on the provided source excerpts. Never use external knowledge.
2. Quote relevant passages VERBATIM from the sources using quotation marks.
3. ALWAYS cite the issue date and page number for every claim: (date, p.X).
4. If the sources do not contain enough information to answer, say so explicitly.
5. Respond in the same language as the user's question."""


def _build_user_message(query: str, results: list[RetrievalResult]) -> str:
    source_blocks = []
    for i, r in enumerate(results, 1):
        source_blocks.append(
            f"[{i}] Date: {r.issue_date} | Page: {r.page}\n{r.text_clean}"
        )
    sources_text = "\n---\n".join(source_blocks)
    return f"SOURCES:\n---\n{sources_text}\n---\n\nQUESTION: {query}"


def _build_sources(results: list[RetrievalResult]) -> list[Source]:
    return [
        Source(
            date=r.issue_date,
            page=r.page,
            text_excerpt=r.text_clean[:300],
            score=r.score,
        )
        for r in results
    ]


async def generate(
    query: str, results: list[RetrievalResult], settings: Settings
) -> SearchResponse:
    if not results:
        return SearchResponse(
            answer="Nuk u gjetën burime relevante për këtë pyetje. / No relevant sources found for this query.",
            sources=[],
            query=query,
        )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_message(query, results)},
    ]

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            resp = await client.post(
                f"{settings.llm_base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.openrouter_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.llm_model,
                    "messages": messages,
                    "max_tokens": settings.llm_max_tokens,
                    "temperature": 0,
                },
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=502,
                detail=f"LLM API error: {e.response.status_code} {e.response.text[:200]}",
            )
        except httpx.RequestError as e:
            raise HTTPException(
                status_code=502, detail=f"LLM API connection error: {e}"
            )

    data = resp.json()
    answer = data["choices"][0]["message"]["content"]

    return SearchResponse(
        answer=answer,
        sources=_build_sources(results),
        query=query,
    )
