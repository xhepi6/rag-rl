"""LLM generation layer using OpenRouter (OpenAI-compatible API)."""

import base64

import httpx

from app.config import Settings
from app.context import PageContext, SourceImage
from app.errors import ServiceError
from app.models import SearchResponse, Source
from app.retrieval import Hit

# Bounds the prompt (and the bill): S3 metadata holds up to 30 KB per chunk.
MAX_SOURCE_CHARS = 2000

NO_SOURCES = "Nuk u gjetën burime relevante për këtë pyetje."

SYSTEM_PROMPT = """\
You are a research assistant for the Rilindja newspaper archive (1945-1990), \
a historical Albanian-language newspaper from Kosovo.

RULES:
1. Answer ONLY based on the provided source excerpts. Never use external knowledge.
2. Quote relevant passages VERBATIM from the sources using quotation marks.
3. ALWAYS cite the issue date and page number for every claim: (date, p.X).
4. If the sources do not contain enough information to answer, say so explicitly.
5. Përgjigju GJITHMONË në shqip.
6. PAGE CONTEXT blocks hold the surrounding text of the same newspaper page. Use and quote \
them like sources, citing the same date and page.
7. Images, when present, are scans of the original article of a source. Use them to read \
words the excerpt garbles; cite date and page as usual."""


def _build_user_message(query: str, hits: list[Hit], contexts=()) -> str:
    blocks = [f"[{i}] Date: {h.issue_date} | Page: {h.page}\n{h.text[:MAX_SOURCE_CHARS]}" for i, h in enumerate(hits, 1)]
    sources_text = "\n---\n".join(blocks)
    message = f"SOURCES:\n---\n{sources_text}\n---\n"
    if contexts:
        pages = "\n---\n".join(
            f"[page of sources {', '.join(map(str, c.ranks))}] Date: {c.issue_date} | Page: {c.page}\n{c.text}"
            for c in contexts)
        message += f"\nPAGE CONTEXT:\n---\n{pages}\n---\n"
    return f"{message}\nQUESTION: {query}"


def _user_content(text: str, images) -> str | list[dict]:
    if not images:
        return text
    parts: list[dict] = [{"type": "text", "text": text}]
    for im in images:
        parts.append({"type": "text", "text": f"Scan of source [{im.rank}] ({im.issue_date}, p.{im.page}):"})
        parts.append({"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(im.jpeg).decode("ascii")}})
    return parts


def _build_sources(hits: list[Hit]) -> list[Source]:
    return [Source(rank=i, date=h.issue_date, page=h.page, text_excerpt=h.text, score=h.score)
            for i, h in enumerate(hits, 1)]


async def generate(query: str, hits: list[Hit], settings: Settings,
                   transport: httpx.AsyncBaseTransport | None = None,
                   contexts: list[PageContext] | tuple = (),
                   images: list[SourceImage] | tuple = ()) -> SearchResponse:
    if not hits:
        return SearchResponse(answer=NO_SOURCES, sources=[], query=query)
    if not settings.openrouter_api_key:
        raise ServiceError(503, "answers are not configured (missing OpenRouter key)")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _user_content(_build_user_message(query, hits, contexts), images)},
    ]
    try:
        async with httpx.AsyncClient(base_url=settings.openrouter_base_url,
                                     timeout=settings.llm_timeout, transport=transport) as client:
            resp = await client.post(
                "/chat/completions",
                headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
                json={"model": settings.llm_model, "messages": messages,
                      "max_tokens": settings.llm_max_tokens, "temperature": 0},
            )
    except httpx.HTTPError:
        raise ServiceError(502, "answer service unreachable") from None
    if resp.status_code != 200:
        raise ServiceError(502, f"answer service error ({resp.status_code})")
    try:
        answer = resp.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise ServiceError(502, "answer service returned an unexpected response") from None
    # A content-filter block or a reasoning model hitting max_tokens returns no text.
    if not isinstance(answer, str) or not answer.strip():
        raise ServiceError(502, "answer service returned no text")

    return SearchResponse(answer=answer, sources=_build_sources(hits), query=query)
