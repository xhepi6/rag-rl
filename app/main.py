"""FastAPI backend for the Rilindja RAG system. No model in RAM: questions are embedded through OpenRouter."""

import asyncio
import logging
import threading

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app.answer_cache import AnswerCache, cache_key
from app.archive import add_archive_routes
from app.config import Settings, get_settings
from app.context import page_contexts
from app.embedding import embed_query
from app.errors import ServiceError
from app.generation import generate
from app.limits import DailyCap, RateLimiter, client_ip
from app.models import HealthResponse, SearchRequest, SearchResponse, ShareRequest, ShareResponse
from app.retrieval import retrieve
from app.scans import page_url, page_urls, source_images
from app.shares import ShareStore
from pipeline import vectors

log = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, client_factory=None, embed=embed_query,
               llm_transport=None, s3_factory=None) -> FastAPI:
    settings = settings or get_settings()
    client_factory = client_factory or (lambda: vectors.make_client(settings.aws_region))
    s3_factory = s3_factory or (lambda: vectors.make_s3_client(settings.aws_region))
    app = FastAPI(title="Rilindja RAG")
    limiter = RateLimiter(settings.rate_limit_per_minute)
    cap = DailyCap(settings.daily_question_cap)
    cache = (AnswerCache(settings.answer_cache_path, settings.answer_cache_hours)
             if settings.answer_cache_path else None)
    shares = ShareStore(settings.share_path, settings.share_days) if settings.share_path else None
    client_lock = threading.Lock()
    state = {"client": None, "scans": None}

    def s3_client():
        with client_lock:
            if state["client"] is None:
                state["client"] = client_factory()
            return state["client"]

    def scans_client():
        with client_lock:
            if state["scans"] is None:
                state["scans"] = s3_factory()
            return state["scans"]

    @app.exception_handler(ServiceError)
    async def _service_error(request: Request, exc: ServiceError):
        return JSONResponse(status_code=exc.status, content={"detail": exc.detail})

    @app.get("/health", response_model=HealthResponse)
    async def health():
        # Liveness only: no AWS or OpenRouter call, so health checks cost nothing.
        fts = settings.fts_path
        return HealthResponse(
            status="ok",
            vector_index=settings.vector_index,
            keyword_index=bool(fts and fts.is_file()),
            llm_configured=bool(settings.openrouter_api_key),
            questions_today=cap.count,
            daily_cap=cap.cap,
        )

    @app.post("/search", response_model=SearchResponse)
    async def search(body: SearchRequest, request: Request):
        if not settings.openrouter_api_key:
            raise ServiceError(503, "search is not configured (missing OpenRouter key)")
        if not limiter.allow(client_ip(request)):
            raise ServiceError(429, "too many questions, try again in a minute")
        key = cache_key(body, settings)
        if cache is not None and (stored := await asyncio.to_thread(cache.get, key)):
            log.info("question answered from the cache")
            return await from_cache(stored, body.query)
        if not cap.take():
            raise ServiceError(429, "the daily question limit is reached, try again tomorrow")
        log.info("question %d/%d today", cap.count, cap.cap)
        client = None
        if body.mode != "keyword":
            try:  # importing boto3 and loading its service model is slow, keep it off the loop
                client = await run_in_threadpool(s3_client)
            except Exception as e:
                log.warning("could not create S3 Vectors client: %s", e)
                raise ServiceError(502, "vector search unavailable") from None
        hits = await retrieve(body.query, mode=body.mode, limit=body.limit,
                              year_from=body.year_from, year_to=body.year_to,
                              settings=settings, client=client, embed=embed)
        contexts = await asyncio.to_thread(page_contexts, hits, settings.fts_path,
                                           settings.page_context_pages, settings.page_context_chars)
        scans, images = None, []
        if settings.pages_bucket and hits:
            try:
                scans = await run_in_threadpool(scans_client)
            except Exception as e:  # scans are optional: answer without them
                log.warning("could not create S3 client for scans: %s", e)
            if scans is not None and settings.llm_image_crops:
                try:
                    images = await asyncio.wait_for(
                        source_images(scans, settings.pages_bucket, hits, settings.llm_image_crops),
                        settings.scan_timeout)
                except TimeoutError:
                    log.warning("scan crops took over %.0fs, answering without them", settings.scan_timeout)
        response = await generate(body.query, hits, settings, transport=llm_transport,
                                  contexts=contexts, images=images)
        if scans is not None:
            try:
                urls = await asyncio.wait_for(
                    page_urls(scans, settings.pages_bucket, [(s.date, s.page) for s in response.sources]),
                    settings.scan_timeout)
            except TimeoutError:
                log.warning("scan check took over %.0fs, answering without page images", settings.scan_timeout)
                urls = {}
            for src in response.sources:
                src.page_image_url = urls.get((src.date, src.page))
        if cache is not None:
            # Signed URLs expire; store only which sources have a scan and sign again on a hit.
            stored = response.model_dump()
            for src in stored["sources"]:
                src["page_image_url"] = bool(src["page_image_url"])
            await asyncio.to_thread(cache.put, key, stored)
        return response

    async def from_cache(stored: dict, query: str) -> SearchResponse:
        response = SearchResponse.model_validate({**stored, "query": query, "sources": [
            {**s, "page_image_url": None} for s in stored["sources"]]})
        scanned = [r for r, s in zip(response.sources, stored["sources"]) if s["page_image_url"]]
        if scanned and settings.pages_bucket:
            try:
                scans = await run_in_threadpool(scans_client)
                for src in scanned:  # signed locally: no S3 request
                    src.page_image_url = page_url(scans, settings.pages_bucket, src.date, src.page)
            except Exception as e:
                log.warning("could not sign scans for a stored answer: %s", e)
        return response

    @app.post("/share", response_model=ShareResponse)
    @app.post("/api/share", response_model=ShareResponse, include_in_schema=False)
    async def share(body: ShareRequest):
        if shares is None:
            raise ServiceError(503, "sharing is not configured")
        stored = {"query": body.query, "answer": body.answer,
                  "sources": [{**s.model_dump(), "page_image_url": bool(s.page_image_url)} for s in body.sources]}
        return ShareResponse(id=await asyncio.to_thread(shares.create, stored))

    @app.get("/result/{share_id}", response_model=SearchResponse)
    @app.get("/api/result/{share_id}", response_model=SearchResponse, include_in_schema=False)
    async def result(share_id: str):
        if shares is None:
            raise ServiceError(503, "sharing is not configured")
        stored = await asyncio.to_thread(shares.get, share_id)
        if stored is None:
            raise ServiceError(404, "no such share")
        return await from_cache(stored, stored["query"])

    add_archive_routes(app, settings, scans_client)
    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
