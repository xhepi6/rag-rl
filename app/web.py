"""The public site (web/index.html), which calls the real API through POST /api/search.

Runs as its own container (rilindja-web) from the API image. Search is the only thing it
forwards to the private API, passing on the X-Forwarded-For Caddy set, so the per-client
rate limit and the daily cap still apply. Started with `uvicorn --factory app.web:create_app`."""

import os
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_BODY = 4096  # a question is at most 500 characters
TIMEOUT = 90.0   # the API answers within the UI timeout (app/config.py)
NO_CACHE = {"Cache-Control": "no-cache"}


def create_app(api_url: str | None = None, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    api_url = (api_url or os.environ.get("API_URL", "http://rilindja-api:8000")).rstrip("/")
    app = FastAPI(title="Rilindja", docs_url=None, redoc_url=None, openapi_url=None)
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    answer_js = (WEB_DIR / "answer.js").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse)
    async def _page():
        return HTMLResponse(page, headers=NO_CACHE)

    @app.get("/answer.js", include_in_schema=False)
    async def _answer_js():
        return Response(answer_js, media_type="text/javascript", headers=NO_CACHE)

    # The design prototypes lived under /v/ before this page became the site.
    @app.get("/v", include_in_schema=False)
    @app.get("/v/{rest:path}", include_in_schema=False)
    async def _old_prototypes(rest: str = ""):
        return RedirectResponse("/", status_code=301)

    @app.post("/api/search")
    async def _search(request: Request):
        body = await request.body()
        if len(body) > MAX_BODY:
            return JSONResponse({"detail": "request too large"}, status_code=413)
        headers = {"Content-Type": "application/json"}
        if xff := request.headers.get("x-forwarded-for"):
            headers["X-Forwarded-For"] = xff
        try:
            async with httpx.AsyncClient(transport=transport, timeout=TIMEOUT) as client:
                r = await client.post(f"{api_url}/search", content=body, headers=headers)
        except httpx.HTTPError:
            return JSONResponse({"detail": "search service unreachable"}, status_code=502)
        return Response(r.content, status_code=r.status_code,
                        media_type=r.headers.get("content-type", "application/json"))

    return app
