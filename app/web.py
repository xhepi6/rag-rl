"""The public site (web/index.html), which calls the real API through /api/.

Runs as its own container (rilindja-web) from the API image. It forwards only the public
endpoints to the private API (search, a share, a shared result, on this day, an issue, a page
scan), passing on the X-Forwarded-For Caddy set, so the per-client rate limits and the daily caps
still apply.
Started with `uvicorn --factory app.web:create_app`."""

import os
from pathlib import Path

import httpx
from fastapi import FastAPI, Query, Request, Response
from fastapi import Path as PathParam
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_BODY = 4096  # a question is at most 500 characters
SHARE_MAX_BODY = 200_000  # the whole result: up to 20 excerpts and the answer
TIMEOUT = 90.0   # the API answers within the UI timeout (app/config.py)
NO_CACHE = {"Cache-Control": "no-cache"}
DATE = r"^\d{4}-\d{2}-\d{2}$"
SHARE_ID = r"^[A-Za-z0-9_-]{1,64}$"
PASSED_HEADERS = ("location", "cache-control")
SCRIPTS = ("answer.js", "dates.js")


def create_app(api_url: str | None = None, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    api_url = (api_url or os.environ.get("API_URL", "http://rilindja-api:8000")).rstrip("/")
    app = FastAPI(title="Rilindja", docs_url=None, redoc_url=None, openapi_url=None)
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    scripts = {name: (WEB_DIR / name).read_text(encoding="utf-8") for name in SCRIPTS}

    async def forward(request: Request, method: str, path: str, **kwargs) -> Response:
        headers = dict(kwargs.pop("headers", {}))
        if xff := request.headers.get("x-forwarded-for"):
            headers["X-Forwarded-For"] = xff
        try:
            async with httpx.AsyncClient(transport=transport, timeout=TIMEOUT) as client:
                r = await client.request(method, f"{api_url}{path}", headers=headers, **kwargs)
        except httpx.HTTPError:
            return JSONResponse({"detail": "search service unreachable"}, status_code=502)
        passed = {k: v for k, v in r.headers.items() if k.lower() in PASSED_HEADERS}
        return Response(r.content, status_code=r.status_code, headers=passed,
                        media_type=r.headers.get("content-type", "application/json"))

    @app.get("/", response_class=HTMLResponse)
    async def _page():
        return HTMLResponse(page, headers=NO_CACHE)

    @app.get("/{name}.js", include_in_schema=False)
    async def _script(name: str):
        if f"{name}.js" not in scripts:
            return Response(status_code=404)
        return Response(scripts[f"{name}.js"], media_type="text/javascript", headers=NO_CACHE)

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
        return await forward(request, "POST", "/search", content=body,
                             headers={"Content-Type": "application/json"})

    @app.post("/api/share")
    async def _share(request: Request):
        body = await request.body()
        if len(body) > SHARE_MAX_BODY:
            return JSONResponse({"detail": "request too large"}, status_code=413)
        return await forward(request, "POST", "/share", content=body,
                             headers={"Content-Type": "application/json"})

    @app.get("/api/result/{share_id}")
    async def _result(request: Request, share_id: str = PathParam(pattern=SHARE_ID)):
        return await forward(request, "GET", f"/result/{share_id}")

    # Parameters are validated here too, so nothing but these exact paths reaches the API.
    @app.get("/api/today")
    async def _today(request: Request, month: int = Query(ge=1, le=12), day: int = Query(ge=1, le=31)):
        return await forward(request, "GET", "/today", params={"month": month, "day": day})

    @app.get("/api/issue/{issue_date}")
    async def _issue(request: Request, issue_date: str = PathParam(pattern=DATE)):
        return await forward(request, "GET", f"/issue/{issue_date}")

    @app.get("/api/scan/{issue_date}/{page}")
    async def _scan(request: Request, issue_date: str = PathParam(pattern=DATE),
                    page: int = PathParam(ge=1, le=200)):
        return await forward(request, "GET", f"/scan/{issue_date}/{page}")

    return app
