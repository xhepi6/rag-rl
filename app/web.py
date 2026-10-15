"""Static UI prototypes under /v/, each calling the real API through POST /v/api/search.

Runs as its own container (rilindja-web) from the API image. It is the only thing it
forwards to the private API, passing on the X-Forwarded-For Caddy set, exactly as the
Streamlit UI does, so the per-client rate limit and the daily cap still apply.
Started with `uvicorn --factory app.web:create_app`."""

import os
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
DESIGNS = {
    "faqja": "Faqja e parë: gazeta e vitit 1975",
    "salla": "Salla e leximit: lexuesi i mikrofilmit",
    "redaksia": "Redaksia: grafika editoriale jugosllave",
}
MAX_BODY = 4096  # a question is at most 500 characters
TIMEOUT = 90.0   # the API answers within the UI timeout (app/config.py)

INDEX = """<!doctype html><html lang="sq"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Arkivi i Rilindjes: prototipet</title>
<style>body{{margin:0;background:#f3eee3;color:#25251f;font:18px/1.6 Georgia,serif}}
main{{max-width:720px;margin:auto;padding:48px 24px}}h1{{font-size:44px;letter-spacing:-1px;margin:0 0 8px}}
p{{color:#656055}}a{{display:block;border-top:1px solid #aaa294;padding:18px 0;color:inherit;text-decoration:none;font-size:22px}}
a:hover,a:focus-visible{{color:#963e32}}small{{display:block;font:12px Arial,sans-serif;letter-spacing:1px;text-transform:uppercase;color:#963e32}}</style>
</head><body><main><h1>Arkivi i Rilindjes</h1><p>Tre prototipe të ndërfaqes, të lidhura me arkivin e vërtetë.</p>
{links}<a href="/"><small>Ndërfaqja aktuale</small>Streamlit</a></main></body></html>"""


def create_app(api_url: str | None = None, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    api_url = (api_url or os.environ.get("API_URL", "http://rilindja-api:8000")).rstrip("/")
    app = FastAPI(title="Rilindja UI prototypes", docs_url=None, redoc_url=None, openapi_url=None)
    pages = {name: (WEB_DIR / f"{name}.html").read_text(encoding="utf-8") for name in DESIGNS}
    links = "".join(f'<a href="/v/{name}/"><small>{i:02d}</small>{title}</a>'
                    for i, (name, title) in enumerate(DESIGNS.items(), 1))
    index = INDEX.format(links=links)
    answer_js = (WEB_DIR / "answer.js").read_text(encoding="utf-8")

    @app.get("/v", include_in_schema=False)
    async def _slash():
        return RedirectResponse("/v/")

    @app.get("/v/", response_class=HTMLResponse)
    async def _index():
        return index

    @app.get("/v/answer.js", include_in_schema=False)
    async def _answer_js():
        return Response(answer_js, media_type="text/javascript", headers={"Cache-Control": "no-cache"})

    @app.get("/v/{name}", include_in_schema=False)
    async def _name_slash(name: str):
        return RedirectResponse(f"/v/{name}/") if name in pages else Response(status_code=404)

    @app.get("/v/{name}/", response_class=HTMLResponse)
    async def _page(name: str):
        if name not in pages:
            return Response(status_code=404)
        return HTMLResponse(pages[name], headers={"Cache-Control": "no-cache"})

    @app.post("/v/api/search")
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

