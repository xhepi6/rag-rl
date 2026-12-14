# Rilindja RAG

Ask questions about the [Rilindja](https://en.wikipedia.org/wiki/Rilindja_(newspaper)) newspaper archive (1945–1990) and get answers that cite the issue date and page, with the scanned page one click away. Or browse: the front pages printed on today's date, or any issue page by page.

Live at **https://rilindja.xhepi.dev**.

The scans come from [FLOSSK](https://flossk.org/)'s public archive of Rilindja at [books.flossk.org/gazetat](https://books.flossk.org/gazetat/), published under CC BY-SA 4.0. See [Data and credits](#data-and-credits).

## Architecture

```
Local PC (heavy):  USB zips -> extract + clean -> chunk -> bge-m3 on GPU -> S3 Vectors
                                                       -> SQLite FTS5 keyword index
                                       -> page scans (WebP) -> private S3 bucket

Hosted (light):    Caddy -> rilindja-web (site, :8080) -> rilindja-api (FastAPI, :8000, private network)
                              rilindja-api -> OpenRouter bge-m3 (question embedding)
                                           -> S3 Vectors + FTS5, fused with RRF
                                           -> OpenRouter LLM (answer with citations)
                                           -> presigned URLs for the cited page scans
```

- **Heavy work stays local.** PDFs are read straight out of the zips on a USB drive; extraction and embedding run on the PC.
- **No vector database to run.** Vectors and chunk text live in Amazon S3 Vectors (`rilindja-vectors` / `rilindja-bge-m3-v2`, 1.81M vectors).
- **The server is tiny.** No model in RAM; the API and site fit on a shared 2 GB VPS.
- **Costs are capped.** A per-client rate limit and a daily question cap stop paid calls, and a repeated question is answered from a cache for free; uploads are dry runs unless confirmed.

Design notes and costs per phase: [`docs/phases/`](docs/phases/README.md).

## Setup

```bash
uv sync               # everything for the dev PC: server, pipeline, GPU embedding, tests
cp .env.example .env  # fill in OPENROUTER_API_KEY and AWS credentials
```

No NVIDIA GPU? Skip the `embed` group (torch and bge-m3, several GB):

```bash
uv sync --no-group embed
```

Everything except `pipeline.cli embed` works without it. Questions are embedded through OpenRouter, so the app never needs a local model.

Dependency groups: `[project.dependencies]` is the server only; `pipeline` (PyMuPDF, numpy) and `embed` (torch, bge-m3) are for the local pipeline; `dev` has pytest and ruff. The server image installs none of the groups; CI installs `pipeline` and `dev`.

## Pipeline

Runs locally. Reads PDFs straight out of the yearly zips (`RV-1981.zip`, …) or a folder of `RV-YYYYMMDD.pdf` files; nothing is unzipped or copied. The scans are not in this repository: see [Data and credits](#data-and-credits).

```bash
# Extract + clean (parallel, resumable) -> data/processed/<year>/<date>.json.gz
uv run python -m pipeline.cli process --source /path/to/rilindja --years 1981
uv run python -m pipeline.cli report                      # per-year summary

# Embedding and keyword index
uv run python -m pipeline.cli embed --years 1981          # bge-m3 on the local GPU -> data/embeddings/
uv run python -m pipeline.cli fts --years 1981            # SQLite FTS5 -> data/fts.sqlite
uv run python -m pipeline.cli compat                      # local vs OpenRouter bge-m3 vectors

# S3 Vectors: dry run by default (prints vectors, GB and cost, sends nothing)
uv run python -m pipeline.cli upload --years 1981
uv run python -m pipeline.cli upload --years 1981 --yes --create-index   # costs money; capped

# Page scans: estimate first, then upload (dry run unless --yes)
uv run python -m pipeline.cli pages-sample --source /path/to/rilindja
uv run python -m pipeline.cli pages-upload --source /path/to/rilindja --years 1981

# Search and evaluation
uv run python -m pipeline.cli search "Tito" --backend fts
uv run python -m pipeline.cli eval --golden eval/golden-1981.json           # retrieval (free)
uv run python -m pipeline.cli eval-answers --golden eval/golden-1981.json   # LLM answers (a few cents)
```

`process` skips issues already done and retries errors; `--force` redoes everything, `--limit N` caps the count, `--workers N` sets parallelism. Golden sets and results are in [`eval/`](eval/README.md).

## Running the app

```bash
# Local dev (needs OPENROUTER_API_KEY and AWS credentials that can query the index)
uv run uvicorn app.main:app --port 8000
API_URL=http://127.0.0.1:8000 uv run uvicorn --factory app.web:create_app --port 8080
# -> http://localhost:8080

# Or Docker (build data/fts.sqlite first)
docker compose up --build   # -> http://localhost:8080
```

Deploying to a VPS: [`deploy/README.md`](deploy/README.md).

### API

- `GET /health`: liveness, keyword index and key present, questions used today. Makes no paid calls.
- `POST /search` with `{query, year_from?, year_to?, limit?, mode?}`
  - `query`: 1–500 chars; `limit`: 1–20; years: 1945–1990 with `year_from <= year_to`
  - `mode`: `hybrid` (default), `dense` or `keyword` (FTS only, no embedding call)
  - Returns `{query, answer, sources}`; each source has date, page, excerpt and a presigned `page_image_url` when scans are configured
  - The same question with the same filters within a day is answered from the cache: no paid calls, not counted in the daily cap
  - Errors: 422 bad input, 429 rate limit or daily cap, 502 upstream failure, 503 no API key

Browsing reads only the keyword index, so it makes no paid calls; the scan download is the one S3 cost:

- `GET /today?month=&day=`: the issues printed on that day in every year, with front-page headlines
- `GET /issue/{YYYY-MM-DD}`: the issue's page count and the issues before and after (`pages: 0` when there was no issue that day)
- `GET /scan/{YYYY-MM-DD}/{page}`: redirect to a 15-minute signed URL for the page scan; rate limited per client and capped per day

The site (`rilindja-web`) forwards only these endpoints and `POST /search` to the API, under `/api/`, passing on the client address so the rate limits still apply.

## Code layout

```
app/
  main.py          # FastAPI application
  web.py           # The site: serves web/ and forwards /api/ to the API
  config.py        # Settings (extends pipeline settings: bucket, index, region)
  models.py        # Request/response schemas and validation
  embedding.py     # Question embedding via OpenRouter bge-m3
  retrieval.py     # S3 Vectors + FTS5 search, RRF fusion
  generation.py    # LLM client and prompt
  context.py       # Optional whole-page context for the LLM (off by default)
  scans.py         # Presigned page-scan URLs and article crops
  answer_cache.py  # Answers to repeated questions, on disk for a day
  archive.py       # Browsing: on this day, issues, page scans
  limits.py        # Rate limit and daily question cap
web/
  index.html       # The site
  answer.js        # Renders answers: Markdown, lists, citation links
  dates.js         # Albanian dates
pipeline/          # Local pipeline: extraction, chunking, embedding, FTS, uploads, eval
deploy/            # VPS: compose file, deploy script, IAM policy
eval/              # Golden sets and results
```

## Configuration

All settings via `.env` (see `.env.example`):

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | Question embedding and answers. Optional at startup; `/search` returns 503 without it |
| `LLM_MODEL` | Answer model (default `google/gemini-3.5-flash-lite`) |
| `AWS_REGION`, `VECTOR_BUCKET`, `VECTOR_INDEX` | S3 Vectors index (defaults `us-east-1`, `rilindja-vectors`, `rilindja-bge-m3-v2`) |
| `PAGES_BUCKET` | Private bucket with the page scans; without it sources have no scans |
| `FTS_PATH` | Keyword index (default `data/fts.sqlite`); hybrid falls back to dense without it |
| `RATE_LIMIT_PER_MINUTE` | Questions per client per minute (default 6) |
| `DAILY_QUESTION_CAP` | Questions per day across all clients (default 60) |
| `ANSWER_CACHE_PATH`, `ANSWER_CACHE_HOURS` | Answer cache file (off when unset; the server uses a Docker volume) and how long answers are kept (24) |
| `SCAN_RATE_PER_MINUTE`, `DAILY_SCAN_CAP` | Page scans opened while browsing, per client per minute (40) and per day (1500, at most ~$0.04 of S3 egress) |

## Development

```bash
uv run ruff check .
uv run pytest
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs both on every push to `main` and every pull request.

## Known limitations

- Text comes from the PDFs' embedded OCR layer, which has reading errors, especially in issues from before the 1972 orthography reform
- Some years are missing from the source archive (1945–47, 1949–54, 1972, 1989–90), and most 1987 files are empty
- Articles are not reconstructed across pages
- The daily question counter lives in memory and resets when the API restarts

## Data and credits

- **Rilindja** was the main Albanian-language daily in Kosovo from 1945 to 1990. The newspaper content belongs to its rights holders.
- **The scans** were digitised and published by [FLOSSK](https://flossk.org/) (Free Libre Open Source Software Kosova) at [books.flossk.org/gazetat](https://books.flossk.org/gazetat/), under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Thank you to FLOSSK and everyone who worked on opening up the archive.
- This repository contains no scans, text or embeddings. To build your own index, use the scans from FLOSSK's archive.
- This project is not affiliated with FLOSSK or Rilindja.

## License

The code is released under the [MIT License](LICENSE). The license covers the code only, not the newspaper content or the scans.
