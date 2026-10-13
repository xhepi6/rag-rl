# Rilindja RAG

RAG system over the [Rilindja](https://en.wikipedia.org/wiki/Rilindja_(newspaper)) newspaper archive (1945–1990), hosted by [FLOSSK](https://flossk.org/).

v1 scope: 5–10 issues, end-to-end pipeline from PDF to searchable Q&A with source citations.

## Architecture

```
Local PC (heavy):  USB zips -> extract -> bge-m3 on GPU -> S3 Vectors  +  data/fts.sqlite
Hosted (light):    [Streamlit :8501] -> [FastAPI :8000] -> OpenRouter bge-m3 (question)
                                                         -> S3 Vectors + FTS5, fused with RRF
                                                         -> OpenRouter LLM (answer)
```

- **bge-m3**: the same model embeds the archive locally and each question via OpenRouter
- **S3 Vectors**: the dense index (pay per GB stored and per query, no server)
- **SQLite FTS5**: keyword index for exact names and phrases, diacritics-insensitive
- **FastAPI**: no model in RAM (~45 MB), per-client rate limit and a daily question cap
- **Streamlit**: lightweight frontend, talks only to FastAPI

Phases and costs: [`docs/phases/`](docs/phases/README.md).

## Setup

```bash
uv sync               # dev PC: server + pipeline (torch, PyMuPDF) + UI + tests
cp .env.example .env  # fill in OPENROUTER_API_KEY
```

Dependencies are split: `[project.dependencies]` is the server only; the `pipeline`, `ui` and `dev` groups are installed by default locally and left out of the server image.

## Pipeline

Runs locally. Reads PDFs straight out of the yearly zips (`RV-1981.zip`, …) or a folder of `RV-YYYYMMDD.pdf` files — nothing is unzipped or copied.

```bash
# Extract + clean (parallel, resumable). Output: data/processed/<year>/<date>.json.gz
uv run python -m pipeline.cli process --source D:/rilindja --years 1981
uv run python -m pipeline.cli process --source D:/rilindja            # everything

# Per-year summary: ok / empty_file / no_text_layer / error, pages, chunks
uv run python -m pipeline.cli report

# Tests
uv run pytest
```

Re-running `process` skips issues already done and retries errors. `--force` redoes everything, `--limit N` processes only N issues, `--workers N` sets parallelism (default: CPU threads − 2).


### Embedding, keyword index and S3 Vectors

```bash
uv run python -m pipeline.cli embed --years 1981          # bge-m3 on the local GPU -> data/embeddings/
uv run python -m pipeline.cli fts --years 1981            # SQLite FTS5 -> data/fts.sqlite
uv run python -m pipeline.cli search "Tito" --backend fts
uv run python -m pipeline.cli compat                      # needs OPENROUTER_API_KEY in .env

# S3 Vectors: dry run by default - prints vectors, GB and cost, sends nothing
uv run python -m pipeline.cli upload --years 1981
# Real upload (costs money): needs --yes; capped by --max-vectors and --max-cost-usd
uv run python -m pipeline.cli upload --years 1981 --yes --create-index
uv run python -m pipeline.cli search "Tito" --backend vectors
```

`scripts/embed_and_store.py` (the old Qdrant path) is kept for reference; the app no longer uses it.

## Running the app

```bash
# Option 1: local dev (needs OPENROUTER_API_KEY and AWS credentials that can query the index)
uv run uvicorn app.main:app --port 8080
API_URL=http://127.0.0.1:8080 uv run streamlit run app/ui.py

# Option 2: Docker (build data/fts.sqlite first, or Docker creates an empty directory there)
docker compose up --build
```

Deploying to operavps: [`deploy/README.md`](deploy/README.md).

**Endpoints:**
- UI: http://localhost:8501
- API: http://localhost:8088 (Docker) or http://localhost:8080 (local)
- `GET /health`: liveness, keyword index and key present, questions used today. Makes no paid calls.
- `POST /search` with `{query, year_from?, year_to?, limit?, mode?}`
  - `query`: 1–500 chars; `limit`: 1–20; years: 1945–1990 with `year_from <= year_to`
  - `mode`: `hybrid` (default), `dense` or `keyword` (FTS only, no embedding call)
  - Errors: 422 bad input, 429 rate limit or daily cap, 502 upstream failure, 503 no API key

## Application structure

```
app/
  config.py        # Settings (extends pipeline settings: bucket, index, region)
  models.py        # Request/response schemas and validation
  embedding.py     # Question embedding via OpenRouter bge-m3
  retrieval.py     # S3 Vectors + FTS5 search, RRF fusion
  generation.py    # LLM client + prompt template
  limits.py        # Rate limit and daily question cap
  main.py          # FastAPI application
  ui.py            # Streamlit frontend
```

## Configuration

All settings via `.env` (see `.env.example`):

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | Question embedding and answers. Optional at startup; `/search` returns 503 without it |
| `LLM_MODEL` | Answer model (default: `google/gemini-2.5-flash`) |
| `AWS_REGION`, `VECTOR_BUCKET`, `VECTOR_INDEX` | S3 Vectors index (defaults: `us-east-1`, `rilindja-vectors`, `rilindja-bge-m3-v1`) |
| `FTS_PATH` | Keyword index (default: `data/fts.sqlite`); hybrid falls back to dense without it |
| `RATE_LIMIT_PER_MINUTE` | Questions per client per minute (default 6) |
| `DAILY_QUESTION_CAP` | Questions per day across all clients (default 60) |

## v1 corpus

9 issues spanning 1948–1988, deliberately chosen across the difficulty distribution:

| Issue date | Pages | Profile |
|---|---|---|
| 1948-01-08 | 6 | Pre-reform Gheg |
| 1956-07-01 | 10 | Mid-1950s baseline |
| 1963-05-04 | 12 | Late pre-reform |
| 1969-03-01 | 20 | 1960s baseline |
| 1974-03-01 | 18 | Early post-reform |
| 1978-09-01 | 16 | 1970s baseline |
| 1981-04-01 | 20 | Kosovo protests era |
| 1984-05-10 | 16 | Clean modern Albanian |
| 1988-11-01 | 20 | Political shift era |

All issues have usable embedded text layers (150 DPI). OCR skipped for v1 — direct extraction via PyMuPDF.

## Known limitations (v1)

- Pre-1972 orthography not handled — retrieval is worse on early issues
- Articles not reconstructed across pages
- No headline-body linking
- Chunks = raw text blocks (no merging)
- Single embedding model, no benchmarking
- 9 issues only, not full corpus

## Roadmap

Tracked via [GitHub Issues](https://github.com/xhepi6/rag-rl/issues), organized by priority labels (P0–P3).
