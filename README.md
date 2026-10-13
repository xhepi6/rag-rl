# Rilindja RAG

RAG system over the [Rilindja](https://en.wikipedia.org/wiki/Rilindja_(newspaper)) newspaper archive (1945–1990), hosted by [FLOSSK](https://flossk.org/).

v1 scope: 5–10 issues, end-to-end pipeline from PDF to searchable Q&A with source citations.

## Architecture

```
[Streamlit :8501] → [FastAPI :8000] → [bge-m3 + Qdrant] + [OpenRouter LLM]
```

- **bge-m3** — dense (1024-dim) + sparse (lexical weights) embeddings in one pass
- **Qdrant** — vector DB with native hybrid search (RRF)
- **OpenRouter** — LLM generation (configurable via `.env`, swap to Anthropic/Ollama/etc.)
- **FastAPI** — backend API, loads embedding model once at startup
- **Streamlit** — lightweight frontend, talks only to FastAPI

## Setup

```bash
uv sync
cp .env.example .env  # fill in OPENROUTER_API_KEY
```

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

The legacy Qdrant path (`scripts/embed_and_store.py`) still backs the current app until Phase 3 switches it to S3 Vectors.

## Running the app

```bash
# Option 1: Local dev
docker compose up -d qdrant
uv run uvicorn app.main:app --port 8080
API_URL=http://127.0.0.1:8080 uv run streamlit run app/ui.py

# Option 2: Docker (everything)
docker compose up --build
```

**Endpoints:**
- UI: http://localhost:8501
- API: http://localhost:8088 (Docker) or http://localhost:8080 (local)
- API health: `GET /health`
- Search: `POST /search` with `{query, year_from?, year_to?, limit?, mode?}`

## Application structure

```
app/
  config.py        # pydantic-settings, reads .env
  models.py        # Pydantic request/response schemas
  retrieval.py     # Shared retrieval (bge-m3 + Qdrant hybrid search)
  generation.py    # LLM client + prompt template
  main.py          # FastAPI application
  ui.py            # Streamlit frontend
```

## Configuration

All settings via `.env` (see `.env.example`):

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | LLM auth |
| `QDRANT_URL` | Vector DB connection (default: `http://localhost:6333`) |
| `LLM_MODEL` | Model identifier (default: `anthropic/claude-sonnet-4`) |
| `LLM_BASE_URL` | API endpoint — swap OpenRouter/Anthropic/Ollama |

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
