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

## Pipeline scripts

| Script | Purpose | Input | Output |
|---|---|---|---|
| `scripts/inspect_pdfs.py` | Inspect PDF quality, DPI, text layers | `data/raw/*.pdf` | `data/inspection-report.json` |
| `scripts/extract_text.py` | Column-aware block extraction | `data/raw/*.pdf` | `data/extracted/*.json` |
| `scripts/postprocess.py` | De-hyphenation, char fixes, Unicode NFC | `data/extracted/*.json` | `data/processed/*.json` |
| `scripts/embed_and_store.py` | Embed with bge-m3, upload to Qdrant | `data/processed/*.json` | Qdrant collection |
| `scripts/search.py` | Hybrid search CLI | Query string | Top-k results |

```bash
# Run the full pipeline
uv run python scripts/inspect_pdfs.py
uv run python scripts/extract_text.py
uv run python scripts/postprocess.py

# Start Qdrant, embed, and search
docker compose up -d qdrant
uv run python scripts/embed_and_store.py
uv run python scripts/search.py "Tito"
uv run python scripts/search.py "Kosovë" --date-from 1980-01-01
```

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
