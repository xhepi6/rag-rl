# Rilindja RAG — Phases

Roadmap from the v1 proof of concept (9 issues, local Qdrant) to the full archive served cheaply online.

## Architecture

Heavy work runs on the local PC. The hosted side only reads what the PC produced.

```
LOCAL PC (RTX 3060 Ti, 32 GB RAM)                      HOSTED (operavps + AWS + OpenRouter)
─────────────────────────────────                      ────────────────────────────────────
USB zips (8,016 PDFs, 106 GB, never copied)            operavps: Caddy → FastAPI (no torch) + frontend
  → extract + clean (parallel, CPU)                        question → OpenRouter bge-m3 (query embedding)
  → chunk                                                  → S3 Vectors (dense) + SQLite FTS5 (keywords)
  → bge-m3 embed (GPU)            ── upload ──▶            → rerank / rewrite → OpenRouter LLM → answer
  → S3 Vectors index + FTS5 file                       AWS us-east-1: S3 Vectors bucket `rilindja-vectors`
```

Key decisions:

- **PDFs stay on the USB.** The zips are uncompressed (`store`), so PDFs are read straight out of them. Only compressed text (`.json.gz`) lands on `C:`.
- **No vector database to run.** Vectors and chunk text live in Amazon S3 Vectors (pay per GB and per query).
- **Same embedding model on both sides.** The corpus is embedded locally with bge-m3; questions are embedded with bge-m3 through OpenRouter. Compatibility is verified in Phase 2 before anything depends on it.
- **The server stays tiny.** No model in RAM, so it fits on the existing 2 GB VPS.
- **Indexes are versioned** (`rilindja-bge-m3-v1`, `-v2`, …). Rebuild next to the old one, switch, delete the old one.

## Budget

Under ~500 questions/month: **≈ $2–5/month** (S3 Vectors storage ~$0.50–1.60, LLM ~$0.25–1.50, hosting $0 on operavps). One-off upload to S3 Vectors ≈ $1–5 per full index build.

## Corpus facts (USB `D:\rilindja\`)

- 34 yearly zips, 8,016 PDFs, `RV-YYYYMMDD.pdf`, no duplicates, no stray files
- Missing years: 1945–47, 1949–54, 1972, 1989, 1990. 1948 has 1 issue, 1966 has 10.
- **1987: 177 of 194 PDFs are empty (0 bytes).** 1978: 16 files under 100 KB (possibly broken).

## Phases

| Phase | Goal | Runs on | Doc |
|---|---|---|---|
| 1 | USB zips → clean text chunks on disk, with a per-issue manifest | PC (CPU) | [phase-1-local-extraction.md](phase-1-local-extraction.md) |
| 2 | Embed on GPU, upload to S3 Vectors (sample index) | PC (GPU) + AWS | [phase-2-embedding-and-vectors.md](phase-2-embedding-and-vectors.md) |
| 3 | Lean hosted app on operavps reading S3 Vectors | operavps | [phase-3-hosted-app.md](phase-3-hosted-app.md) |
| 4 | Measure and improve answer quality, then embed the full corpus | PC + hosted | [phase-4-quality.md](phase-4-quality.md) |
| 4b | Page text context for the LLM, page scans in S3 shown with each source | PC + AWS + hosted | [phase-4b-page-context-and-scans.md](phase-4b-page-context-and-scans.md) |
| 5 | Conversation: multi-turn, query rewriting, agentic search | hosted | [phase-5-conversation.md](phase-5-conversation.md) |
| 6 | Public frontend | static hosting | [phase-6-frontend.md](phase-6-frontend.md) |

Each phase ends with something that runs. Phases 1–3 deliberately keep v1 chunking so the end-to-end path works early; Phase 4 changes chunking once there's a way to measure the effect.
