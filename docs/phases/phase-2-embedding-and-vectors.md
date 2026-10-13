# Phase 2 — Embedding and S3 Vectors

**Goal:** embed processed chunks with bge-m3 on the local GPU and upload them to Amazon S3 Vectors, starting with a sample index (1–2 years).

## Scope

- **GPU environment:** CUDA build of PyTorch for Windows via a `uv` index scoped to `sys_platform == 'win32'` (PyPI only ships CPU torch for Windows). Verify `torch.cuda.is_available()`.
- **Compatibility gate (do first):** embed ~20 Albanian chunks locally and through OpenRouter's `bge-m3` endpoint; require cosine ≥ 0.99 per pair. If it fails, embed the corpus through OpenRouter too (~$4 for ~1M chunks) so both sides match.
- **Vector bucket + index:** `rilindja-vectors` / `rilindja-bge-m3-v1`, 1024 dims, cosine. Filterable metadata: `year`, `issue_date`, `page`. Non-filterable: `text`, `chunk_id`, `bbox` (40 KB total limit per vector, 2 KB filterable).
- **Uploader:** per issue, batches of ≤ 500 vectors per `PutVectors`, deterministic keys (`chunk_id`), progress file for resume, retry on throttling.
- **Re-runs:** delete an issue's vectors before re-uploading it (keys can change when chunking changes).
- **Keyword index:** build `data/fts.sqlite` (SQLite FTS5 over `text_clean`, with `chunk_id`, `issue_date`, `page`) from the processed files.
- **Local check:** `scripts/search.py` queries S3 Vectors instead of Qdrant.

## Out of scope

- Hosted app changes (Phase 3)
- Full-corpus index (after chunking is settled in Phase 4)

## Cost

PUT $0.20/GB, storage $0.06/GB-month. A 1–2 year sample is well under $1.

## Confirm with the user before

Creating the vector bucket and index in AWS.

## Issues touched

#12 (incremental upload design), #27 (ColBERT stays local-only; noted), #20 (model fixed to bge-m3 for now)

## Results (local, 2026-10-13 — no AWS calls made)

Full Phase 1 extraction: 8,016 PDFs read in 11 min → 7,823 usable issues, 133,180 pages, **6,415,954 chunks**, 1.3 GB. Anomalies: 1987 (177 empty files), 1978 (16 issues without text layer).

| Measure | 1981 | Full corpus (projected from 1981) |
|---|---|---|
| Chunks | 324,752 | 6.42 M |
| GPU embedding (RTX 3060 Ti, fp16, batch 64) | 21.5 min, ~251 chunks/s | ~7 h |
| Embeddings on disk (float16) | 636 MB | ~12.6 GB |
| FTS5 keyword index | 177 MB, 33 s | ~3.5 GB |
| S3 Vectors logical size (dry run) | 1.36 GB | ~27 GB |
| S3 Vectors upload (one-off) | **$0.27** | ~$5.40 |
| S3 Vectors storage | **$0.08/month** | ~$1.60/month |

Quality spot checks:
- FTS: "Podujeva" returns headlines naming Podujeva; "Tito" returns poems/tributes (exact-term matching works, diacritics folded).
- Dense (numpy over 1981 vectors): "demonstratat e studentëve në Prishtinë" → 1981-04-07 p.2 "Pas demonstratës së parë të studentëve në Prishtinë…" (cosine 0.77). English queries partly work cross-lingually.
- Chunks are short fragments (v1 chunking) — confirms Phase 4 block merging is the main quality and cost lever (fewer, longer chunks → smaller index, better context).

Pending (needs user approval / API key): OpenRouter compatibility check, creating the vector bucket/index, the 1981 sample upload, and a live query.
