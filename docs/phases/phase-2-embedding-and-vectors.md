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
