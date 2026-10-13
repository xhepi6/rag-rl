# Phase 3 — Lean hosted app on operavps

**Goal:** the chat works online at a subdomain, served from the existing VPS, reading the S3 Vectors sample index. No model in RAM.

## Scope

- **Server dependencies:** remove `torch`, `FlagEmbedding`, `pymupdf` from the server image. Split dependencies: `pipeline` (local) vs `server` groups.
- **Query embedding:** OpenRouter `bge-m3` call in `app/retrieval.py`.
- **Retrieval backend:** S3 Vectors `QueryVectors` with year filter; optional FTS5 keyword search; merge with RRF.
- **Config:** single `Settings` source of truth (#34): index name, region, model names, limits.
- **Fixes:** #33 (health check without collection, embed docs), request validation (`limit` bounds, `year_from ≤ year_to`).
- **Security:** no public ports except via Caddy; rate limit on `/search`; AWS credentials for the server limited to `s3vectors:QueryVectors`/`GetVectors` on the one index (read-only IAM user).
- **Deploy:** add to `caddy-infra` and the operavps compose setup, same pattern as other apps. Check RAM headroom (≈ 0.9 GB free today).

## Out of scope

- Answer quality work (Phase 4), conversation features (Phase 5), new frontend (Phase 6)

## Confirm with the user before

Any change to operavps, Caddy config or DNS.

## Issues touched

#33, #34, #24 (API key optional pattern), #7 (UI score display)

## Status (2026-10-13)

**Built and tested locally:**
- **API** (`app/`):
  - OpenRouter bge-m3 question embedding, S3 Vectors dense search, FTS5 keyword search, RRF fusion and OpenRouter answers;
  - modes `hybrid`, `dense` and `keyword`;
  - validation (422), a per-client rate limit and a global daily cap (429), safe upstream errors (502/503);
  - a `/health` that makes no paid calls.
- **Images:** the API image has no torch. It is 477 MB and idles at **~45 MB RAM**. The UI image is Streamlit only.
- **Deploy kit:** `deploy/` has the operavps compose (with `mem_limit`s), the read-only IAM policy and step-by-step instructions.

**Not yet done:**
- **Needs the owner's approval:**
  - the read-only IAM user;
  - the OpenRouter server key with a credit limit;
  - copying `fts.sqlite` to the VPS;
  - Caddy and DNS for the subdomain.
- **Needs `OPENROUTER_API_KEY`:** the live end-to-end run (OpenRouter embedding against the 1981 index) and `pipeline.cli compat`.

**Expected running cost** at ≤ 60 questions/day (the default cap):
- S3 Vectors queries: < $0.01/month;
- OpenRouter embeddings: ~$0;
- LLM: ~$0.001–0.003 per answer with `gemini-2.5-flash`;
- storage: $0.08/month for 1981.
