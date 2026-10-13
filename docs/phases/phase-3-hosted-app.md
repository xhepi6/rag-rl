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
