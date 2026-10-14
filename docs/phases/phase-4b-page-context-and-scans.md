# Phase 4b — Page context and page scans

**Goal:** answers see more than the matched chunk, and readers see the original newspaper page.

## Scope

1. **Page text context (no new storage).** Besides each matched chunk, the LLM gets the surrounding text of the same page, in reading order, from the keyword index already on the server (`docs` table). Capped per page and per question.
2. **Page scans.** Every page is rendered once on the PC (grayscale WebP, zoom 1.5, about 1200×1800 px, ~230 KB) and stored in a private S3 bucket.
   - The UI shows the page of each source through a short-lived presigned URL (no public bucket).
   - The API can send cropped article images (from the chunk's bounding box) to the LLM, so it can read text the OCR layer garbled. Off unless the answer evaluation shows it helps.

## Measured before planning (RV-1981-01-06, page 2)

- Page is 811×1188 pt; the embedded scan is a 1690×2474 JPEG (657 KB).
- Zoom 1.5 grayscale: WebP q50 232 KB, JPEG q60 332 KB. Body text is legible at zoom 1.5.
- Archive: 139,529 pages in ok issues.

## Cost

| Item | Estimate |
|---|---|
| Page context, LLM input | ~5k extra tokens/question ≈ $0.0015 (Gemini 2.5 Flash) |
| Scans, S3 storage | ~32 GB ≈ $0.75/month (confirmed by `pages sample` before upload) |
| Scans, upload | 139,529 PUTs ≈ $0.70 once |
| Scans, page views | ~1.2 MB egress/question ≈ $0.0001 |
| Article crops to LLM (if enabled) | ~3k tokens/question ≈ $0.001 |

## Gates

- Upload of scans and the bucket creation need explicit approval (AWS bill).
- Deploy to operavps needs approval (infra).
- Each feature is kept only if `eval-answers` on the golden set shows it helps.

## Plan

[docs/superpowers/plans/2026-10-14-phase-4b-page-context-and-scans.md](../superpowers/plans/2026-10-14-phase-4b-page-context-and-scans.md)
