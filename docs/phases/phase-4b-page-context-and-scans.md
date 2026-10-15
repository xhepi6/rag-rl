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

## Results

Answer evaluation on the 1981 golden set (38 questions, 5 hybrid sources each, Gemini 2.5 Flash), `eval/results/answers-v2-1981.json`:

| Variant | cites correct page | no answer | avg citations |
|---|---|---|---|
| chunks only | 0.97 | 0.00 | 2.0 |
| + page context (3 pages, 6000 chars) | 0.95 | 0.00 | 1.8 |

Decision: page context **off** by default (`PAGE_CONTEXT_PAGES=0`). It did not beat chunks alone; the one difference is a sports question where the answer cited a neighbouring page. The code stays, so it can be turned on with `PAGE_CONTEXT_PAGES=3` if a harder golden set shows a gain.

Article scans (`eval/results/answers-v2-1981-crops.json`; page context off, as shipped, up to 3 crops per question rendered from the USB):

| Variant | cites correct page | no answer | avg citations |
|---|---|---|---|
| chunks only | 0.97 | 0.00 | 2.1 |
| + article crops | 0.95 | 0.00 | 2.1 |

Decision: crops to the LLM **off** (`LLM_IMAGE_CROPS=0`); one question lost its correct citation, none gained. The 1981 text layer is already good enough for these questions. Scans are still uploaded for readers. The run found pages stored sideways (`/Rotate 270`, e.g. 1981-04-24 p9-12): crops now rotate the bbox using the page rotation kept in the S3 object metadata.

Scan sample (`pages-sample`, 2 issues per year, 1,094 pages): 69-314 KB/page; estimate 132,836 pages, 34.9 GB, upload ~$0.66 once, storage ~$0.80/month. 1955 and 1987 pages are legible at zoom 1.5.

Upload (2026-10-14 23:29 to 2026-10-15 12:06, 4 workers, one attempt, no retries): 7,823 issues, 132,836 pages, 37.71 GB in `s3://rilindja-pages-ACCOUNT_ID/pages/` (private, all public access blocked). The sample under-estimated by 8%: storage is ~$0.87/month.

## Deployed

2026-10-15 to operavps with `bash deploy/first-deploy.sh`: query IAM policy now allows `s3:GetObject` on `pages/*`, format 3 keyword index (2.2 GB), `PAGES_BUCKET` in the server `.env`. Live checks: 3 questions answered in 10-11 s, every source with a scan URL; a signed URL returns 200 `image/webp`, the same URL without its signature 403, `X-Amz-Expires=900`; API 150 MiB of its 300 MiB limit; the UI shows the page scan under each source.

## Plan

[docs/superpowers/plans/2026-10-14-phase-4b-page-context-and-scans.md](../superpowers/plans/2026-10-14-phase-4b-page-context-and-scans.md)
