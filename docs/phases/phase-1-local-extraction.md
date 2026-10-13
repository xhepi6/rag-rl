# Phase 1 — Local extraction pipeline

**Goal:** turn the 8,016 PDFs on the USB into clean text chunks on `C:`, without copying or unzipping the PDFs, in a run that is parallel, resumable and reports what it found.

**Implementation plan:** [../superpowers/plans/2026-10-13-phase-1-local-extraction.md](../superpowers/plans/2026-10-13-phase-1-local-extraction.md)

## Scope

- Read PDFs directly from the yearly zips (or from a folder of loose PDFs)
- One pass per PDF: page stats + text-layer check + column-aware block extraction + cleaning
- Same chunking rules as v1 (`MIN_BLOCK_CHARS = 50`, column clustering) — changing them is Phase 4
- Parallel across CPU cores, resumable (skip issues already done), one failure never stops the run
- Output: `data/processed/<year>/<issue_date>.json.gz` (UTF-8) + `data/manifest.jsonl`
- `report` command: per-year counts of ok / empty / no text layer / error, pages, chunks
- Fix #32 (UTF-8) as part of the new I/O
- Tests (pytest) using small PDFs generated in the tests, so no real data is needed

## Out of scope

- Embedding, GPU setup, S3 Vectors (Phase 2)
- Chunk merging, headlines, block types (Phase 4: #5, #8, #13)
- OCR for issues without a text layer (they are recorded, not processed)

## Deliverables

1. `pipeline/` package: `naming`, `sources`, `extract`, `clean`, `store`, `process`, `cli`
2. `uv run python -m pipeline.cli process --source D:/rilindja [--years ...] [--workers N] [--limit N] [--force]`
3. `uv run python -m pipeline.cli report`
4. Old `inspect_pdfs.py`, `extract_text.py`, `postprocess.py` removed; README updated; `embed_and_store.py` reads the new output
5. Trial run on 1981 with timing and chunk counts, and the 1987/1978 anomalies confirmed in the report

## Done when

- `uv run pytest` passes
- The 1981 trial completes and `report` shows its numbers
- Re-running the same command skips everything already done
- Disk used on `C:` by outputs is measured and noted here

## Results

Trial run on 2026-10-13, 14 workers, source on the USB drive (SanDisk USB 3.2, ~150 MB/s).

| Measure | 1981 |
|---|---|
| Issues processed | 330 (ok 330, no_text_layer 0, error 0) |
| Wall-clock time | 33 s for 325 issues (5.1 GB read) — limited by USB read speed, not CPU |
| Chunks | 324,752 total, ~984 per issue |
| Output size | 58 MB for the year (~0.18 MB per issue) |

Projection for all 8,016 issues (scaled from 1981): ~12–15 min to read 106 GB, ~1.4 GB on `C:`, **~7.5M chunks** with v1 chunking (higher than the earlier 6M estimate — block merging in Phase 4 matters for index size and cost).

Anomalies:
- **1987:** 177 of 194 files are empty (`empty_file`). Only 17 real issues (330 pages).
- **1978:** 16 issues (1978-08-03 … late August) have pages but no text layer (`no_text_layer`) — they are scans without OCR. Skipped for now; candidates for OCR later.
- No `error` records in 846 issues.

## Issues touched

#32 (fixed), #6 (partly: local ingest, manifest, filename validation), #15 (the report flags suspicious issues)
