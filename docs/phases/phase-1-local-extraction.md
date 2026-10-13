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

_Filled in after the trial run: time per issue, chunks per issue, output size per year, projected full-run time and size._

## Issues touched

#32 (fixed), #6 (partly: local ingest, manifest, filename validation), #15 (the report flags suspicious issues)
