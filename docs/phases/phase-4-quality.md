# Phase 4 — Answer quality, then the full corpus

**Goal:** measure answer quality, improve chunking and ranking against that measurement, then build the full-corpus index once.

## Scope

1. **Golden set** (#2): hand-made questions with known answers across eras and query types, in `eval/golden-set.json`.
2. **Evaluation script** (#3): Hit@k / MRR per era, per query type, per retrieval mode; results committed under `eval/results/`.
3. **Text quality** (#22): CER per era, to separate extraction errors from old spelling.
4. **Chunking** (#5): merge adjacent blocks; fix filter-before-merge; keep source bboxes.
5. **Headlines** (#8, #4, #13): keep and classify short blocks, attach headlines to body chunks.
6. **Ranking** (#26, #27, #7): rerank candidates. Options that fit a CPU-light server: a reranker API, or the LLM as reranker. Measure before adopting.
7. **Old spelling** (#18): only if per-era retrieval shows the gap.
8. **Model choice:** run the golden set through 2–3 OpenRouter LLMs; pick the cheapest that passes.
9. **Full corpus:** re-chunk from the saved `.json.gz` (no PDF re-read), embed everything, upload as `rilindja-bge-m3-v2`, switch the app, delete v1.

## Issues touched

#2, #3, #4, #5, #7, #8, #9, #13, #14, #18, #22, #26, #27, #6 (full ingest)
