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

## Results (2026-10-13)

**Retrieval on the 1981 golden set** (38 questions; a hit means the right issue and page; local and free):

| | v1 (blocks) | v2 (articles + headlines) |
|---|---|---|
| Chunks (1981) | 324,752 | 85,172 |
| Avg chars per chunk | 244 | 1,010 |
| Dense hit@1 / hit@5 / MRR | 0.58 / 0.89 / 0.737 | 0.66 / 0.87 / 0.762 |
| Keyword hit@1 / hit@5 / MRR | 0.39 / 0.63 / 0.482 | 0.68 / 0.84 / 0.742 |
| **Hybrid hit@1 / hit@5 / hit@10 / MRR** | 0.63 / 0.89 / 0.95 / 0.735 | **0.76 / 0.89 / 0.97 / 0.820** |

v2 ranks the right page first more often, and each hit gives the LLM 4× more text, with 4× fewer vectors to store.

**Choices measured along the way:**
- **Keyword index:** FTS5 `detail=column` was 8% smaller but made bm25 tie every match (keyword hit@5 0.00). The index keeps `detail=full`.
- **Keyword index size (1981):** the contentless index plus zlib-compressed text is **111 MB**, down from 170 MB (v1), even with all short blocks kept.
- **GPU batch size:** 16 runs at 66 chunks/s, while 64 runs at 31 chunks/s because it overflows the 8 GB GPU.

**Full corpus (v2):**
- **Extraction:** 7,823 issues, 1,813,600 chunks, 776 MB, 19 min.
- **Embedding:** about 8 h on the GPU.
- **Upload estimate**, scaled from the exact 1981 dry run: about **8.9 GB logical, ~$1.80 once, ~$0.53/month**, and about 17 GB sent, roughly 8 h at 5 Mbit/s.
- **Keyword index:** about 2.4 GB on the server.

**Deferred:** reranking (#26/#27) and the LLM comparison. Both will be measured with the same golden set once v2 is live.
