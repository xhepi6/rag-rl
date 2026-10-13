# Retrieval evaluation

`golden-1981.json` has 38 questions written by reading randomly sampled 1981 articles. The source is `make_golden.py`, sampled with `random.Random(7)`.
- **Types:** `entity` (names, places, works), `event` (what happened) and `paraphrase` (the question avoids the article's own words).
- **What counts as a hit:** a retrieved chunk from the right **issue and page**. That makes the score independent of chunking, so v1 and v2 compare fairly.

Run it locally. It's free: queries are embedded on the GPU and nothing goes to AWS or OpenRouter.

```
uv run python -m pipeline.cli eval --out data    --golden eval/golden-1981.json --label v1-1981
uv run python -m pipeline.cli eval --out data/v2 --golden eval/golden-1981.json --label v2-1981
```

Results go to `results/<label>.json`.

**Caveat:** the questions were written from the text itself, so the absolute numbers are optimistic. Use them to compare settings, not as a quality claim.
