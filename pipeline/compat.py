"""Check that two embedders (local GPU vs OpenRouter) produce the same vectors."""

from pathlib import Path

import numpy as np

from pipeline.embed import Embedder, processed_issue_dates
from pipeline.store import issue_path, read_issue

PASS_THRESHOLD = 0.99


def sample_texts(out_dir: Path, n: int = 20, min_chars: int = 200) -> list[str]:
    texts = []
    for date in processed_issue_dates(out_dir):
        for chunk in read_issue(issue_path(out_dir, date)):
            if len(chunk["text_clean"]) >= min_chars:
                texts.append(chunk["text_clean"])
                break
        if len(texts) == n:
            break
    return texts


def compare(a: Embedder, b: Embedder, texts: list[str]) -> dict:
    va, vb = a.encode(texts), b.encode(texts)
    sims = np.sum(va * vb, axis=1)  # both are L2-normalized
    return {"n": len(texts), "min": float(sims.min()), "mean": float(sims.mean())}
