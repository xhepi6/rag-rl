"""Dense bge-m3 embeddings, computed locally (GPU) or through OpenRouter."""

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from pipeline.store import issue_path, read_issue

DIM = 1024


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class LocalBgeM3:
    """BAAI/bge-m3 dense vectors on the local GPU (CPU fallback)."""

    name = "bge-m3"

    def __init__(self, batch_size: int = 64, max_length: int = 1024):
        import torch
        from FlagEmbedding import BGEM3FlagModel

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        self.max_length = max_length
        self.model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=self.device == "cuda",
                                    devices=self.device)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, DIM), dtype=np.float32)
        out = self.model.encode(
            texts, batch_size=self.batch_size, max_length=self.max_length,
            return_dense=True, return_sparse=False, return_colbert_vecs=False,
        )
        return normalize(out["dense_vecs"])


def embedding_path(out_dir: Path, model: str, issue_date: str) -> Path:
    return out_dir / "embeddings" / model / issue_date[:4] / f"{issue_date}.npy"


def is_embedded(out_dir: Path, model: str, issue_date: str) -> bool:
    path = embedding_path(out_dir, model, issue_date)
    source = issue_path(out_dir, issue_date)
    return path.exists() and path.stat().st_mtime >= source.stat().st_mtime


def load_embeddings(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float32)


def processed_issue_dates(out_dir: Path, years: set[int] | None = None) -> list[str]:
    dates = [p.name.removesuffix(".json.gz")
             for p in (out_dir / "processed").glob("*/*.json.gz")]
    return sorted(d for d in dates if years is None or int(d[:4]) in years)


def _save(path: Path, vectors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, vectors.astype(np.float16))
    os.replace(tmp, path)


def embed_issues(
    issue_dates: list[str],
    out_dir: Path,
    embedder: Embedder,
    force: bool = False,
    on_result: Callable[[int, int, str, int, float], None] | None = None,
) -> int:
    todo = [d for d in issue_dates if force or not is_embedded(out_dir, embedder.name, d)]
    for i, date in enumerate(todo, 1):
        started = time.perf_counter()
        chunks = read_issue(issue_path(out_dir, date))
        if chunks:
            vectors = embedder.encode([c["text_clean"] for c in chunks])
        else:
            vectors = np.zeros((0, DIM), dtype=np.float32)
        _save(embedding_path(out_dir, embedder.name, date), vectors)
        if on_result:
            on_result(i, len(todo), date, len(chunks), round(time.perf_counter() - started, 2))
    return len(todo)
