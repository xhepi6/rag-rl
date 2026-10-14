"""Retrieval evaluation against a golden set, fully local: GPU query embeddings, numpy dense
search, local FTS5. Costs nothing. A hit is a result on the right (issue_date, page), so the
score does not depend on how the text was chunked."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from app.retrieval import CANDIDATES_PER_RESULT, Hit, rrf
from pipeline import fts
from pipeline.embed import embedding_path, load_embeddings
from pipeline.store import issue_path, read_issue

TYPES = {"entity", "event", "paraphrase"}


def load_golden(path: Path) -> list[dict]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    seen = set()
    for item in items:
        if item["id"] in seen:
            raise ValueError(f"duplicate id {item['id']}")
        seen.add(item["id"])
        if not item.get("question") or not item.get("answers"):
            raise ValueError(f"{item['id']}: needs a question and at least one answer")
        if item.get("type") not in TYPES:
            raise ValueError(f"{item['id']}: type must be one of {sorted(TYPES)}")
    return items


def _rank(hits: list[Hit], answers: set[tuple[str, int]]) -> int | None:
    for i, h in enumerate(hits, 1):
        if (h.issue_date, h.page) in answers:
            return i
    return None


def _summary(ranks: list[int | None], ks) -> dict:
    n = len(ranks)
    max_k = max(ks)
    out = {"n": n}
    for k in ks:
        out[f"hit@{k}"] = sum(1 for r in ranks if r is not None and r <= k) / n if n else 0.0
    out["mrr"] = sum(1 / r for r in ranks if r is not None and r <= max_k) / n if n else 0.0
    return out


def evaluate(golden: list[dict], search: Callable[[str], list[Hit]], ks=(1, 5, 10)) -> dict:
    ranks: dict[str, int | None] = {}
    for item in golden:
        answers = {(a["issue_date"], int(a["page"])) for a in item["answers"]}
        rank = _rank(search(item["question"])[: max(ks)], answers)
        ranks[item["id"]] = rank
    result = _summary(list(ranks.values()), ks)
    result["per_type"] = {
        t: _summary([ranks[i["id"]] for i in golden if i["type"] == t], ks)
        for t in sorted({i["type"] for i in golden})
    }
    result["misses"] = [i for i, r in ranks.items() if r is None or r > max(ks)]
    result["ranks"] = ranks
    return result


class LocalIndex:
    """Chunks and embeddings for some issues, searched exactly in memory."""

    def __init__(self, out_dir: Path, model: str, issue_dates: list[str]):
        self.out_dir = Path(out_dir)
        self.meta: list[tuple[str, str, int, str, list | None]] = []
        blocks = []
        for date in issue_dates:
            chunks = read_issue(issue_path(self.out_dir, date))
            vectors = load_embeddings(embedding_path(self.out_dir, model, date))
            if len(chunks) != len(vectors):
                raise ValueError(f"{date}: {len(chunks)} chunks but {len(vectors)} vectors")
            self.meta.extend((c["chunk_id"], c["issue_date"], c["page"], c["text_clean"], c.get("bbox"))
                             for c in chunks)
            blocks.append(vectors)
        self.matrix = np.vstack(blocks) if blocks else np.zeros((0, 1024), dtype=np.float32)
        self.avg_chars = (sum(len(m[3]) for m in self.meta) / len(self.meta)) if self.meta else 0.0

    def dense(self, vector, k: int) -> list[Hit]:
        scores = self.matrix @ np.asarray(vector, dtype=np.float32)
        k = min(k, len(scores))
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [Hit(chunk_id=self.meta[i][0], issue_date=self.meta[i][1], page=self.meta[i][2],
                    text=self.meta[i][3], score=float(scores[i]), bbox=self.meta[i][4]) for i in top]

    def keyword(self, query: str, k: int) -> list[Hit]:
        rows = fts.search(fts.fts_path(self.out_dir), query, limit=k)
        return [Hit(chunk_id=r["chunk_id"], issue_date=r["issue_date"], page=r["page"],
                    text=r["text"], score=-r["score"], bbox=r.get("bbox")) for r in rows]


def run_modes(golden: list[dict], index: LocalIndex, embedder, modes, k: int = 10,
              ks=(1, 5, 10)) -> dict:
    vectors: dict[str, np.ndarray] = {}

    def vec(q):
        if q not in vectors:
            vectors[q] = embedder.encode([q])[0]
        return vectors[q]

    searches = {
        "dense": lambda q: index.dense(vec(q), k),
        "keyword": lambda q: index.keyword(q, k),
        "hybrid": lambda q: rrf([index.dense(vec(q), k * CANDIDATES_PER_RESULT),
                                 index.keyword(q, k * CANDIDATES_PER_RESULT)], limit=k),
    }
    return {m: evaluate(golden, searches[m], ks) for m in modes}


def hybrid_search(index: LocalIndex, embedder, k: int) -> Callable[[str], list[Hit]]:
    """The app's hybrid retrieval over a LocalIndex (same RRF, same candidate count)."""
    vectors: dict[str, np.ndarray] = {}

    def search(q: str) -> list[Hit]:
        if q not in vectors:
            vectors[q] = embedder.encode([q])[0]
        return rrf([index.dense(vectors[q], k * CANDIDATES_PER_RESULT),
                    index.keyword(q, k * CANDIDATES_PER_RESULT)], limit=k)

    return search
