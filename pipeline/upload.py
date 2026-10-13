"""Plan, estimate and run S3 Vectors uploads, one issue at a time."""

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pipeline.costs import Estimate, vector_bytes
from pipeline.embed import embedding_path, is_embedded, load_embeddings
from pipeline.store import issue_path, read_issue
from pipeline.vectors import chunk_metadata, delete_keys, put_vectors


@dataclass
class IssuePlan:
    issue_date: str
    keys: list[str]
    hash: str
    estimate: Estimate


def record_path(out_dir: Path, bucket: str, index: str, issue_date: str) -> Path:
    return out_dir / "uploads" / bucket / index / issue_date[:4] / f"{issue_date}.json"


def _read_record(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load(out_dir: Path, model: str, issue_date: str):
    chunks = read_issue(issue_path(out_dir, issue_date))
    vectors = load_embeddings(embedding_path(out_dir, model, issue_date))
    return chunks, vectors


def _issue_hash(chunks, vectors) -> str:
    h = hashlib.sha256()
    for chunk in chunks:
        h.update(chunk["chunk_id"].encode("utf-8"))
        h.update(json.dumps(chunk_metadata(chunk), ensure_ascii=False, sort_keys=True).encode("utf-8"))
    h.update(vectors.astype("float16").tobytes())
    return h.hexdigest()


def plan_upload(issue_dates, out_dir: Path, model: str, bucket: str, index: str,
                force: bool = False) -> tuple[list[IssuePlan], list[str]]:
    plans: list[IssuePlan] = []
    warnings: list[str] = []
    for date in issue_dates:
        if not is_embedded(out_dir, model, date):
            warnings.append(f"{date}: no up-to-date embeddings (run `embed` first), skipped")
            continue
        chunks, vectors = _load(out_dir, model, date)
        if len(chunks) != len(vectors):
            warnings.append(f"{date}: {len(chunks)} chunks but {len(vectors)} vectors, skipped")
            continue
        digest = _issue_hash(chunks, vectors)
        record = _read_record(record_path(out_dir, bucket, index, date))
        if record and record["hash"] == digest and not force:
            continue
        size = sum(vector_bytes(c["chunk_id"], chunk_metadata(c)) for c in chunks)
        plans.append(IssuePlan(date, [c["chunk_id"] for c in chunks], digest,
                               Estimate(len(chunks), size)))
    return plans, warnings


def total(plans: list[IssuePlan]) -> Estimate:
    result = Estimate(0, 0)
    for plan in plans:
        result = result + plan.estimate
    return result


def _write_record(path: Path, keys: list[str], digest: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"keys": keys, "hash": digest}), encoding="utf-8")
    os.replace(tmp, path)


def upload(plans: list[IssuePlan], out_dir: Path, model: str, client, bucket: str, index: str,
           on_result: Callable[[int, int, str, int], None] | None = None) -> int:
    sent = 0
    for i, plan in enumerate(plans, 1):
        chunks, vectors = _load(out_dir, model, plan.issue_date)
        rec_path = record_path(out_dir, bucket, index, plan.issue_date)
        previous = _read_record(rec_path)
        stale = sorted(set(previous["keys"]) - set(plan.keys)) if previous else []
        items = [(c["chunk_id"], vectors[j].tolist(), chunk_metadata(c))
                 for j, c in enumerate(chunks)]
        put_vectors(client, bucket, index, items)
        if stale:
            delete_keys(client, bucket, index, stale)
        _write_record(rec_path, plan.keys, plan.hash)
        sent += len(items)
        if on_result:
            on_result(i, len(plans), plan.issue_date, len(items))
    return sent
