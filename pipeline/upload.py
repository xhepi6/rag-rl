"""Plan, estimate and run S3 Vectors uploads, one issue at a time."""

import hashlib
import json
import os
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from pipeline.costs import Estimate, vector_bytes
from pipeline.embed import embedding_path, is_embedded, load_embeddings
from pipeline.store import issue_path, read_issue
from pipeline.vectors import chunk_metadata, delete_keys, put_vectors


class UploadStopped(Exception):
    """An upload stopped part-way; carries where and why."""

    def __init__(self, issue_date: str, done: int, total: int, cause: BaseException):
        super().__init__(f"{issue_date}: {cause}")
        self.issue_date = issue_date
        self.done = done
        self.total = total
        self.cause = cause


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


def _issue_hash(chunks, model: str) -> str:
    """Identity of what gets uploaded: keys, metadata and model — not raw vector bits.

    Re-embedding can flip low fp16 bits without any real change; hashing the
    vectors would re-upload (and re-pay for) every such issue. Use --force to
    push new vectors for unchanged text.
    """
    h = hashlib.sha256(model.encode("utf-8"))
    for chunk in chunks:
        h.update(chunk["chunk_id"].encode("utf-8"))
        h.update(json.dumps(chunk_metadata(chunk), ensure_ascii=False, sort_keys=True).encode("utf-8"))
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
        digest = _issue_hash(chunks, model)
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


def _write_record(path: Path, keys: list[str], digest: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"keys": keys, "hash": digest}), encoding="utf-8")
    os.replace(tmp, path)


def upload(plans: list[IssuePlan], out_dir: Path, model: str, client, bucket: str, index: str,
           on_result: Callable[[int, int, str, int], None] | None = None,
           workers: int = 1) -> int:
    if workers > 1:
        return _upload_parallel(plans, out_dir, model, client, bucket, index, on_result, workers)
    sent = 0
    for i, plan in enumerate(plans, 1):
        try:
            sent += _upload_issue(plan, out_dir, model, client, bucket, index)
        except BaseException as e:
            raise UploadStopped(plan.issue_date, i - 1, len(plans), e) from e
        if on_result:
            on_result(i, len(plans), plan.issue_date, len(plan.keys))
    return sent


def _upload_parallel(plans, out_dir, model, client, bucket, index, on_result, workers) -> int:
    """Several issues in flight at once to fill the uplink. Each issue keeps its own
    pending/final record, so a stop leaves every issue either done or safely resumable."""
    sent = done = 0
    pending: dict = {}
    queue = list(reversed(plans))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while queue or pending:
                while queue and len(pending) < workers:
                    plan = queue.pop()
                    pending[pool.submit(_upload_issue, plan, out_dir, model, client,
                                        bucket, index)] = plan
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    plan = pending.pop(future)
                    try:
                        sent += future.result()
                    except BaseException as e:
                        queue.clear()
                        wait(pending)  # let in-flight issues finish their records
                        raise UploadStopped(plan.issue_date, done, len(plans), e) from e
                    done += 1
                    if on_result:
                        on_result(done, len(plans), plan.issue_date, len(plan.keys))
        except KeyboardInterrupt as e:
            queue.clear()
            wait(pending)
            first = next(iter(pending.values()), plans[min(done, len(plans) - 1)])
            raise UploadStopped(first.issue_date, done, len(plans), e) from e
    return sent


def _upload_issue(plan: IssuePlan, out_dir: Path, model: str, client, bucket: str, index: str) -> int:
    chunks, vectors = _load(out_dir, model, plan.issue_date)
    rec_path = record_path(out_dir, bucket, index, plan.issue_date)
    previous = _read_record(rec_path)
    previous_keys = set(previous["keys"]) if previous else set()
    # Pending record first: if this upload dies part-way, the next run still
    # knows every key that may exist in the index and can delete the stale ones.
    _write_record(rec_path, sorted(previous_keys | set(plan.keys)), None)
    stale = sorted(previous_keys - set(plan.keys))
    items = [(c["chunk_id"], vectors[j].tolist(), chunk_metadata(c))
             for j, c in enumerate(chunks)]
    put_vectors(client, bucket, index, items)
    if stale:
        delete_keys(client, bucket, index, stale)
    _write_record(rec_path, plan.keys, plan.hash)
    return len(items)
