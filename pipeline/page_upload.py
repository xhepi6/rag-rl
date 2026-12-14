"""Render page scans from the source zips and upload them to a private S3 bucket, one issue at a time.

An issue gets its record only after all its pages are uploaded, so a re-run redoes at most
the issues that were in flight (PUTs overwrite, nothing is duplicated)."""

import json
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from botocore.exceptions import ClientError

from pipeline.pages import CONTENT_TYPE, WEBP_QUALITY, ZOOM, page_key, page_rotations, render_issue
from pipeline.sources import PdfSource, read_bytes
from pipeline.vectors import _code

PUBLIC_ACCESS_BLOCK = {"BlockPublicAcls": True, "IgnorePublicAcls": True,
                       "BlockPublicPolicy": True, "RestrictPublicBuckets": True}


class BucketMissing(Exception):
    pass


class PagesStopped(Exception):
    def __init__(self, issue_date: str, done: int, total: int, cause: BaseException):
        super().__init__(f"{issue_date}: {cause}")
        self.issue_date, self.done, self.total, self.cause = issue_date, done, total, cause


def record_path(out_dir: Path, bucket: str, issue_date: str) -> Path:
    return Path(out_dir) / "page-uploads" / bucket / issue_date[:4] / f"{issue_date}.json"


def is_uploaded(out_dir: Path, bucket: str, issue_date: str) -> bool:
    path = record_path(out_dir, bucket, issue_date)
    if not path.exists():
        return False
    rec = json.loads(path.read_text(encoding="utf-8"))
    return rec.get("zoom") == ZOOM and rec.get("quality") == WEBP_QUALITY


def ensure_bucket(client, bucket: str, region: str, create: bool) -> None:
    try:
        client.head_bucket(Bucket=bucket)
        return
    except ClientError as e:
        if _code(e) not in ("404", "NoSuchBucket", "NotFound"):
            raise
    if not create:
        raise BucketMissing(bucket)
    kwargs = {"Bucket": bucket}
    if region != "us-east-1":
        kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
    client.create_bucket(**kwargs)
    client.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration=PUBLIC_ACCESS_BLOCK)


def _upload_issue(client, bucket: str, out_dir: Path, src: PdfSource, render) -> int:
    data = read_bytes(src)
    pages = render(data)
    rotations = page_rotations(data)
    for i, body in enumerate(pages, 1):
        # The render is upright but chunk bboxes are not: crops need the page's /Rotate.
        client.put_object(Bucket=bucket, Key=page_key(src.issue_date, i), Body=body,
                          ContentType=CONTENT_TYPE, CacheControl="private, max-age=86400",
                          Metadata={"rotation": str(rotations[i - 1])})
    size = sum(len(p) for p in pages)
    path = record_path(out_dir, bucket, src.issue_date)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"pages": len(pages), "bytes": size, "zoom": ZOOM,
                               "quality": WEBP_QUALITY}), encoding="utf-8")
    os.replace(tmp, path)
    return size


def upload_pages(client, bucket: str, out_dir: Path, sources: list[PdfSource], workers: int = 4,
                 max_bytes: int | None = None, on_result=None, render=render_issue) -> tuple[int, int]:
    """Returns (issues, bytes) uploaded. Raises PagesStopped on an error or the size cap."""
    done = sent = 0
    queue = list(reversed(sources))
    pending: dict = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while queue or pending:
                while queue and len(pending) < workers:
                    src = queue.pop()
                    pending[pool.submit(_upload_issue, client, bucket, out_dir, src, render)] = src
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    src = pending.pop(future)
                    try:
                        sent += future.result()
                    except BaseException as e:
                        queue.clear()
                        wait(pending)
                        raise PagesStopped(src.issue_date, done, len(sources), e) from e
                    done += 1
                    if on_result:
                        on_result(done, len(sources), src.issue_date)
                    if max_bytes is not None and sent > max_bytes:
                        queue.clear()
                        wait(pending)
                        raise PagesStopped(src.issue_date, done, len(sources),
                                           RuntimeError(f"size cap reached ({sent / 1e9:.1f} GB)"))
        except KeyboardInterrupt as e:
            queue.clear()
            wait(pending)
            raise PagesStopped("(interrupted)", done, len(sources), e) from e
    return done, sent
