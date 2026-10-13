"""Process issue PDFs: one worker per PDF, resumable, manifest per issue."""

import signal
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from pipeline.clean import clean_text
from pipeline.extract import extract_issue
from pipeline.sources import PdfSource, read_bytes
from pipeline.store import (
    append_manifest, issue_path, manifest_path, read_manifest, write_issue,
)


def _record(src: PdfSource, status: str, started: float, **fields) -> dict:
    return {
        "issue_date": src.issue_date,
        "source": src.label,
        "size_bytes": src.size,
        "status": status,
        "pages": fields.get("pages", 0),
        "chars": fields.get("chars", 0),
        "images": fields.get("images", 0),
        "chunks": fields.get("chunks", 0),
        "error": fields.get("error"),
        "seconds": round(time.perf_counter() - started, 2),
    }


def process_source(src: PdfSource, out_dir: Path, chunking: str = "v1") -> dict:
    """Read, extract, clean and store one issue. Never raises."""
    started = time.perf_counter()
    try:
        data = read_bytes(src)
        result = extract_issue(data, src.issue_date, chunking=chunking)
        if result.status == "ok":
            for chunk in result.chunks:
                if "text_clean" not in chunk:  # v2 chunks arrive cleaned
                    chunk["text_clean"] = clean_text(chunk["text_raw"])
            write_issue(issue_path(out_dir, src.issue_date), result.chunks)
        record = _record(
            src, result.status, started,
            pages=result.pages, chars=result.chars, images=result.images,
            chunks=len(result.chunks), error=result.error,
        )
        if chunking != "v1":
            record["chunking"] = chunking
        return record
    except Exception as e:
        return _record(src, "error", started, error=f"{type(e).__name__}: {e}")


def process_source_v2(src: PdfSource, out_dir: Path) -> dict:
    """Module-level so worker processes can pickle it."""
    return process_source(src, out_dir, chunking="v2")


def is_done(record: dict | None, out_dir: Path) -> bool:
    """Finished issues are skipped on re-run; errors are retried."""
    if record is None or record["status"] == "error":
        return False
    if record["status"] == "ok":
        return issue_path(out_dir, record["issue_date"]).exists()
    return True


def run(
    sources: list[PdfSource],
    out_dir: Path,
    workers: int = 1,
    force: bool = False,
    limit: int | None = None,
    on_result: Callable[[int, int, dict], None] | None = None,
    process: Callable[[PdfSource, Path], dict] = process_source,
) -> list[dict]:
    manifest_file = manifest_path(out_dir)
    manifest = read_manifest(manifest_file)
    todo = [s for s in sources if force or not is_done(manifest.get(s.issue_date), out_dir)]
    if limit is not None:
        todo = todo[:limit]

    records: list[dict] = []

    def finish(record: dict) -> None:
        append_manifest(manifest_file, record)
        records.append(record)
        if on_result:
            on_result(len(records), len(todo), record)

    if workers <= 1:
        for src in todo:
            finish(process(src, out_dir))
        return records

    queue = list(reversed(todo))  # pop() takes the next issue in date order
    while queue:
        suspects = _run_pool(queue, out_dir, workers, process, finish)
        # A worker died: one of the issues in flight killed it. Run each alone
        # so only the real culprit is recorded as an error.
        for src in suspects:
            finish(_run_isolated(src, out_dir, process))
    return records


def _ignore_sigint() -> None:
    # Ctrl+C is handled by the main process, which cancels the pool.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _run_pool(queue, out_dir, workers, process, finish) -> list[PdfSource]:
    """Run issues until the queue is empty or the pool breaks.

    Keeps at most `workers` issues in flight, so a broken pool or Ctrl+C only
    affects those. Returns the in-flight issues if a worker died, else [].
    """
    pool = ProcessPoolExecutor(max_workers=workers, initializer=_ignore_sigint)
    in_flight: dict = {}
    try:
        while queue or in_flight:
            while queue and len(in_flight) < workers:
                try:
                    future = pool.submit(process, queue[-1], out_dir)
                except BrokenProcessPool:
                    if not in_flight:  # an idle worker died; start a fresh pool
                        pool.shutdown(wait=False, cancel_futures=True)
                        return []
                    break  # the failed future is reported by wait()
                in_flight[future] = queue.pop()
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                src = in_flight.pop(future)
                try:
                    record = future.result()
                except BrokenProcessPool:
                    suspects = [src, *in_flight.values()]
                    pool.shutdown(wait=False, cancel_futures=True)
                    return suspects
                finish(record)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    return []


def _run_isolated(src: PdfSource, out_dir: Path, process) -> dict:
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=1, initializer=_ignore_sigint) as pool:
        try:
            return pool.submit(process, src, out_dir).result()
        except BrokenProcessPool:
            return _record(src, "error", started,
                           error="worker crashed (process died while handling this PDF)")
