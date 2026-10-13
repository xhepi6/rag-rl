"""Process issue PDFs: one worker per PDF, resumable, manifest per issue."""

import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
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


def process_source(src: PdfSource, out_dir: Path) -> dict:
    """Read, extract, clean and store one issue. Never raises."""
    started = time.perf_counter()
    try:
        data = read_bytes(src)
        result = extract_issue(data, src.issue_date)
        if result.status == "ok":
            for chunk in result.chunks:
                chunk["text_clean"] = clean_text(chunk["text_raw"])
            write_issue(issue_path(out_dir, src.issue_date), result.chunks)
        return _record(
            src, result.status, started,
            pages=result.pages, chars=result.chars, images=result.images,
            chunks=len(result.chunks), error=result.error,
        )
    except Exception as e:
        return _record(src, "error", started, error=f"{type(e).__name__}: {e}")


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
            finish(process_source(src, out_dir))
        return records

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_source, src, out_dir): src for src in todo}
        for future in as_completed(futures):
            src = futures[future]
            try:
                record = future.result()
            except Exception as e:  # worker process died
                record = _record(src, "error", time.perf_counter(), error=f"worker: {e}")
            finish(record)
    return records
