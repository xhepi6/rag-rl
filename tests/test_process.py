from pathlib import Path

from pipeline.process import is_done, process_source, run
from pipeline.sources import PdfSource, find_sources
from pipeline.store import issue_path, manifest_path, read_issue, read_manifest
from tests.conftest import make_pdf, make_zip, two_column_page


def _corpus(tmp_path: Path) -> Path:
    src = tmp_path / "archive"
    src.mkdir()
    make_zip(src / "RV-1981.zip", {
        "RV-19810401.pdf": make_pdf([two_column_page()]),
        "RV-19810402.pdf": b"",
        "RV-19810403.pdf": b"garbage",
    })
    return src


def test_process_source_writes_cleaned_chunks(tmp_path):
    sources, _ = find_sources(_corpus(tmp_path))
    out = tmp_path / "data"
    record = process_source(sources[0], out)

    assert record["status"] == "ok"
    assert record["issue_date"] == "1981-04-01"
    assert record["source"] == "RV-1981.zip:RV-19810401.pdf"
    assert record["chunks"] == 4
    assert record["pages"] == 1
    assert record["seconds"] >= 0
    chunks = read_issue(issue_path(out, "1981-04-01"))
    assert len(chunks) == 4
    assert all(c["text_clean"] for c in chunks)


def test_missing_container_records_error(tmp_path):
    gone = PdfSource("1981-04-01", "RV-19810401.pdf", tmp_path / "RV-1981.zip", "RV-19810401.pdf", 10)
    record = process_source(gone, tmp_path / "data")
    assert record["status"] == "error"
    assert record["error"]


def test_run_records_every_status(tmp_path):
    sources, _ = find_sources(_corpus(tmp_path))
    out = tmp_path / "data"
    records = run(sources, out, workers=1)

    statuses = {r["issue_date"]: r["status"] for r in records}
    assert statuses == {"1981-04-01": "ok", "1981-04-02": "empty_file", "1981-04-03": "error"}
    assert read_manifest(manifest_path(out)).keys() == statuses.keys()
    assert issue_path(out, "1981-04-01").exists()
    assert not issue_path(out, "1981-04-02").exists()


def test_rerun_skips_done_and_retries_errors(tmp_path):
    sources, _ = find_sources(_corpus(tmp_path))
    out = tmp_path / "data"
    run(sources, out, workers=1)

    second = run(sources, out, workers=1)
    assert [r["issue_date"] for r in second] == ["1981-04-03"]

    forced = run(sources, out, workers=1, force=True)
    assert len(forced) == 3


def test_leftover_tmp_is_not_done(tmp_path):
    out = tmp_path / "data"
    path = issue_path(out, "1981-04-01")
    path.parent.mkdir(parents=True)
    path.with_name(path.name + ".tmp").write_bytes(b"partial")
    record = {"issue_date": "1981-04-01", "status": "ok"}
    assert not is_done(record, out)
    assert not is_done(None, out)
    assert is_done({"issue_date": "1981-04-02", "status": "empty_file"}, out)


def test_limit_and_progress_callback(tmp_path):
    sources, _ = find_sources(_corpus(tmp_path))
    seen = []
    records = run(sources, tmp_path / "data", workers=1, limit=2,
                  on_result=lambda i, total, r: seen.append((i, total, r["issue_date"])))
    assert len(records) == 2
    assert [(i, total) for i, total, _ in seen] == [(1, 2), (2, 2)]


def test_process_pool(tmp_path):
    # Exercises spawn-based workers on Windows: functions must be importable.
    sources, _ = find_sources(_corpus(tmp_path))
    records = run(sources, tmp_path / "data", workers=2)
    assert sorted(r["status"] for r in records) == ["empty_file", "error", "ok"]


def crash_on_second_issue(src, out_dir):
    """Worker stand-in that kills its process on one issue, like a MuPDF segfault."""
    import os
    if src.issue_date == "1981-04-02":
        os._exit(1)
    return process_source(src, out_dir)


def slow_process(src, out_dir):
    import time
    time.sleep(1.0)
    return process_source(src, out_dir)


def _valid_corpus(tmp_path: Path, n: int) -> Path:
    src = tmp_path / "archive"
    src.mkdir()
    pdf = make_pdf([two_column_page()])
    make_zip(src / "RV-1981.zip", {f"RV-198104{d:02d}.pdf": pdf for d in range(1, n + 1)})
    return src


def test_worker_crash_only_fails_the_culprit(tmp_path):
    sources, _ = find_sources(_valid_corpus(tmp_path, 6))
    records = run(sources, tmp_path / "data", workers=2, process=crash_on_second_issue)

    statuses = {r["issue_date"]: r["status"] for r in records}
    assert len(statuses) == 6
    assert statuses.pop("1981-04-02") == "error"
    assert set(statuses.values()) == {"ok"}
    crashed = next(r for r in records if r["issue_date"] == "1981-04-02")
    assert "crashed" in crashed["error"]


def test_interrupt_stops_without_draining_queue(tmp_path):
    import time
    import pytest

    sources, _ = find_sources(_valid_corpus(tmp_path, 16))

    def interrupt(i, total, r):
        raise KeyboardInterrupt

    started = time.perf_counter()
    with pytest.raises(KeyboardInterrupt):
        run(sources, tmp_path / "data", workers=2, process=slow_process, on_result=interrupt)
    # Draining 16 one-second tasks on 2 workers would take ~8 s.
    assert time.perf_counter() - started < 5
    assert len(read_manifest(manifest_path(tmp_path / "data"))) == 1


def test_process_source_v2_writes_article_chunks(tmp_path):
    from pipeline.process import process_source_v2

    sources, _ = find_sources(_corpus(tmp_path))
    out = tmp_path / "data"
    record = process_source_v2(sources[0], out)
    assert record["status"] == "ok" and record["chunking"] == "v2"
    chunks = read_issue(issue_path(out, "1981-04-01"))
    assert chunks and all(c["chunk_id"].startswith("1981-04-01-p1-c") for c in chunks)
    assert all(c["text_clean"] and "\n" not in c["text_clean"] for c in chunks)
