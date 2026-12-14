import json

import pytest

from pipeline.cli import main
from pipeline.page_upload import record_path
from pipeline.settings import PipelineSettings
from pipeline.store import append_manifest, manifest_path
from tests.conftest import make_pdf, make_zip, two_column_page
from tests.fakes import FakeS3, client_error

BUCKET = "rilindja-pages-test"


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setattr("pipeline.cli.get_settings",
                        lambda: PipelineSettings(_env_file=None, pages_bucket=BUCKET))
    src = tmp_path / "archive"
    src.mkdir()
    make_zip(src / "RV-1981.zip", {
        "RV-19810401.pdf": make_pdf([two_column_page(), two_column_page()]),
        "RV-19810402.pdf": make_pdf([two_column_page()]),
    })
    out = tmp_path / "out"
    for date, pages in (("1981-04-01", 2), ("1981-04-02", 1)):
        append_manifest(manifest_path(out), {"issue_date": date, "status": "ok", "pages": pages})
    return src, out


def _run(args, src, out, client):
    return main(["pages-upload", "--source", str(src), "--out", str(out), "--workers", "1"] + args,
                s3_client_factory=lambda: client)


def test_pages_upload_dry_run_sends_nothing(archive, capsys):
    src, out = archive
    client = FakeS3()
    assert _run([], src, out, client) == 0
    text = capsys.readouterr().out
    assert "3 pages" in text and "DRY RUN" in text
    assert client.calls == []


def test_pages_upload_needs_create_bucket(archive, capsys):
    src, out = archive
    client = FakeS3()
    assert _run(["--yes"], src, out, client) == 1
    assert "--create-bucket" in capsys.readouterr().out
    assert [n for n, _ in client.calls] == ["head_bucket"]


def test_pages_upload_creates_private_bucket_and_resumes(archive, capsys):
    src, out = archive
    client = FakeS3()
    assert _run(["--yes", "--create-bucket"], src, out, client) == 0
    assert all(client.public_access[BUCKET].values())
    keys = sorted(client.buckets[BUCKET])
    assert keys == ["pages/1981/1981-04-01/p001.webp", "pages/1981/1981-04-01/p002.webp",
                    "pages/1981/1981-04-02/p001.webp"]
    assert client.content_types[keys[0]] == "image/webp"
    assert client.metadata[keys[0]] == {"rotation": "0"}  # crops need it for sideways scans
    rec = json.loads(record_path(out, BUCKET, "1981-04-01").read_text(encoding="utf-8"))
    assert rec["pages"] == 2 and rec["zoom"] == 1.5
    capsys.readouterr()
    assert _run(["--yes"], src, out, client) == 0
    assert "Nothing to upload" in capsys.readouterr().out


def test_pages_upload_cost_cap_blocks(archive, capsys):
    src, out = archive
    client = FakeS3()
    assert _run(["--yes", "--create-bucket", "--max-cost-usd", "0"], src, out, client) == 1
    assert "cap" in capsys.readouterr().out
    assert client.calls == []


def test_pages_upload_error_stops_and_resumes(archive, capsys):
    src, out = archive
    client = FakeS3()
    # The bucket exists; calls are head_bucket, two puts for issue 1, then issue 2's put fails.
    client.buckets[BUCKET] = {}
    client.fail_next = [None, None, None, client_error("SlowDown", "PutObject")]
    assert _run(["--yes"], src, out, client) == 1
    text = capsys.readouterr().out
    assert "Stopped at 1981-04-02" in text and "re-run" in text
    assert record_path(out, BUCKET, "1981-04-01").exists()
    assert not record_path(out, BUCKET, "1981-04-02").exists()
    assert _run(["--yes"], src, out, client) == 0
    assert record_path(out, BUCKET, "1981-04-02").exists()


def test_pages_upload_needs_bucket_setting(archive, monkeypatch, capsys):
    src, out = archive
    monkeypatch.setattr("pipeline.cli.get_settings", lambda: PipelineSettings(_env_file=None))
    assert _run([], src, out, FakeS3()) == 2
    assert "PAGES_BUCKET" in capsys.readouterr().out
