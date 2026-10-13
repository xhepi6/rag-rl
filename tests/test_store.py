import gzip
import json

from pipeline.store import (
    append_manifest, issue_path, manifest_path, read_issue, read_manifest, write_issue,
)


def test_issue_path_layout(tmp_path):
    assert issue_path(tmp_path, "1981-04-01") == tmp_path / "processed" / "1981" / "1981-04-01.json.gz"
    assert manifest_path(tmp_path) == tmp_path / "manifest.jsonl"


def test_roundtrip_keeps_non_latin1_characters(tmp_path):
    # Regression for #32: cp1252 cannot encode Đ, č, ć.
    path = issue_path(tmp_path, "1981-04-01")
    chunks = [{"text_clean": "Đuković, Čačak, Kosovës, çështja"}]
    write_issue(path, chunks)
    assert read_issue(path) == chunks
    raw = gzip.decompress(path.read_bytes())
    assert "Đuković".encode("utf-8") in raw


def test_write_issue_leaves_no_tmp(tmp_path):
    path = issue_path(tmp_path, "1981-04-01")
    write_issue(path, [{"a": 1}])
    assert sorted(p.name for p in path.parent.iterdir()) == ["1981-04-01.json.gz"]


def test_write_issue_survives_lone_surrogate(tmp_path):
    path = issue_path(tmp_path, "1981-04-01")
    write_issue(path, [{"text_raw": "bad \ud800 char"}])
    assert read_issue(path)[0]["text_raw"].startswith("bad ")


def test_manifest_last_record_wins(tmp_path):
    path = manifest_path(tmp_path)
    assert read_manifest(path) == {}
    append_manifest(path, {"issue_date": "1981-04-01", "status": "error"})
    append_manifest(path, {"issue_date": "1981-04-02", "status": "ok"})
    append_manifest(path, {"issue_date": "1981-04-01", "status": "ok", "note": "Đ"})
    manifest = read_manifest(path)
    assert manifest["1981-04-01"] == {"issue_date": "1981-04-01", "status": "ok", "note": "Đ"}
    assert len(manifest) == 2
    assert all(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
