import json

import pytest
from botocore.exceptions import ClientError

from pipeline.embed import embed_issues, embedding_path
from pipeline.store import issue_path, write_issue
from pipeline.upload import UploadStopped, plan_upload, record_path, total, upload
from pipeline.vectors import create_index
from tests.fakes import FakeEmbedder, FakeS3Vectors, client_error

BUCKET, INDEX = "rilindja-vectors", "rilindja-bge-m3-v1"


def _issue(out, date, texts):
    write_issue(issue_path(out, date), [
        {"chunk_id": f"{date}-p1-b{i:03d}", "issue_date": date, "page": 1,
         "bbox": [0, 0, 1, 1], "text_clean": t}
        for i, t in enumerate(texts)
    ])
    embed_issues([date], out, FakeEmbedder(), force=True)


def _client():
    c = FakeS3Vectors()
    create_index(c, BUCKET, INDEX)
    return c


def test_plan_counts_and_estimates(tmp_path):
    _issue(tmp_path, "1981-04-01", ["a", "b"])
    _issue(tmp_path, "1981-04-02", ["c"])
    plans, warnings = plan_upload(["1981-04-01", "1981-04-02"], tmp_path, "fake", BUCKET, INDEX)
    assert warnings == []
    assert [p.issue_date for p in plans] == ["1981-04-01", "1981-04-02"]
    assert plans[0].keys == ["1981-04-01-p1-b000", "1981-04-01-p1-b001"]
    est = total(plans)
    assert est.vectors == 3
    assert est.bytes > 3 * 4096


def test_plan_skips_missing_embeddings(tmp_path):
    _issue(tmp_path, "1981-04-01", ["a"])
    write_issue(issue_path(tmp_path, "1981-04-02"), [
        {"chunk_id": "x", "issue_date": "1981-04-02", "page": 1, "bbox": [0, 0, 1, 1], "text_clean": "x"}])
    plans, warnings = plan_upload(["1981-04-01", "1981-04-02"], tmp_path, "fake", BUCKET, INDEX)
    assert [p.issue_date for p in plans] == ["1981-04-01"]
    assert any("1981-04-02" in w for w in warnings)


def test_plan_skips_mismatched_embeddings(tmp_path):
    _issue(tmp_path, "1981-04-01", ["a", "b"])
    # Re-extract with 3 chunks but keep the old 2-row embedding file.
    path = embedding_path(tmp_path, "fake", "1981-04-01")
    old = path.read_bytes()
    write_issue(issue_path(tmp_path, "1981-04-01"), [
        {"chunk_id": f"k{i}", "issue_date": "1981-04-01", "page": 1, "bbox": [0, 0, 1, 1],
         "text_clean": "t"} for i in range(3)])
    path.write_bytes(old)
    plans, warnings = plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, INDEX)
    assert plans == []
    assert any("1981-04-01" in w for w in warnings)


def test_upload_writes_vectors_and_records(tmp_path):
    _issue(tmp_path, "1981-04-01", ["a", "b"])
    c = _client()
    plans, _ = plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, INDEX)
    assert upload(plans, tmp_path, "fake", c, BUCKET, INDEX) == 2
    stored = c.vectors[(BUCKET, INDEX)]
    assert set(stored) == {"1981-04-01-p1-b000", "1981-04-01-p1-b001"}
    assert stored["1981-04-01-p1-b000"]["metadata"]["text"] == "a"
    record = json.loads(record_path(tmp_path, BUCKET, INDEX, "1981-04-01").read_text(encoding="utf-8"))
    assert record["keys"] == ["1981-04-01-p1-b000", "1981-04-01-p1-b001"]

    again, _ = plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, INDEX)
    assert again == []


def test_reupload_deletes_stale_keys(tmp_path):
    _issue(tmp_path, "1981-04-01", ["a", "b", "c"])
    c = _client()
    upload(plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, INDEX)[0], tmp_path, "fake", c, BUCKET, INDEX)

    _issue(tmp_path, "1981-04-01", ["a2"])  # re-extracted: now one chunk
    plans, _ = plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, INDEX)
    upload(plans, tmp_path, "fake", c, BUCKET, INDEX)
    assert set(c.vectors[(BUCKET, INDEX)]) == {"1981-04-01-p1-b000"}
    assert c.vectors[(BUCKET, INDEX)]["1981-04-01-p1-b000"]["metadata"]["text"] == "a2"


def test_failed_put_leaves_only_a_pending_record(tmp_path):
    _issue(tmp_path, "1981-04-01", ["a"])
    c = _client()
    c.fail_next = [client_error("AccessDeniedException")]
    plans, _ = plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, INDEX)
    with pytest.raises(UploadStopped) as stopped:
        upload(plans, tmp_path, "fake", c, BUCKET, INDEX)
    assert isinstance(stopped.value.cause, ClientError)
    assert (stopped.value.issue_date, stopped.value.done, stopped.value.total) == ("1981-04-01", 0, 1)
    record = json.loads(record_path(tmp_path, BUCKET, INDEX, "1981-04-01").read_text(encoding="utf-8"))
    assert record["hash"] is None  # pending: never matches, so the next run re-uploads
    assert len(plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, INDEX)[0]) == 1


def test_records_are_per_index(tmp_path):
    _issue(tmp_path, "1981-04-01", ["a"])
    c = _client()
    upload(plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, INDEX)[0], tmp_path, "fake", c, BUCKET, INDEX)
    other, _ = plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, "rilindja-bge-m3-v2")
    assert len(other) == 1


def test_interrupted_first_upload_then_shrink_leaves_no_orphans(tmp_path):
    _issue(tmp_path, "1981-04-01", [f"t{i}" for i in range(600)])
    c = _client()
    c.fail_next = [None, client_error("AccessDeniedException")]  # batch 1 lands, batch 2 fails
    with pytest.raises(Exception):
        upload(plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, INDEX)[0], tmp_path, "fake", c, BUCKET, INDEX)
    assert len(c.vectors[(BUCKET, INDEX)]) == 500

    _issue(tmp_path, "1981-04-01", ["only"])  # re-extracted: one chunk
    upload(plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, INDEX)[0], tmp_path, "fake", c, BUCKET, INDEX)
    assert set(c.vectors[(BUCKET, INDEX)]) == {"1981-04-01-p1-b000"}


def test_reembed_without_text_change_does_not_reupload(tmp_path):
    import numpy as np

    _issue(tmp_path, "1981-04-01", ["a", "b"])
    c = _client()
    upload(plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, INDEX)[0], tmp_path, "fake", c, BUCKET, INDEX)

    # Re-embedding can flip low fp16 bits without any real change.
    path = embedding_path(tmp_path, "fake", "1981-04-01")
    vectors = np.load(path).astype(np.float32)
    vectors[:, 0] += 1e-3
    np.save(path, vectors.astype(np.float16))

    assert plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, INDEX)[0] == []
    assert len(plan_upload(["1981-04-01"], tmp_path, "fake", BUCKET, INDEX, force=True)[0]) == 1


def test_parallel_issues_upload_everything(tmp_path):
    dates = [f"1981-04-0{d}" for d in range(1, 6)]
    for d in dates:
        _issue(tmp_path, d, [f"{d}-a", f"{d}-b"])
    c = _client()
    plans, _ = plan_upload(dates, tmp_path, "fake", BUCKET, INDEX)
    seen = []
    assert upload(plans, tmp_path, "fake", c, BUCKET, INDEX, workers=3,
                  on_result=lambda i, n, d, k: seen.append(d)) == 10
    assert sorted(seen) == dates
    assert len(c.vectors[(BUCKET, INDEX)]) == 10
    assert plan_upload(dates, tmp_path, "fake", BUCKET, INDEX)[0] == []


def test_parallel_failure_stops_and_leaves_pending_record(tmp_path):
    dates = [f"1981-04-0{d}" for d in range(1, 5)]
    for d in dates:
        _issue(tmp_path, d, [f"{d}-a"])
    c = _client()
    c.fail_next = [None, client_error("AccessDeniedException")]
    plans, _ = plan_upload(dates, tmp_path, "fake", BUCKET, INDEX)
    with pytest.raises(UploadStopped) as stopped:
        upload(plans, tmp_path, "fake", c, BUCKET, INDEX, workers=2)
    assert isinstance(stopped.value.cause, ClientError)
    remaining, _ = plan_upload(dates, tmp_path, "fake", BUCKET, INDEX)
    assert stopped.value.issue_date in [p.issue_date for p in remaining]
    assert 1 <= len(remaining) <= 3
