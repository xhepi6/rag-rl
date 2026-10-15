import pytest
from botocore.exceptions import ClientError

from pipeline.vectors import (
    MAX_TEXT_BYTES, NON_FILTERABLE, chunk_metadata, create_index, delete_keys,
    index_exists, put_vectors, query, year_filter,
)
from tests.fakes import FakeEmbedder, FakeS3Vectors, client_error

BUCKET, INDEX = "rilindja-vectors", "rilindja-bge-m3-v1"


def _items(n, prefix="1981-04-01"):
    vecs = FakeEmbedder().encode([f"t{i}" for i in range(n)])
    return [(f"{prefix}-p1-b{i:03d}", vecs[i].tolist(),
             {"year": int(prefix[:4]), "issue_date": prefix, "page": 1, "text": f"t{i}"})
            for i in range(n)]


def _ready():
    c = FakeS3Vectors()
    create_index(c, BUCKET, INDEX)
    return c


def test_create_index_config():
    c = FakeS3Vectors()
    assert not index_exists(c, BUCKET, INDEX)
    create_index(c, BUCKET, INDEX)
    assert index_exists(c, BUCKET, INDEX)
    call = next(kw for name, kw in c.calls if name == "create_index")
    assert call["dimension"] == 1024
    assert call["distanceMetric"] == "cosine"
    assert call["dataType"] == "float32"
    assert call["metadataConfiguration"] == {"nonFilterableMetadataKeys": NON_FILTERABLE}


def test_create_index_reuses_existing_bucket():
    c = FakeS3Vectors()
    c.create_vector_bucket(vectorBucketName=BUCKET)
    create_index(c, BUCKET, INDEX)
    assert index_exists(c, BUCKET, INDEX)


def test_chunk_metadata_shape_and_truncation():
    chunk = {"chunk_id": "1981-04-01-p3-b002", "issue_date": "1981-04-01", "page": 3,
             "bbox": [1, 2, 3, 4], "text_clean": "ë" * 40_000}
    meta = chunk_metadata(chunk)
    assert set(meta) == {"year", "issue_date", "page", "text", "bbox"}
    assert meta["year"] == 1981 and meta["page"] == 3
    assert len(meta["text"].encode("utf-8")) <= MAX_TEXT_BYTES
    assert meta["text"] == "ë" * (MAX_TEXT_BYTES // 2)


def test_put_batches_of_500():
    c = _ready()
    put_vectors(c, BUCKET, INDEX, _items(1201))
    counts = [kw["count"] for name, kw in c.calls if name == "put_vectors"]
    assert counts == [500, 500, 201]
    assert len(c.vectors[(BUCKET, INDEX)]) == 1201


def test_put_skips_zero_vectors():
    c = _ready()
    items = _items(2)
    items.append(("zero", [0.0] * 1024, {}))
    put_vectors(c, BUCKET, INDEX, items)
    assert "zero" not in c.vectors[(BUCKET, INDEX)]
    assert len(c.vectors[(BUCKET, INDEX)]) == 2


def test_put_retries_throttling():
    c = _ready()
    c.fail_next = [client_error("TooManyRequestsException"), client_error("ServiceUnavailableException")]
    slept = []
    put_vectors(c, BUCKET, INDEX, _items(3), sleep=slept.append)
    assert len(c.vectors[(BUCKET, INDEX)]) == 3
    assert slept == [1, 2]


def test_put_gives_up():
    c = _ready()
    c.fail_next = [client_error("TooManyRequestsException")] * 10
    with pytest.raises(ClientError):
        put_vectors(c, BUCKET, INDEX, _items(1), sleep=lambda s: None)


def test_put_does_not_retry_validation_errors():
    c = _ready()
    c.fail_next = [client_error("ValidationException")]
    with pytest.raises(ClientError):
        put_vectors(c, BUCKET, INDEX, _items(1), sleep=lambda s: pytest.fail("must not retry"))


def test_delete_in_batches():
    c = _ready()
    items = _items(700)
    put_vectors(c, BUCKET, INDEX, items)
    delete_keys(c, BUCKET, INDEX, [k for k, _, _ in items])
    sizes = [len(kw["keys"]) for name, kw in c.calls if name == "delete_vectors"]
    assert sizes == [500, 200]
    assert c.vectors[(BUCKET, INDEX)] == {}


def test_year_filter():
    assert year_filter(None, None) is None
    assert year_filter(1980, None) == {"year": {"$gte": 1980}}
    assert year_filter(None, 1985) == {"year": {"$lte": 1985}}
    assert year_filter(1980, 1985) == {"year": {"$gte": 1980, "$lte": 1985}}


def test_query_returns_nearest_with_metadata():
    c = _ready()
    items = _items(5) + _items(5, prefix="1987-01-03")
    put_vectors(c, BUCKET, INDEX, items)
    target = items[7]
    hits = query(c, BUCKET, INDEX, target[1], top_k=3, flt=year_filter(1987, None))
    assert hits[0]["key"] == target[0]
    assert hits[0]["metadata"]["issue_date"] == "1987-01-03"
    assert all(h["metadata"]["year"] == 1987 for h in hits)
    assert hits[0]["distance"] == pytest.approx(0.0, abs=1e-5)


def test_put_rounds_values_to_shrink_the_request():
    import numpy as np

    c = _ready()
    items = _items(2)
    put_vectors(c, BUCKET, INDEX, items)
    stored = c.vectors[(BUCKET, INDEX)][items[0][0]]["data"]
    assert all(round(x, 5) == x for x in stored)
    v = np.array(stored)
    assert abs(np.linalg.norm(v) - 1) < 1e-3
    assert float(v @ np.array(items[0][1])) > 0.9999


def test_put_drops_vectors_that_round_to_zero():
    c = _ready()
    put_vectors(c, BUCKET, INDEX, [("tiny", [1e-7] * 1024, {})] + _items(1))
    assert "tiny" not in c.vectors[(BUCKET, INDEX)]


def test_put_parallel_batches_store_everything():
    c = _ready()
    put_vectors(c, BUCKET, INDEX, _items(1700), workers=4)
    counts = sorted(kw["count"] for name, kw in c.calls if name == "put_vectors")
    assert counts == [200, 500, 500, 500]
    assert len(c.vectors[(BUCKET, INDEX)]) == 1700


def test_put_parallel_failure_raises():
    c = _ready()
    c.fail_next = [None, client_error("AccessDeniedException")]
    with pytest.raises(ClientError):
        put_vectors(c, BUCKET, INDEX, _items(1700), workers=2)


def test_bulk_client_config_is_patient_enough_for_uploads():
    from pipeline.vectors import client_config

    query_cfg, bulk = client_config(), client_config(bulk=True)
    # A 500-vector batch is ~2.5 MB of JSON: on a home uplink with parallel workers one
    # request can take far longer than the 10 s that suits app queries.
    assert bulk.read_timeout >= 120
    assert bulk.retries["max_attempts"] >= 8
    assert query_cfg.read_timeout == 10 and query_cfg.retries["max_attempts"] == 3
