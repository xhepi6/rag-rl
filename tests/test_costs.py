import json

from pipeline.costs import GB, PUT_PER_GB, STORAGE_PER_GB_MONTH, Estimate, vector_bytes


def test_vector_bytes_counts_vector_key_and_metadata():
    meta = {"year": 1981, "text": "Kosovës"}
    expected = 4 * 1024 + len("k1") + len(json.dumps(meta, ensure_ascii=False).encode("utf-8"))
    assert vector_bytes("k1", meta) == expected


def test_estimate_prices():
    e = Estimate(vectors=1000, bytes=GB)
    assert e.gb == 1.0
    assert e.put_usd == PUT_PER_GB
    assert e.storage_usd_month == STORAGE_PER_GB_MONTH


def test_estimates_add_and_format():
    total = Estimate(1, 100) + Estimate(2, 200)
    assert (total.vectors, total.bytes) == (3, 300)
    text = Estimate(325_000, int(1.4 * GB)).format()
    assert "325,000 vectors" in text
    assert "$0.28" in text


def test_wire_estimate_counts_json_vectors():
    from pipeline.costs import Estimate

    e = Estimate(vectors=1000, bytes=1000 * (4096 + 1500))
    # JSON floats rounded to 5 decimals are ~9 bytes each, plus the metadata
    assert 1000 * 1024 * 8 < e.wire_bytes < 1000 * (1024 * 10 + 2000)
    assert "sent" in e.format()
