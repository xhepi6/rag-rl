import os
import time

import numpy as np

from pipeline.embed import (
    embed_issues, embedding_path, is_embedded, load_embeddings, processed_issue_dates,
)
from pipeline.store import issue_path, write_issue
from tests.fakes import FakeEmbedder, is_unit


def _issue(out, date, texts):
    write_issue(issue_path(out, date), [
        {"chunk_id": f"{date}-p1-b{i:03d}", "issue_date": date, "page": 1,
         "bbox": [0, 0, 1, 1], "text_clean": t}
        for i, t in enumerate(texts)
    ])


def test_processed_issue_dates(tmp_path):
    _issue(tmp_path, "1981-04-02", ["a"])
    _issue(tmp_path, "1981-04-01", ["b"])
    _issue(tmp_path, "1982-01-05", ["c"])
    assert processed_issue_dates(tmp_path) == ["1981-04-01", "1981-04-02", "1982-01-05"]
    assert processed_issue_dates(tmp_path, {1982}) == ["1982-01-05"]


def test_embeds_issue_to_float16_file(tmp_path):
    _issue(tmp_path, "1981-04-01", ["Kosova", "Prishtina", "Tito"])
    emb = FakeEmbedder()
    assert embed_issues(["1981-04-01"], tmp_path, emb) == 1

    path = embedding_path(tmp_path, "fake", "1981-04-01")
    assert path == tmp_path / "embeddings" / "fake" / "1981" / "1981-04-01.npy"
    assert np.load(path).dtype == np.float16
    vectors = load_embeddings(path)
    assert vectors.shape == (3, 1024)
    assert vectors.dtype == np.float32
    assert all(is_unit(v) for v in vectors)
    assert np.allclose(vectors[0], FakeEmbedder().encode(["Kosova"])[0], atol=1e-3)


def test_skips_done_and_force_redoes(tmp_path):
    _issue(tmp_path, "1981-04-01", ["a"])
    emb = FakeEmbedder()
    embed_issues(["1981-04-01"], tmp_path, emb)
    assert embed_issues(["1981-04-01"], tmp_path, emb) == 0
    assert embed_issues(["1981-04-01"], tmp_path, emb, force=True) == 1
    assert len(emb.calls) == 2


def test_stale_embeddings_are_redone(tmp_path):
    _issue(tmp_path, "1981-04-01", ["a"])
    emb = FakeEmbedder()
    embed_issues(["1981-04-01"], tmp_path, emb)
    path = embedding_path(tmp_path, "fake", "1981-04-01")
    old = time.time() - 100
    os.utime(path, (old, old))  # processed file is now newer than the vectors
    assert not is_embedded(tmp_path, "fake", "1981-04-01")
    assert embed_issues(["1981-04-01"], tmp_path, emb) == 1


def test_empty_issue_writes_empty_matrix(tmp_path):
    write_issue(issue_path(tmp_path, "1981-04-01"), [])
    embed_issues(["1981-04-01"], tmp_path, FakeEmbedder())
    assert load_embeddings(embedding_path(tmp_path, "fake", "1981-04-01")).shape == (0, 1024)


def test_progress_callback(tmp_path):
    _issue(tmp_path, "1981-04-01", ["a", "b"])
    seen = []
    embed_issues(["1981-04-01"], tmp_path, FakeEmbedder(),
                 on_result=lambda i, total, date, n, secs: seen.append((i, total, date, n)))
    assert seen == [(1, 1, "1981-04-01", 2)]
