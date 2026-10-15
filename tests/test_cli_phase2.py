from pipeline.cli import main
from pipeline.embed import embedding_path
from pipeline.fts import fts_path
from pipeline.store import issue_path, write_issue
from pipeline.upload import record_path
from pipeline.vectors import create_index
from tests.fakes import FakeEmbedder, FakeS3Vectors

BUCKET, INDEX = "rilindja-vectors", "rilindja-bge-m3-v1"


def _issue(out, date, texts):
    write_issue(issue_path(out, date), [
        {"chunk_id": f"{date}-p1-b{i:03d}", "issue_date": date, "page": 1,
         "bbox": [0, 0, 1, 1], "text_clean": t}
        for i, t in enumerate(texts)
    ])


def _run(argv, out, client=None, embedder=None):
    return main(argv + ["--out", str(out)],
                client_factory=(lambda: client) if client else None,
                embedder_factory=(lambda kind: embedder) if embedder else None)


def test_embed_command(tmp_path, capsys):
    _issue(tmp_path, "1981-04-01", ["Tito", "Kosova"])
    assert _run(["embed"], tmp_path, embedder=FakeEmbedder()) == 0
    assert embedding_path(tmp_path, "fake", "1981-04-01").exists()
    assert "1981-04-01" in capsys.readouterr().out


def test_upload_dry_run_sends_nothing(tmp_path, capsys):
    _issue(tmp_path, "1981-04-01", ["Tito"])
    _run(["embed"], tmp_path, embedder=FakeEmbedder())
    client = FakeS3Vectors()
    assert _run(["upload", "--model", "fake"], tmp_path, client=client) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "1 vectors" in out
    assert client.calls == []


def test_cost_cap_blocks_upload(tmp_path, capsys):
    _issue(tmp_path, "1981-04-01", ["Tito"])
    _run(["embed"], tmp_path, embedder=FakeEmbedder())
    client = FakeS3Vectors()
    code = _run(["upload", "--model", "fake", "--yes", "--max-cost-usd", "0"], tmp_path, client=client)
    assert code == 1
    assert "cap" in capsys.readouterr().out
    assert client.calls == []


def test_vector_cap_blocks_upload(tmp_path, capsys):
    _issue(tmp_path, "1981-04-01", ["a", "b"])
    _run(["embed"], tmp_path, embedder=FakeEmbedder())
    client = FakeS3Vectors()
    assert _run(["upload", "--model", "fake", "--yes", "--max-vectors", "1"], tmp_path, client=client) == 1
    assert client.calls == []


def test_upload_requires_existing_index_unless_create(tmp_path, capsys):
    _issue(tmp_path, "1981-04-01", ["Tito"])
    _run(["embed"], tmp_path, embedder=FakeEmbedder())
    client = FakeS3Vectors()
    assert _run(["upload", "--model", "fake", "--yes"], tmp_path, client=client) == 1
    assert "--create-index" in capsys.readouterr().out
    assert [name for name, _ in client.calls] == ["get_index"]

    assert _run(["upload", "--model", "fake", "--yes", "--create-index"], tmp_path, client=client) == 0
    assert record_path(tmp_path, BUCKET, INDEX, "1981-04-01").exists()


def test_upload_real_run(tmp_path, capsys):
    _issue(tmp_path, "1981-04-01", ["Tito", "Kosova"])
    _run(["embed"], tmp_path, embedder=FakeEmbedder())
    client = FakeS3Vectors()
    create_index(client, BUCKET, INDEX)
    assert _run(["upload", "--model", "fake", "--yes"], tmp_path, client=client) == 0
    assert len(client.vectors[(BUCKET, INDEX)]) == 2


def test_fts_and_search_commands(tmp_path, capsys):
    _issue(tmp_path, "1981-04-01", ["Tito vizitoi Prishtinën"])
    assert _run(["fts"], tmp_path) == 0
    assert fts_path(tmp_path).exists()
    assert _run(["search", "Tito", "--backend", "fts"], tmp_path) == 0
    assert "1981-04-01" in capsys.readouterr().out


def test_vector_search_command(tmp_path, capsys):
    _issue(tmp_path, "1981-04-01", ["Tito vizitoi Prishtinën"])
    emb = FakeEmbedder()
    _run(["embed"], tmp_path, embedder=emb)
    client = FakeS3Vectors()
    create_index(client, BUCKET, INDEX)
    _run(["upload", "--model", "fake", "--yes"], tmp_path, client=client)
    capsys.readouterr()
    code = _run(["search", "Tito vizitoi Prishtinën", "--backend", "vectors"], tmp_path,
                client=client, embedder=emb)
    assert code == 0
    assert "1981-04-01" in capsys.readouterr().out


def test_compat_without_key(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("pipeline.cli.get_settings",
                        lambda: __import__("pipeline.settings", fromlist=["x"]).PipelineSettings(_env_file=None))
    _issue(tmp_path, "1981-04-01", ["x" * 300])
    assert _run(["compat"], tmp_path) == 2
    assert "OPENROUTER_API_KEY" in capsys.readouterr().out


def test_upload_error_prints_clear_message(tmp_path, capsys):
    _issue(tmp_path, "1981-04-01", ["Tito"])
    _issue(tmp_path, "1981-04-02", ["Kosova"])
    _run(["embed"], tmp_path, embedder=FakeEmbedder())
    client = FakeS3Vectors()
    create_index(client, BUCKET, INDEX)
    from tests.fakes import client_error
    client.fail_next = [None, client_error("AccessDeniedException")]
    # Serial run: with parallel workers the done-count at the stop depends on timing.
    code = _run(["upload", "--model", "fake", "--yes", "--workers", "1"], tmp_path, client=client)
    out = capsys.readouterr().out
    assert code == 1
    assert "Stopped at 1981-04-02" in out
    assert "AccessDeniedException" in out
    assert "1/2 issues uploaded" in out
    assert "re-run" in out


def test_upload_interrupt_exits_130(tmp_path, capsys):
    _issue(tmp_path, "1981-04-01", ["Tito"])
    _run(["embed"], tmp_path, embedder=FakeEmbedder())
    client = FakeS3Vectors()
    create_index(client, BUCKET, INDEX)
    client.fail_next = [KeyboardInterrupt()]
    assert _run(["upload", "--model", "fake", "--yes"], tmp_path, client=client) == 130
    assert "re-run" in capsys.readouterr().out


def test_real_aws_client_is_blocked_in_tests():
    import pytest
    import pipeline.cli as cli
    import pipeline.vectors as vectors

    with pytest.raises(RuntimeError, match="blocked"):
        vectors.make_client("us-east-1")
    with pytest.raises(RuntimeError, match="blocked"):
        cli._default_client()


def test_eval_command_writes_results(tmp_path, capsys):
    import json

    _issue(tmp_path, "1981-04-01", ["Kuvendi i Krahinës", "Minatorët e Trepçës"])
    emb = FakeEmbedder()
    assert _run(["embed"], tmp_path, embedder=emb) == 0
    assert _run(["fts"], tmp_path) == 0
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps([{"id": "t", "question": "Trepçës", "type": "entity",
                                   "answers": [{"issue_date": "1981-04-01", "page": 1}]}]),
                      encoding="utf-8")
    results = tmp_path / "results"
    assert _run(["eval", "--golden", str(golden), "--results-dir", str(results),
                 "--label", "t1"], tmp_path, embedder=emb) == 0
    out = capsys.readouterr().out
    assert "hybrid" in out and "hit@5" in out
    saved = json.loads((results / "t1.json").read_text(encoding="utf-8"))
    assert saved["modes"]["keyword"]["hit@1"] == 1.0
    assert saved["chunks"] == 2


def test_upload_parallel_workers_flag(tmp_path, capsys):
    for d in ("1981-04-01", "1981-04-02", "1981-04-03"):
        _issue(tmp_path, d, [f"{d} Tito"])
    _run(["embed"], tmp_path, embedder=FakeEmbedder())
    client = FakeS3Vectors()
    create_index(client, BUCKET, INDEX)
    assert _run(["upload", "--model", "fake", "--yes", "--workers", "3"], tmp_path, client=client) == 0
    assert len(client.vectors[(BUCKET, INDEX)]) == 3
    assert "sent" in capsys.readouterr().out
