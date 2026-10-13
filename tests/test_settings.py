from pipeline.settings import REPO_ROOT, PipelineSettings


def test_defaults(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    s = PipelineSettings(_env_file=None)
    assert s.openrouter_api_key is None
    assert s.vector_bucket == "rilindja-vectors"
    assert s.vector_index == "rilindja-bge-m3-v1"
    assert s.aws_region == "us-east-1"


def test_reads_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=sk-test\nQDRANT_URL=ignored\n", encoding="utf-8")
    assert PipelineSettings(_env_file=env).openrouter_api_key == "sk-test"


def test_repo_root():
    assert (REPO_ROOT / "pyproject.toml").exists()
