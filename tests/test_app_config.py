from app.config import Settings
from pipeline.settings import REPO_ROOT, PipelineSettings


def test_defaults(monkeypatch):
    for var in ("OPENROUTER_API_KEY", "LLM_MODEL", "FTS_PATH"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.openrouter_api_key is None  # optional: the app starts without it (#24)
    assert s.embed_model == "baai/bge-m3"
    assert s.llm_model == "google/gemini-3.5-flash-lite"
    assert s.vector_index == "rilindja-bge-m3-v2"
    assert s.fts_path == REPO_ROOT / "data" / "fts.sqlite"
    assert s.rate_limit_per_minute == 6
    assert s.daily_question_cap == 60


def test_shares_pipeline_settings():
    # One source of truth for bucket, index and region (#34).
    assert issubclass(Settings, PipelineSettings)


def test_env_file_extra_keys_ignored(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=sk-test\nQDRANT_URL=old\nDAILY_QUESTION_CAP=5\n",
                   encoding="utf-8")
    s = Settings(_env_file=env)
    assert s.openrouter_api_key == "sk-test"
    assert s.daily_question_cap == 5


def test_env_example_matches_default_llm():
    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "LLM_MODEL=google/gemini-3.5-flash-lite" in text


def test_limits_cannot_be_disabled():
    import pytest
    from pydantic import ValidationError

    for field in ("rate_limit_per_minute", "daily_question_cap"):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **{field: 0})


def test_timeouts_fit_inside_the_page_and_proxy_timeouts():
    import re

    from app.web import TIMEOUT as proxy

    s = Settings(_env_file=None)
    from pipeline.vectors import client_config

    cfg = client_config()
    aws = cfg.connect_timeout + cfg.read_timeout
    page = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    browser = int(re.search(r"controller\.abort\(\),(\d+)\)", page).group(1)) / 1000
    assert cfg.retries["max_attempts"] <= 3
    # embed, vector query, the scan stage (capped by scan_timeout), LLM.
    server = s.embed_timeout + aws + s.scan_timeout + s.llm_timeout
    assert server < proxy <= browser


def test_scans_client_fails_fast():
    from pipeline.vectors import scans_client_config

    cfg = scans_client_config()
    # One attempt: the scan stage has its own budget and is optional.
    assert cfg.retries["total_max_attempts"] == 1
    assert cfg.connect_timeout + cfg.read_timeout <= Settings(_env_file=None).scan_timeout
