"""Pipeline settings from environment variables or <repo>/.env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class PipelineSettings(BaseSettings):
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    aws_region: str = "us-east-1"
    vector_bucket: str = "rilindja-vectors"
    vector_index: str = "rilindja-bge-m3-v2"
    pages_bucket: str | None = None  # private S3 bucket with page scans (Phase 4b)

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )


@lru_cache
def get_settings() -> PipelineSettings:
    return PipelineSettings()
