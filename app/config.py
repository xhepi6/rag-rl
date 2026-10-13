"""Server settings. Extends the pipeline settings so bucket, index and region live in one place."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field

from pipeline.settings import REPO_ROOT, PipelineSettings


class Settings(PipelineSettings):
    embed_model: str = "baai/bge-m3"
    llm_model: str = "google/gemini-2.5-flash"
    llm_max_tokens: int = 1024
    # embed + S3 Vectors (13 s worst case) + LLM must stay under the UI timeout (75 s).
    embed_timeout: float = 10.0
    llm_timeout: float = 45.0
    fts_path: Path | None = REPO_ROOT / "data" / "fts.sqlite"
    # Cost guards: every question costs an embedding, an S3 Vectors query and an LLM call.
    rate_limit_per_minute: int = Field(default=6, ge=1)
    daily_question_cap: int = Field(default=60, ge=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
