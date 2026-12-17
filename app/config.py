"""Server settings. Extends the pipeline settings so bucket, index and region live in one place."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field

from pipeline.settings import REPO_ROOT, PipelineSettings


class Settings(PipelineSettings):
    embed_model: str = "baai/bge-m3"
    llm_model: str = "google/gemini-3.5-flash-lite"
    llm_max_tokens: int = 1024
    # embed + S3 Vectors (13 s) + scan stage (scan_timeout) + LLM must stay under the UI timeout (90 s).
    embed_timeout: float = 10.0
    llm_timeout: float = 45.0
    # Scan existence checks and crops; past this the answer comes without scans.
    scan_timeout: float = 8.0
    fts_path: Path | None = REPO_ROOT / "data" / "fts.sqlite"
    # Cost guards: every question costs an embedding, an S3 Vectors query and an LLM call.
    rate_limit_per_minute: int = Field(default=6, ge=1)
    daily_question_cap: int = Field(default=60, ge=1)
    # Page scans opened while browsing (~280 KB of S3 egress each): 1500/day is at most ~$0.04/day.
    scan_rate_per_minute: int = Field(default=40, ge=1)
    daily_scan_cap: int = Field(default=1500, ge=1)
    # Repeated questions are answered from this file for answer_cache_hours, free and outside
    # the daily cap. None turns it off (the default: only the server sets it).
    answer_cache_path: Path | None = None
    answer_cache_hours: float = Field(default=24, gt=0)
    # Share links: saved results on disk for share_days, capped at 5000. None turns sharing off.
    share_path: Path | None = None
    share_days: float = Field(default=30, gt=0)
    # Phase 4b. Page context: surrounding text of the best matched pages (0 turns it off).
    # Off: it did not beat chunks alone on the golden set (0.95 vs 0.97, phase-4b doc).
    page_context_pages: int = Field(default=0, ge=0, le=10)
    page_context_chars: int = Field(default=6000, ge=500, le=20000)
    # Article scans sent to the LLM per question (needs PAGES_BUCKET); 0 = off.
    llm_image_crops: int = Field(default=0, ge=0, le=5)


@lru_cache
def get_settings() -> Settings:
    return Settings()
