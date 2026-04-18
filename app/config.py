from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openrouter_api_key: str
    qdrant_url: str = "http://localhost:6333"
    collection_name: str = "rilindja"
    llm_model: str = "anthropic/claude-sonnet-4"
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_max_tokens: int = 1024
    retrieval_limit: int = 5
    retrieval_mode: str = "hybrid"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    return Settings()
