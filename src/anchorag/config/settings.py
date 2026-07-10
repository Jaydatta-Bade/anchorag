from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from environment variables / .env.

    Defaults match the local docker-compose Postgres so a clean clone
    works with zero configuration.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql://anchorag:anchorag@localhost:5432/anchorag"
    log_level: str = "INFO"

    # LLM generation (query-time only). Gemini free tier for iteration;
    # Moonshot's Kimi models for the final benchmark run (see llm/client.py)
    # — Gemini's free tier daily quota proved too low for a 150+ call eval run.
    gemini_api_key: str | None = None
    generation_model: str = "gemini-2.5-flash"
    moonshot_api_key: str | None = None
    moonshot_model: str = "kimi-k2.6"
    openai_api_key: str | None = None
    # .env uses OPENAI_MODEL_NAME (matching the OpenAI SDK's own conventions).
    openai_model: str = Field(default="gpt-5.4-mini", validation_alias="OPENAI_MODEL_NAME")

    # Load embedding + reranker models in a background task at API startup,
    # so the first real query doesn't pay the ~10s model load. Tests disable
    # this to avoid pulling 2GB models into the suite.
    warm_models_on_startup: bool = True
    # /query response cache (per-process, TTL+LRU). 0 disables.
    response_cache_size: int = 256
    response_cache_ttl_s: float = 900.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
