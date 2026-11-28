from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from anchorag.ingestion.embedder import DEFAULT_EMBEDDING_MODEL, EMBEDDING_DIM
from anchorag.retrieval.reranker import DEFAULT_RERANKER_MODEL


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

    # Self-hosted retrieval models. The defaults are the benchmarked pair; a
    # CPU-only deployment can use a small pair instead (see the README). The
    # vector column is created with embedding_dim, so another embedding model
    # needs its own database, and a mismatch fails at startup.
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dim: int = Field(default=EMBEDDING_DIM, ge=1)
    reranker_model: str = DEFAULT_RERANKER_MODEL

    # Load embedding + reranker models in a background task at API startup,
    # so the first real query doesn't pay the ~10s model load. Tests disable
    # this to avoid pulling 2GB models into the suite.
    warm_models_on_startup: bool = True
    # /query response cache (per-process, TTL+LRU). 0 disables.
    response_cache_size: int = 256
    response_cache_ttl_s: float = 900.0

    # MCP retrieval server (anchorag.mcp_server). Binds to localhost only; it
    # has no auth of its own. Only allowlisted collections are searchable, so
    # nothing is exposed until one is configured — the arXiv corpus never is
    # unless listed explicitly. Env: comma-separated, e.g.
    # MCP_ALLOWED_COLLECTIONS=vendorgate-policies
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8120
    mcp_allowed_collections: Annotated[frozenset[str], NoDecode] = frozenset()

    @field_validator("mcp_allowed_collections", mode="before")
    @classmethod
    def _split_collections(cls, value: object) -> object:
        if isinstance(value, str):
            return frozenset(name.strip() for name in value.split(",") if name.strip())
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
