from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from environment variables / .env.

    Defaults match the local docker-compose Postgres so a clean clone
    works with zero configuration.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql://anchorag:anchorag@localhost:5432/anchorag"
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
