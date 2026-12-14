from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EDUSENSE_", env_file=".env", extra="ignore")

    # SQLite for local development; docker-compose sets a PostgreSQL URL.
    database_url: str = "sqlite:///./edusense.db"
    # When set, writes (creating sessions, sending samples) need an X-API-Key header.
    api_key: str | None = None
    # Largest batch of samples one request may carry.
    max_batch_size: int = 500


@lru_cache
def get_settings() -> Settings:
    return Settings()
