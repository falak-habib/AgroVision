"""
AgroVision centralized configuration management using pydantic-settings.
"""

from functools import lru_cache
import secrets
from typing import List, Optional, Union
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application configuration settings loaded from environment variables and/or .env file.
    Provides sensible defaults for local development.
    """

    # Application identity
    APP_NAME: str = "AgroVision API"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = False
    ENVIRONMENT: str = "development"

    # API Routing
    API_V1_PREFIX: str = "/api/v1"

    # Database configuration (PostgreSQL with Psycopg 3 driver)
    DATABASE_URL: str = "postgresql+psycopg://postgres:postgres@localhost:5432/agrovision"

    # JWT Authentication configuration
    # Uses a cryptographically random ephemeral secret in dev if not set in environment.
    # Production environments must supply JWT_SECRET_KEY explicitly.
    JWT_SECRET_KEY: Optional[str] = None
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # File Upload Limits
    MAX_UPLOAD_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB

    # CORS configuration
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8000",
    ]

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def normalize_database_url(cls, v: Union[str, object]) -> Union[str, object]:
        """Normalize postgres:// and postgresql:// URLs to postgresql+psycopg:// for Psycopg 3."""
        if not isinstance(v, str):
            return v
        url = v.strip()
        if url.startswith("postgres://"):
            return "postgresql+psycopg://" + url[len("postgres://") :]
        if url.startswith("postgresql://"):
            return "postgresql+psycopg://" + url[len("postgresql://") :]
        return url

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        """Support comma-separated strings or list representations from environment variables."""
        if isinstance(v, str) and not v.strip().startswith("["):
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v

    @model_validator(mode="after")
    def validate_jwt_secret(self) -> "Settings":
        """Require an explicit JWT_SECRET_KEY in production; allow ephemeral fallback in dev/test."""
        env = (self.ENVIRONMENT or "").strip().lower()
        secret = self.JWT_SECRET_KEY.strip() if isinstance(self.JWT_SECRET_KEY, str) else ""

        if env in {"production", "prod"}:
            if not secret or secret.startswith("CHANGE_ME"):
                raise ValueError(
                    "JWT_SECRET_KEY must be explicitly configured when ENVIRONMENT is 'production'."
                )
            self.JWT_SECRET_KEY = secret
        else:
            self.JWT_SECRET_KEY = secret or secrets.token_urlsafe(32)
        return self

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached singleton instance of application settings."""
    return Settings()


settings = get_settings()
