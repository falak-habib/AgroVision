"""Unit tests for production DATABASE_URL normalization and JWT secret validation."""

from pydantic import ValidationError
import pytest

from backend.app.core.config import Settings


def test_database_url_normalizes_postgres_and_postgresql_schemes():
    raw_postgres = "postgres://user_1:p%40ss@db.render.com:5432/agrovision?sslmode=require"
    s1 = Settings(_env_file=None, DATABASE_URL=raw_postgres)
    assert (
        s1.DATABASE_URL
        == "postgresql+psycopg://user_1:p%40ss@db.render.com:5432/agrovision?sslmode=require"
    )

    raw_postgresql = "postgresql://user_1:p%40ss@db.render.com:5432/agrovision?sslmode=require"
    s2 = Settings(_env_file=None, DATABASE_URL=raw_postgresql)
    assert (
        s2.DATABASE_URL
        == "postgresql+psycopg://user_1:p%40ss@db.render.com:5432/agrovision?sslmode=require"
    )


def test_database_url_preserves_already_normalized_and_sqlite_urls():
    normalized = "postgresql+psycopg://postgres:postgres@localhost:5432/agrovision"
    s1 = Settings(_env_file=None, DATABASE_URL=normalized)
    assert s1.DATABASE_URL == normalized

    sqlite_url = "sqlite:///./test.db"
    s2 = Settings(_env_file=None, DATABASE_URL=sqlite_url)
    assert s2.DATABASE_URL == sqlite_url


def test_production_requires_explicit_jwt_secret_key():
    for bad_secret in (None, "", "   ", "CHANGE_ME_TO_A_SECURE_RANDOM_SECRET_KEY"):
        with pytest.raises(ValidationError) as exc_info:
            Settings(
                _env_file=None,
                ENVIRONMENT="production",
                JWT_SECRET_KEY=bad_secret,
            )
        assert "JWT_SECRET_KEY" in str(exc_info.value)


def test_production_accepts_valid_jwt_secret_key():
    secret = "super-secret-production-signing-key-32-chars"
    s = Settings(
        _env_file=None,
        ENVIRONMENT="production",
        JWT_SECRET_KEY=secret,
    )
    assert s.JWT_SECRET_KEY == secret


def test_development_generates_fallback_jwt_secret_when_unset():
    s = Settings(_env_file=None, ENVIRONMENT="development", JWT_SECRET_KEY=None)
    assert isinstance(s.JWT_SECRET_KEY, str)
    assert len(s.JWT_SECRET_KEY) >= 32
