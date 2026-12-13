"""
Application Configuration Module
Customer Support Intelligence Platform

Centralized Pydantic v2 Settings loader reading OS environment variables
and project-root .env files for database connectivity, approved ML/SLA thresholds,
FastAPI settings, and optional single-call LLM summarization configuration.
"""

from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Annotated, Any, Optional
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from src.services.routing_service import (
    DEFAULT_APPROACHING_THRESHOLD_RATIO,
    DEFAULT_CONFIDENCE_THRESHOLD,
)

BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
ENV_FILE_PATH: Path = BASE_DIR / ".env"

_ALLOWED_DB_PREFIXES = (
    "postgresql+psycopg2://",
    "postgresql://",
    "sqlite:///",
    "sqlite://",
)


class Settings(BaseSettings):
    """Validated application configuration loaded from environment and .env."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    APP_NAME: str = "Customer Support Intelligence Platform"
    APP_ENV: str = "development"

    DATABASE_URL: str = Field(
        default="postgresql+psycopg2://postgres:CHANGE_ME_LOCAL_PASSWORD@localhost:5432/support_intelligence"
    )
    SQLALCHEMY_ECHO: bool = False

    CONFIDENCE_THRESHOLD: float = DEFAULT_CONFIDENCE_THRESHOLD
    APPROACHING_SLA_RATIO: float = DEFAULT_APPROACHING_THRESHOLD_RATIO

    SAVED_MODELS_DIR: Path = BASE_DIR / "saved_models"

    # Phase 6: FastAPI & Optional Simple SLA-Aware LLM Settings
    API_TITLE: str = "Customer Support Intelligence Platform API"
    API_VERSION: str = "1.0.0"
    API_PREFIX: str = "/api/v1"
    API_BASE_URL: str = "http://127.0.0.1:8000"
    CORS_ORIGINS: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:8501", "http://127.0.0.1:8501"]
    )
    API_TIMEOUT: float = 10.0
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4o-mini"
    AGENT_API_KEY: Optional[str] = None
    SUPERVISOR_API_KEY: Optional[str] = None

    @field_validator("DATABASE_URL")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        """Ensure DATABASE_URL is a non-empty SQLAlchemy PostgreSQL or SQLite URL."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("DATABASE_URL must be a non-empty connection string.")
        cleaned = value.strip()
        if not cleaned.startswith(_ALLOWED_DB_PREFIXES):
            raise ValueError(
                f"DATABASE_URL must start with one of {_ALLOWED_DB_PREFIXES}."
            )
        return cleaned

    @field_validator("CONFIDENCE_THRESHOLD")
    @classmethod
    def validate_confidence_threshold(cls, value: float) -> float:
        """Validate CONFIDENCE_THRESHOLD is finite and within [0.0, 1.0]."""
        numeric = float(value)
        if math.isnan(numeric) or math.isinf(numeric) or not (0.0 <= numeric <= 1.0):
            raise ValueError(
                f"CONFIDENCE_THRESHOLD must be between 0.0 and 1.0, got {value!r}."
            )
        return numeric

    @field_validator("APPROACHING_SLA_RATIO")
    @classmethod
    def validate_approaching_sla_ratio(cls, value: float) -> float:
        """Validate APPROACHING_SLA_RATIO is finite and strictly within (0.0, 1.0)."""
        numeric = float(value)
        if math.isnan(numeric) or math.isinf(numeric) or not (0.0 < numeric < 1.0):
            raise ValueError(
                f"APPROACHING_SLA_RATIO must be strictly between 0.0 and 1.0, got {value!r}."
            )
        return numeric

    @field_validator("API_TITLE", "API_VERSION")
    @classmethod
    def validate_non_empty_api_metadata(cls, value: str) -> str:
        """Ensure API_TITLE and API_VERSION are non-empty strings."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("API metadata fields (API_TITLE, API_VERSION) cannot be empty.")
        return value.strip()

    @field_validator("API_PREFIX")
    @classmethod
    def validate_api_prefix(cls, value: str) -> str:
        """Validate API_PREFIX starts with '/' and has no trailing slash."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("API_PREFIX must be a non-empty path prefix.")
        cleaned = value.strip().rstrip("/")
        if not cleaned or not cleaned.startswith("/"):
            raise ValueError(
                f"API_PREFIX must start with '/' and not be empty, got {value!r}."
            )
        return cleaned

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: Any) -> list[str]:
        """Parse comma-separated strings, JSON arrays, or Python lists of CORS origins."""
        if value is None:
            return []
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                try:
                    parsed = json.loads(stripped)
                except Exception as exc:
                    raise ValueError(f"Invalid CORS_ORIGINS JSON array: {exc}") from exc
                if not isinstance(parsed, list):
                    raise ValueError("CORS_ORIGINS JSON must be a list of origin strings.")
                origins = [str(item).strip() for item in parsed if str(item).strip()]
            else:
                origins = [item.strip() for item in stripped.split(",") if item.strip()]
        elif isinstance(value, list):
            origins = [str(item).strip() for item in value if str(item).strip()]
        else:
            raise ValueError("CORS_ORIGINS must be a list or comma-separated string.")

        for origin in origins:
            if origin != "*" and not origin.startswith(("http://", "https://")):
                raise ValueError(
                    f"Invalid CORS origin {origin!r}; expected http://, https://, or '*'."
                )
        return origins

    @field_validator("API_TIMEOUT", mode="before")
    @classmethod
    def validate_api_timeout(cls, value: Any) -> float:
        """Validate API_TIMEOUT is finite and strictly within (0.0, 60.0]."""
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError("API_TIMEOUT must be a positive number <= 60.0.")
        numeric = float(value)
        if math.isnan(numeric) or math.isinf(numeric) or not (0.0 < numeric <= 60.0):
            raise ValueError(
                f"API_TIMEOUT must be > 0.0 and <= 60.0, got {value!r}."
            )
        return numeric

    @field_validator("API_BASE_URL", mode="before")
    @classmethod
    def validate_api_base_url(cls, value: Any) -> str:
        """Validate API_BASE_URL uses http/https without query/fragment and strip trailing '/'."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("API_BASE_URL must be a non-empty HTTP or HTTPS URL.")
        cleaned = value.strip()
        parsed = urlsplit(cleaned)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                f"API_BASE_URL must use http:// or https:// with a valid host, got {value!r}."
            )
        if parsed.query or parsed.fragment:
            raise ValueError(
                f"API_BASE_URL must not include query parameters or fragments, got {value!r}."
            )
        normalized_path = parsed.path.rstrip("/")
        return urlunsplit((scheme, parsed.netloc, normalized_path, "", ""))

    @field_validator("OPENAI_API_KEY", "AGENT_API_KEY", "SUPERVISOR_API_KEY", mode="before")
    @classmethod
    def normalize_optional_api_key(cls, value: Any) -> Optional[str]:
        """Normalize empty/whitespace API keys to None."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("API key must be a string or None.")
        cleaned = value.strip()
        return cleaned if cleaned else None

    @field_validator("OPENAI_MODEL")
    @classmethod
    def validate_openai_model(cls, value: str) -> str:
        """Ensure OPENAI_MODEL is a non-empty model identifier."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("OPENAI_MODEL must be a non-empty string.")
        return value.strip()

    @property
    def has_llm_configured(self) -> bool:
        """Return True when a non-empty OPENAI_API_KEY is configured."""
        return bool(self.OPENAI_API_KEY)

    @property
    def has_auth_configured(self) -> bool:
        """Return True when at least one staff API key is configured."""
        return bool(self.AGENT_API_KEY or self.SUPERVISOR_API_KEY)

    def masked_database_url(self) -> str:
        """Return DATABASE_URL with any password replaced by '***' for safe logging."""
        parts = urlsplit(self.DATABASE_URL)
        if parts.password is None:
            return self.DATABASE_URL
        userinfo = parts.username or ""
        host_port = parts.hostname or ""
        if parts.port is not None:
            host_port = f"{host_port}:{parts.port}"
        netloc = f"{userinfo}:***@{host_port}" if userinfo else f"***@{host_port}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))

    @staticmethod
    def _mask_secret(secret: Optional[str]) -> Optional[str]:
        """Mask a secret string without exposing the full credential."""
        if not secret:
            return None
        if len(secret) <= 6:
            return "***"
        return f"***{secret[-4:]}"

    def masked_openai_api_key(self) -> Optional[str]:
        """Return masked OPENAI_API_KEY (never exposing the full secret)."""
        return self._mask_secret(self.OPENAI_API_KEY)

    def masked_agent_api_key(self) -> Optional[str]:
        """Return masked AGENT_API_KEY (never exposing the full secret)."""
        return self._mask_secret(self.AGENT_API_KEY)

    def masked_supervisor_api_key(self) -> Optional[str]:
        """Return masked SUPERVISOR_API_KEY (never exposing the full secret)."""
        return self._mask_secret(self.SUPERVISOR_API_KEY)

    def __repr__(self) -> str:
        return (
            f"Settings(APP_NAME={self.APP_NAME!r}, APP_ENV={self.APP_ENV!r}, "
            f"DATABASE_URL={self.masked_database_url()!r}, "
            f"CONFIDENCE_THRESHOLD={self.CONFIDENCE_THRESHOLD}, "
            f"APPROACHING_SLA_RATIO={self.APPROACHING_SLA_RATIO}, "
            f"API_TITLE={self.API_TITLE!r}, API_VERSION={self.API_VERSION!r}, "
            f"API_PREFIX={self.API_PREFIX!r}, API_BASE_URL={self.API_BASE_URL!r}, "
            f"API_TIMEOUT={self.API_TIMEOUT}, "
            f"OPENAI_MODEL={self.OPENAI_MODEL!r}, "
            f"OPENAI_API_KEY={self.masked_openai_api_key()!r}, "
            f"AGENT_API_KEY={self.masked_agent_api_key()!r}, "
            f"SUPERVISOR_API_KEY={self.masked_supervisor_api_key()!r})"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()


settings: Settings = get_settings()
