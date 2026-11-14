"""Configuration management and startup validation for Secure RAG Assistant."""

import json
import os
from enum import Enum
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Role(str, Enum):
    """Allowed tenant caller roles."""

    ADMIN = "admin"
    READER = "reader"


class ApiKeyEntry(BaseModel):
    """Validated entry for a tenant-scoped API key."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(..., min_length=16, description="Secret API key token")
    tenant: str = Field(..., min_length=1, max_length=64, description="Tenant identifier")
    role: Role = Field(..., description="Role assigned to this key")


class Settings(BaseModel):
    """Application settings with strict validation."""

    model_config = ConfigDict(extra="ignore")

    api_keys: list[ApiKeyEntry]
    rag_db_path: Path = Field(default=Path("./rag-data/rag.sqlite3"))
    ollama_url: str = Field(default="http://127.0.0.1:11434")
    rag_embed_model: str = Field(default="nomic-embed-text")
    rag_chat_model: str = Field(default="llama3.2")
    rag_similarity_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    rag_rate_limit_per_min: int = Field(default=60, gt=0)

    @field_validator("ollama_url")
    @classmethod
    def validate_ollama_url(cls, v: str) -> str:
        parsed = urlparse(v)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError(f"Invalid OLLAMA_URL '{v}': missing scheme or host.")

        hostname = (parsed.hostname or "").lower()
        if parsed.scheme == "http":
            loopback_hosts = {"127.0.0.1", "localhost", "::1"}
            if hostname not in loopback_hosts:
                raise ValueError(
                    f"Non-loopback OLLAMA_URL '{v}' rejected. Non-loopback endpoints must use https://."
                )
        elif parsed.scheme != "https":
            raise ValueError(f"Invalid OLLAMA_URL scheme '{parsed.scheme}'. Must be http or https.")
        return v

    @classmethod
    def load_from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        """Load and strictly validate settings from environment variables."""
        source_env = os.environ if env is None else env

        raw_keys_json = source_env.get("RAG_API_KEYS_JSON")
        if not raw_keys_json:
            raise ValueError("RAG_API_KEYS_JSON environment variable is required.")

        try:
            parsed_keys_raw = json.loads(raw_keys_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"RAG_API_KEYS_JSON is not valid JSON: {exc}") from exc

        if not isinstance(parsed_keys_raw, list) or len(parsed_keys_raw) == 0:
            raise ValueError("RAG_API_KEYS_JSON must be a non-empty JSON array of key objects.")

        validated_keys = [ApiKeyEntry.model_validate(item) for item in parsed_keys_raw]

        db_path_str = source_env.get("RAG_DB_PATH", "./rag-data/rag.sqlite3")
        ollama_url_str = source_env.get("OLLAMA_URL", "http://127.0.0.1:11434")
        embed_model = source_env.get("RAG_EMBED_MODEL", "nomic-embed-text")
        chat_model = source_env.get("RAG_CHAT_MODEL", "llama3.2")

        threshold_val = float(source_env.get("RAG_SIMILARITY_THRESHOLD", "0.25"))
        rate_limit_val = int(source_env.get("RAG_RATE_LIMIT_PER_MIN", "60"))

        return cls(
            api_keys=validated_keys,
            rag_db_path=Path(db_path_str),
            ollama_url=ollama_url_str,
            rag_embed_model=embed_model,
            rag_chat_model=chat_model,
            rag_similarity_threshold=threshold_val,
            rag_rate_limit_per_min=rate_limit_val,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings loaded from environment."""
    return Settings.load_from_env()


def reset_settings_cache() -> None:
    """Clear cached settings for isolated testing."""
    get_settings.cache_clear()
