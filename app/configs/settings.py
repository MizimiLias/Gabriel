"""Typed application settings loaded from environment variables."""

from collections.abc import Iterable
from functools import lru_cache
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


def _missing_credentials(
    candidates: Iterable[tuple[str, object]], *, strip_strings: bool = True
) -> list[str]:
    """Return the names of credential fields that were not supplied.

    ``strip_strings`` preserves the historical RAG behaviour, where a blank
    plain-string value was still considered configured.
    """

    missing: list[str] = []
    for name, value in candidates:
        if value is None:
            missing.append(name)
        elif isinstance(value, SecretStr):
            if not value.get_secret_value().strip():
                missing.append(name)
        elif isinstance(value, str) and strip_strings and not value.strip():
            missing.append(name)
    return missing


class Settings(BaseSettings):
    """Runtime configuration for the agent service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Gabriel Agent"
    app_env: Literal["development", "test", "production"] = "development"
    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8086, ge=1, le=65535)
    app_log_level: str = "INFO"
    app_docs_enabled: bool = True
    app_timezone: str = "Asia/Shanghai"

    db_host: str = "localhost"
    db_port: int = Field(default=5432, ge=1, le=65535)
    db_name: str = "gabriel_db"
    db_username: str = "postgres"
    db_password: SecretStr
    db_echo: bool = False
    db_connect_timeout_seconds: float = Field(default=5.0, gt=0)

    chat_base_url: str
    chat_api_key: SecretStr
    chat_model: str
    chat_temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    chat_timeout_seconds: float = Field(default=60.0, gt=0)
    chat_max_retries: int = Field(default=2, ge=0, le=10)
    chat_context_max_tokens_web: int = Field(default=600_000, ge=1)
    chat_context_max_tokens: int = Field(default=200_000, ge=1)
    chat_compaction_keep_messages: int = Field(default=20, ge=2)
    chat_model_context_tokens: int | None = Field(default=None, ge=1)

    mcp_enabled: bool = False
    mcp_config_path: str = "mcp.json"
    mcp_allowed_tools: str = ""

    qq_bot_enabled: bool = False
    qq_bot_app_id: str | None = None
    qq_bot_app_secret: SecretStr | None = None
    qq_mcp_enabled: bool = True

    dingtalk_bot_enabled: bool = False
    dingtalk_bot_client_id: str | None = None
    dingtalk_bot_client_secret: SecretStr | None = None
    dingtalk_mcp_enabled: bool = True

    discord_bot_enabled: bool = False
    discord_bot_token: SecretStr | None = None
    discord_bot_proxy: str | None = None
    discord_mcp_enabled: bool = True

    embedding_base_url: str | None = None
    embedding_api_key: SecretStr | None = None
    embedding_model: str | None = None
    embedding_dimensions: int = Field(default=1024, gt=0)

    rag_enabled: bool = False
    rag_top_k: int = Field(default=5, ge=1, le=100)
    rag_vector_table: str = "vector_store"
    rag_vector_index_type: Literal["HNSW", "IVFFlat"] = "HNSW"
    rag_vector_distance: Literal["cosine", "l2", "inner_product"] = "cosine"

    @field_validator("app_timezone")
    @classmethod
    def validate_app_timezone(cls, value: str) -> str:
        """Require a valid IANA timezone identifier."""

        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown timezone: {value}") from exc
        return value

    @field_validator("discord_bot_proxy", mode="before")
    @classmethod
    def normalize_discord_proxy(cls, value: str | None) -> str | None:
        """Treat a blank proxy as a direct connection."""

        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @model_validator(mode="after")
    def validate_optional_integrations(self) -> Settings:
        if self.rag_enabled:
            missing_embeddings = _missing_credentials(
                (
                    ("EMBEDDING_BASE_URL", self.embedding_base_url),
                    ("EMBEDDING_API_KEY", self.embedding_api_key),
                    ("EMBEDDING_MODEL", self.embedding_model),
                ),
                strip_strings=False,
            )
            if missing_embeddings:
                raise ValueError(f"RAG_ENABLED=true requires: {', '.join(missing_embeddings)}")

        if self.qq_bot_enabled:
            missing_qq = _missing_credentials(
                (
                    ("QQ_BOT_APP_ID", self.qq_bot_app_id),
                    ("QQ_BOT_APP_SECRET", self.qq_bot_app_secret),
                )
            )
            if missing_qq:
                raise ValueError(f"QQ_BOT_ENABLED=true requires: {', '.join(missing_qq)}")

        if self.dingtalk_bot_enabled:
            missing_dingtalk = _missing_credentials(
                (
                    ("DINGTALK_BOT_CLIENT_ID", self.dingtalk_bot_client_id),
                    ("DINGTALK_BOT_CLIENT_SECRET", self.dingtalk_bot_client_secret),
                )
            )
            if missing_dingtalk:
                raise ValueError(
                    f"DINGTALK_BOT_ENABLED=true requires: {', '.join(missing_dingtalk)}"
                )

        if self.discord_bot_enabled:
            missing_discord = _missing_credentials((("DISCORD_BOT_TOKEN", self.discord_bot_token),))
            if missing_discord:
                raise ValueError(f"DISCORD_BOT_ENABLED=true requires: {', '.join(missing_discord)}")
        return self

    @property
    def database_url(self) -> URL:
        """Build a safe SQLAlchemy URL from individual database settings."""

        return URL.create(
            drivername="postgresql+asyncpg",
            username=self.db_username,
            password=self.db_password.get_secret_value(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )

    @property
    def docs_url(self) -> str | None:
        """Return the OpenAPI UI path when documentation is enabled."""

        return "/docs" if self.app_docs_enabled else None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance."""

    return Settings()
