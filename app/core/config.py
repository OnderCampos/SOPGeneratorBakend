from functools import lru_cache
from pathlib import Path
from typing import ClassVar

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _normalize_timeout_seconds(value: int | None) -> int | None:
    if value is None or value <= 0:
        return None
    return value


class Settings(BaseSettings):
    default_cors_allowed_origins: ClassVar[str] = (
        "http://localhost:5173,"
        "http://127.0.0.1:5173,"
        "https://happy-bay-00652b30f.7.azurestaticapps.net"
    )

    azure_openai_api_key: str = Field(alias="AZURE_OPENAI_API_KEY")
    azure_openai_endpoint: str = Field(alias="AZURE_OPENAI_ENDPOINT")
    azure_deployment: str = Field(alias="AZURE_DEPLOYMENT")
    api_version: str = Field(alias="API_VERSION")
    logging_endpoint: str | None = Field(default=None, alias="LOGGING_ENDPOINT")
    llmops_api_key: str | None = Field(default=None, alias="LLMOPS_API_KEY")
    llmops_email: str = Field(default="", alias="LLMOPS_EMAIL")
    sop_template_path: str | None = Field(default=None, alias="SOP_TEMPLATE_PATH")
    debug_swarm: bool = Field(default=False, alias="DEBUG_SWARM")
    max_upload_size_mb: int = Field(default=10, alias="MAX_UPLOAD_SIZE_MB", ge=1)
    allow_legacy_doc: bool = Field(default=False, alias="ALLOW_LEGACY_DOC")
    analysis_chunk_max_chars: int = Field(
        default=12000,
        alias="ANALYSIS_CHUNK_MAX_CHARS",
        ge=1000,
    )
    analysis_chunk_overlap_chars: int = Field(
        default=1200,
        alias="ANALYSIS_CHUNK_OVERLAP_CHARS",
        ge=0,
    )
    sop_generation_timeout_seconds: int = Field(
        default=240,
        alias="SOP_GENERATION_TIMEOUT_SECONDS",
        ge=0,
    )
    sop_analysis_timeout_seconds_override: int | None = Field(
        default=None,
        alias="SOP_ANALYSIS_TIMEOUT_SECONDS",
        ge=0,
    )
    sop_document_timeout_seconds_override: int | None = Field(
        default=None,
        alias="SOP_DOCUMENT_TIMEOUT_SECONDS",
        ge=0,
    )
    azure_openai_timeout_seconds: int | None = Field(
        default=None,
        alias="AZURE_OPENAI_TIMEOUT_SECONDS",
        ge=0,
    )
    legacy_doc_conversion_timeout_seconds: int | None = Field(
        default=60,
        alias="LEGACY_DOC_CONVERSION_TIMEOUT_SECONDS",
        ge=0,
    )
    cors_allowed_origins_raw: str = Field(
        default=default_cors_allowed_origins,
        alias="CORS_ALLOWED_ORIGINS",
    )
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def template_path(self) -> Path | None:
        if not self.sop_template_path:
            return None
        return Path(self.sop_template_path).expanduser().resolve()

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def sop_analysis_timeout_seconds(self) -> int | None:
        if self.sop_analysis_timeout_seconds_override is not None:
            return _normalize_timeout_seconds(
                self.sop_analysis_timeout_seconds_override
            )
        return _normalize_timeout_seconds(self.sop_generation_timeout_seconds)

    @property
    def sop_document_timeout_seconds(self) -> int | None:
        if self.sop_document_timeout_seconds_override is not None:
            return _normalize_timeout_seconds(
                self.sop_document_timeout_seconds_override
            )

        base_timeout = _normalize_timeout_seconds(self.sop_generation_timeout_seconds)
        if base_timeout is None:
            return None
        return max(base_timeout, 480)

    @property
    def cors_allowed_origins(self) -> list[str]:
        return [
            origin.rstrip("/")
            for origin in self.cors_allowed_origins_raw.split(",")
            if origin.strip()
            for origin in [origin.strip()]
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
