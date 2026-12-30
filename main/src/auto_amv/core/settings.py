from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _detect_project_root() -> Path:
    env_root = Path(__file__).resolve()
    # main/src/auto_amv/core/settings.py -> repo root
    return env_root.parents[4]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AUTO_AMV_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    root: Path = Field(default_factory=_detect_project_root)
    env: str = "development"
    host: str = "127.0.0.1"
    port: int = 18080
    max_upload_mb: int = 2048
    max_videos_per_job: int = 48
    max_videos_per_batch: int = 4
    max_batch_upload_mb: int = 800
    max_batch_duration_sec: int = 3000
    max_job_upload_mb: int = 12288
    max_queued_jobs: int = 20
    cors_origins: str = "http://127.0.0.1:15173,http://localhost:15173"
    allowed_hosts: str = "127.0.0.1,localhost,testserver,backend"
    access_token: str = ""
    cookie_secure: bool = False
    enable_docs: bool = False
    rate_limit_per_minute: int = 60
    media_rate_limit_per_minute: int = 3000
    login_limit_per_minute: int = 8
    log_level: str = "INFO"
    enable_yolo: bool = False
    enable_demucs: bool = False
    enable_gpu: bool = True
    cpu_threads: int = 0
    min_free_gb: float = 40
    recover_jobs: bool = True
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    config_path: Optional[Path] = None
    # Writable data and shared models may live apart from the read-only program root.
    userdata_dir: Optional[Path] = None
    models_root: Optional[Path] = None
    frontend_dir: Optional[Path] = None
    max_request_mb: int = 8192
    # Where automatic error reports go. Empty turns reporting off.
    error_report_url: str = ""

    @model_validator(mode="after")
    def _fallback_llm_key(self) -> "Settings":
        if not self.llm_api_key and self.env != "desktop":
            import os

            self.llm_api_key = os.environ.get("OPENAI_API_KEY", "")
        return self

    @field_validator("root", mode="before")
    @classmethod
    def _normalize_root(cls, value: object) -> object:
        if value in (None, "", "."):
            return _detect_project_root()
        return value

    @field_validator("env", mode="before")
    @classmethod
    def _normalize_env(cls, value: object) -> object:
        text = str(value or "development").strip().lower()
        if text not in {"development", "production", "desktop"}:
            raise ValueError("AUTO_AMV_ENV must be development, production or desktop")
        return text

    @property
    def is_production(self) -> bool:
        return self.env == "production"

    @property
    def is_desktop(self) -> bool:
        return self.env == "desktop"

    @property
    def auth_required(self) -> bool:
        return bool(self.access_token) or self.is_production

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def allowed_host_list(self) -> list[str]:
        hosts = [item.strip() for item in self.allowed_hosts.split(",") if item.strip()]
        return hosts or ["127.0.0.1", "localhost"]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_batch_upload_bytes(self) -> int:
        return self.max_batch_upload_mb * 1024 * 1024

    @property
    def max_job_upload_bytes(self) -> int:
        return self.max_job_upload_mb * 1024 * 1024

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def output_dir(self) -> Path:
        return (self.userdata_dir or self.root) / "output"

    @property
    def jobs_dir(self) -> Path:
        return self.output_dir / "jobs"

    @property
    def exports_dir(self) -> Path:
        return self.output_dir / "exports"

    @property
    def archive_dir(self) -> Path:
        return self.output_dir / "archive"

    @property
    def logs_dir(self) -> Path:
        return (self.userdata_dir or self.root) / "logs"

    @property
    def models_dir(self) -> Path:
        return self.models_root or (self.root / "models")

    def validate_runtime(self) -> None:
        if self.is_desktop:
            if self.host != "127.0.0.1":
                raise ValueError("desktop mode only listens on 127.0.0.1")
            if any(item == "*" for item in self.cors_origin_list + self.allowed_host_list):
                raise ValueError("desktop mode cannot allow every origin or host")
        if self.is_production:
            if len(self.access_token) < 16:
                raise ValueError("production requires AUTO_AMV_ACCESS_TOKEN with at least 16 characters")
            if any(origin == "*" for origin in self.cors_origin_list):
                raise ValueError("production CORS origins cannot contain *")
            if any(host == "*" for host in self.allowed_host_list):
                raise ValueError("production allowed hosts cannot contain *")
            if not self.cors_origin_list:
                raise ValueError("production requires AUTO_AMV_CORS_ORIGINS")

    def pipeline_config(self) -> dict[str, Any]:
        path = self.config_path or (self.root / "main" / "configs" / "default.yaml")
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError("pipeline config must be a mapping")
        return loaded


class FixedSettings(Settings):
    """Settings taken only from arguments, ignoring the environment and .env files."""

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings,
                                   dotenv_settings, file_secret_settings):
        return (init_settings,)


_installed: Optional[Settings] = None


def install_settings(settings: Optional[Settings]) -> None:
    global _installed
    _installed = settings
    get_settings.cache_clear()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = _installed if _installed is not None else Settings()
    if not settings.root:
        settings.root = _detect_project_root()
    settings.root = Path(settings.root).resolve()
    for name in ("userdata_dir", "models_root", "frontend_dir"):
        value = getattr(settings, name)
        if value is not None:
            setattr(settings, name, Path(value).resolve())
    settings.validate_runtime()
    return settings
