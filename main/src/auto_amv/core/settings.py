from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import Field, field_validator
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
    host: str = "127.0.0.1"
    port: int = 18080
    max_upload_mb: int = 2048
    cors_origins: str = "http://127.0.0.1:15173,http://localhost:15173"
    log_level: str = "INFO"
    enable_yolo: bool = False
    enable_demucs: bool = False
    config_path: Optional[Path] = None

    @field_validator("root", mode="before")
    @classmethod
    def _normalize_root(cls, value: object) -> object:
        if value in (None, "", "."):
            return _detect_project_root()
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    @property
    def jobs_dir(self) -> Path:
        return self.output_dir / "jobs"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    def pipeline_config(self) -> dict[str, Any]:
        path = self.config_path or (self.root / "main" / "configs" / "default.yaml")
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError("pipeline config must be a mapping")
        return loaded


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    if not settings.root:
        settings.root = _detect_project_root()
    settings.root = Path(settings.root).resolve()
    return settings
