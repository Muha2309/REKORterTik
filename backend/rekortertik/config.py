"""Настройки процесса. Читаются из окружения и .env; секреты никогда не попадают в БД и ответы API."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="REKORTERTIK_", env_file=(".env", "../.env"), extra="ignore")

    data_dir: Path = Path("data")
    # Каталоги, из которых разрешено добавлять файлы по локальному пути (через запятую).
    media_roots: str = ""
    frontend_dir: Path | None = None
    allowed_hosts: str = "localhost,127.0.0.1,[::1]"
    workers: int = 0  # 0 = подобрать по числу ядер
    max_upload_gb: float = 20
    device: str = "auto"  # auto | cpu | cuda
    log_level: str = "INFO"

    openrouter_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openai_base_url: str = "https://api.openai.com/v1"
    ollama_base_url: str = "http://localhost:11434/v1"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def music_dir(self) -> Path:
        return self.data_dir / "music"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rekortertik.db"

    @property
    def allowed_media_roots(self) -> list[Path]:
        roots = [Path(p.strip()).expanduser() for p in self.media_roots.split(",") if p.strip()]
        return [p.resolve() for p in [*roots, self.data_dir / "media", self.uploads_dir]]

    @property
    def worker_count(self) -> int:
        return self.workers if self.workers > 0 else max(1, min(4, (os.cpu_count() or 2) // 2))

    def ensure_dirs(self) -> None:
        for path in (self.uploads_dir, self.cache_dir, self.exports_dir, self.music_dir, self.models_dir,
                     self.data_dir / "media"):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_config() -> AppConfig:
    config = AppConfig()
    config.data_dir = config.data_dir.expanduser().resolve()
    config.ensure_dirs()
    return config
