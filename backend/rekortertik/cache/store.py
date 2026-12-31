"""Файловый кэш: <отпечаток файла>/<этап>-<хэш параметров>.json. Неизменённое видео не анализируется повторно."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)
CHUNK = 4 * 1024 * 1024


def fingerprint(path: Path) -> str:
    """Отпечаток содержимого: размер плюс блоки начала, середины и конца. Быстро даже для файлов в десятки ГБ."""
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with path.open("rb") as f:
        for offset in sorted({0, max(0, size // 4), max(0, size // 2), max(0, size * 3 // 4), max(0, size - CHUNK)}):
            f.seek(offset)
            digest.update(f.read(CHUNK))
    return digest.hexdigest()[:32]


def params_hash(params: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:12]


def atomic_write(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
        os.chmod(tmp, 0o644)  # mkstemp создаёт файл, который видит только владелец
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class CacheStore:
    def __init__(self, root: Path):
        self.root = root

    def dir_for(self, key: str) -> Path:
        path = self.root / key
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _path(self, key: str, stage: str, params: dict[str, Any]) -> Path:
        return self.root / key / f"{stage}-{params_hash(params)}.json"

    def get(self, key: str, stage: str, params: dict[str, Any], model: type[M]) -> M | None:
        path = self._path(key, stage, params)
        try:
            return model.model_validate_json(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValidationError):
            return None  # повреждённая или старая запись просто пересчитывается

    def put(self, key: str, stage: str, params: dict[str, Any], value: BaseModel) -> None:
        atomic_write(self._path(key, stage, params), value.model_dump_json())

    def get_or_compute(self, key: str, stage: str, params: dict[str, Any], model: type[M],
                       compute: Callable[[], M]) -> M:
        cached = self.get(key, stage, params, model)
        if cached is not None:
            return cached
        value = compute()
        self.put(key, stage, params, value)
        return value
