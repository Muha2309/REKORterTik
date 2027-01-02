"""Состояние системы: GPU, FFmpeg, диск."""

from __future__ import annotations

import logging
import shutil
import subprocess
from functools import lru_cache

from ..config import get_config


def setup_logging() -> None:
    logging.basicConfig(level=get_config().log_level.upper(), force=True,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # не пишем адреса запросов


@lru_cache
def cuda_available() -> bool:
    if get_config().device == "cpu":
        return False
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # драйвер может отсутствовать или быть сломан, тогда работаем на CPU
        return False


@lru_cache
def nvenc_available(codec: str) -> bool:
    """Наличие энкодера в сборке FFmpeg ещё не значит, что есть видеокарта, поэтому пробуем кодировать."""
    if get_config().device == "cpu":
        return False
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=256x256:d=0.1", "-c:v", f"{codec}_nvenc",
         "-f", "null", "-"], capture_output=True)
    return result.returncode == 0


def system_status() -> dict:
    config = get_config()
    disk = shutil.disk_usage(config.data_dir)
    return {
        "ffmpeg": shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None,
        "ocr": shutil.which("tesseract") is not None,
        "cuda": cuda_available(),
        "nvenc": nvenc_available("h264"),
        "workers": config.worker_count,
        "disk_free_gb": round(disk.free / 1e9, 1),
        "providers": {
            "heuristic": True,
            "ollama": True,
            "openrouter": config.openrouter_api_key is not None and bool(config.openrouter_api_key.get_secret_value()),
            "openai": config.openai_api_key is not None and bool(config.openai_api_key.get_secret_value()),
        },
        "media_roots": [str(p) for p in config.allowed_media_roots],
    }
