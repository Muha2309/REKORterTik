"""Запуск FFmpeg с прогрессом и возможностью остановки."""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

from .errors import RekorterError

Progress = Callable[[float], None]


def no_progress(_: float) -> None:
    return None


def run_ffmpeg(args: list[str], duration: float = 0, progress: Progress = no_progress) -> str:
    """Запускает ffmpeg и возвращает stderr. Исключение из progress() останавливает процесс."""
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-progress", "pipe:1", "-nostats", *args]
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True)
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                key, _, value = line.strip().partition("=")
                if key == "out_time_us" and value.lstrip("-").isdigit():
                    progress(min(1.0, max(0.0, int(value) / 1e6 / duration)) if duration else 0.0)
            code = proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        finally:
            proc.stdout.close()
        err.seek(0)
        log = err.read()
    if code != 0:
        raise RekorterError(f"FFmpeg завершился с ошибкой: {' | '.join(log.strip().splitlines()[-4:])}")
    return log


def ffprobe_json(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode != 0:
        raise RekorterError(f"Не удалось прочитать видео: {result.stderr.strip()[-300:]}")
    return json.loads(result.stdout)
