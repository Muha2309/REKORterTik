"""Делает мат неразборчивым: голос, громкость и ритм остаются, сами звуки переставлены."""

from __future__ import annotations

import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..proc import run_ffmpeg
from ..schemas import TimeSpan

RATE = 48000
MIN_SPAN = 0.16


def _envelope(mono: np.ndarray, size: int) -> np.ndarray:
    kernel = np.ones(size) / size
    return np.sqrt(np.convolve(np.pad(mono**2, (size // 2, size - 1 - size // 2), mode="edge"), kernel, mode="valid"))


def scramble(sound: np.ndarray, level: int = 0) -> np.ndarray:
    """sound: [отсчёты, каналы]. Куски переставлены и развёрнуты, громкость повторяет исходную. Выше level, мельче куски."""
    length = len(sound)
    fade = int(RATE * 0.008)
    if length < fade * 6:
        return np.zeros_like(sound)
    count = 3 + level % 4
    bounds = np.linspace(0, length, count + 1).astype(int)
    order = [1, 2, 0] if count == 3 else [*range(1, count, 2), *range(0, count, 2)]
    if count == 4:
        order = [2, 0, 3, 1]
    out = np.zeros((length + fade, sound.shape[1]), np.float64)
    ramp = np.linspace(0, 1, fade)[:, None]
    at = 0
    for i in order:
        a, b = bounds[i], min(length, bounds[i + 1] + fade)
        piece = sound[a:b][::-1].astype(np.float64).copy()
        edge = min(fade, len(piece) // 2)
        piece[:edge] *= ramp[:edge]
        piece[-edge:] *= ramp[:edge][::-1]
        size = min(len(piece), len(out) - at)
        out[at:at + size] += piece[:size]
        at += bounds[i + 1] - bounds[i]
    out = out[:length]
    window = int(RATE * 0.03)
    wanted, got = _envelope(sound.mean(axis=1), window), _envelope(out.mean(axis=1), window)
    gain = np.clip(wanted / np.maximum(got, wanted.max() * 0.05 + 1e-9), 0, 3)
    return np.clip(out * gain[:, None], -1, 1)


def censor_samples(samples: np.ndarray, offset: float, censor: list[tuple[TimeSpan, int]]) -> np.ndarray:
    result = samples.copy()
    fade = int(RATE * 0.01)
    for span, level in censor:
        a, b = max(0, int((span.start - offset) * RATE)), min(len(samples), int((span.end - offset) * RATE))
        if b - a < int(MIN_SPAN * RATE):
            middle, half = (a + b) // 2, int(MIN_SPAN * RATE / 2)
            a, b = max(0, middle - half), min(len(samples), middle + half)
        if b - a < fade * 4:
            continue
        mix = np.ones(b - a)
        mix[:fade], mix[-fade:] = np.linspace(0, 1, fade), np.linspace(1, 0, fade)
        result[a:b] = samples[a:b] * (1 - mix[:, None]) + scramble(samples[a:b], level) * mix[:, None]
    return result


def _write(path: Path, samples: np.ndarray) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())
    return path


def _widen(span: TimeSpan, by: float) -> TimeSpan:
    return TimeSpan(start=max(0.0, span.start - by), end=span.end + by)


def merge_hits(censor: list[tuple[TimeSpan, int]], hits: list[TimeSpan]) -> list[tuple[TimeSpan, int]]:
    """Мат всё ещё слышен: рядом с заменённым местом замена усиливается, в новом месте добавляется."""
    result = list(censor)
    for hit in hits:
        near = [i for i, (span, _) in enumerate(result) if hit.start < span.end + 0.25 and hit.end > span.start - 0.25]
        if near:
            for i in near:
                span, level = result[i]
                result[i] = (_widen(span, 0.05), level + 1)
        else:
            result.append((hit, 0))
    return sorted(result, key=lambda item: item[0].start)


def censored_audio(source: Path, start: float, end: float, censor: list[TimeSpan], target: Path,
                   listen: Callable[[Path], list[TimeSpan]] | None = None, passes: int = 6) -> tuple[Path, bool | None]:
    """Пишет WAV с дорожкой фрагмента [start, end], где мат неразборчив. Исходник не меняется.

    listen возвращает мат, который ещё слышен, во времени исходника. Каждая попытка делается заново из оригинала.
    Второе значение: мат больше не слышен (None, если не проверяли).
    """
    run_ffmpeg(["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(source), "-map", "0:a:0", "-vn",
                "-af", "aresample=48000:async=1:first_pts=0", "-ac", "2", "-c:a", "pcm_s16le", str(target)])
    with wave.open(str(target)) as w:
        raw = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    samples = raw.reshape(-1, 2).astype(np.float64) / 32768
    marks = [(span, 0) for span in censor]
    for attempt in range(passes if listen else 1):
        if marks or attempt == 0:
            _write(target, censor_samples(samples, start, marks))
        if listen is None:
            return target, None
        hits = listen(target)
        if not hits:
            return target, True
        marks = merge_hits(marks, hits)
    _write(target, censor_samples(samples, start, marks))
    return target, False
