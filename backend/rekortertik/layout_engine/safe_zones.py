"""Области, которые не закрывают кнопки и подписи площадок. Значения приблизительные, в долях кадра."""

from __future__ import annotations

from dataclasses import dataclass

from ..schemas import ClipFormat, OutputSettings, Platform


@dataclass(frozen=True)
class SafeZone:
    top: float
    bottom: float
    left: float
    right: float


SAFE_ZONES: dict[Platform, SafeZone] = {
    Platform.tiktok: SafeZone(0.10, 0.22, 0.06, 0.14),
    Platform.reels: SafeZone(0.12, 0.22, 0.06, 0.13),
    Platform.shorts: SafeZone(0.10, 0.20, 0.06, 0.14),
    Platform.youtube: SafeZone(0.05, 0.08, 0.05, 0.05),
}


def frame_size(fmt: ClipFormat, output: OutputSettings) -> tuple[int, int]:
    long = output.height
    short = round(long * 9 / 16 / 2) * 2
    return (short, long) if fmt == ClipFormat.vertical else (long, short)
