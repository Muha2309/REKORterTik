"""Проверка готового файла: полностью декодируем его и сверяем с планом."""

from __future__ import annotations

import re
from pathlib import Path

from ..errors import RekorterError
from ..ingestion.service import probe
from ..layout_engine import frame_size
from ..proc import run_ffmpeg
from ..schemas import EditPlan, QualityCheckItem, QualityReport
from .render import shot_frames


def check_file(path: Path, plan: EditPlan, source_has_audio: bool) -> QualityReport:
    checks: list[QualityCheckItem] = []

    def add(name: str, passed: bool, detail: str, critical: bool = True) -> None:
        checks.append(QualityCheckItem(name=name, passed=passed, detail=detail, critical=critical))

    try:
        info = probe(path)
    except RekorterError as exc:
        add("Файл читается", False, str(exc))
        return QualityReport(passed=False, checks=checks)
    expected = sum(shot_frames(s, plan.output.fps) for s in plan.shots) / plan.output.fps
    size = frame_size(plan.format, plan.output)
    add("Размер кадра", (info.width, info.height) == size, f"{info.width}×{info.height}")
    add("Длительность", abs(info.duration - expected) < 0.25, f"{info.duration:.2f} с, по плану {expected:.2f} с")
    add("Кодек", info.video_codec == plan.output.codec.replace("h265", "hevc"), info.video_codec)
    add("Звуковая дорожка", info.has_audio, info.audio_tracks[0].codec if info.has_audio else "нет")
    try:
        log = run_ffmpeg(["-xerror", "-i", str(path), "-vf", "blackdetect=d=0.5:pix_th=0.08",
                          "-af", "silencedetect=n=-50dB:d=2,ebur128", "-f", "null", "-"])
    except RekorterError as exc:
        add("Декодирование", False, str(exc))
        return QualityReport(passed=False, checks=checks)
    add("Декодирование", True, "без ошибок")
    black = sum(float(x) for x in re.findall(r"black_duration:([\d.]+)", log))
    add("Чёрный экран", black < info.duration * 0.3, f"{black:.1f} с", critical=False)
    if source_has_audio:
        silent = sum(float(x) for x in re.findall(r"silence_duration: ([\d.]+)", log))
        add("Тишина", silent < info.duration * 0.5, f"{silent:.1f} с", critical=False)
        levels = re.findall(r"I:\s+(-?[\d.]+) LUFS", log)
        if levels and plan.audio.normalize and not plan.audio.music_file:
            target = plan.audio.target_lufs + plan.audio.volume_db
            add("Громкость", abs(float(levels[-1]) - target) <= 3, f"{levels[-1]} LUFS, цель {target:g}", critical=False)
    return QualityReport(passed=all(c.passed for c in checks if c.critical), checks=checks)
