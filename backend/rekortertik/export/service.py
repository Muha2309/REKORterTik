"""Экспорт: папка на каждый ролик, подписи и субтитры рядом с видео, существующие файлы не перезаписываются."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from ..cache.store import atomic_write
from ..ingestion.service import safe_name
from ..schemas import EditPlan
from ..subtitle_engine import build_srt


def export_path(root: Path, video_title: str, video_id: str, plan: EditPlan) -> Path:
    folder = root / f"{safe_name(video_title)[:60].strip(' .')}-{video_id[:6]}" / plan.platform.value
    stamp = f"{int(plan.start_time) // 60:02d}m{int(plan.start_time) % 60:02d}s"
    name = f"{stamp}-{safe_name(plan.title or 'clip')[:50].strip(' .')}"
    path = folder / f"{name}.{plan.output.container}"
    n = 2
    while path.exists():
        path = folder / f"{name} ({n}).{plan.output.container}"
        n += 1
    return path


def write_sidecars(video: Path, plan: EditPlan) -> None:
    tags = " ".join(f"#{t.lstrip('#')}" for t in plan.hashtags)
    text = "\n".join(filter(None, [f"Название: {plan.title}", f"Обложка: {plan.cover_text}", "", plan.caption, tags]))
    atomic_write(video.with_suffix(".txt"), text + "\n")
    if plan.words:
        atomic_write(video.with_suffix(".srt"), build_srt(plan))


def _cell(value: object) -> object:
    """Название ролика приходит извне: не даём таблице принять его за формулу."""
    return f"'{value}" if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t") else value


def report_csv(rows: list[dict[str, object]]) -> str:
    out = io.StringIO()
    if rows:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: _cell(v) for k, v in row.items()} for row in rows)
    return "\ufeff" + out.getvalue()
