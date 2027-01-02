"""Кадрирование: держит лицо в кадре, а интерфейс и широкий текст показывает целиком."""

from __future__ import annotations

from typing import Literal

import numpy as np

from ..schemas import (
    Area,
    Box,
    ChatPlan,
    ChatWindows,
    ClipFormat,
    CropShot,
    FrameFaces,
    LayoutMode,
    MediaInfo,
    TrackPoint,
    VideoAnalysis,
)

CUT_ZOOM = 1.08


def main_faces(analysis: VideoAnalysis, start: float, end: float) -> list[list[Box]]:
    """Лица внутри отрезка (или ближайшие к нему при редкой выборке), без одиночных ложных срабатываний."""
    step = analysis.visual.sample_interval
    near = [f for f in analysis.visual.faces if start - step <= f.t <= end + step]
    inside = [f for f in near if start <= f.t <= end] or near
    result = []
    for frame in inside:
        faces = [b for b in frame.faces if len(near) < 3 or any(
            abs(o.cx - b.cx) < 0.15 and abs(o.cy - b.cy) < 0.2
            for other in near if other is not frame for o in other.faces)]
        if faces:
            result.append(faces)
    return result


def choose_layout(analysis: VideoAnalysis, start: float, end: float, requested: LayoutMode,
                  target_ratio: float) -> tuple[LayoutMode, float, float]:
    """Возвращает режим и точку фокуса для отрезка без склеек."""
    media = analysis.media
    crop_share = min(1.0, target_ratio / (media.width / media.height))  # доля ширины, которая попадёт в кадр
    faces = main_faces(analysis, start, end)
    largest = [max(group, key=lambda b: b.h) for group in faces]
    focus_x = float(np.median([b.cx for b in largest])) if largest else 0.5
    focus_y = float(np.median([b.cy for b in largest])) if largest else 0.5
    if requested == LayoutMode.center:
        return LayoutMode.center, 0.5, 0.5
    if requested == LayoutMode.split:
        return (LayoutMode.split if media.width > media.height else LayoutMode.center), focus_x, focus_y
    if requested == LayoutMode.fit_blur:
        return LayoutMode.fit_blur, 0.5, 0.5
    if requested == LayoutMode.face:
        return (LayoutMode.face if largest else LayoutMode.center), focus_x, focus_y

    if crop_share > 0.95:
        return LayoutMode.center, 0.5, 0.5
    texts = [t for t in analysis.visual.texts if start - 5 <= t.t <= end + 5]
    important_text = any(t.box.w > crop_share * 0.9 for t in texts) or len(texts) >= 6
    if not largest or important_text:
        return LayoutMode.fit_blur, 0.5, 0.5  # без лица нельзя понять, что важно, поэтому кадр не режем
    # Все крупные лица должны поместиться целиком, иначе показываем весь кадр.
    biggest = max(b.h for b in largest)
    spans = [(min(b.x for b in big), max(b.x + b.w for b in big))
             for group in faces if (big := [b for b in group if b.h > biggest * 0.5])]
    if float(np.median([right - left for left, right in spans])) > crop_share * 0.96:
        return LayoutMode.fit_blur, 0.5, 0.5
    if float(np.median([len(group) for group in faces])) > 1:  # несколько людей: центр между ними
        focus_x = float(np.median([(left + right) / 2 for left, right in spans]))
    return LayoutMode.face, float(np.clip(focus_x, 0, 1)), focus_y


def plan_chat(windows: ChatWindows, blur: Literal["window", "face", "off"], faces: list[FrameFaces],
              media: MediaInfo) -> ChatPlan:
    """Наводит камеру внутри окон так, чтобы поместились все, кто сидит у автора."""
    def people(area: Area) -> list[Box]:
        return [Box(x=(b.x - area.x) / area.w, y=(b.y - area.y) / area.h, w=b.w / area.w, h=b.h / area.h)
                for f in faces for b in f.faces
                if area.x < b.cx < area.x + area.w and area.y < b.cy < area.y + area.h]

    own, guest = people(windows.own), people(windows.guest)
    plan = ChatPlan(windows=windows, blur=blur)
    if guest:
        plan.guest_x = float(np.clip(np.median([b.cx for b in guest]), 0, 1))
    if own:
        left, right = (float(np.clip(np.percentile([b.x for b in own], 8), 0, 1)),
                       float(np.clip(np.percentile([b.x + b.w for b in own], 92), 0, 1)))
        share = min(1.0, 9 / 8 / (windows.own.w * media.width / (windows.own.h * media.height)))
        plan.own_x = (left + right) / 2
        plan.own_y = float(np.clip(np.median([b.cy for b in own]), 0, 1))
        plan.own_fit = right - left > share / CUT_ZOOM
    return plan


def camera_track(faces: list[FrameFaces], start: float, end: float, focus_x: float,
                 crop_share: float) -> list[TrackPoint]:
    """Плавный путь камеры за главным лицом. Пока лицо почти на месте, камера стоит."""
    times, xs = [], []
    last = focus_x
    for frame in faces:
        if start <= frame.t <= end:
            # Держимся за того же человека: близость к прошлой точке важнее размера лица.
            best = max(frame.faces, key=lambda b: b.h - 1.5 * abs(b.cx - last))
            last = best.cx
            times.append(frame.t - start)
            xs.append(best.cx)
    if len(xs) < 3:
        return []
    path = np.array([np.median(xs[max(0, i - 2): i + 3]) for i in range(len(xs))])  # убираем одиночные выбросы
    dead = crop_share * 0.12
    if path.max() - path.min() <= dead * 2:
        return []
    grid = np.arange(0, end - start + 0.25, 0.25)
    wanted = np.interp(grid, times, path)
    held = [float(wanted[0])]
    for x in wanted[1:]:  # мёртвая зона гасит дрожание
        held.append(float(np.clip(held[-1], x - dead, x + dead)))
    pad = np.pad(held, 2, mode="edge")
    smooth = np.convolve(pad, np.ones(5) / 5, mode="valid")
    points = [TrackPoint(t=round(float(t), 2), x=round(float(np.clip(x, 0, 1)), 4))
              for t, x in zip(grid, smooth, strict=True)]
    # Точки на прямых участках не нужны.
    result = [points[0]]
    for prev, cur, nxt in zip(points, points[1:], points[2:], strict=False):
        if abs((prev.x + nxt.x) / 2 - cur.x) > 0.0008:
            result.append(cur)
    result.append(points[-1])
    return result[:200]


def build_shots(analysis: VideoAnalysis, keep: list[tuple[float, float]], cuts: list[float], requested: LayoutMode,
                fmt: ClipFormat, zoom_cuts: bool, dense: list[FrameFaces] | None = None,
                chat: ChatPlan | None = None) -> list[CropShot]:
    ratio = 9 / 16 if fmt == ClipFormat.vertical else 16 / 9
    shots: list[CropShot] = []
    for index, (start, end) in enumerate(keep):
        inner = [start]
        for cut in cuts:
            if inner[-1] + 0.25 < cut < end - 0.25:
                inner.append(cut)
        inner.append(end)
        for a, b in zip(inner, inner[1:], strict=False):
            if chat and fmt == ClipFormat.vertical and requested in (LayoutMode.auto, LayoutMode.chat):
                shots.append(CropShot(start=round(a, 3), end=round(b, 3), layout=LayoutMode.chat,
                                      zoom=CUT_ZOOM if zoom_cuts and index % 2 and not chat.own_fit else 1.0))
                continue
            if fmt == ClipFormat.horizontal:
                same = abs(analysis.media.width / analysis.media.height - ratio) < 0.1
                layout, x, y = (LayoutMode.center if same else LayoutMode.fit_blur), 0.5, 0.5
            else:
                # Видеочат выбран, но окна не найдены: решаем как обычно.
                wanted = LayoutMode.auto if requested == LayoutMode.chat else requested
                layout, x, y = choose_layout(analysis, a, b, wanted, ratio)
            # Лёгкий наезд через одну склейку делает вырезанную паузу похожей на смену плана.
            zoom = CUT_ZOOM if zoom_cuts and index % 2 and layout == LayoutMode.face else 1.0
            share = min(1.0, ratio / (analysis.media.width / analysis.media.height)) / zoom
            track = camera_track(dense or [], a, b, x, share) if layout in (LayoutMode.face, LayoutMode.split) else []
            shots.append(CropShot(start=round(a, 3), end=round(b, 3), layout=layout,
                                  focus_x=round(float(np.clip(x, 0, 1)), 4),
                                  focus_y=round(float(np.clip(y, 0, 1)), 4), zoom=zoom, track=track))
    return shots
