"""Маска лиц собеседника для размытия. Если лицо не найдено, закрывается всё окно, а не ничего."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from ..errors import RekorterError
from ..proc import Progress, no_progress
from ..schemas import Area, MediaInfo
from .visual import FaceDetector

MASK_FPS = 10
MASK_SIZE = (160, 120)


def draw_mask(faces: list[list[tuple[float, float, float, float]]], reach: int = 3) -> np.ndarray:
    """faces: по кадрам (центр x, центр y, ширина, высота) в долях окна. Белое размывается."""
    width, height = MASK_SIZE
    frames = np.full((len(faces), height, width), 255, np.uint8)
    for i in range(len(faces)):
        near = faces[max(0, i - reach): i + reach + 1]  # лицо движется между кадрами: берём и соседние положения
        if not any(near):
            continue
        mask = np.zeros((height, width), np.uint8)
        for cx, cy, w, h in (box for group in near for box in group):
            axes = (max(3, round(w * width * 0.95)), max(3, round(h * height * 0.9)))
            cv2.ellipse(mask, (round(cx * width), round(cy * height)), axes, 0, 0, 360, 255, -1)
        frames[i] = mask
    return frames


def write_face_mask(source: Path, media: MediaInfo, start: float, end: float, area: Area, target: Path,
                    progress: Progress = no_progress) -> Path:
    width = 640
    height = max(64, round(width * area.h * media.height / (area.w * media.width) / 2) * 2)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(source),
           "-map", "0:v:0", "-an", "-vf",
           f"fps={MASK_FPS},crop=iw*{area.w}:ih*{area.h}:iw*{area.x}:ih*{area.y},scale={width}:{height}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    detector = FaceDetector(width, height, threshold=0.45)
    faces: list[list[tuple[float, float, float, float]]] = []
    size = width * height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    try:
        while len(raw := proc.stdout.read(size)) == size:
            found = detector.find(np.frombuffer(raw, np.uint8).reshape(height, width, 3))
            faces.append([(b.cx, b.cy, b.w, b.h) for b in found])
            progress(min(1.0, len(faces) / MASK_FPS / max(0.1, end - start)))
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    if not faces:
        raise RekorterError("Не удалось прочитать окно собеседника для размытия")
    masks = draw_mask(faces)
    tail = np.full((MASK_FPS, *masks.shape[1:]), 255, np.uint8)  # запас в конце: лишний кадр не останется без размытия
    target.write_bytes(np.concatenate([masks, tail]).tobytes())
    return target
