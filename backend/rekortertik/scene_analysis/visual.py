"""Анализ картинки на уменьшенной копии кадра: лица, движение, склейки, текст на экране."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from ..cache import CacheStore
from ..errors import RekorterError
from ..monitoring.system import cuda_available
from ..proc import Progress, run_ffmpeg
from ..schemas import Box, EventKind, FrameFaces, MediaInfo, ScreenText, TimelineEvent, VisualAnalysis

ANALYSIS_WIDTH = 640
PART_SECONDS = 300.0
SAMPLE_FPS = {"fast": 0.5, "balanced": 1.0, "thorough": 3.0}


FACE_MODEL = Path(__file__).parent.parent / "assets" / "face_detection_yunet_2023mar.onnx"


class FaceDetector:
    """YuNet из OpenCV Zoo. Видит и наклонённые, и повёрнутые лица; работает на CPU."""

    def __init__(self, width: int, height: int, threshold: float = 0.7):
        self.size = (width, height)
        self.net = cv2.FaceDetectorYN.create(str(FACE_MODEL), "", self.size, score_threshold=threshold)

    def find(self, bgr: np.ndarray) -> list[Box]:
        _, found = self.net.detect(bgr)
        w, h = self.size
        boxes = []
        for x, y, fw, fh in (found[:, :4] if found is not None else []):
            x0, y0, x1, y1 = max(0, x / w), max(0, y / h), min(1, (x + fw) / w), min(1, (y + fh) / h)
            if y1 - y0 >= 0.05 and x1 > x0:
                boxes.append(Box(x=float(x0), y=float(y0), w=float(x1 - x0), h=float(y1 - y0)))
        return boxes


def _frame_size(media: MediaInfo) -> tuple[int, int]:
    width = min(ANALYSIS_WIDTH, media.width // 2 * 2)
    return width, max(2, round(width * media.height / media.width / 2) * 2)


def _analyze_part(source: Path, media: MediaInfo, start: float, end: float, fps: float, fast: bool,
                  progress: Progress) -> VisualAnalysis:
    width, height = _frame_size(media)
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if cuda_available():
        cmd += ["-hwaccel", "cuda"]
    if fast:
        cmd += ["-skip_frame", "nokey"]
    cmd += ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(source), "-map", "0:v:0", "-an",
            "-vf", f"fps={fps},scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    detector = FaceDetector(width, height)
    result = VisualAnalysis(sample_interval=1 / fps)
    previous: np.ndarray | None = None
    prev_hist: np.ndarray | None = None
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    index = 0
    try:
        while len(raw := proc.stdout.read(width * height * 3)) == width * height * 3:
            t = start + index / fps
            frame = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            hist = cv2.calcHist([gray], [0], None, [32], [0, 256]).ravel() / gray.size
            if previous is not None and prev_hist is not None:
                diff = float(np.abs(small - previous).mean() / 255)
                result.motion.append(round(diff, 4))
                if diff > 0.12 and float(np.abs(hist - prev_hist).sum()) > 0.45:
                    result.events.append(TimelineEvent(kind=EventKind.scene_cut, start=round(t, 2), end=round(t, 2),
                                                       strength=min(1.0, diff * 3)))
            else:
                result.motion.append(0.0)
            previous, prev_hist = small, hist
            faces = detector.find(frame)
            if faces:
                result.faces.append(FrameFaces(t=round(t, 2), faces=faces))
            index += 1
            progress((t - start) / max(0.1, end - start))
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    if index == 0 and end - start > 2:
        raise RekorterError("Не удалось декодировать кадры видео")
    return result


def analyze_visual(source: Path, media: MediaInfo, speed: str, cache: CacheStore, key: str, threads: int,
                   progress: Progress) -> VisualAnalysis:
    """Длинное видео делится на части, которые считаются параллельно и кэшируются по отдельности."""
    fps = SAMPLE_FPS[speed]
    count = max(1, round(media.duration / PART_SECONDS))
    bounds = [media.duration * i / count for i in range(count + 1)]
    done = [0.0] * count

    def work(i: int) -> VisualAnalysis:
        params: dict[str, Any] = {"v": 3, "fps": fps, "part": i, "count": count}

        def report(p: float) -> None:
            done[i] = p
            progress(sum(done) / count)

        part = cache.get_or_compute(key, "visual", params, VisualAnalysis, lambda: _analyze_part(
            source, media, bounds[i], bounds[i + 1], fps, speed == "fast", report))
        report(1.0)
        return part

    with ThreadPoolExecutor(max(1, min(threads, count))) as pool:
        futures = [pool.submit(work, i) for i in range(count)]
        try:
            parts = [f.result() for f in futures]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return VisualAnalysis(sample_interval=1 / fps, motion=[m for p in parts for m in p.motion],
                          faces=[f for p in parts for f in p.faces], events=[e for p in parts for e in p.events])


def grab_frame(source: Path, t: float, target: Path, width: int = 1280) -> Path:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{uuid4().hex}{target.suffix}")
        run_ffmpeg(["-ss", f"{max(0, t):.3f}", "-i", str(source), "-frames:v", "1", "-vf",
                    f"scale='min({width},iw)':-2", "-q:v", "3", "-f", "image2", "-update", "1", str(tmp)])
        if not tmp.exists():
            raise RekorterError("Не удалось извлечь кадр")
        tmp.replace(target)
    return target


def dense_faces(source: Path, media: MediaInfo, start: float, end: float, fps: float = 6) -> list[FrameFaces]:
    """Частая выборка лиц внутри выбранного момента: по ней камера следует за человеком."""
    return _analyze_part(source, media, start, end, fps, False, lambda _: None).faces


def exact_cuts(source: Path, start: float, end: float) -> list[float]:
    """Точные моменты склеек внутри фрагмента, чтобы кадрирование менялось ровно на них."""
    log = run_ffmpeg(["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(source), "-an",
                      "-vf", "scale=320:-2,scdet=threshold=12", "-f", "null", "-"])
    cuts = []
    for line in log.splitlines():
        if "lavfi.scd.time:" in line:
            t = start + float(line.rsplit("lavfi.scd.time:", 1)[1].split()[0])
            if start + 0.2 < t < end - 0.2:
                cuts.append(round(t, 3))
    return cuts


def read_screen_text(image: Path, t: float, languages: str = "rus+eng") -> list[ScreenText]:
    """OCR через Tesseract. Если он не установлен, просто возвращает пустой список."""
    try:
        run = subprocess.run(["tesseract", str(image), "stdout", "-l", languages, "--psm", "11", "tsv"],
                             capture_output=True, text=True, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    if run.returncode != 0:
        return read_screen_text(image, t, "eng") if languages != "eng" else []
    rows = [line.split("\t") for line in run.stdout.splitlines()[1:]]
    page = next(((int(r[8]), int(r[9])) for r in rows if len(r) >= 12 and r[0] == "1"), None)
    if not page:
        return []
    lines: dict[tuple[str, ...], list[list[str]]] = {}
    for r in rows:
        if len(r) >= 12 and float(r[10]) >= 65 and sum(c.isalnum() for c in r[11]) >= 2:
            lines.setdefault(tuple(r[2:5]), []).append(r)
    result = []
    for words in lines.values():
        x0 = min(int(w[6]) for w in words) / page[0]
        y0 = min(int(w[7]) for w in words) / page[1]
        x1 = max(int(w[6]) + int(w[8]) for w in words) / page[0]
        y1 = max(int(w[7]) + int(w[9]) for w in words) / page[1]
        result.append(ScreenText(t=round(t, 2), text=" ".join(w[11] for w in words),
                                 box=Box(x=x0, y=y0, w=x1 - x0, h=y1 - y0)))
    return result
