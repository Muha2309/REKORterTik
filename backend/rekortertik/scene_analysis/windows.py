"""Поиск двух видеоокон видеочата на записи экрана.

Граница окна отличается от содержимого тем, что стоит на месте, пока картинка внутри меняется. Поэтому ищем
прямые линии, которые видны на большинстве кадров, и собираем из них пару прямоугольников.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from ..errors import RekorterError
from ..schemas import Area, ChatWindows, MediaInfo, Strict
from .visual import FaceDetector, grab_frame

LONG_SIDE = 960
EDGE = 5.0
Rect = tuple[int, int, int, int]  # x0, y0, x1, y1
Candidate = tuple[float, Rect]


class WindowSearch(Strict):
    windows: ChatWindows | None = None
    warning: str = ""


def load_frames(source: Path, media: MediaInfo, times: list[float], folder: Path) -> list[np.ndarray]:
    width = round(LONG_SIDE * min(1.0, media.width / media.height))

    def load(t: float) -> np.ndarray | None:
        try:
            return cv2.imdecode(np.fromfile(grab_frame(source, t, folder / f"{t:.2f}-{width}.jpg", width), np.uint8),
                                cv2.IMREAD_COLOR)
        except RekorterError:
            return None

    with ThreadPoolExecutor(4) as pool:
        frames = [f for f in pool.map(load, times) if f is not None]
    return [f for f in frames if f.shape == frames[0].shape]


def _lines(strength: np.ndarray, limit: int = 32) -> list[int]:
    """Номера столбцов, где много устойчивой границы. Для строк передаётся транспонированная карта."""
    support = (strength >= EDGE).sum(axis=0).astype(float) + strength.clip(0, 30).mean(axis=0) * 0.1
    found: list[int] = []
    for x in np.argsort(-support):
        if support[x] < strength.shape[0] * 0.15 or len(found) >= limit:
            break
        if all(abs(x - o) > 3 for o in found):
            found.append(int(x))
    return sorted(found)


def _edges(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Сила вертикальных и горизонтальных границ. stack: [кадры, высота, ширина] в оттенках серого."""
    _, h, w = stack.shape
    f = stack.astype(np.float32)
    dx: np.ndarray = np.zeros((h, w), np.float32)
    dy: np.ndarray = np.zeros((h, w), np.float32)
    # Медиана по кадрам: случайный предмет внутри окна границей не станет.
    dx[:, 1:] = np.median(np.abs(np.diff(f, axis=2)), axis=0)
    dy[1:, :] = np.median(np.abs(np.diff(f, axis=1)), axis=0)
    dx = cv2.dilate(dx, np.ones((1, 3), np.uint8))  # граница может лежать на соседнем столбце
    dy = cv2.dilate(dy, np.ones((3, 1), np.uint8))
    return dx, dy


def find_rects(stack: np.ndarray) -> list[Candidate]:
    """Прямоугольники с четырьмя устойчивыми сторонами."""
    _, h, w = stack.shape
    dx, dy = _edges(stack)
    sum_x = np.vstack([np.zeros((1, w)), np.cumsum(dx >= EDGE, axis=0)])
    sum_y = np.hstack([np.zeros((h, 1)), np.cumsum(dy >= EDGE, axis=1)])
    xs, ys = sorted({0, w, *_lines(dx)}), sorted({0, h, *_lines(dy.T)})

    def vertical(x: int, a: int, b: int) -> float:
        return 0.8 if x in (0, w) else (sum_x[b, x] - sum_x[a, x]) / (b - a)

    def horizontal(y: int, a: int, b: int) -> float:
        return 0.8 if y in (0, h) else (sum_y[y, b] - sum_y[y, a]) / (b - a)

    result = []
    for x0, x1 in combinations(xs, 2):
        if x1 - x0 < w * 0.15:
            continue
        for y0, y1 in combinations(ys, 2):
            if y1 - y0 < h * 0.15 or not 0.45 <= (x1 - x0) / (y1 - y0) <= 2.3 or (x1 - x0) * (y1 - y0) > w * h * 0.7:
                continue
            sides = [vertical(x0, y0, y1), vertical(x1, y0, y1), horizontal(y0, x0, x1), horizontal(y1, x0, x1)]
            if min(sides) >= 0.55:
                result.append((sum(sides) / 4, (x0, y0, x1, y1)))
    return result


def still_there(frames: list[np.ndarray], windows: ChatWindows, enough: float = 0.45) -> bool:
    """Стоят ли на этих кадрах те же окна: видны ли их границы."""
    if not frames:
        return False
    stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
    _, h, w = stack.shape
    dx, dy = _edges(stack)
    dx, dy = cv2.dilate(dx, np.ones((1, 7), np.uint8)), cv2.dilate(dy, np.ones((7, 1), np.uint8))
    for a in (windows.own, windows.guest):
        x0, x1 = round(a.x * w), min(w - 1, round((a.x + a.w) * w))
        y0, y1 = round(a.y * h), min(h - 1, round((a.y + a.h) * h))
        sides = [float((line >= EDGE).mean()) for at, line in (
            (x0 > 4, dx[y0:y1, x0]), (x1 < w - 5, dx[y0:y1, x1]), (y0 > 4, dy[y0, x0:x1]), (y1 < h - 5, dy[y1, x0:x1])) if at]
        if sides and min(sides) < enough:
            return False
    return True


def _share(rect: Rect, mask: np.ndarray) -> float:
    x0, y0, x1, y1 = rect
    return float(mask[y0:y1, x0:x1].mean())


def _unique(rects: list[Candidate], near: int = 5) -> list[Candidate]:
    """Почти одинаковые рамки (двойные линии, скругления) сводятся к лучшей из них."""
    kept: list[Candidate] = []
    for item in sorted(rects, reverse=True):
        if all(max(abs(a - b) for a, b in zip(item[1], other[1], strict=True)) > near for other in kept):
            kept.append(item)
    return kept


def _has_dead_margin(rect: Rect, lively: list[Rect], total: np.ndarray) -> bool:
    """Внутри рамки есть окно поменьше, где движется всё, а вокруг него всё неподвижно: лишнее это кнопки сайта.

    Тихую стену у автора так не отрезать: судим только по окнам, где движется почти вся картинка.
    """
    def moving(r: Rect) -> float:
        x0, y0, x1, y1 = r
        return float(total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0])

    def size(r: Rect) -> int:
        return (r[2] - r[0]) * (r[3] - r[1])

    for o in lively:
        extra = size(rect) - size(o)
        if extra > size(o) * 0.04 and rect[0] - 5 <= o[0] and rect[1] - 5 <= o[1] and rect[2] + 5 >= o[2] \
                and rect[3] + 5 >= o[3] and (moving(rect) - moving(o)) / extra < 0.3:
            return True
    return False


def find_pair(frames: list[np.ndarray], faces: list[list[tuple[float, float]]]) -> tuple[Rect, Rect] | None:
    """faces: центры лиц по кадрам, в пикселях. Без лиц в обоих окнах это не видеочат."""
    stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
    _, h, w = stack.shape
    alive = np.abs(stack.astype(np.int16) - np.median(stack, axis=0).astype(np.int16)).mean(axis=0) > 1.5

    def leaks(rect: Rect) -> list[float]:
        """По сторонам: доля движущейся картинки сразу за рамкой. У настоящего окна снаружи неподвижный сайт."""
        x0, y0, x1, y1 = rect
        strips = [alive[y0:y1, max(0, x0 - 8):max(0, x0 - 3)], alive[max(0, y0 - 8):max(0, y0 - 3), x0:x1],
                  alive[y0:y1, x1 + 3:x1 + 8], alive[y1 + 3:y1 + 8, x0:x1]]
        return [float(s.mean()) if s.size else 0.0 for s in strips]

    def seen(rect: Rect) -> float:
        x0, y0, x1, y1 = rect
        return sum(any(x0 < x < x1 and y0 < y < y1 for x, y in group) for group in faces) / max(1, len(faces))

    rects: list[Candidate] = []
    for score, rect in find_rects(stack):
        present, moving = seen(rect), _share(rect, alive)
        if present >= 0.25 and moving >= 0.04:  # у автора за кадром может двигаться только он сам
            rects.append((score + 0.5 * moving + 0.3 * present, rect))
    rects = _unique(rects)
    lively = [r for _, r in rects if _share(r, alive) >= 0.6]
    total = cv2.integral(alive.astype(np.uint8))
    rects = [item for item in rects if not _has_dead_margin(item[1], lively, total)][:400]
    outside = {r: leaks(r) for _, r in rects}
    best: tuple[float, Rect, Rect] | None = None
    for (sa, a), (sb, b) in combinations(rects, 2):
        if min(a[2], b[2]) - max(a[0], b[0]) > 4 and min(a[3], b[3]) - max(a[1], b[1]) > 4:
            continue  # пересекаются
        area_a, area_b = [(r[2] - r[0]) * (r[3] - r[1]) for r in (a, b)]
        if max(area_a, area_b) > 3 * min(area_a, area_b):
            continue
        beside = max(abs(a[1] - b[1]), abs(a[3] - b[3])) / h
        above = max(abs(a[0] - b[0]), abs(a[2] - b[2])) / w
        aligned = min(beside, above)
        if aligned > 0.12:
            continue
        leak = 0.0
        for one, two in ((a, b), (b, a)):
            # За общей стороной двух соседних окон движется второе окно, это не ошибка.
            shared = [abs(one[k] - two[(k + 2) % 4]) < 12 and (beside if k in (0, 2) else above) <= 0.12 for k in range(4)]
            leak += sum(v for v, skip in zip(outside[one], shared, strict=True) if not skip) / 4
        # Большое окно лучше рамки внутри него, ровный ряд лучше случайной пары.
        score = sa + sb + 1.2 * ((area_a + area_b) / (w * h)) ** 0.5 - 2 * aligned - 1.5 * leak \
            - 0.4 * abs(np.log(area_a / area_b))
        if best is None or score > best[0]:
            best = score, a, b
    return (best[1], best[2]) if best else None


def _stability(stack: np.ndarray, rect: Rect) -> float:
    """Насколько меняется окно за всю запись. У автора камера стоит, а собеседники и их комнаты меняются."""
    x0, y0, x1, y1 = rect
    small = np.stack([cv2.resize(f[y0:y1, x0:x1], (24, 24), interpolation=cv2.INTER_AREA) for f in stack]).astype(float)
    return float(np.median(np.abs(small - np.median(small, axis=0))))


def _area(rect: Rect, w: int, h: int) -> Area:
    """Чуть внутрь, чтобы в ролик не попала рамка сайта."""
    pad = 2
    x0, y0, x1, y1 = rect[0] + pad, rect[1] + pad, rect[2] - pad, rect[3] - pad
    return Area(x=round(x0 / w, 4), y=round(y0 / h, 4), w=round((x1 - x0) / w, 4), h=round((y1 - y0) / h, 4))


def detect_windows(frames: list[np.ndarray], own_near: Area | None = None) -> ChatWindows | None:
    if len(frames) < 6:
        return None
    h, w = frames[0].shape[:2]
    detector = FaceDetector(w, h)
    faces = [[(b.cx * w, b.cy * h) for b in detector.find(f)] for f in frames]
    pair = find_pair(frames, faces)
    if pair is None:
        return None
    if own_near:
        cx, cy = (own_near.x + own_near.w / 2) * w, (own_near.y + own_near.h / 2) * h
        pair_sorted = sorted(pair, key=lambda r: abs((r[0] + r[2]) / 2 - cx) + abs((r[1] + r[3]) / 2 - cy))
    else:
        small = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
        pair_sorted = sorted(pair, key=lambda r: _stability(small, r))
    return ChatWindows(own=_area(pair_sorted[0], w, h), guest=_area(pair_sorted[1], w, h))


def _own_side(w: ChatWindows) -> tuple[bool, bool]:
    return w.own.x + w.own.w / 2 > w.guest.x + w.guest.w / 2 + 0.1, w.own.y + w.own.h / 2 > w.guest.y + w.guest.h / 2 + 0.1


def _sides(a: Area) -> tuple[float, float, float, float]:
    return a.x, a.y, a.x + a.w, a.y + a.h


def _trims(small: ChatWindows, big: ChatWindows) -> bool:
    """Та же пара окон, у которой с одной и той же стороны отрезана лишняя полоса.

    Мебель в одном окне так не сработает: у второго окна граница при этом не сдвинется.
    """
    moved = []
    for a, b in ((small.own, big.own), (small.guest, big.guest)):
        inward = [(q - p) * (1 if k < 2 else -1) for k, (p, q) in enumerate(zip(_sides(b), _sides(a), strict=True))]
        changed = [k for k, v in enumerate(inward) if abs(v) > 0.012]
        if len(changed) != 1 or inward[changed[0]] < 0:
            return False
        moved.append((changed[0], round(_sides(a)[changed[0]], 3)))
    return moved[0][0] == moved[1][0] and abs(moved[0][1] - moved[1][1]) < 0.02


def detect_recording(frames: list[np.ndarray], part: int = 12) -> ChatWindows | None:
    """Окна по кадрам всей записи. Если их размер менялся, ищет по частям и верит большинству, чьё окно где."""
    found = detect_windows(frames)
    if len(frames) < part:
        return found
    # Из кадров с разным размером окон может сложиться рамка, которой нет ни на одном из них.
    if found and sum(still_there([f], found, enough=0.2) for f in frames) >= 0.7 * len(frames):
        whole = found
    else:
        whole = None
    parts = [detect_windows(frames[i:i + part]) for i in range(0, len(frames) - part // 2, part // 2)]
    some = [p for p in parts if p]
    if whole:
        # Раньше на месте кнопок могло стоять окно, тогда по всей записи полоса кнопок кажется живой.
        trimmed = [p for p in some if _trims(p, whole) and _own_side(p) == _own_side(whole)]
        agree = [p for p in some if _distance(p.own, whole.own) + _distance(p.guest, whole.guest) < 0.02]
        return trimmed[-1] if len(trimmed) >= max(2, len(agree)) else whole
    if not some:
        return None
    sides = [_own_side(p) for p in some]
    common = max(set(sides), key=sides.count)
    return next(p for p, side in zip(some, sides, strict=True) if side == common)


def _distance(a: Area, b: Area) -> float:
    return abs(a.x + a.w / 2 - b.x - b.w / 2) + abs(a.y + a.h / 2 - b.y - b.h / 2)


def check_clip(frames: list[np.ndarray], whole: ChatWindows) -> WindowSearch:
    """Окна для одного момента и предупреждение, если собеседник может оказаться не закрыт."""
    # Общие окна надёжнее: за короткий момент и неподвижный шкаф выглядит рамкой.
    local = detect_windows(frames, own_near=whole.own)
    windows = whole if still_there(frames, whole) and not (local and _trims(local, whole)) else local
    if windows is None:
        return WindowSearch(warning="В этом моменте видеочат не найден, лица не размыты. "
                                    "Проверьте клип или укажите окна вручную.")
    if windows is not whole and _distance(windows.own, whole.own) > 0.5 * _distance(windows.guest, whole.own):
        return WindowSearch(windows=windows, warning="Окна видеочата в этом моменте стоят иначе, чем в остальной записи. "
                                                     "Проверьте, что размыт именно собеседник.")
    gone = [not still_there([f], windows, enough=0.2) for f in frames]
    if any(a and b for a, b in zip(gone, gone[1:], strict=False)):
        return WindowSearch(windows=windows, warning="Окна видеочата двигаются или пропадают внутри момента. "
                                                     "Проверьте размытие.")
    return WindowSearch(windows=windows)


def spread(start: float, end: float, count: int) -> list[float]:
    step = (end - start) / count
    return [round(start + step * (i + 0.5), 2) for i in range(count)]
