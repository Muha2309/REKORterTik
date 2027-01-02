"""Субтитры ASS: группы по несколько слов, подсветка произносимого слова, безопасные зоны."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from functools import lru_cache

from PIL import ImageFont

from ..layout_engine.safe_zones import SAFE_ZONES, frame_size
from ..schemas import CropShot, EditPlan, LayoutMode, SubtitleStyle, Word

FONTS = ["Inter", "Montserrat", "Open Sans", "Roboto", "DejaVu Sans"]


@dataclass(frozen=True)
class Group:
    start: float
    end: float
    words: tuple[Word, ...]


def map_words(words: list[Word], shots: list[CropShot]) -> list[Word]:
    """Переносит слова со времени исходника на время готового клипа, где часть пауз уже вырезана."""
    result: list[Word] = []
    for word in words:
        offset = 0.0
        middle = (word.start + word.end) / 2
        for shot in shots:
            if shot.start <= middle < shot.end:
                start = offset + max(0.0, word.start - shot.start)
                end = offset + min(shot.end, word.end) - shot.start
                if result:
                    start = max(start, result[-1].start + 0.01)
                result.append(word.model_copy(update={"start": round(start, 3), "end": round(max(end, start + 0.05), 3)}))
                break
            offset += shot.end - shot.start
    return result


@lru_cache
def font_file(family: str) -> str | None:
    try:
        run = subprocess.run(["fc-match", "-f", "%{file}", f"{family}:bold"], capture_output=True, text=True, timeout=10)
        return run.stdout.strip() or None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


@lru_cache(maxsize=64)
def _font(family: str, size: int) -> ImageFont.FreeTypeFont | None:
    path = font_file(family)
    try:
        return ImageFont.truetype(path, size) if path else None
    except OSError:
        return None


def text_width(text: str, family: str, size: int) -> float:
    font = _font(family, size)
    return float(font.getlength(text)) if font else len(text) * size * 0.62


def group_words(words: list[Word], style: SubtitleStyle, max_width: float, size: int, total: float) -> list[Group]:
    groups: list[list[Word]] = []
    for word in words:
        if groups:
            last = groups[-1]
            line = " ".join(w.text for w in [*last, word])
            shown = line.upper() if style.uppercase else line
            if (len(last) < style.max_words and word.start - last[-1].end < 0.6
                    and not last[-1].text.endswith((".", "!", "?", "…"))
                    and text_width(shown, style.font, size) <= max_width):
                last.append(word)
                continue
        groups.append([word])
    result = []
    for i, g in enumerate(groups):
        limit = groups[i + 1][0].start if i + 1 < len(groups) else total
        end = min(max(g[-1].end + 0.35, g[0].start + 0.4), limit)
        if end > g[0].start:
            result.append(Group(g[0].start, end, tuple(g)))
    return result


def wrap(text: str, family: str, size: int, max_width: float, max_lines: int) -> tuple[list[str], int]:
    """Подбирает перенос и кегль так, чтобы текст гарантированно влез в безопасную зону."""
    while True:
        lines: list[str] = []
        for word in text.split():
            joined = f"{lines[-1]} {word}" if lines else word
            if lines and text_width(joined, family, size) <= max_width:
                lines[-1] = joined
            else:
                lines.append(word)
        if size <= 18 or (len(lines) <= max_lines and all(text_width(x, family, size) <= max_width for x in lines)):
            return lines, size
        size = int(size * 0.92)


def escape(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ").replace("\r", " ")


def _time(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _color(value: str, alpha: str = "00") -> str:
    r, g, b = value[1:3], value[3:5], value[5:7]
    return f"&H{alpha}{b}{g}{r}".upper()


def _norm(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum() or c == "-")


def build_ass(plan: EditPlan) -> str:
    width, height = frame_size(plan.format, plan.output)
    scale = min(width, height) / 1080
    zone, style, total = SAFE_ZONES[plan.platform], plan.subtitles, plan.output_duration
    left, right = width * zone.left, width * (1 - zone.right)
    x, max_width = round((left + right) / 2), (right - left) * 0.96
    size = max(12, round(style.size * scale))

    looks = {  # BorderStyle, Outline, Shadow, цвет обводки, цвет фона
        "bold": (1, 6 * scale, 2 * scale, "&H00000000", "&H80000000"),
        "clean": (1, 2.5 * scale, 0, "&H00000000", "&H80000000"),
        "box": (3, 14 * scale, 0, "&H30000000", "&H30000000"),
        "neon": (1, 5 * scale, 0, _color(style.highlight_color, "40"), "&H80000000"),
    }
    border, outline, shadow, outline_color, back = looks[style.template]
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}",
        "WrapStyle: 2", "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        f"Style: Sub,{style.font},{size},{_color(style.color)},&H000000FF,{outline_color},{back},-1,0,0,0,100,100,0,0,"
        f"{border},{outline:.1f},{shadow:.1f},2,0,0,0,1",
        f"Style: Hook,{style.font},{size},&H00111111,&H000000FF,&H00FFFFFF,&H00FFFFFF,-1,0,0,0,100,100,0,0,"
        f"3,{16 * scale:.1f},0,8,0,0,0,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    if plan.hook and plan.hook_seconds > 0:
        hook_lines, hook_size = wrap(escape(plan.hook), style.font, round(80 * scale), max_width * 0.94, 3)
        y = height * (zone.top + 0.02)
        # Каждая строка отдельным событием: иначе плашки соседних строк перекрывают текст.
        for i, line in enumerate(hook_lines):
            lines.append(f"Dialogue: 2,{_time(0)},{_time(min(plan.hook_seconds, total))},Hook,,0,0,0,,"
                         f"{{\\pos({x},{round(y + i * hook_size * 1.42)})\\fs{hook_size}\\fad(80,150)}}{line}")
    if style.enabled:
        # В видеочате строка стоит сразу под стыком окон и не закрывает ни одно лицо.
        seam = style.position == "auto" and any(s.layout == LayoutMode.chat for s in plan.shots)
        y = height * 0.526 if seam else height * 0.58 if style.position == "middle" else height * (1 - zone.bottom)
        anchor = "\\an8" if seam else ""
        highlight = _color(style.highlight_color)
        keys = {_norm(k) for k in plan.keywords}
        for group in group_words(map_words(plan.words, plan.shots), style, max_width, round(size * 1.05), total):
            texts = [escape(w.text.upper() if style.uppercase else w.text) for w in group.words]
            widest = text_width(" ".join(texts), style.font, size)
            fit = min(size, int(size * max_width / widest)) if widest > max_width else size
            for i, word in enumerate(group.words):
                end = group.words[i + 1].start if i + 1 < len(group.words) else group.end
                start = group.start if i == 0 else word.start
                if end - start < 0.01:
                    continue
                parts = []
                for j, value in enumerate(texts):
                    if j == i:
                        parts.append(f"{{\\c{highlight}&\\fscx105\\fscy105}}{value}{{\\r\\fs{fit}}}")
                    elif _norm(group.words[j].text) in keys:
                        parts.append(f"{{\\c{highlight}&}}{value}{{\\r\\fs{fit}}}")
                    else:
                        parts.append(value)
                lines.append(f"Dialogue: 1,{_time(start)},{_time(end)},Sub,,0,0,0,,"
                             f"{{{anchor}\\pos({x},{round(y)})\\fs{fit}}}{' '.join(parts)}")
    return "\n".join(lines) + "\n"


def build_srt(plan: EditPlan) -> str:
    def stamp(t: float) -> str:
        ms = max(0, round(t * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    style = plan.subtitles.model_copy(update={"max_words": 8})
    groups = group_words(map_words(plan.words, plan.shots), style, 10**6, 20, plan.output_duration)
    return "\n".join(f"{i}\n{stamp(g.start)} --> {stamp(g.end)}\n{' '.join(w.text for w in g.words)}\n"
                     for i, g in enumerate(groups, 1))
