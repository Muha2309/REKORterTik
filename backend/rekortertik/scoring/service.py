"""Поиск законченных смысловых отрезков и оценка вероятности удержания.

Оценки являются эвристикой для сортировки, а не обученным на просмотрах прогнозом.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..profanity import clean_text, is_profane
from ..schemas import (
    Candidate,
    ClipFormat,
    ContentType,
    EventKind,
    ProcessingSettings,
    VideoAnalysis,
    Word,
)
from .text import (
    CONTROVERSY,
    CURIOSITY,
    EMOTION,
    NUMBER,
    QUESTION,
    SENSITIVE,
    STORY,
    USEFUL,
    keywords,
    shorten,
    stems_hit,
)

AXES = ("hook", "curiosity", "emotion", "story", "visual", "pacing")
BASE_WEIGHTS = dict(hook=0.25, curiosity=0.18, emotion=0.15, story=0.2, visual=0.1, pacing=0.12)
TYPE_BOOST: dict[ContentType, dict[str, float]] = {
    ContentType.educational: {"curiosity": 1.3, "story": 1.2},
    ContentType.motivational: {"emotion": 1.5, "story": 1.2},
    ContentType.dramatic: {"emotion": 1.5, "story": 1.3},
    ContentType.informational: {"curiosity": 1.2},
    ContentType.controversial: {"curiosity": 1.3, "emotion": 1.3},
    ContentType.diy: {"visual": 1.6, "pacing": 1.2},
    ContentType.entertainment: {"emotion": 1.4, "visual": 1.3, "pacing": 1.2},
    ContentType.business: {"curiosity": 1.2, "story": 1.2},
}
MIN_CANDIDATES = 3


@dataclass(frozen=True)
class Sentence:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Window:
    start: float
    end: float


def split_sentences(words: list[Word], gap: float = 0.8, max_len: float = 14.0) -> list[Sentence]:
    """Собирает предложения по пунктуации и паузам. Именно они, а не отдельные кадры, задают границы клипов."""
    result: list[Sentence] = []
    bucket: list[Word] = []

    def flush() -> None:
        if bucket:
            result.append(Sentence(bucket[0].start, bucket[-1].end, " ".join(w.text for w in bucket)))
            bucket.clear()

    for w in words:
        if bucket and (w.start - bucket[-1].end > gap or w.end - bucket[0].start > max_len):
            flush()
        bucket.append(w)
        if w.text.rstrip("\"'»”)").endswith((".", "!", "?", "…")):
            flush()
    flush()
    return result


def clip_limits(duration: float, settings: ProcessingSettings) -> tuple[float, float]:
    """Для коротких исходников нижняя граница уменьшается, чтобы было из чего выбирать."""
    low = settings.min_clip
    if duration < low * MIN_CANDIDATES:
        low = max(2.0, duration / (MIN_CANDIDATES + 1))
    return min(low, duration), min(settings.max_clip, duration)


def _speech_windows(sentences: list[Sentence], low: float, high: float) -> list[Window]:
    """До трёх вариантов длины на каждую точку старта."""
    windows: list[Window] = []
    ideal = low + (high - low) * 0.4
    for i, first in enumerate(sentences):
        options: list[Window] = []
        for last in sentences[i:]:
            length = last.end - first.start
            if length > high:
                break
            if length >= low:
                options.append(Window(first.start, last.end))
        if options:
            middle = min(options, key=lambda w: abs(w.end - w.start - ideal))
            windows.extend(dict.fromkeys([options[0], middle, options[-1]]))
    return windows


def _grid_windows(duration: float, low: float, high: float) -> list[Window]:
    length = min(high, max(low, min(duration / MIN_CANDIDATES, (low + high) / 2)))
    count = max(1, int((duration - length) / (length / 2)) + 1)
    return [Window(round(i * length / 2, 2), round(min(duration, i * length / 2 + length), 2)) for i in range(count)]


def _overlap(a: Candidate, b: Candidate) -> float:
    common = min(a.end_time, b.end_time) - max(a.start_time, b.start_time)
    return max(0.0, common) / min(a.duration, b.duration)


def _iou(a: Candidate, b: Candidate) -> float:
    common = max(0.0, min(a.end_time, b.end_time) - max(a.start_time, b.start_time))
    return common / (a.duration + b.duration - common)


def _clamp(v: float) -> float:
    return round(float(np.clip(v, 0, 100)), 1)


def score_window(analysis: VideoAnalysis, window: Window, settings: ProcessingSettings,
                 low: float | None = None) -> Candidate:
    start, end = window.start, window.end
    duration = end - start
    words = analysis.transcript.between(start, end)
    text = " ".join(w.text for w in words)
    sentences = split_sentences(words)
    events = [e for e in analysis.events if e.start < end and e.end > start]
    opening = " ".join(w.text for w in words if w.start < start + 4)

    def count(kind: EventKind) -> float:
        return sum(e.strength for e in events if e.kind == kind)

    curious, emotional = stems_hit(text, CURIOSITY), stems_hit(text, EMOTION)
    story, disputed, useful = stems_hit(text, STORY), stems_hit(text, CONTROVERSY), stems_hit(text, USEFUL)
    questions = [s for s in sentences if QUESTION.search(s.text)]
    numbers = NUMBER.findall(text)

    early_peak = any(e.kind in (EventKind.energy_peak, EventKind.laughter) and e.start < start + 3 for e in events)
    lead_in = words[0].start - start if words else duration
    hook = (25 + 22 * bool(QUESTION.search(opening)) + 9 * min(3, len(stems_hit(opening, CURIOSITY + EMOTION)))
            + 10 * bool(NUMBER.search(opening)) + 14 * early_peak + 12 * (0 < len(opening.split()) and lead_in < 0.6)
            - 15 * (lead_in > 1.5))
    curiosity = 20 + 14 * min(3, len(curious)) + 13 * min(2, len(questions)) + 6 * min(2, len(numbers)) \
        + 8 * min(2, len(disputed))
    emotion = 15 + 13 * min(3, len(emotional)) + 9 * min(3, count(EventKind.energy_peak)) \
        + 16 * min(2, count(EventKind.laughter)) + 10 * min(1, count(EventKind.applause)) + 6 * min(2, len(disputed))

    complete = bool(sentences) and sentences[-1].text.rstrip("\"'»”)").endswith((".", "!", "?", "…"))
    story_score = (15 * bool(words) + 12 * min(3, len(story)) + 25 * complete + 6 * min(2, len(useful))
                   + 10 * (len(sentences) >= 3) + 8 * min(1, count(EventKind.speaker_change)))

    interval = analysis.visual.sample_interval
    motion = analysis.visual.motion[int(start / interval): int(end / interval) + 1]
    samples = max(1, duration / interval)
    face_share = min(1.0, sum(start <= f.t <= end for f in analysis.visual.faces) / samples)
    closeup = any(max(b.h for b in f.faces) > 0.35 for f in analysis.visual.faces if start <= f.t <= end)
    screen_text = [t for t in analysis.visual.texts if start <= t.t <= end]
    visual = 20 + 35 * face_share + 12 * closeup + 250 * min(0.1, float(np.mean(motion)) if motion else 0) \
        + 6 * min(2, count(EventKind.scene_cut)) + 5 * min(2, len(screen_text))

    rate = len(words) / duration
    pauses = sum(max(0.0, min(e.end, end) - max(e.start, start)) for e in events if e.kind == EventKind.pause)
    noise = sum(max(0.0, min(e.end, end) - max(e.start, start)) for e in events if e.kind == EventKind.noise)
    desired = 1.6 + settings.energy / 100 * 1.8  # слов в секунду
    pacing = 85 - 22 * abs(rate - desired) - 90 * max(0, pauses / duration - 0.15) - 100 * noise / duration

    scores = dict(hook=_clamp(hook), curiosity=_clamp(curiosity), emotion=_clamp(emotion), story=_clamp(story_score),
                  visual=_clamp(visual), pacing=_clamp(pacing))
    weights = {k: v * TYPE_BOOST[settings.content_type].get(k, 1) for k, v in BASE_WEIGHTS.items()}
    total = sum(scores[k] * weights[k] for k in AXES) / sum(weights.values())
    if settings.prefer_face:
        total += 12 * (face_share - 0.4)

    risks = [flag for flag, stems in SENSITIVE.items() if stems_hit(text, stems)]
    if not words:
        risks.append("no_speech")
        total -= 15
    elif not complete:
        risks.append("incomplete_thought")
        total -= 6
    if words and float(np.mean([w.probability for w in words])) < 0.5:
        risks.append("low_transcript_confidence")
        total -= 6
    if noise / duration > 0.25:
        risks.append("noisy_audio")
    if duration < settings.min_clip:
        risks.append("shorter_than_requested")
        total -= 20 * (1 - duration / settings.min_clip)  # обрывок хуже полного момента

    reasons = [label for ok, label in [
        (QUESTION.search(opening), "начинается с вопроса"), (early_peak, "энергичное начало"),
        (curious, "интригующие формулировки: " + ", ".join(curious[:3])),
        (emotional, "эмоциональная лексика: " + ", ".join(emotional[:3])),
        (disputed, "спорный тезис"), (useful, "практическая польза"),
        (count(EventKind.laughter), "похоже на смех"), (count(EventKind.applause), "похоже на аплодисменты"),
        (story, "есть развитие или поворот"), (complete, "мысль завершена"),
        (closeup, "крупный план лица"), (numbers, "есть конкретные числа"),
    ] if ok]
    if not reasons:
        reasons = ["самый ровный по темпу и картинке отрезок" if words else "фрагмент без речи, выбран по картинке и звуку"]

    ranked = sorted(sentences, key=lambda s: (
        2 * bool(QUESTION.search(s.text)) + len(stems_hit(s.text, CURIOSITY + EMOTION + CONTROVERSY))
        - 3 * any(is_profane(w) for w in s.text.split())  # для заголовка лучше фраза без мата
        + 0.5 * bool(NUMBER.search(s.text)) - 0.02 * abs(len(s.text) - 60)), reverse=True)
    clean = clean_text if settings.censor else str
    quotes = [clean(s.text) for s in ranked[:3]]
    title = shorten(quotes[0], 70) if quotes else "Момент без речи"
    tags = keywords(text, 3)
    return Candidate(
        start_time=round(start, 2), end_time=round(end, 2), duration=round(round(end, 2) - round(start, 2), 2),
        transcript=text, **{f"{k}_score": v for k, v in scores.items()}, total_score=_clamp(total),
        reason="; ".join(reasons).capitalize(),
        recommended_format=recommend_format(analysis, start, end),
        suggested_title=title,
        suggested_caption=shorten(clean(sentences[0].text), 160) if sentences else "",
        cover_text=shorten(quotes[0], 40) if quotes else (tags[0] if tags else "Смотрите момент"),
        risk_flags=risks, source_quotes=quotes,
    )


def recommend_format(analysis: VideoAnalysis, start: float, end: float) -> ClipFormat:
    """Горизонталь советуем длинным сценам, где важна вся ширина кадра: много текста или широко стоящие люди."""
    if analysis.media.height >= analysis.media.width:
        return ClipFormat.vertical
    wide_text = any(t.box.w > 0.5 for t in analysis.visual.texts if start <= t.t <= end)
    spreads = [max(b.x + b.w for b in f.faces) - min(b.x for b in f.faces)
               for f in analysis.visual.faces if start <= f.t <= end and len(f.faces) > 1]
    if end - start > 45 and (wide_text or (len(spreads) >= 3 and float(np.median(spreads)) > 0.6)):
        return ClipFormat.horizontal
    return ClipFormat.vertical


def select(candidates: list[Candidate], limit: int, need: int = MIN_CANDIDATES) -> list[Candidate]:
    """Лучшие без сильных пересечений. Если выбор мал, пересечения допускаются постепенно."""
    ordered = sorted(candidates, key=lambda c: c.total_score, reverse=True)
    chosen: list[Candidate] = []
    for allowed in (0.15, 0.4, 0.7):
        for c in ordered:
            if len(chosen) >= limit:
                break
            if c not in chosen and all(_overlap(c, o) <= allowed for o in chosen):
                chosen.append(c)
        if len(chosen) >= min(need, limit):
            break
    else:  # очень короткий исходник: предлагаем заметно разные варианты границ одного момента
        for c in ordered:
            if len(chosen) >= min(need, limit):
                break
            if c not in chosen and all(_iou(c, o) <= 0.8 for o in chosen):
                chosen.append(c)
    return sorted(chosen, key=lambda c: c.total_score, reverse=True)


def find_candidates(analysis: VideoAnalysis, settings: ProcessingSettings, limit: int,
                    until: float | None = None) -> list[Candidate]:
    duration = min(until or analysis.media.duration, analysis.media.duration)
    low, high = clip_limits(analysis.media.duration, settings)
    sentences = [s for s in split_sentences(analysis.transcript.words) if s.end <= duration + 0.5]
    windows = _speech_windows(sentences, low, high)
    if len(windows) < MIN_CANDIDATES:  # одно-два предложения: делим по коротким паузам и запятым
        clauses = split_sentences([w.model_copy(update={"text": w.text + "."}) if w.text.endswith((",", ";", ":")) else w
                                   for w in analysis.transcript.words if w.end <= duration + 0.5], gap=0.4)
        windows = list(dict.fromkeys([*windows, *_speech_windows(clauses, low, high)]))
    if len(windows) < MIN_CANDIDATES and until is None:
        windows += _grid_windows(analysis.media.duration, low, high)
    pad = [Window(max(0.0, w.start - 0.1), min(analysis.media.duration, w.end + 0.25)) for w in windows]
    return select([score_window(analysis, w, settings) for w in pad if w.end - w.start >= 1], limit)
