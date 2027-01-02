"""Какие куски фрагмента оставить: длинные паузы и точные повторы убираются, смех и аплодисменты остаются."""

from __future__ import annotations

from ..schemas import EventKind, ProcessingSettings, TimelineEvent, Word

PROTECTED = {EventKind.laughter, EventKind.applause}


def _norm(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def drop_repeats(words: list[Word]) -> list[Word]:
    """Убирает дословный повтор фразы от трёх слов (дубль), оставляя последний вариант."""
    result = list(words)
    i = 0
    while i < len(result):
        for n in range(min(12, (len(result) - i) // 2), 2, -1):
            first = [_norm(w.text) for w in result[i:i + n]]
            if first == [_norm(w.text) for w in result[i + n:i + 2 * n]] and len(set(first)) > 1:
                del result[i:i + n]
                break
        else:
            i += 1
    return result


def keep_ranges(start: float, end: float, words: list[Word], events: list[TimelineEvent],
                settings: ProcessingSettings) -> list[tuple[float, float]]:
    if settings.cutting == "off" or not words:
        return [(start, end)]
    threshold = {"soft": settings.max_pause * 1.6, "normal": settings.max_pause,
                 "aggressive": max(settings.min_pause + 0.1, settings.max_pause * 0.6)}[settings.cutting]
    leave = max(0.12, settings.min_pause)  # столько тишины остаётся на месте вырезанной паузы
    kept = words if settings.cutting == "soft" else drop_repeats(words)
    kept_ids = {id(w) for w in kept}

    ranges: list[tuple[float, float]] = []
    begin = max(start, kept[0].start - 0.15) if kept[0].start - start > threshold or kept[0] is not words[0] else start
    for prev, nxt in zip(kept, kept[1:], strict=False):
        dropped = any(id(w) not in kept_ids and prev.end <= w.start < nxt.start for w in words)
        gap = nxt.start - prev.end
        protected = any(e.kind in PROTECTED and e.start < nxt.start and e.end > prev.end for e in events)
        if dropped or (gap > threshold and not protected):
            if dropped:
                cut_from = prev.end + min(0.05, max(0.0, gap / 2))
                cut_to = nxt.start - 0.05
            else:
                cut_from, cut_to = prev.end + leave * 0.6, nxt.start - leave * 0.4
            if cut_to > cut_from > begin:
                ranges.append((begin, cut_from))
                begin = cut_to
    tail = end - kept[-1].end
    tail_protected = any(e.kind in PROTECTED and e.end > kept[-1].end and e.start < end for e in events)
    finish = min(end, kept[-1].end + 0.35) if tail > threshold and not tail_protected else end
    ranges.append((begin, max(finish, begin + 0.2)))
    return [(round(a, 3), round(b, 3)) for a, b in ranges if b - a >= 0.1]
