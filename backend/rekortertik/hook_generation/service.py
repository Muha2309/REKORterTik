"""Хуки: генерация и проверка на соответствие ролику.

Без ИИ хуки собираются только из слов самого фрагмента. Хуки от ИИ проходят ту же проверку фактов.
"""

from __future__ import annotations

import re

from ..profanity import is_profane
from ..schemas import Candidate, ContentType, Hook
from ..scoring.text import (
    CONTROVERSY,
    CURIOSITY,
    EMOTION,
    NUMBER,
    QUESTION,
    STOP,
    USEFUL,
    WORD,
    keywords,
    shorten,
    stems_hit,
    tokens,
)

MIN_HOOKS = 5
MAX_HOOK_LEN = 70

BANNED = [re.compile(p, re.I) for p in (
    r"гарантир", r"100\s?%", r"без усилий", r"за один день", r"вы не поверите", r"врачи (скрывают|в шоке)",
    r"учёные доказали", r"ученые доказали", r"чудо[- ]?(средство|способ)", r"навсегда избав", r"мгновенно разбогат",
    r"шок(ирующ|!)", r"только дурак", r"\b(идиот|дебил|тупы[ехй]|урод|лох)", r"если ты не .* то ты",
    r"guarantee", r"you won'?t believe", r"doctors hate", r"scientists proved", r"get rich", r"miracle cure",
    r"\b(idiot|stupid|moron|loser)s?\b",
)]


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower().replace("ё", "е")).split())


def hook_problems(text: str, transcript: str, seconds: float | None = None) -> list[str]:
    """Пустой список означает, что хук можно показывать."""
    problems = []
    if not 3 <= len(text.strip()) <= MAX_HOOK_LEN + 5:
        problems.append("длина")
    if any(p.search(text) for p in BANNED):
        problems.append("запрещённая формулировка")
    if any(is_profane(w) for w in text.split()):
        problems.append("мат")
    known = set(NUMBER.findall(transcript))
    if seconds:
        known.add(str(round(seconds)))
    if any(n not in known for n in NUMBER.findall(text)):
        problems.append("число, которого нет в ролике")
    source = _plain(transcript)
    for quote in re.findall(r"[«“\"]([^»”\"]+)[»”\"]", text):
        if _plain(quote.rstrip("…")) not in source:
            problems.append("цитата, которой нет в ролике")
    return problems


def _stem(word: str) -> str:
    word = word.lower().replace("ё", "е")
    return word[:max(4, len(word) - 3)]


def invented(text: str, facts: str, allowed: float = 0.34) -> bool:
    """Правда, если заметной части смысловых слов нет в речи и на экране: модель пересказала то, чего не было."""
    source = {w.replace("ё", "е") for w in tokens(facts)}
    unknown, total = 0, 0
    for match in WORD.finditer(text):
        word = match.group()
        if len(word) < 4 or word.lower() in STOP:
            continue
        total += 1
        if not any(s.startswith(_stem(word)) for s in source):
            name = word[:1].isupper() and match.start() > 0 and text[:match.start()].rstrip()[-1:] not in (".", "!", "?", "«", "\"")
            if name:
                return True  # выдуманное имя или название
            unknown += 1
    return total > 0 and unknown / total > allowed


def quoted(quote: str, facts: str) -> bool:
    return bool(_plain(quote)) and _plain(quote) in _plain(facts)


def _is_ru(candidate: Candidate, language: str) -> bool:
    if language in ("ru", "en"):
        return language == "ru"
    return not candidate.transcript or bool(re.search(r"[а-яё]", candidate.transcript, re.I))


def heuristic_hooks(candidate: Candidate, content_type: ContentType, language: str = "auto") -> list[Hook]:
    ru, text, seconds = _is_ru(candidate, language), candidate.transcript, round(candidate.duration)
    raw: list[tuple[str, ContentType, str]] = []

    def add(value: str, style: ContentType, quote: str = "") -> None:
        value = value[:1].upper() + value[1:]
        raw.append((shorten(value, MAX_HOOK_LEN), style, quote))

    T = ContentType
    quotes = candidate.source_quotes
    for q in quotes:
        if QUESTION.search(q):
            add(q.strip(), T.educational, q)
    if quotes:
        q = quotes[0]
        style = T.controversial if stems_hit(q, CONTROVERSY) else T.dramatic if stems_hit(q, EMOTION) \
            else T.informational if not stems_hit(q, CURIOSITY) else T.entertainment
        inner = shorten(q, MAX_HOOK_LEN - 2).strip("«»\"")
        add(f"«{inner}»", style, q)
    for q in quotes:
        if NUMBER.search(q):
            add(q, T.business, q)
    words = keywords(text, 4)
    if words:
        k = words[0]
        pair = f"{k}, {words[1]}" if len(words) > 1 else k
        options = [
            (T.informational, f"{k}: коротко и по делу", f"{k}: short and to the point"),
            (T.educational, f"{k}: суть за {seconds} секунд", f"{k}: the point in {seconds} seconds"),
            (T.business, f"{k}: на что обратить внимание", f"{k}: what to notice"),
            (T.motivational, f"{pair}: послушайте эту мысль", f"{pair}: hear this thought"),
            (T.controversial, f"{k}: а вы согласны?", f"{k}: do you agree?"),
            (T.entertainment, f"{pair}: тот самый момент", f"{pair}: that moment"),
            (T.dramatic, f"{pair}: дослушайте мысль", f"{pair}: hear it to the end"),
        ]
        if stems_hit(text, USEFUL):
            options.insert(0, (T.diy, f"{k}: берите на заметку", f"{k}: worth noting down"))
        for style, a, b in options:
            add(a if ru else b, style)
    if len(raw) < MIN_HOOKS:
        for style, a, b in [
            (T.entertainment, "Что здесь происходит?", "What is happening here?"),
            (T.dramatic, "Посмотрите внимательно", "Look closely"),
            (T.informational, f"Один момент за {seconds} секунд", f"One moment in {seconds} seconds"),
            (T.motivational, "Просто посмотрите", "Just watch"),
            (T.educational, "Заметили эту деталь?", "Did you notice this?"),
        ]:
            add(a if ru else b, style)

    hooks: list[Hook] = []
    seen: set[str] = set()
    for value, style, quote in raw:
        key = _plain(value)
        if key and key not in seen and not hook_problems(value, text, seconds):
            seen.add(key)
            hooks.append(Hook(text=value, style=style, source_quote=quote[:300]))
    # Слова самого автора сильнее шаблона, поэтому они первые; внутри групп впереди выбранный тип контента.
    hooks.sort(key=lambda h: (not h.source_quote, h.style != content_type))
    return hooks


def merge_hooks(generated: list[Hook], candidate: Candidate, content_type: ContentType,
                language: str = "auto", limit: int = 8) -> list[Hook]:
    """Оставляет проверенные хуки ИИ и добирает эвристическими минимум до пяти."""
    result: list[Hook] = []
    seen: set[str] = set()
    for hook in [*generated, *heuristic_hooks(candidate, content_type, language)]:
        key = _plain(hook.text)
        if key in seen or hook_problems(hook.text, candidate.transcript, candidate.duration):
            continue
        seen.add(key)
        result.append(hook)
    return result[:max(limit, MIN_HOOKS)]
