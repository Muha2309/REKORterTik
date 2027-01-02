"""Мат: поиск в распознанных словах, замена в текстах и отрезки звука, которые надо сделать неразборчивыми."""

from __future__ import annotations

import re

from ..schemas import TimeSpan, Word

MASK = "***"

# Корень ищется от начала слова с учётом приставок, иначе ловятся «сухую», «страхуй», «употреблять» и «небо».
_PREFIX = (r"(?:а|в|вз|въ|во|вы|до|за|из|ис|изъ|на|не|ни|недо|о|об|объ|от|отъ|пере|по|под|подъ|при|про|"
           r"раз|разъ|рас|с|со|съ|у)")
_ROOTS = [re.compile(p) for p in (
    rf"^(?!сух){_PREFIX}{{0,2}}ху(?:[йяию]|е(?!т))",
    rf"^{_PREFIX}{{0,2}}хует",
    r"п[ие]зд(?!ат)|пиздат",
    rf"^(?!себ[еяо])(?:{_PREFIX}{{0,2}}|долб[оа]|дол[оа]|остое|худо)(?:е|йо)б(?!ург|онит)|долбое[бк]",
    r"^еп$",
    r"^(?:вы|вз|об|про)?бля(?:$|[дт])",
    r"^сук(?:а|и|у|е|ой|ам|ами|ин|ина|ины)$|^суч(?:к[аиуео]|ар|ий$|ья$|ье$|ьи$)",
    r"^муд(?:ак|ач|ил|озв|охат)",
    r"^г[ао]ндон",
    r"^п[ие]д[ао]р|^пидр|^педик(?:$|[аиуо])",
    r"^залуп|^шлюх|^(?:за|на|по|от|вы)?дроч",
    r"^манд(?:а|у|ой|авош\w*)$",
    r"fuck|^(?:bull)?shit|^bitch|^cunt|^asshole",
    r"^(?:s?kurw|(?:s|za|wy|od|po)?pierdol|(?:za|wy|po|u|prze)?jeb|(?:po)?chuj|курв)",
)]
_TOKEN = re.compile(r"[^\W\d_]+(?:[*@#]+[^\W\d_]*)*|[*]{2,}[^\W\d_]+")


def is_profane(word: str) -> bool:
    low = word.lower().replace("ё", "е")
    if re.search(r"[^\W\d_]\*+|\*{2,}[^\W\d_]", low):  # Whisper иногда сам пишет «б***ь»
        return True
    return any(root.search(part) for part in re.findall(r"[^\W\d_]+", low) for root in _ROOTS)


def clean_text(text: str) -> str:
    """Заменяет матерные слова, остальной текст и пунктуацию не трогает."""
    return _TOKEN.sub(lambda m: MASK if is_profane(m.group()) else m.group(), text)


def clean_words(words: list[Word]) -> list[Word]:
    return [w.model_copy(update={"text": clean_text(w.text)}) if is_profane(w.text) else w for w in words]


def spans(words: list[Word], before: float = 0.08, after: float = 0.1) -> list[TimeSpan]:
    """Отрезки звука с матом. Запас по краям нужен, потому что Whisper ставит границы слов неточно."""
    result: list[TimeSpan] = []
    for i, word in enumerate(words):
        if not is_profane(word.text):
            continue
        start, end = word.start - before, word.end + after
        # Соседние слова почти не задеваем.
        if i and not is_profane(words[i - 1].text):
            start = max(start, min(word.start, words[i - 1].end) - 0.04)
        if i + 1 < len(words) and not is_profane(words[i + 1].text):
            end = min(end, max(word.end, words[i + 1].start) + 0.04)
        start = max(0.0, start)
        if result and start <= result[-1].end + 0.02:
            result[-1] = TimeSpan(start=result[-1].start, end=round(max(end, result[-1].end), 3))
        elif end > start:
            result.append(TimeSpan(start=round(start, 3), end=round(end, 3)))
    return result
