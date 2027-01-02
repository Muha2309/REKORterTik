"""Словари и простая работа с текстом на русском и английском."""

from __future__ import annotations

import re
from collections import Counter

from ..profanity import is_profane

QUESTION = re.compile(r"\?|^(почему|зачем|как|что если|кто|сколько|когда|why|how|what if|what|who|when)\b", re.I)
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
WORD = re.compile(r"[^\W\d_][\w-]*", re.U)

CURIOSITY = ("секрет", "оказалось", "оказывается", "неожидан", "никто не", "мало кто", "на самом деле", "представ",
             "главн", "самое", "ошибк", "правда", "впервые", "внезапн", "странн", "загадк", "почему", "вопрос",
             "secret", "turns out", "actually", "nobody", "mistake", "truth", "surpris", "imagine", "unexpected",
             "the reason", "most people", "first time", "strange", "why")
EMOTION = ("боюсь", "страх", "страшн", "любл", "ненавиж", "ужас", "потряса", "шок", "обалде", "невероятн", "больно",
           "счаст", "плака", "смешн", "круто", "жесть", "кошмар", "безумн", "обидн", "гордость", "риск", "опасн",
           "love", "hate", "fear", "terrible", "amazing", "incredible", "shock", "crazy", "pain", "happy", "cry",
           "awesome", "insane", "danger", "proud", "wow")
STORY = ("потом", "тогда", "однажды", "в итоге", "но ", "однако", "вдруг", "поэтому", "после этого", "сначала",
         "наконец", "в результате", "потому что", "then", "suddenly", "but ", "however", "finally", "because",
         "so that", "in the end", "one day", "at first", "eventually", "as a result")
CONTROVERSY = ("не соглас", "спорн", "бред", "неправ", "ложь", "врут", "враньё", "миф", "запрещ", "скандал",
               "disagree", "wrong", "myth", "lie", "controvers", "banned", "scandal")
USEFUL = ("нужно", "совет", "способ", "шаг", "сделай", "попробуй", "важно", "используй", "например", "инструкц",
          "should", "tip", "step", "try", "important", "use ", "for example", "how to", "you need")
SENSITIVE = {
    "medical_claim": ("лекарств", "вылеч", "диагноз", "дозировк", "medicine", "cure", "diagnos", "dosage"),
    "financial_claim": ("инвестиц", "гарантированн", "доходност", "криптовалют", "invest", "guaranteed", "crypto"),
    "violence": ("убий", "убил", "оружи", "взрыв", "murder", "killed", "weapon", "explosion"),
    "profanity": ("блять", "бляд", "сука", "хуй", "пизд", "ебат", "ёбан", "fuck", "shit", "bitch"),
}
STOP = set("""и в во не что он на я с со как а то все всё она так его но да ты к у же вы за бы по только её мне было вот
от меня ещё еще нет о из ему теперь когда даже ну ли если уже или ни быть был него до вас вам ведь там потом себя ничего
ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет тогда кто этот
того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех можно при об
это эти эта очень просто который которые которая которое такой такие такая какие нас нам своих свой более вообще
the a an and or but of to in on for with is are was were be been it this that these those i you he she we they me my your
our their his her its as at by from so if not no do does did have has had will would can could just about what which who
there here when then than very really like know get got go going one all some any more up out them him us because into
ask said say says want fellow""".split())


def stems_hit(text: str, stems: tuple[str, ...]) -> list[str]:
    low = f" {text.lower()} "
    return [s.strip() for s in stems if re.search(rf"(?<!\w){re.escape(s)}", low)]


def tokens(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text)]


def keywords(text: str, limit: int = 6) -> list[str]:
    """Самые частые содержательные слова фрагмента; при равенстве важнее длинные."""
    found = [w for w in tokens(text) if len(w) >= 4 and w not in STOP and not is_profane(w)]
    return [w for w, _ in sorted(Counter(found).items(), key=lambda kv: (-kv[1], -len(kv[0]), found.index(kv[0])))][:limit]


def shorten(text: str, limit: int) -> str:
    """Укорачивает по границе слова и честно ставит многоточие."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:-—.") + "…"
