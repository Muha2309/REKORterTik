"""Мат, выдумки в распознавании и заголовках, ИИ-зрители."""
import json
import subprocess

import numpy as np
import pytest
from conftest import make_words

from rekortertik.cache import CacheStore
from rekortertik.hook_generation import hook_problems, invented, quoted
from rekortertik.profanity import clean_text, clean_words, is_profane, spans
from rekortertik.schemas import (
    CropShot,
    EditPlan,
    Listener,
    TimeSpan,
    Transcript,
    TranscriptSegment,
    ViewerIssue,
    Word,
)
from rekortertik.transcription.service import is_ghost, refine, weak_ranges
from rekortertik.video_editor.censor import RATE, censor_samples, censored_audio, merge_hits
from rekortertik.viewers.service import Remark, check_remark, merge, review_clip

BAD = ("блядь блять нахуй похуй хуйня охуенно нихуя дохуя заебал ебать ебаный уебок долбоёб заебись выебывается пиздец "
       "распиздяй сука суки мудак гандон пидор выблядок разъебал съебался ёбаный хуёво б***ь fucking").split()
GOOD = ("сухую плохую тихую страхуй застрахуем психует употреблять оскорблять рубля корабля небо хлеб требовать тебе себе "
        "себя ребенок учеба худой похудел художник сукно мудрый команда мандарин педаль поезд приезд звезда опоздать "
        "скипидар хулиган погреб дебил лебедь помидор сосуд объект").split()


def test_profanity_is_found_without_false_alarms():
    assert [w for w in BAD if not is_profane(w)] == []
    assert [w for w in GOOD if is_profane(w)] == []
    assert clean_text("Ну ты, сука, и «пиздец»! Хлеб.") == "Ну ты, ***, и «***»! Хлеб."


def test_profane_words_give_audio_spans():
    words = [Word(start=0, end=0.5, text="вот"), Word(start=0.52, end=0.9, text="сука,"), Word(start=1.5, end=2, text="да")]
    [span] = spans(words)
    assert 0.44 <= span.start <= 0.5 and 0.9 <= span.end <= 1.05
    assert [w.text for w in clean_words(words)] == ["вот", "***,", "да"]


def test_censor_changes_only_the_word_and_keeps_loudness():
    t = np.arange(RATE * 2) / RATE
    voice = (0.3 * np.sin(2 * np.pi * (200 + 300 * t) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t)))[:, None].repeat(2, 1)
    done = censor_samples(voice, 10, [(TimeSpan(start=10.5, end=11), 0)])
    a, b = int(RATE * 0.5), RATE
    assert np.array_equal(done[:a], voice[:a]) and np.array_equal(done[b:], voice[b:])
    assert abs(np.corrcoef(done[a:b, 0], voice[a:b, 0])[0, 1]) < 0.4
    assert 0.6 < np.sqrt((done[a:b] ** 2).mean() / (voice[a:b] ** 2).mean()) < 1.4


def test_heard_again_makes_it_stronger():
    marks = [(TimeSpan(start=1, end=1.4), 0)]
    again = merge_hits(marks, [TimeSpan(start=1.1, end=1.3), TimeSpan(start=5, end=5.3)])
    assert again[0][1] == 1 and again[0][0].start < 1 and again[1] == (TimeSpan(start=5, end=5.3), 0)


@pytest.mark.ffmpeg
def test_listening_repeats_until_silent(tmp_path):
    source = tmp_path / "s.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=d=3:a=0.2", str(source)], check=True)
    answers = [[TimeSpan(start=1, end=1.3)], [TimeSpan(start=1, end=1.3)], []]
    _, hidden = censored_audio(source, 0, 3, [TimeSpan(start=1, end=1.3)], tmp_path / "a.wav", lambda _: answers.pop(0))
    assert hidden is True and not answers
    _, hidden = censored_audio(source, 0, 3, [], tmp_path / "b.wav", lambda _: [TimeSpan(start=1, end=1.3)], passes=2)
    assert hidden is False


def test_ghost_subtitles_are_dropped():
    assert is_ghost("Субтитры сделал DimaTorzok", 0.95)
    assert is_ghost("Продолжение следует...", 0.5) and not is_ghost("Продолжение следует", 0.9)
    assert is_ghost("да да да да", 0.9, repeat=3) and not is_ghost("Обычная фраза", 0.8, 0.1, 1.2)


def part(start, text, probability):
    words = [w.model_copy(update={"probability": probability}) for w in make_words(text, start)]
    return TranscriptSegment(start=start, end=words[-1].end, text=text, words=words)


def test_weak_speech_is_heard_twice(tmp_path):
    wav = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=d=12:a=0.1:r=16000", "-ac", "1", str(wav)], check=True)
    transcript = Transcript(language="ru", segments=[part(0.2, "всё слышно хорошо", 0.9), part(5, "лицо закрой давай", 0.3)])
    assert weak_ranges(transcript) == [(5, transcript.segments[1].end)]

    class Again:
        sure = 0.8

        def recognize(self, samples, *_):
            return "ru", [part(0.3, "не на лицо закрой", self.sure)]

    def run(sure, key):
        again = Again()
        again.sure = sure
        return refine(transcript, wav, tmp_path / "clean.wav", CacheStore(tmp_path / key), "k", {"translate": False},
                      lambda: again, lambda _: None)

    better = run(0.8, "x")
    assert [s.text for s in better.segments] == ["всё слышно хорошо", "не на лицо закрой"]
    assert better.segments[1].start >= 4.9
    assert run(0.31, "y") == transcript


def test_invented_titles_are_rejected():
    speech = "Расскажи психолог, почему у нас всё время ссоры. Объясни нам."
    assert not invented("Почему у нас ссоры: спросили психолога", speech)
    assert invented("Таинственный незнакомец раскрыл страшную тайну", speech)
    assert invented("Психолог Андрей объясняет ссоры", speech)
    assert quoted("у нас всё время ссоры", speech) and not quoted("я ухожу навсегда", speech)
    assert "мат" in hook_problems("Ну и пиздец", "ну и пиздец")


WORDS = make_words("Лицо закрой быстро. А теперь скажи что случилось")
PLAN = EditPlan(source="x", start_time=0, end_time=5, shots=[CropShot(start=0, end=5, layout="face")], words=WORDS, hook="Что случилось?")


def remark(kind, proof, sec=0.0):
    return Remark(sec=sec, proof_type=kind, proof=proof, problem="непонятно")


def test_viewers_need_proof():
    pauses = [TimeSpan(start=2, end=3)]
    found = check_remark(remark("quote", "«лицо, закрой»", 4), PLAN, WORDS, pauses, 5)
    assert found and found.sec == 0.2
    assert check_remark(remark("quote", "этого никто не говорил"), PLAN, WORDS, pauses, 5) is None
    assert check_remark(remark("pause", "пауза", 2.4), PLAN, WORDS, pauses, 5).proof == "пауза 1,0 с"
    assert check_remark(remark("pause", "пауза", 4.4), PLAN, WORDS, pauses, 5) is None
    assert check_remark(remark("hook", "другой хук"), PLAN, WORDS, pauses, 5) is None
    same = [ViewerIssue(sec=1, problem="a", proof="«x»"), ViewerIssue(sec=3, problem="b", proof="«y»"),
            ViewerIssue(sec=1.2, problem="c", proof="«z»")]
    assert [(i.problem, i.votes) for i in merge(same)] == [("a", 2), ("b", 1)]


@pytest.mark.ffmpeg
def test_review_survives_bad_answers(sample_video):
    def ask(system, _user, _schema):
        if "хейтер" in system:
            return "не JSON"
        return json.dumps({"left_at": 2, "issues": [
            {"sec": 0, "proof_type": "quote", "proof": "лицо закрой", "problem": "непонятно", "fix": "исправить"},
            {"sec": 0, "proof_type": "quote", "proof": "выдумка", "problem": "плохо"}]})

    review = review_clip(sample_video, PLAN, ask)
    assert review and (review.viewers, review.left_early, review.leave_at, review.rejected) == (6, 6, 2, 6)
    assert [(i.votes, i.fix) for i in review.issues] == [(6, "исправить")]
    assert review_clip(sample_video, PLAN, lambda *_: None) is None


def test_prompted_hearing_needs_confidence(director, tmp_path):
    class Hinted:
        def recognize(self, samples, language, translate, prompt, tick):
            if not prompt:
                return "ru", [part(0, "ссоры объясни", 0.9)]
            found = part(0, "блядь ссоры сука объясни", 0.9)
            found.words[0].probability = 0.3
            return "ru", [found]

    director._recognizer = lambda _: Hinted()
    voice = tmp_path / "v.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=d=3:a=0.1", str(voice)], check=True)
    plan = PLAN.model_copy(update={"listener": Listener(model="tiny", language="ru"), "start_time": 10.0,
                                   "shots": [CropShot(start=10, end=13, layout="face")]})
    [span] = director._listener(plan, tmp_path, lambda _: None)(voice)
    assert 10.7 < span.start < 10.8  # «сука» звучит на 0,8 с; неуверенное слово пропущено
