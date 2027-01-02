import pytest
from conftest import make_transcript
from pydantic import ValidationError

from rekortertik.schemas import (
    AudioAnalysis,
    Candidate,
    ContentType,
    EventKind,
    MediaInfo,
    ProcessingSettings,
    TimelineEvent,
    VideoAnalysis,
)
from rekortertik.scoring import Window, find_candidates, score_window
from rekortertik.scoring.service import split_sentences

SETTINGS = ProcessingSettings(min_clip=5, max_clip=20)


def test_sentences_follow_punctuation(analysis):
    assert [s.text.split()[0] for s in split_sentences(analysis.transcript.words)] == \
        ["Почему", "Оказалось,", "Однажды", "Но", "Тогда", "В"]


def test_candidates_are_complete_thoughts_and_sorted(analysis):
    found = find_candidates(analysis, SETTINGS, 8)
    assert len(found) >= 3
    assert [c.total_score for c in found] == sorted((c.total_score for c in found), reverse=True)
    for c in found:
        assert c.transcript.endswith((".", "?"))
        assert c.duration <= 20.5
        assert all(q in c.transcript for q in c.source_quotes)


def test_question_opening_beats_flat_text(analysis):
    flat = VideoAnalysis(media=analysis.media, transcript=make_transcript("Стол стоит возле стены. Дверь белая и ровная. " * 3))
    window = Window(0, 8)
    strong, weak = score_window(analysis, window, SETTINGS), score_window(flat, window, SETTINGS)
    assert strong.hook_score > weak.hook_score
    assert strong.total_score > weak.total_score


def test_laughter_raises_emotion(analysis):
    laugh = AudioAnalysis(events=[TimelineEvent(kind=EventKind.laughter, start=2, end=4, strength=1)])
    loud = analysis.model_copy(update={"audio": laugh})
    assert score_window(loud, Window(0, 8), SETTINGS).emotion_score > score_window(analysis, Window(0, 8), SETTINGS).emotion_score


def test_content_type_changes_total(analysis):
    drama = SETTINGS.model_copy(update={"content_type": ContentType.dramatic})
    assert score_window(analysis, Window(0, 8), drama).total_score != score_window(analysis, Window(0, 8), SETTINGS).total_score


@pytest.mark.parametrize("duration", [10, 45, 200])
def test_three_candidates_even_without_speech(duration):
    silent = VideoAnalysis(media=MediaInfo(duration=duration, width=1280, height=720, fps=30, video_codec="h264"))
    found = find_candidates(silent, ProcessingSettings(), 8)
    assert len(found) >= 3
    assert all("no_speech" in c.risk_flags and c.end_time <= duration for c in found)


def test_single_sentence_gives_variants():
    t = make_transcript("Я расскажу вам историю, которая случилась давно, и вы поймёте, зачем нужен план, а потом решите сами.")
    a = VideoAnalysis(media=MediaInfo(duration=t.words[-1].end + 0.3, width=1280, height=720, fps=30, video_codec="h264"), transcript=t)
    assert len(find_candidates(a, ProcessingSettings(), 8)) >= 3


def test_sensitive_topics_are_flagged():
    t = make_transcript("Это лекарство поможет. Диагноз ставит врач.")
    a = VideoAnalysis(media=MediaInfo(duration=20, width=1280, height=720, fps=30, video_codec="h264"), transcript=t)
    assert "medical_claim" in score_window(a, Window(0, 5), SETTINGS).risk_flags


def test_candidate_schema_is_strict(analysis):
    data = score_window(analysis, Window(0, 8), SETTINGS).model_dump()
    with pytest.raises(ValidationError):
        Candidate.model_validate({**data, "hook_score": 120})
    with pytest.raises(ValidationError):
        Candidate.model_validate({**data, "end_time": 0})
    with pytest.raises(ValidationError):
        Candidate.model_validate({**data, "extra": 1})
