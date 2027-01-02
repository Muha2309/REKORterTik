import json

import httpx
import pytest
from pydantic import SecretStr

from rekortertik.config import get_config
from rekortertik.director.llm import available, review_segment
from rekortertik.director.service import Director
from rekortertik.hook_generation import MIN_HOOKS, heuristic_hooks, hook_problems, merge_hooks
from rekortertik.schemas import ContentType, Hook, LLMSettings, MediaInfo, ProcessingSettings, VideoAnalysis
from rekortertik.scoring import Window, score_window

SETTINGS = ProcessingSettings(min_clip=5, max_clip=20)


@pytest.fixture
def candidate(analysis):
    return score_window(analysis, Window(0, 14), SETTINGS)


@pytest.mark.parametrize("content_type", list(ContentType))
def test_at_least_five_valid_hooks(candidate, content_type):
    hooks = heuristic_hooks(candidate, content_type)
    assert len(hooks) >= MIN_HOOKS
    assert len({h.text for h in hooks}) == len(hooks)
    for h in hooks:
        assert not hook_problems(h.text, candidate.transcript, candidate.duration)


def test_five_hooks_without_speech():
    silent = VideoAnalysis(media=MediaInfo(duration=30, width=1280, height=720, fps=30, video_codec="h264"))
    assert len(heuristic_hooks(score_window(silent, Window(0, 10), SETTINGS), ContentType.diy)) >= MIN_HOOKS


@pytest.mark.parametrize("text,problem", [
    ("Гарантированный результат", "запрещённая"), ("Учёные доказали, что бег полезен", "запрещённая"),
    ("99 способов начать бегать", "число"), ("Он сказал: «я сдаюсь навсегда»", "цитата"), ("ы" * 100, "длина"),
])
def test_bad_hooks_are_rejected(candidate, text, problem):
    assert any(problem in p for p in hook_problems(text, candidate.transcript, candidate.duration))


def test_invented_llm_hooks_are_dropped(candidate):
    good = Hook(text="Почему новое дело бросают через месяц?", style=ContentType.educational, origin="llm")
    bad = Hook(text="Я похудел на 40 кг", style=ContentType.dramatic, origin="llm")
    merged = merge_hooks([bad, good], candidate, ContentType.educational)
    assert merged[0] == good
    assert bad not in merged and len(merged) >= MIN_HOOKS


def review(**extra):
    return {"hook_score": 90, "curiosity_score": 90, "emotion_score": 90, "story_score": 90, "reason": "Сильный вопрос",
            "title": "Почему бросают новое дело", "caption": "История про бег", "cover_text": "Главная ошибка",
            "hooks": [{"text": "Главная ошибка в начале", "style": "dramatic"}], **extra}


def client(*bodies):
    queue = list(bodies)
    return httpx.Client(transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json={"choices": [{"message": {"content": queue.pop(0)}}]})))


def test_llm_answer_is_validated_and_retried(candidate):
    settings = LLMSettings(provider="ollama", model="test")
    answer = review_segment(candidate, settings, ContentType.diy, [], [], client("не json", json.dumps(review())))
    assert answer and answer.title == "Почему бросают новое дело"
    broken = json.dumps(review(hook_score=500))
    assert review_segment(candidate, settings, ContentType.diy, [], [], client(broken, broken)) is None


@pytest.mark.parametrize("provider,expected", [("ollama", "json_schema"), ("openai", "json_object")])
def test_answer_format_depends_on_provider(candidate, monkeypatch, provider, expected):
    monkeypatch.setattr(get_config(), "openai_api_key", SecretStr("test"))
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(review())}}]})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    assert review_segment(candidate, LLMSettings(provider=provider, model="test"), ContentType.diy, [], [], http)
    assert sent[0]["response_format"]["type"] == expected
    assert ("reasoning_effort" in sent[0]) == (provider == "ollama")


def test_llm_facts_are_checked(candidate):
    from rekortertik.director.llm import SegmentReview
    applied = Director._apply_review(candidate, SegmentReview.model_validate(review(title="Он пробежал 500 км")), [])
    assert applied.suggested_title == candidate.suggested_title  # выдуманное число не прошло
    assert applied.cover_text == "Главная ошибка"
    assert applied.total_score > candidate.total_score


def test_cloud_provider_needs_key(monkeypatch):
    monkeypatch.setattr(get_config(), "openrouter_api_key", None)
    assert "нет ключа" in (available(LLMSettings(provider="openrouter", model="x")) or "")
