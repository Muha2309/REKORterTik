import re

import pytest
from conftest import make_words

from rekortertik.layout_engine import SAFE_ZONES
from rekortertik.schemas import CropShot, EditPlan, LayoutMode, Platform, SubtitleStyle, Word
from rekortertik.subtitle_engine import build_ass, build_srt, map_words
from rekortertik.subtitle_engine.service import text_width


def shot(a, b):
    return CropShot(start=a, end=b, layout=LayoutMode.center)


def plan(words, shots, **extra):
    return EditPlan(source="x.mp4", start_time=shots[0].start, end_time=shots[-1].end, shots=shots, words=words, **extra)


def seconds(stamp):
    h, m, s = stamp.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def dialogues(ass, style):
    return [line.split(",", 9) for line in ass.splitlines() if line.startswith("Dialogue") and f",{style}," in line]


def test_words_move_with_cuts():
    words = [Word(start=10.5, end=11, text="раз"), Word(start=12.5, end=13, text="вырезано"), Word(start=15.2, end=15.6, text="два")]
    mapped = map_words(words, [shot(10, 12), shot(15, 17)])
    assert [(w.text, w.start) for w in mapped] == [("раз", 0.5), ("два", 2.2)]


def test_events_do_not_overlap_and_stay_inside_clip():
    p = plan(make_words("один два три четыре пять шесть семь восемь. девять десять"), [shot(0, 5)])
    events = [(seconds(d[1]), seconds(d[2])) for d in dialogues(build_ass(p), "Sub")]
    assert len(events) == 10
    assert all(a < b for a, b in events)
    assert all(prev[1] <= nxt[0] + 0.011 for prev, nxt in zip(events, events[1:], strict=False))
    assert events[-1][1] <= 5.01


def test_spoken_word_is_highlighted():
    p = plan(make_words("один два три"), [shot(0, 3)], subtitles=SubtitleStyle(highlight_color="#FF0000"))
    first, second, _ = dialogues(build_ass(p), "Sub")
    assert "\\c&H000000FF&" in first[9] and "}один{" in first[9]
    assert "}два{" in second[9]


@pytest.mark.parametrize("platform", list(Platform))
def test_text_fits_safe_zone(platform):
    long = "Достопримечательность высокопревосходительство электрофотополупроводниковый"
    p = plan(make_words(long), [shot(0, 5)], platform=platform, hook=long, subtitles=SubtitleStyle(size=160))
    zone = SAFE_ZONES[platform]
    limit = 1080 * (1 - zone.left - zone.right)
    ass = build_ass(p)
    for d in dialogues(ass, "Sub") + dialogues(ass, "Hook"):
        size = int(re.findall(r"\\fs(\d+)", d[9])[0])
        assert text_width(re.sub(r"{[^}]*}", "", d[9]), "Inter", size) <= limit
        x, y = map(int, re.findall(r"\\pos\((\d+),(\d+)\)", d[9])[0])
        assert 1920 * zone.top <= y <= 1920 * (1 - zone.bottom) + 1


def test_user_text_cannot_inject_tags():
    ass = build_ass(plan(make_words("{\\fs900}взлом"), [shot(0, 2)], hook="{\\b1}хук\\N"))
    assert "\\fs900" not in ass and "\\b1" not in ass


def test_disabled_subtitles():
    assert not dialogues(build_ass(plan(make_words("тест"), [shot(0, 2)], subtitles=SubtitleStyle(enabled=False))), "Sub")


def test_srt():
    text = build_srt(plan(make_words("Привет мир."), [shot(0, 2)]))
    assert text.startswith("1\n00:00:00,200 --> ") and "Привет мир." in text
