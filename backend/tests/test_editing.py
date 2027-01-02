from conftest import make_words

from rekortertik.layout_engine import build_shots
from rekortertik.schemas import (
    Box,
    ClipFormat,
    EventKind,
    FrameFaces,
    LayoutMode,
    MediaInfo,
    ProcessingSettings,
    ScreenText,
    TimelineEvent,
    VideoAnalysis,
    VisualAnalysis,
    Word,
)
from rekortertik.transcription.service import join_tokens, plan_chunks
from rekortertik.video_editor.cutting import drop_repeats, keep_ranges

W = [Word(start=1, end=1.5, text="первое"), Word(start=4.5, end=5, text="второе")]


def test_long_pause_is_cut_but_natural_pause_stays():
    ranges = keep_ranges(0.9, 5.2, W, [], ProcessingSettings(max_pause=1, min_pause=0.3))
    assert len(ranges) == 2
    left = (ranges[0][1] - 1.5) + (4.5 - ranges[1][0])
    assert 0.25 <= left <= 0.35


def test_laughter_and_off_mode_keep_pause():
    laugh = [TimelineEvent(kind=EventKind.laughter, start=2, end=4)]
    assert len(keep_ranges(0.9, 5.2, W, laugh, ProcessingSettings())) == 1
    assert keep_ranges(0.9, 5.2, W, [], ProcessingSettings(cutting="off")) == [(0.9, 5.2)]


def test_repeated_take_removed_but_rhetoric_kept():
    texts = [w.text for w in drop_repeats(make_words("итак мы начинаем итак мы начинаем сегодня"))]
    assert texts == ["итак", "мы", "начинаем", "сегодня"]
    assert len(drop_repeats(make_words("очень очень важно"))) == 3


def video(faces=(), texts=(), size=(1920, 1080)):
    return VideoAnalysis(media=MediaInfo(duration=20, width=size[0], height=size[1], fps=25, video_codec="h264"),
                         visual=VisualAnalysis(faces=list(faces), texts=list(texts)))


def face(t, x, w=0.12):
    return FrameFaces(t=t, faces=[Box(x=x, y=0.2, w=w, h=0.3)])


def layouts(a, dense=None, requested=LayoutMode.auto):
    return build_shots(a, [(0, 10)], [], requested, ClipFormat.vertical, True, dense)


def test_face_is_centered():
    [s] = layouts(video([face(t, 0.7) for t in range(10)]))
    assert s.layout == LayoutMode.face and abs(s.focus_x - 0.76) < 0.01 and not s.track


def test_camera_follows_moving_face():
    dense = [face(i / 5, 0.1 + i * 0.012) for i in range(50)]
    [s] = layouts(video(dense), dense)
    crop = 9 / 16 / (16 / 9)
    assert len(s.track) >= 2
    for f in dense:
        after = next((p for p in s.track if p.t >= f.t), s.track[-1])
        before = [p for p in s.track if p.t <= f.t][-1]
        part = 0 if after.t == before.t else (f.t - before.t) / (after.t - before.t)
        camera = min(1 - crop / 2, max(crop / 2, before.x + (after.x - before.x) * part))
        box = f.faces[0]
        assert camera - crop / 2 <= box.x + 0.001 and box.x + box.w <= camera + crop / 2 + 0.001


def test_interface_and_wide_groups_are_not_cropped():
    wide = ScreenText(t=5, text="Меню настроек", box=Box(x=0.1, y=0.1, w=0.7, h=0.05))
    assert layouts(video([face(t, 0.4) for t in range(10)], [wide]))[0].layout == LayoutMode.fit_blur
    two = [FrameFaces(t=t, faces=[Box(x=0.05, y=0.2, w=0.1, h=0.3), Box(x=0.8, y=0.2, w=0.1, h=0.3)]) for t in range(10)]
    assert layouts(video(two))[0].layout == LayoutMode.fit_blur
    assert layouts(video())[0].layout == LayoutMode.fit_blur


def test_crop_changes_only_on_cuts():
    a = video([face(t, 0.1 if t < 5 else 0.7) for t in range(10)])
    shots = build_shots(a, [(0, 10)], [5.0], LayoutMode.auto, ClipFormat.vertical, True)
    assert [s.end for s in shots] == [5.0, 10]
    assert shots[0].focus_x < 0.3 < 0.6 < shots[1].focus_x


def test_chunks_split_in_silence():
    loud = [-20.0] * 7000
    loud[3050:3070] = [-60.0] * 20
    chunks = plan_chunks(700, loud, 0.1)
    assert chunks[0][0] == 0 and chunks[-1][1] == 700
    assert 305 <= chunks[0][1] <= 307


def test_tokens_are_joined():
    assert [w.text for w in join_tokens([(0, 1, " 4", 1), (1, 1.2, "%", 1), (1.3, 2, " налог", 1)])] == ["4%", "налог"]
