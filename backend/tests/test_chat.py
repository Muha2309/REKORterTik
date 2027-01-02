import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from rekortertik.director import PlanOptions
from rekortertik.ingestion.service import probe
from rekortertik.layout_engine import build_shots, plan_chat
from rekortertik.scene_analysis.face_mask import draw_mask
from rekortertik.scene_analysis.windows import (
    check_clip,
    detect_recording,
    detect_windows,
    find_pair,
    still_there,
)
from rekortertik.schemas import (
    Area,
    Box,
    ChatPlan,
    ChatSettings,
    ChatWindows,
    ClipFormat,
    CropShot,
    EditPlan,
    FrameFaces,
    LayoutMode,
    MediaInfo,
    OutputSettings,
    ProcessingSettings,
    SubtitleStyle,
    VideoAnalysis,
)
from rekortertik.subtitle_engine import build_ass
from rekortertik.video_editor.render import render

WINDOWS = ChatWindows(guest=Area(x=0.05, y=0.1, w=0.4, h=0.6), own=Area(x=0.55, y=0.1, w=0.4, h=0.6))
MEDIA = MediaInfo(duration=20, width=1920, height=1200, fps=30, video_codec="h264")


def screen(count=14, left=(40, 60, 440, 400), right=(480, 60, 920, 400), shelf=True):
    """Тёмный сайт с кнопками и два окна: слева всё меняется, справа стоит камера и двигается человек."""
    rng = np.random.default_rng(1)
    room = cv2.GaussianBlur(rng.integers(90, 200, (right[3] - right[1], right[2] - right[0], 3), np.uint8), (0, 0), 25)
    if shelf:  # неподвижная мебель внутри окна не должна стать его границей
        room[:, 120:128] = 20
    frames = []
    for _ in range(count):
        f = np.full((600, 960, 3), 32, np.uint8)
        f[480:530, 40:200], f[480:530, 300:460] = (200, 80, 40), (60, 60, 220)
        x0, y0, x1, y1 = left
        f[y0:y1, x0:x1] = cv2.resize(rng.integers(60, 255, (6, 8, 3), np.uint8), (x1 - x0, y1 - y0))
        x0, y0, x1, y1 = right
        f[y0:y1, x0:x1] = cv2.add(room, rng.integers(0, 8, room.shape, np.uint8))
        px = x0 + 180 + int(rng.integers(0, 60))
        cv2.circle(f, (px, (y0 + y1) // 2), 60, (90, 120, 200), -1)
        frames.append(f)
    return frames


def site(kind, count=14, seed=3, scale=1.0):
    """Две настоящие раскладки: чат на весь экран с полосой кнопок снизу и чат внутри программы для стрима."""
    rng = np.random.default_rng(seed)
    if kind == "full":
        left, right = (0, 0, 480, 444), (480, 0, 960, 444)
    else:
        left = (190, 147, 190 + int(287 * scale), 147 + int(246 * scale))
        right = (left[2] + 1, 147, left[2] + 1 + int(292 * scale), left[3])
    room = cv2.GaussianBlur(rng.integers(90, 200, (right[3] - right[1], right[2] - right[0], 3), np.uint8), (0, 0), 20)
    room[:, 90:96], room[150:156] = 30, 40  # шкаф и край стола
    frames = []
    for i in range(count):
        f = np.full((600, 960, 3), 24, np.uint8)
        if kind == "full":
            cv2.rectangle(f, (6, 450), (954, 588), (44, 44, 44), -1)
            for y in (570, 576):
                f[y:y + 2, 6:954] = 90
            for x in (20, 140, 260, 500, 620, 800):
                cv2.rectangle(f, (x, 470), (x + 100, 540), (200, 90, 40), -1)
        else:
            for x in range(0, 960, 60):
                f[:, x:x + 1] = 60
            for y in range(0, 600, 40):
                f[y:y + 1, :] = 60
            cv2.rectangle(f, (186, 120), (774, 474), (50, 50, 50), -1)
            for x in (200, 300, 400, 560, 660):
                cv2.rectangle(f, (x, left[3] + 12), (x + 80, left[3] + 50), (180, 120, 40), -1)
        x0, y0, x1, y1 = left
        f[y0:y1, x0:x1] = cv2.resize(rng.integers(40, 255, (5, 6, 3), np.uint8), (x1 - x0, y1 - y0))
        x0, y0, x1, y1 = right
        f[y0:y1, x0:x1] = cv2.add(room, rng.integers(0, 8, room.shape, np.uint8))
        for part in (0.3, 0.7):
            px = x0 + int((x1 - x0) * part) + int(rng.integers(-15, 15))
            cv2.ellipse(f[y0:y1, x0:x1], (px - x0, int((y1 - y0) * 0.75)), ((x1 - x0) // 7, (y1 - y0) // 3), 0, 0, 360, (60, 60, 60 + 9 * i), -1)
        frames.append(f)
    faces = [[((r[0] + r[2]) / 2, (r[1] + r[3]) / 2) for r in (left, right)] if i % 2 else [] for i in range(count)]
    return frames, faces, left, right


@pytest.mark.parametrize("kind,scale,seed", [("full", 1, 3), ("full", 1, 4), ("studio", 1, 3), ("studio", 0.9, 5)])
def test_site_buttons_stay_outside(kind, scale, seed):
    frames, faces, left, right = site(kind, seed=seed, scale=scale)
    pair = find_pair(frames, faces)
    assert pair is not None
    a, b = sorted(pair)
    assert near(a, left) and near(b, right), (a, b, left, right)


def near(rect, wanted):
    return all(abs(a - b) <= 4 for a, b in zip(rect, wanted, strict=True))


@pytest.mark.parametrize("left,right", [((40, 60, 440, 400), (480, 60, 920, 400)), ((10, 40, 470, 440), (480, 40, 950, 440))])
def test_windows_are_found(left, right):
    frames = screen(left=left, right=right)
    faces = [[((left[0] + left[2]) / 2, 200), ((right[0] + right[2]) / 2, 200)]] * len(frames)
    pair = find_pair(frames, faces)
    assert pair is not None
    a, b = sorted(pair)
    assert near(a, left) and near(b, right)


def test_own_window_is_the_steady_one(monkeypatch):
    class TwoFaces:
        def __init__(self, *_):
            pass

        def find(self, _):
            return [Box(x=0.2, y=0.3, w=0.05, h=0.1), Box(x=0.7, y=0.3, w=0.05, h=0.1)]

    monkeypatch.setattr("rekortertik.scene_analysis.windows.FaceDetector", TwoFaces)
    frames = screen()
    found = detect_windows(frames)
    assert found and found.own.x > 0.45 and found.guest.x < 0.1
    assert still_there(frames, found)
    assert not still_there([np.full_like(f, 32) for f in frames], found)


def test_ordinary_video_has_no_windows():
    rng = np.random.default_rng(2)
    frames = [cv2.GaussianBlur(rng.integers(0, 255, (540, 960, 3), np.uint8), (0, 0), 30) for _ in range(8)]
    assert find_pair(frames, [[(300, 200), (700, 200)]] * 8) is None


def faces(*xs):
    return [FrameFaces(t=t, faces=[Box(x=x, y=0.3, w=0.05, h=0.12) for x in xs]) for t in range(10)]


def test_chat_shots_keep_both_hosts():
    chat = plan_chat(WINDOWS, "window", faces(0.2, 0.68, 0.8), MEDIA)
    assert not chat.own_fit and abs(chat.own_x - 0.5) < 0.05
    assert plan_chat(WINDOWS, "window", faces(0.2, 0.55, 0.9), MEDIA.model_copy(update={"width": 2600})).own_fit
    shots = build_shots(VideoAnalysis(media=MEDIA), [(0, 5), (6, 10)], [], LayoutMode.auto, ClipFormat.vertical, True, [], chat)
    assert [s.layout for s in shots] == [LayoutMode.chat] * 2
    [plain] = build_shots(VideoAnalysis(media=MEDIA), [(0, 5)], [], LayoutMode.chat, ClipFormat.vertical, True)
    assert plain.layout == LayoutMode.fit_blur  # окон нет


def test_mask_hides_everything_when_face_is_lost():
    face = [(0.5, 0.5, 0.2, 0.3)]
    masks = draw_mask([face] * 5 + [[]] * 12)
    assert masks[0, 60, 80] == 255 and masks[0, 0, 0] == 0
    assert masks[6, 60, 80] == 255 and masks[6, 0, 0] == 0  # лицо пропало на мгновение
    assert (masks[12] == 255).all()


@pytest.fixture(scope="module")
def chat_video(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("chat") / "chat.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=0x202020:s=960x600:r=25:d=4",
                    "-f", "lavfi", "-i", "testsrc2=s=384x360:r=25:d=4", "-f", "lavfi", "-i", "testsrc2=s=384x360:r=25:d=4",
                    "-f", "lavfi", "-i", "sine=f=300:d=4", "-filter_complex",
                    "[0][1]overlay=48:60[a];[a][2]overlay=528:60[v]", "-map", "[v]", "-map", "3:a",
                    "-c:v", "libx264", "-preset", "ultrafast", str(path)], check=True)
    return path


def sharpness(image: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def first_frame(path: Path) -> np.ndarray:
    reader = cv2.VideoCapture(str(path))
    for _ in range(4):
        ok, frame = reader.read()
    assert ok
    return frame


@pytest.mark.ffmpeg
@pytest.mark.parametrize("blur", ["window", "face", "off"])
def test_guest_is_hidden_and_host_is_sharp(chat_video, tmp_path, blur):
    plan = EditPlan(source=str(chat_video), start_time=0, end_time=4, chat=ChatPlan(windows=WINDOWS, blur=blur),
                    shots=[CropShot(start=0, end=1.5, layout="chat"), CropShot(start=2, end=3.5, layout="chat", zoom=1.08)],
                    subtitles=SubtitleStyle(enabled=False), output=OutputSettings(height=640, preset="ultrafast"))
    path, _, _ = render(plan, probe(chat_video), tmp_path / f"{blur}.mp4", tmp_path)
    frame = first_frame(path)
    assert frame.shape[:2] == (640, 360)
    guest, own = sharpness(frame[10:300]), sharpness(frame[340:630])
    assert own > 200
    assert guest > 200 if blur == "off" else guest < 20


@pytest.mark.ffmpeg
def test_guest_is_hidden_in_horizontal_format(chat_video, tmp_path):
    plan = EditPlan(source=str(chat_video), start_time=0, end_time=4, chat=ChatPlan(windows=WINDOWS), format="16:9",
                    shots=[CropShot(start=0, end=1.5, layout="fit_blur")], subtitles=SubtitleStyle(enabled=False),
                    output=OutputSettings(height=1280, preset="ultrafast"))
    frame = first_frame(render(plan, probe(chat_video), tmp_path / "wide.mp4", tmp_path)[0])
    left, top, width, height = 64, 0, 1152, 720  # кадр 16:10 внутри 16:9
    def part(a: Area) -> np.ndarray:
        x, y = left + a.x * width, top + a.y * height
        return frame[int(y):int(y + a.h * height), int(x):int(x + a.w * width)]
    assert sharpness(part(WINDOWS.guest)) < 20 < 200 < sharpness(part(WINDOWS.own))


@pytest.mark.ffmpeg
def test_director_uses_manual_windows_and_warns_when_lost(director, chat_video, monkeypatch):
    from conftest import make_transcript

    from rekortertik.scoring import Window, score_window
    media = probe(chat_video)
    settings = ProcessingSettings(ocr=False, min_clip=3)
    analysis = VideoAnalysis(media=media, transcript=make_transcript(step=0.1))
    candidate = score_window(analysis, Window(0, 3.5), settings)
    manual = PlanOptions(chat=ChatSettings(windows=WINDOWS))
    plan = director.create_edit_plan(chat_video, analysis, candidate, [], settings, manual)
    assert plan.chat and plan.chat.windows == WINDOWS and plan.shots[0].layout == "chat" and not plan.privacy_warning
    monkeypatch.setattr(director, "recording_windows", lambda *_: ChatWindows(
        guest=Area(x=0.1, y=0.3, w=0.3, h=0.3), own=Area(x=0.6, y=0.3, w=0.3, h=0.3)))
    lost = director.create_edit_plan(chat_video, analysis, candidate, [], settings)
    assert lost.chat is None  # других окон на этих кадрах нет: лиц не видно
    assert any(i.code == "privacy" for i in director.validate_edit_plan(lost, media).issues)


@pytest.fixture
def faces_in_both(monkeypatch):
    class TwoFaces:
        def __init__(self, *_):
            pass

        def find(self, _):
            return [Box(x=0.3, y=0.35, w=0.05, h=0.1), Box(x=0.6, y=0.35, w=0.05, h=0.1)]

    monkeypatch.setattr("rekortertik.scene_analysis.windows.FaceDetector", TwoFaces)


def test_window_size_may_change_inside_recording(faces_in_both):
    small, big = site("studio", count=18, scale=0.85)[0], site("studio", count=18)[0]
    whole = detect_recording(small + big)
    assert whole and whole.own.x > whole.guest.x
    for frames, width in ((small[:14], 0.85), (big[:14], 1)):
        found = check_clip(frames, whole)
        assert found.windows and not found.warning
        assert abs(found.windows.guest.w - 287 * width / 960) < 0.012
    assert check_clip(small[:9] + big[:5], whole).warning
    assert check_clip([np.full((600, 960, 3), 30, np.uint8)] * 14, whole).windows is None


def test_subtitles_move_under_the_seam():
    from conftest import make_words
    plan = EditPlan(source="x", start_time=0, end_time=3, shots=[CropShot(start=0, end=3, layout="chat")], words=make_words("раз два"))
    assert "\\an8\\pos(" in build_ass(plan)
    assert "\\an8" not in build_ass(plan.model_copy(update={"shots": [CropShot(start=0, end=3, layout="face")]}))


def test_v1_settings_still_load():
    old = ProcessingSettings().model_dump(mode="json")
    for key in ("chat", "censor", "viewers"):
        del old[key]
    old["subtitles"]["position"] = "lower"
    assert ProcessingSettings.model_validate(old).subtitles.position == "auto"
    new = ProcessingSettings(subtitles=SubtitleStyle(position="lower")).model_dump(mode="json")
    assert ProcessingSettings.model_validate(new).subtitles.position == "lower"


def moving_chat(big=20, low=8):
    """Большую часть записи окна наверху, а в начале они мельче и стоят на месте нынешних кнопок."""
    rng = np.random.default_rng(7)
    frames = []
    for i in range(low + big):
        f = np.full((600, 960, 3), 24, np.uint8)
        f[147:528, 190:770] = 50
        f[528:531, 186:774] = f[144:147, 186:774] = 110  # рамка программы стоит всегда
        f[144:531, 187:190] = f[144:531, 770:773] = f[144:531, 478:480] = 110
        y0, y1 = (330, 528) if i < low else (147, 390)
        f[y0:y1, 190:478] = cv2.resize(rng.integers(60, 255, (5, 6, 3), np.uint8), (288, y1 - y0))
        f[y0:y1, 480:770] = cv2.add(np.full((y1 - y0, 290, 3), 150, np.uint8), rng.integers(0, 8, (y1 - y0, 290, 3), np.uint8))
        cv2.circle(f, (620 + int(rng.integers(-20, 20)), (y0 + y1) // 2 + 20), 60, (80, 90, 180), -1)
        if i >= low:
            for x in (200, 300, 400, 520, 640):
                cv2.rectangle(f, (x, 430), (x + 80, 480), (180, 120, 40), -1)
        frames.append(f)
    return frames


def test_buttons_stay_outside_when_windows_moved_earlier(faces_in_both):
    frames = moving_chat()
    whole = detect_recording(frames)
    found = check_clip(frames[10:24], whole)
    assert found.windows and abs(found.windows.guest.y + found.windows.guest.h - 390 / 600) < 0.012, (whole, found)
    assert abs(found.windows.own.y + found.windows.own.h - 390 / 600) < 0.012
    assert abs(whole.guest.y + whole.guest.h - 390 / 600) < 0.012
