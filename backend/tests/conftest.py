from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

os.environ["REKORTERTIK_DATA_DIR"] = tempfile.mkdtemp(prefix="rekortertik-test-")
os.environ["REKORTERTIK_ALLOWED_HOSTS"] = "testserver,localhost"
os.environ["REKORTERTIK_DEVICE"] = "cpu"

import pytest

from rekortertik.cache import CacheStore
from rekortertik.config import get_config
from rekortertik.director import Director
from rekortertik.schemas import MediaInfo, Transcript, TranscriptSegment, VideoAnalysis, Word

TEXT = ("Почему большинство людей бросают новое дело через месяц? Оказалось, что главная ошибка в самом начале. "
        "Однажды я решил бегать по 10 километров. Но через неделю я лежал с больным коленом. "
        "Тогда я начал с пяти минут в день. В итоге я пробежал свой первый марафон.")


def make_words(text: str, start: float = 0.2, step: float = 0.4) -> list[Word]:
    words, t = [], start
    for token in text.split():
        words.append(Word(start=round(t, 2), end=round(t + step * 0.8, 2), text=token))
        t += step + (0.3 if token.endswith((".", "?", "!")) else 0)
    return words


def make_transcript(text: str = TEXT, start: float = 0.2, step: float = 0.4) -> Transcript:
    words = make_words(text, start, step)
    return Transcript(language="ru", segments=[TranscriptSegment(start=words[0].start, end=words[-1].end, text=text, words=words)])


class FakeRecognizer:
    """Возвращает готовый текст: тесты не скачивают модель."""
    calls = 0

    def __init__(self, text: str = TEXT, step: float = 0.2):
        self.text, self.step = text, step

    def recognize(self, samples, language, translate, prompt, tick):  # noqa: ANN001, ANN201
        FakeRecognizer.calls += 1
        tick(0.5)
        limit = len(samples) / 16000
        words = [w for w in make_words(self.text, step=self.step) if w.end < limit]
        return "ru", [TranscriptSegment(start=words[0].start, end=words[-1].end, text=self.text, words=words)]


@pytest.fixture
def analysis() -> VideoAnalysis:
    transcript = make_transcript()
    return VideoAnalysis(media=MediaInfo(duration=transcript.words[-1].end + 1, width=1920, height=1080, fps=25,
                                         video_codec="h264"), transcript=transcript)


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """10 секунд: движущаяся картинка, склейка на 5-й секунде и звук с паузой."""
    path = tmp_path_factory.mktemp("media") / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=5", "-f", "lavfi", "-i", "mandelbrot=s=640x360:r=25",
        "-f", "lavfi", "-i", "aevalsrc='0.3*sin(2*PI*220*t)*(0.6+0.4*sin(2*PI*3*t))*(1-between(t,6,7.5))':d=10:s=44100",
        "-filter_complex", "[1:v]trim=duration=5,setpts=PTS-STARTPTS[b];[0:v][b]concat=n=2:v=1[v]",
        "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(path),
    ], check=True)
    return path


@pytest.fixture
def director(tmp_path: Path) -> Director:
    return Director(get_config(), CacheStore(tmp_path / "cache"), recognizer_factory=lambda _: FakeRecognizer())
