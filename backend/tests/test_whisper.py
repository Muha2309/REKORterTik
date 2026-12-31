"""Запускается отдельно: make test-whisper. Нужны интернет при первом запуске и файл с речью."""

import os
from pathlib import Path

import pytest

from rekortertik.transcription.service import WhisperRecognizer, extract_audio, read_wav

pytestmark = pytest.mark.whisper


def test_real_speech(tmp_path):
    source = os.getenv("SPEECH_FILE")
    if not source:
        pytest.skip("Укажите SPEECH_FILE=путь к файлу с речью")
    wav = extract_audio(Path(source), tmp_path / "a.wav", 0, lambda _: None)
    _, segments = WhisperRecognizer("tiny", "cpu", 1).recognize(read_wav(wav, 0, 60), None, False, "", lambda _: None)
    words = [w for s in segments for w in s.words]
    assert len(words) > 5
    assert all(a.start <= b.start for a, b in zip(words, words[1:], strict=False))
