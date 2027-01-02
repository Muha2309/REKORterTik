"""Транскрипция faster-whisper по частям. Каждая часть кэшируется, поэтому остановка не теряет работу."""

from __future__ import annotations

import contextlib
import logging
import re
import wave
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

import numpy as np

from ..cache import CacheStore
from ..config import get_config
from ..monitoring.system import cuda_available
from ..proc import Progress, run_ffmpeg
from ..schemas import Transcript, TranscriptSegment, Word

RATE = 16000
CHUNK_SECONDS = 300.0


def extract_audio(source: Path, target: Path, duration: float, progress: Progress) -> Path:
    if not target.exists():
        tmp = target.with_name(f".{uuid4().hex}.wav")  # два воркера могут готовить один и тот же файл
        run_ffmpeg(["-i", str(source), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(RATE),
                    "-c:a", "pcm_s16le", str(tmp)], duration, progress)
        tmp.replace(target)
    return target


def clean_speech(wav: Path, target: Path) -> Path:
    """Копия для второго прослушивания: гул и шум приглушены, тихая речь поднята."""
    if not target.exists():
        tmp = target.with_name(f".{uuid4().hex}.wav")
        run_ffmpeg(["-i", str(wav), "-af", "highpass=f=90,afftdn=nr=12:nf=-35,speechnorm=e=6:p=0.9",
                    "-ar", str(RATE), "-c:a", "pcm_s16le", str(tmp)])
        tmp.replace(target)
    return target


def wav_duration(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def read_wav(path: Path, start: float, end: float) -> np.ndarray:
    with wave.open(str(path)) as w:
        first = min(w.getnframes(), max(0, int(start * RATE)))
        w.setpos(first)
        raw = w.readframes(max(0, int(end * RATE) - first))
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def plan_chunks(duration: float, loudness: list[float], hop: float, target: float = CHUNK_SECONDS,
                slack: float = 20.0) -> list[tuple[float, float]]:
    """Режет длинный звук в самых тихих местах рядом с границей, чтобы не рвать слова."""
    bounds = [0.0]
    levels = np.asarray(loudness, dtype=float)
    while duration - bounds[-1] > target * 1.3:
        want = bounds[-1] + target
        lo, hi = int((want - slack) / hop), int((want + slack) / hop)
        window = levels[lo:hi]
        if len(window) >= 5:
            smooth = np.convolve(window, np.ones(5) / 5, mode="same")
            smooth[:2] = smooth[-2:] = np.inf  # края свёртки занижены
            want = (lo + int(np.argmin(smooth))) * hop
        bounds.append(round(want, 3))
    return list(zip(bounds, [*bounds[1:], duration], strict=True))


# Whisper подставляет эти строки из чужих титров, когда речи не слышно.
GHOSTS = re.compile(r"dimatorzok|субтитры (?:сделал|создавал|подогнал|делал)|редактор субтитров|корректор а\.|"
                    r"продолжение следует|спасибо за (?:просмотр|внимание)[.!]*$|amara\.org|"
                    r"thanks? (?:you )?for watching[.!]*$|подпис(?:ывайтесь|ывайся) на (?:мой )?канал[.!]*$", re.I)


def is_ghost(text: str, probability: float, no_speech: float = 0, repeat: float = 1) -> bool:
    """Выдуманный кусок: чужие титры, зацикленный повтор или уверенная тишина с неуверенным текстом."""
    if re.search(r"dimatorzok|amara\.org|редактор субтитров", text, re.I):
        return True
    return bool(GHOSTS.search(text) and probability < 0.75) or repeat > 2.6 or (no_speech > 0.6 and probability < 0.45)


def confidence(words: list[Word]) -> float:
    """Средняя уверенность, взвешенная по длине слова: «и» и «а» почти ничего не значат."""
    weight = sum(len(w.text) for w in words)
    return sum(w.probability * len(w.text) for w in words) / weight if weight else 0.0


def weak_ranges(transcript: Transcript, limit: float = 0.62, longest: float = 28.0) -> list[tuple[float, float]]:
    """Отрезки, где распознавание сомневалось. Соседние склеиваются, чтобы модель слышала контекст."""
    result: list[tuple[float, float]] = []
    for s in transcript.segments:
        if s.words and confidence(s.words) < limit:
            if result and s.start - result[-1][1] < 1.5 and s.end - result[-1][0] <= longest:
                result[-1] = (result[-1][0], s.end)
            else:
                result.append((s.start, s.end))
    return result


def replace_range(transcript: Transcript, start: float, end: float, found: list[TranscriptSegment]) -> Transcript:
    kept = [s for s in transcript.segments if not start <= (s.start + s.end) / 2 <= end]
    return transcript.model_copy(update={"segments": sorted([*kept, *found], key=lambda s: s.start)})


def join_tokens(raw: list[tuple[float, float, str, float]]) -> list[Word]:
    """Whisper отдаёт «4» и «%» отдельно. Кусок без пробела в начале продолжает предыдущее слово."""
    words: list[Word] = []
    for start, end, text, probability in raw:
        if not text.strip():
            continue
        if words and not text[0].isspace():
            last = words[-1]
            words[-1] = last.model_copy(update={"text": last.text + text.strip(), "end": max(last.end, end)})
        else:
            words.append(Word(start=max(0, start), end=max(0, end), text=text.strip(), probability=float(probability)))
    return words


class Recognizer(Protocol):
    def recognize(self, samples: np.ndarray, language: str | None, translate: bool, prompt: str,
                  tick: Progress) -> tuple[str, list[TranscriptSegment]]: ...


class WhisperRecognizer:
    def __init__(self, model_name: str, device: str, beam_size: int):
        self.beam_size = beam_size
        self.model = _load_model(model_name, device)

    def recognize(self, samples: np.ndarray, language: str | None, translate: bool, prompt: str,
                  tick: Progress) -> tuple[str, list[TranscriptSegment]]:
        segments, info = self.model.transcribe(
            samples, language=language, task="translate" if translate else "transcribe",
            beam_size=self.beam_size, word_timestamps=True, vad_filter=True,
            initial_prompt=prompt or None, condition_on_previous_text=False,
        )
        result = []
        for s in segments:
            words = join_tokens([(w.start, w.end, w.word, w.probability) for w in s.words or []])
            tick(min(1.0, s.end * RATE / max(1, len(samples))))
            if is_ghost(s.text, confidence(words), s.no_speech_prob, s.compression_ratio):
                continue
            result.append(TranscriptSegment(start=max(0, s.start), end=max(0, s.end), text=s.text.strip(), words=words))
        return info.language, result


@lru_cache(maxsize=1)
def _load_model(name: str, device: str) -> Any:
    from faster_whisper import WhisperModel, download_model

    with contextlib.suppress(Exception):  # детектор речи внутри faster-whisper использует ONNX Runtime
        import onnxruntime
        onnxruntime.disable_telemetry_events()
    root = str(get_config().models_dir)
    try:  # уже скачанная модель работает без интернета
        name = download_model(name, local_files_only=True, cache_dir=root)
    except Exception:
        logging.getLogger(__name__).info("Скачиваю модель Whisper «%s»", name)
    if device != "cpu" and cuda_available():
        try:
            return WhisperModel(name, device="cuda", compute_type="float16", download_root=root)
        except Exception as exc:  # нехватка видеопамяти или библиотек CUDA: продолжаем на CPU
            logging.getLogger(__name__).warning("GPU недоступен для Whisper, переключаюсь на CPU: %s", exc)
    return WhisperModel(name, device="cpu", compute_type="int8", download_root=root)


def _shift(segment: TranscriptSegment, offset: float) -> TranscriptSegment:
    return segment.model_copy(update={
        "start": segment.start + offset, "end": segment.end + offset,
        "words": [w.model_copy(update={"start": w.start + offset, "end": w.end + offset}) for w in segment.words],
    })


def refine(transcript: Transcript, wav: Path, cleaned: Path, cache: CacheStore, key: str, params: dict[str, Any],
           make_recognizer: Callable[[], Recognizer], progress: Progress) -> Transcript:
    """Переслушивает сомнительные места с очищенным звуком и берёт вариант, только если он заметно увереннее."""
    ranges = weak_ranges(transcript)
    budget = max(60.0, wav_duration(wav) * 0.25)  # очень шумную запись целиком второй раз не слушаем
    recognizer: Recognizer | None = None
    language = None if transcript.language == "unknown" else transcript.language
    for i, (start, end) in enumerate(ranges):
        budget -= end - start
        if budget < 0:
            break
        part_params = {**params, "v": 1, "start": round(start, 2), "end": round(end, 2)}
        again = cache.get(key, "asr2", part_params, Transcript)
        if again is None:
            recognizer = recognizer or make_recognizer()
            a = max(0.0, start - 0.3)
            source = clean_speech(wav, cleaned)
            _, found = recognizer.recognize(read_wav(source, a, end + 0.3), language, params["translate"], "", lambda _: None)
            again = Transcript(language=transcript.language, segments=[_shift(s, a) for s in found])
            cache.put(key, "asr2", part_params, again)
        before = [w for s in transcript.segments if start <= (s.start + s.end) / 2 <= end for w in s.words]
        if again.words and len(again.words) >= len(before) * 0.6 \
                and confidence(again.words) > confidence(before) + 0.05:
            transcript = replace_range(transcript, start, end, again.segments)
        progress((i + 1) / len(ranges))
    return transcript


def transcribe(audio: Path, chunks: list[tuple[float, float]], cache: CacheStore, key: str, params: dict[str, Any],
               make_recognizer: Callable[[], Recognizer], progress: Progress,
               on_partial: Callable[[Transcript, float], None] | None = None) -> Transcript:
    """on_partial получает накопленный текст после каждой части: интерфейс показывает результат сразу."""
    language = None if params["language"] == "auto" else params["language"]
    segments: list[TranscriptSegment] = []
    detected = language or "unknown"
    recognizer: Recognizer | None = None
    for i, (start, end) in enumerate(chunks):
        progress(i / len(chunks))
        chunk_params = {**params, "start": round(start, 2), "end": round(end, 2)}
        part = cache.get(key, "asr", chunk_params, Transcript)
        if part is None:
            recognizer = recognizer or make_recognizer()
            prompt = " ".join(s.text for s in segments[-3:])[-200:]

            def tick(p: float, base: int = i) -> None:
                progress((base + p) / len(chunks))

            lang, found = recognizer.recognize(read_wav(audio, start, end), language, params["translate"], prompt, tick)
            part = Transcript(language=lang, segments=[_shift(s, start) for s in found])
            cache.put(key, "asr", chunk_params, part)
        segments.extend(part.segments)
        if part.segments and language is None:
            language = detected = part.language  # язык ролика фиксируем по первой части с речью
        if on_partial and len(chunks) > 1:
            on_partial(Transcript(language=detected, segments=list(segments)), end)
    progress(1.0)
    return Transcript(language="en" if params["translate"] else detected, segments=segments)
