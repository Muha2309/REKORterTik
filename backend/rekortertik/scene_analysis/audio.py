"""Анализ звука: громкость, всплески энергии, паузы, смех, аплодисменты, обрывы, шум, смена спикеров.

Смех, аплодисменты, шум и спикеры определяются простыми акустическими признаками, то есть приблизительно.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from ..proc import Progress
from ..schemas import AudioAnalysis, EventKind, TimelineEvent, Transcript, TranscriptSegment
from ..transcription.service import RATE, read_wav

HOP = 0.1


class AudioFeatures(BaseModel):
    hop: float = HOP
    loudness: list[float] = []
    flatness: list[float] = []


def extract_features(path: Path, progress: Progress) -> AudioFeatures:
    size = int(RATE * HOP)
    loud: list[np.ndarray] = []
    flat: list[np.ndarray] = []
    window = np.hanning(size)
    with wave.open(str(path)) as w:
        total = max(1, w.getnframes())
        while True:
            raw = w.readframes(size * 600)
            if not raw:
                break
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if len(x) % size:
                x = np.pad(x, (0, size - len(x) % size))
            frames = x.reshape(-1, size)
            loud.append(20 * np.log10(np.sqrt((frames**2).mean(axis=1)) + 1e-5))
            power = np.abs(np.fft.rfft(frames * window, axis=1))[:, 10:600] ** 2 + 1e-12  # 100-6000 Гц
            flat.append(np.exp(np.log(power).mean(axis=1)) / power.mean(axis=1))
            progress(w.tell() / total)
    if not loud:
        return AudioFeatures()
    return AudioFeatures(loudness=np.round(np.concatenate(loud), 1).tolist(),
                         flatness=np.round(np.concatenate(flat), 3).tolist())


def _runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= min_len]


def detect_events(features: AudioFeatures, transcript: Transcript) -> AudioAnalysis:
    loud = np.asarray(features.loudness)
    if len(loud) == 0:
        return AudioAnalysis()
    flat, hop = np.asarray(features.flatness), features.hop
    speech = np.zeros(len(loud), dtype=bool)
    for w in transcript.words:
        speech[int(w.start / hop): int(w.end / hop) + 1] = True

    active = loud[speech] if speech.sum() > 10 else loud[loud > -55]
    ref = float(np.median(active)) if len(active) else -30.0
    floor = float(np.percentile(loud, 10))
    quiet = loud < max(-55.0, min(ref - 18, floor + 8))
    events: list[TimelineEvent] = []

    def add(kind: EventKind, a: int, b: int, strength: float) -> None:
        events.append(TimelineEvent(kind=kind, start=round(a * hop, 2), end=round(b * hop, 2),
                                    strength=float(np.clip(strength, 0, 1))))

    for a, b in _runs(quiet, 6):
        add(EventKind.pause, a, b, (b - a) * hop / 3)
        before = loud[max(0, a - 10): max(0, a - 1)]
        if len(before) >= 5 and before.mean() > ref + 1 and b - a >= 7:
            add(EventKind.abrupt_stop, max(0, a - 2), min(len(loud), a + 5), (before.mean() - ref) / 10)

    smooth = np.convolve(loud, np.ones(5) / 5, mode="same")
    spread = max(2.5, float(np.std(active)) if len(active) else 3.0)
    for a, b in _runs(smooth > ref + spread, 3):
        add(EventKind.energy_peak, a, b, (smooth[a:b].max() - ref) / (3 * spread))

    for a, b in _runs(~speech & ~quiet, 7):
        level, tone, wobble = loud[a:b].mean(), flat[a:b].mean(), loud[a:b].std()
        if tone > 0.25 and level > ref - 6 and b - a >= 10:
            add(EventKind.applause, a, b, (level - ref + 12) / 18)
        elif tone > 0.25 and b - a >= 15:
            add(EventKind.noise, a, b, tone)
        elif tone <= 0.25 and level > ref - 8 and wobble > 3 and b - a <= 60:
            add(EventKind.laughter, a, b, wobble / 10)
    return AudioAnalysis(hop=hop, loudness_db=features.loudness, speech_floor_db=floor, events=events)


def _pitch(x: np.ndarray) -> float | None:
    """Медианная высота голоса по автокорреляции."""
    size, values = 640, []
    for i in range(0, min(len(x), RATE * 6) - size, size):
        frame = x[i:i + size] - x[i:i + size].mean()
        energy = float((frame**2).sum())
        if energy < 0.05:
            continue
        spectrum = np.fft.rfft(frame, 2 * size)
        corr = np.fft.irfft(np.abs(spectrum) ** 2)[:size]
        lo, hi = RATE // 350, RATE // 70
        lag = lo + int(np.argmax(corr[lo:hi]))
        if corr[lag] > 0.4 * corr[0]:
            values.append(RATE / lag)
    return float(np.median(values)) if len(values) >= 5 else None


def assign_speakers(audio: Path, transcript: Transcript) -> tuple[Transcript, list[TimelineEvent]]:
    """Делит реплики максимум на двух спикеров по высоте голоса. Если разница мала, считает спикера одним."""
    pitches = [_pitch(read_wav(audio, s.start, s.end)) if s.end - s.start >= 0.8 else None
               for s in transcript.segments]
    known = np.array([12 * np.log2(p) for p in pitches if p])
    split: float | None = None
    if len(known) >= 4:
        a, b = np.percentile(known, 15), np.percentile(known, 85)
        for _ in range(20):
            near_a = np.abs(known - a) <= np.abs(known - b)
            if near_a.all() or not near_a.any():
                break
            a, b = known[near_a].mean(), known[~near_a].mean()
        share = float((np.abs(known - a) <= np.abs(known - b)).mean())
        if abs(b - a) > 5 and 0.1 < share < 0.9:
            split = (a + b) / 2

    segments: list[TranscriptSegment] = []
    events: list[TimelineEvent] = []
    current = "S1"
    for seg, pitch in zip(transcript.segments, pitches, strict=True):
        speaker = current
        if split is not None and pitch:
            speaker = "S1" if 12 * np.log2(pitch) < split else "S2"
        if segments and speaker != current:
            events.append(TimelineEvent(kind=EventKind.speaker_change, start=seg.start, end=seg.start, strength=0.6))
        current = speaker
        segments.append(seg.model_copy(update={"speaker": speaker}))
    return transcript.model_copy(update={"segments": segments}), events
