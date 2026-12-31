"""Директор управляет всем процессом: от сканирования до проверки готового клипа.

Он принимает решения и раздаёт задачи модулям, но не знает ни про HTTP, ни про базу данных, ни про очередь.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import Field

from ..cache import CacheStore
from ..config import AppConfig
from ..errors import RekorterError
from ..hook_generation import hook_problems, merge_hooks
from ..ingestion.service import probe
from ..layout_engine import build_shots
from ..proc import Progress, no_progress
from ..scene_analysis.audio import AudioFeatures, assign_speakers, detect_events, extract_features
from ..scene_analysis.visual import analyze_visual, dense_faces, exact_cuts, grab_frame, read_screen_text
from ..schemas import (
    AudioAnalysis,
    AudioSettings,
    Candidate,
    ClipFormat,
    EditPlan,
    Hook,
    LayoutMode,
    MediaInfo,
    OutputSettings,
    PlanValidation,
    Platform,
    ProcessingSettings,
    QualityReport,
    RenderResult,
    ScreenText,
    Strict,
    SubtitleStyle,
    Transcript,
    ValidationIssue,
    VideoAnalysis,
)
from ..scoring import Window, find_candidates, score_window, select
from ..scoring.service import MIN_CANDIDATES
from ..scoring.text import keywords
from ..transcription.service import (
    Recognizer,
    WhisperRecognizer,
    extract_audio,
    plan_chunks,
    transcribe,
    wav_duration,
)
from ..video_editor.cutting import drop_repeats, keep_ranges
from ..video_editor.quality import check_file
from ..video_editor.render import render
from .llm import SegmentReview, available, review_segment

log = logging.getLogger(__name__)

StageProgress = Callable[[str, float], None]


def _silent(_stage: str, _value: float) -> None:
    return None


class PlanOptions(Strict):
    """То, что пользователь меняет на экране монтажа. Пустые поля берутся из настроек ролика."""
    hook: str | None = Field(default=None, max_length=90)
    hook_seconds: float = Field(default=3.0, ge=0, le=10)
    title: str | None = Field(default=None, max_length=150)
    caption: str | None = Field(default=None, max_length=2000)
    cover_text: str | None = Field(default=None, max_length=90)
    hashtags: list[str] | None = None
    format: ClipFormat | None = None
    platform: Platform | None = None
    layout: LayoutMode | None = None
    subtitles: SubtitleStyle | None = None
    audio: AudioSettings | None = None
    soft_transitions: bool | None = None
    output: OutputSettings = OutputSettings()


class SegmentResult(Strict):
    candidate: Candidate
    texts: list[ScreenText] = []
    review_hooks: list[Hook] = []


class Director:
    def __init__(self, config: AppConfig, cache: CacheStore,
                 recognizer_factory: Callable[[ProcessingSettings], Recognizer] | None = None):
        self.config = config
        self.cache = cache
        self._recognizer = recognizer_factory or self._whisper

    def _whisper(self, settings: ProcessingSettings) -> Recognizer:
        device = self.config.device if self.config.device != "auto" else settings.device
        try:
            return WhisperRecognizer(settings.whisper_model, device, beam_size=1 if settings.speed == "fast" else 5)
        except Exception as exc:
            raise RekorterError(f"Не удалось загрузить модель Whisper «{settings.whisper_model}». "
                                f"При первом запуске нужен доступ к huggingface.co. ({type(exc).__name__})") from exc

    # ---------- 1. Быстрое сканирование ----------
    def scan_video(self, source: Path, key: str, settings: ProcessingSettings, progress: StageProgress = _silent,
                   on_partial: Callable[[VideoAnalysis, list[Candidate]], None] | None = None) -> VideoAnalysis:
        """Звук и картинка анализируются параллельно. on_partial отдаёт первые находки до конца обработки."""
        progress("probe", 0)
        media = self.cache.get_or_compute(key, "media", {}, MediaInfo, lambda: probe(source))
        progress("probe", 1)
        threads = max(1, 4 // self.config.worker_count + 1)
        with ThreadPoolExecutor(1) as pool:
            visual_job = pool.submit(analyze_visual, source, media, settings.speed, self.cache, key, threads,
                                     lambda p: progress("visual", p))
            transcript, audio = self._scan_audio(source, key, media, settings, progress, on_partial)
            visual = visual_job.result()
        progress("visual", 1)
        return VideoAnalysis(media=media, transcript=transcript, audio=audio, visual=visual)

    def _scan_audio(self, source: Path, key: str, media: MediaInfo, settings: ProcessingSettings,
                    progress: StageProgress, on_partial: Callable[[VideoAnalysis, list[Candidate]], None] | None,
                    ) -> tuple[Transcript, AudioAnalysis]:
        if not media.has_audio:
            progress("audio", 1)
            progress("transcribe", 1)
            return Transcript(), AudioAnalysis()
        wav = extract_audio(source, self.cache.dir_for(key) / "audio.wav", media.duration,
                            lambda p: progress("audio", p * 0.6))
        features = self.cache.get_or_compute(key, "audio", {"v": 1}, AudioFeatures, lambda: extract_features(
            wav, lambda p: progress("audio", 0.6 + p * 0.4)))
        progress("audio", 1)

        def partial(transcript: Transcript, until: float) -> None:
            if on_partial:
                draft = VideoAnalysis(media=media, transcript=transcript, audio=detect_events(features, transcript))
                on_partial(draft, find_candidates(draft, settings, settings.max_clips, until=until))

        params = {"v": 2, "model": settings.whisper_model, "language": settings.language,
                  "translate": settings.subtitle_language == "en", "beam": 1 if settings.speed == "fast" else 5}
        transcript = transcribe(wav, plan_chunks(wav_duration(wav), features.loudness, features.hop), self.cache, key,
                                params, lambda: self._recognizer(settings), lambda p: progress("transcribe", p), partial)
        transcript, changes = assign_speakers(wav, transcript)
        audio = detect_events(features, transcript)
        audio.events.extend(changes)
        return transcript, audio

    # ---------- 2. Подробный разбор отрезка ----------
    def analyze_segment(self, source: Path, key: str, analysis: VideoAnalysis, window: Window,
                        settings: ProcessingSettings) -> SegmentResult:
        """Добавляет к отрезку текст с экрана и, если подключён ИИ, его редакторскую оценку."""
        start, end = window.start, window.end
        frames: list[Path] = []
        use_llm = available(settings.llm) is None
        if settings.ocr or (use_llm and settings.llm.send_frames):
            for share in (0.2, 0.5, 0.8):
                t = round(start + (end - start) * share, 1)
                try:
                    frames.append(grab_frame(source, t, self.cache.dir_for(key) / "frames" / f"{t:.1f}.jpg"))
                except RekorterError as exc:
                    log.warning("Кадр %.1f с пропущен: %s", t, exc)
        texts: list[ScreenText] = []
        if settings.ocr:
            for frame in frames:
                texts += read_screen_text(frame, float(frame.stem))
        local = analysis.model_copy(update={"visual": analysis.visual.model_copy(update={"texts": texts})})
        candidate = score_window(local, window, settings)
        if not use_llm or not candidate.transcript:
            return SegmentResult(candidate=candidate, texts=texts)

        params = {"v": 1, "llm": settings.llm.model_dump(), "type": settings.content_type, "start": start, "end": end,
                  "text": candidate.transcript}
        review = self.cache.get(key, "review", params, SegmentReview)
        if review is None:
            review = review_segment(candidate, settings.llm, settings.content_type, [t.text for t in texts], frames)
            if review is None:
                return SegmentResult(candidate=candidate, texts=texts)
            self.cache.put(key, "review", params, review)
        return SegmentResult(
            candidate=self._apply_review(candidate, review, [t.text for t in texts]), texts=texts,
            review_hooks=[Hook(text=h.text[:90], style=h.style, origin="llm") for h in review.hooks
                          if len(h.text.strip()) >= 3 and not hook_problems(h.text, candidate.transcript, candidate.duration)])

    @staticmethod
    def _apply_review(candidate: Candidate, review: SegmentReview, screen_text: list[str]) -> Candidate:
        """Оценка ИИ усредняется с локальной, а тексты принимаются только после проверки фактов."""
        update: dict = {}
        shift = 0.0
        for axis in ("hook_score", "curiosity_score", "emotion_score", "story_score"):
            old = getattr(candidate, axis)
            update[axis] = round((old + getattr(review, axis)) / 2, 1)
            shift += (update[axis] - old) * 0.2
        update["total_score"] = round(min(100, max(0, candidate.total_score + shift)), 1)
        facts = " ".join([candidate.transcript, *screen_text])
        for field, value, limit in (("suggested_title", review.title, 70), ("cover_text", review.cover_text, 60)):
            if len(value) <= limit and not hook_problems(value, facts, candidate.duration):
                update[field] = value.strip()
        caption_issues = [p for p in hook_problems(review.caption, facts, candidate.duration) if p != "длина"]
        if review.caption.strip() and not caption_issues:
            update["suggested_caption"] = review.caption.strip()
        if review.reason.strip():
            update["reason"] = f"{review.reason.strip()} ({candidate.reason})"
        update["risk_flags"] = list(dict.fromkeys([*candidate.risk_flags, *(f[:40] for f in review.risk_flags)]))
        return candidate.model_copy(update=update)

    # ---------- 3. Отбор ----------
    def rank_candidates(self, candidates: list[Candidate], settings: ProcessingSettings) -> list[Candidate]:
        return select(candidates, max(settings.max_clips, 1))

    def find_moments(self, source: Path, key: str, analysis: VideoAnalysis, settings: ProcessingSettings,
                     progress: Progress = no_progress) -> tuple[VideoAnalysis, list[tuple[Candidate, list[Hook]]]]:
        """Черновой отбор, подробный разбор лучших отрезков и финальный рейтинг с хуками."""
        drafts = find_candidates(analysis, settings, max(settings.max_clips + 4, MIN_CANDIDATES))
        results: list[SegmentResult] = []
        lock = threading.Lock()

        def work(c: Candidate) -> SegmentResult:
            result = self.analyze_segment(source, key, analysis, Window(c.start_time, c.end_time), settings)
            with lock:
                results.append(result)
                progress(len(results) / len(drafts))
            return result

        with ThreadPoolExecutor(3) as pool:
            done = list(pool.map(work, drafts))
        texts = [t for r in done for t in r.texts]
        analysis = analysis.model_copy(update={"visual": analysis.visual.model_copy(update={"texts": texts})})
        extra = {(r.candidate.start_time, r.candidate.end_time): r.review_hooks for r in done}
        ranked = self.rank_candidates([r.candidate for r in done], settings)
        return analysis, [(c, self.generate_hooks(c, settings, extra[(c.start_time, c.end_time)])) for c in ranked]

    # ---------- 4. Хуки ----------
    def generate_hooks(self, candidate: Candidate, settings: ProcessingSettings,
                       generated: list[Hook] | None = None) -> list[Hook]:
        return merge_hooks(generated or [], candidate, settings.content_type, settings.llm.language)

    # ---------- 5. План монтажа ----------
    def create_edit_plan(self, source: Path, analysis: VideoAnalysis, candidate: Candidate, hooks: list[Hook],
                         settings: ProcessingSettings, options: PlanOptions | None = None) -> EditPlan:
        o = options or PlanOptions()
        start, end = candidate.start_time, min(candidate.end_time, analysis.media.duration)
        fmt = o.format or ClipFormat.vertical
        words = analysis.transcript.between(start, end)
        events = [e for e in analysis.events if e.start < end and e.end > start]
        keep = keep_ranges(start, end, words, events, settings)
        try:
            cuts = exact_cuts(source, start, end) if fmt == ClipFormat.vertical else []
        except RekorterError:
            cuts = [e.start for e in events if e.kind == "scene_cut"]
        layout = o.layout or settings.layout
        dense = []
        if fmt == ClipFormat.vertical and layout in (LayoutMode.auto, LayoutMode.face, LayoutMode.split):
            try:
                dense = dense_faces(source, analysis.media, start, end)
            except RekorterError as exc:
                log.warning("Слежение за лицом отключено: %s", exc)
        if dense:  # точные данные по выбранному моменту заменяют редкую выборку
            rest = [f for f in analysis.visual.faces if not start <= f.t <= end]
            visual = analysis.visual.model_copy(update={"faces": sorted([*rest, *dense], key=lambda f: f.t)})
            analysis = analysis.model_copy(update={"visual": visual})
        platform = o.platform or (Platform.youtube if fmt == ClipFormat.horizontal else settings.platform)
        caption = o.caption if o.caption is not None else "\n\n".join(
            filter(None, [candidate.suggested_caption, settings.signature]))
        return EditPlan(
            source=str(source), start_time=start, end_time=end, format=fmt, platform=platform,
            shots=build_shots(analysis, keep, cuts, layout, fmt, settings.zoom_cuts, dense),
            words=words if settings.cutting in ("off", "soft") else drop_repeats(words),
            hook=o.hook if o.hook is not None else (hooks[0].text if hooks else ""), hook_seconds=o.hook_seconds,
            title=o.title if o.title is not None else (settings.title or candidate.suggested_title),
            caption=caption, hashtags=o.hashtags if o.hashtags is not None else settings.hashtags,
            cover_text=o.cover_text if o.cover_text is not None else candidate.cover_text,
            keywords=keywords(candidate.transcript, 5),
            subtitles=o.subtitles or settings.subtitles, audio=o.audio or settings.audio,
            soft_transitions=settings.soft_transitions if o.soft_transitions is None else o.soft_transitions,
            output=o.output,
        )

    def validate_edit_plan(self, plan: EditPlan, media: MediaInfo) -> PlanValidation:
        issues: list[ValidationIssue] = []

        def add(level: str, code: str, message: str) -> None:
            issues.append(ValidationIssue(level=level, code=code, message=message))  # type: ignore[arg-type]

        if not Path(plan.source).is_file():
            add("error", "source_missing", "Исходный файл не найден. Возможно, его переместили.")
        for a, b in zip(plan.shots, plan.shots[1:], strict=False):
            if b.start < a.end - 0.001:
                add("error", "shots_order", "Куски монтажа пересекаются или идут не по порядку")
                break
        if plan.shots[-1].end > media.duration + 0.1:
            add("error", "out_of_range", "План выходит за конец исходника")
        if plan.output_duration < 1:
            add("error", "too_short", "Клип короче одной секунды")
        if plan.output_duration > 180:
            add("error", "too_long", "Клип длиннее трёх минут")
        if plan.audio.music_file and not (self.config.music_dir / Path(plan.audio.music_file).name).is_file():
            add("error", "music_missing", "Файл музыки не найден в папке music")
        text = " ".join(w.text for w in plan.words)
        if plan.hook:
            # Свой хук пользователь вправе оставить, поэтому это предупреждение, а не запрет.
            for problem in hook_problems(plan.hook, text, plan.end_time - plan.start_time):
                add("warning", "hook", f"Хук: {problem}")
        if plan.words and plan.output_duration < 0.35 * (plan.end_time - plan.start_time):
            add("warning", "heavy_cut", "Вырезано больше 65% фрагмента, проверьте смысл")
        return PlanValidation(ok=not any(i.level == "error" for i in issues), issues=issues)

    # ---------- 6. Рендер и проверка ----------
    def render_clip(self, plan: EditPlan, media: MediaInfo, target: Path,
                    progress: Progress = no_progress) -> RenderResult:
        validation = self.validate_edit_plan(plan, media)
        if not validation.ok:
            raise RekorterError("; ".join(i.message for i in validation.issues if i.level == "error"))
        path, encoder, spent = render(plan, media, target, self.config.music_dir, progress)
        quality = self.quality_check(path, plan, media)
        return RenderResult(path=str(path), duration=round(probe(path).duration, 2) if quality.passed else 0,
                            encoder=encoder, seconds_spent=spent, quality=quality)

    def quality_check(self, path: Path, plan: EditPlan, media: MediaInfo) -> QualityReport:
        return check_file(path, plan, media.has_audio)
