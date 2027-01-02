"""Директор управляет всем процессом: от сканирования до проверки готового клипа.

Он принимает решения и раздаёт задачи модулям, но не знает ни про HTTP, ни про базу данных, ни про очередь.
"""

from __future__ import annotations

import logging
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import Field

from ..cache import CacheStore, fingerprint
from ..config import AppConfig
from ..errors import RekorterError
from ..hook_generation import hook_problems, invented, merge_hooks, quoted
from ..ingestion.service import probe
from ..layout_engine import build_shots, plan_chat
from ..proc import Progress, no_progress, run_ffmpeg
from ..profanity import clean_text, clean_words, is_profane
from ..profanity import spans as profane_spans
from ..scene_analysis.audio import AudioFeatures, assign_speakers, detect_events, extract_features
from ..scene_analysis.visual import analyze_visual, dense_faces, exact_cuts, grab_frame, read_screen_text
from ..scene_analysis.windows import WindowSearch, detect_windows, load_frames, spread, still_there
from ..schemas import (
    AudioAnalysis,
    AudioSettings,
    Candidate,
    ChatPlan,
    ChatSettings,
    ChatWindows,
    ClipFormat,
    EditPlan,
    Hook,
    LayoutMode,
    Listener,
    LLMSettings,
    MediaInfo,
    OutputSettings,
    PlanValidation,
    Platform,
    ProcessingSettings,
    QualityCheckItem,
    QualityReport,
    RenderResult,
    ScreenText,
    Strict,
    SubtitleStyle,
    TimeSpan,
    Transcript,
    ValidationIssue,
    VideoAnalysis,
    ViewerReview,
)
from ..scoring import Window, find_candidates, score_window, select
from ..scoring.service import MIN_CANDIDATES
from ..scoring.text import keywords
from ..transcription.service import (
    Recognizer,
    WhisperRecognizer,
    extract_audio,
    plan_chunks,
    read_wav,
    refine,
    transcribe,
    wav_duration,
)
from ..video_editor.censor import censored_audio
from ..video_editor.cutting import drop_repeats, keep_ranges
from ..video_editor.quality import check_file
from ..video_editor.render import render
from ..viewers import review_clip
from .llm import SegmentReview, ask_text, available, review_segment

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
    chat: ChatSettings | None = None
    censor: bool | None = None
    word_fixes: dict[str, str] = Field(default_factory=dict, max_length=200)  # «секунда начала слова»: новый текст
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

        params = {"v": 3, "model": settings.whisper_model, "language": settings.language,
                  "translate": settings.subtitle_language == "en", "beam": 1 if settings.speed == "fast" else 5}
        transcript = transcribe(wav, plan_chunks(wav_duration(wav), features.loudness, features.hop), self.cache, key,
                                params, lambda: self._recognizer(settings), lambda p: progress("transcribe", p * 0.9), partial)
        transcript = refine(transcript, wav, wav.with_name("audio-clean.wav"), self.cache, key, params,
                            lambda: self._recognizer(settings), lambda p: progress("transcribe", 0.9 + p * 0.1))
        progress("transcribe", 1)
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

        params = {"v": 2, "llm": settings.llm.model_dump(), "type": settings.content_type, "start": start, "end": end,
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
                          if len(h.text.strip()) >= 3 and not invented(h.text, candidate.transcript, 0.5)
                          and not hook_problems(h.text, candidate.transcript, candidate.duration)])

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
            proved = not invented(value, facts) and (not review.title_quote or quoted(review.title_quote, facts))
            if len(value) <= limit and proved and not hook_problems(value, facts, candidate.duration):
                update[field] = value.strip()
        caption_issues = [p for p in hook_problems(review.caption, facts, candidate.duration) if p != "длина"]
        if review.caption.strip() and not caption_issues and not invented(review.caption, facts, 0.45):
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
        self.recording_windows(source, key, analysis.media, settings.chat)  # кэш: экран монтажа откроется быстро
        return analysis, [(c, self.generate_hooks(c, settings, extra[(c.start_time, c.end_time)])) for c in ranked]

    # ---------- 4. Хуки ----------
    def generate_hooks(self, candidate: Candidate, settings: ProcessingSettings,
                       generated: list[Hook] | None = None) -> list[Hook]:
        return merge_hooks(generated or [], candidate, settings.content_type, settings.llm.language)

    # ---------- Видеочат ----------
    def recording_windows(self, source: Path, key: str, media: MediaInfo, chat: ChatSettings) -> ChatWindows | None:
        """Окна видеочата по кадрам всей записи. По ней же видно, чья камера всегда одна и та же."""
        if chat.mode == "off":
            return None
        if chat.windows:
            return chat.windows
        folder = self.cache.dir_for(key) / "windows"

        def search() -> WindowSearch:
            count = int(min(48, max(12, media.duration / 30)))
            try:
                return WindowSearch(windows=detect_windows(load_frames(source, media, spread(0, media.duration, count), folder)))
            except (RekorterError, OSError) as exc:
                log.warning("Окна видеочата не определены: %s", exc)
                return WindowSearch()

        return self.cache.get_or_compute(key, "windows", {"v": 1}, WindowSearch, search).windows

    def clip_windows(self, source: Path, key: str, media: MediaInfo, chat: ChatSettings, start: float,
                     end: float) -> ChatWindows | None:
        """Уточняет окна для одного момента: их могли подвинуть, или в этом месте идёт уже не видеочат."""
        whole = self.recording_windows(source, key, media, chat)
        if whole is None or chat.windows:
            return whole

        def search() -> WindowSearch:
            frames = load_frames(source, media, spread(start, end, 14), self.cache.dir_for(key) / "windows")
            # Общие окна надёжнее: за короткий момент и неподвижный шкаф выглядит рамкой.
            if still_there(frames, whole):
                return WindowSearch(windows=whole)
            return WindowSearch(windows=detect_windows(frames, own_near=whole.own))

        return self.cache.get_or_compute(key, "clip-windows", {"v": 1, "whole": whole.model_dump(), "start": start, "end": end}, WindowSearch,
                                         search).windows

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
        chat_settings = o.chat or settings.chat
        windows = self.clip_windows(source, fingerprint(source), analysis.media, chat_settings, start, end)
        dense = []
        if fmt == ClipFormat.vertical and layout in (LayoutMode.auto, LayoutMode.face, LayoutMode.split, LayoutMode.chat):
            try:
                dense = dense_faces(source, analysis.media, start, end)
            except RekorterError as exc:
                log.warning("Слежение за лицом отключено: %s", exc)
        if dense:  # точные данные по выбранному моменту заменяют редкую выборку
            rest = [f for f in analysis.visual.faces if not start <= f.t <= end]
            visual = analysis.visual.model_copy(update={"faces": sorted([*rest, *dense], key=lambda f: f.t)})
            analysis = analysis.model_copy(update={"visual": visual})
        chat: ChatPlan | None = None
        if windows:
            chat = plan_chat(windows, chat_settings.blur, dense or [f for f in analysis.visual.faces if start <= f.t <= end],
                             analysis.media)
        warning = ""
        if chat_settings.mode != "off" and chat_settings.blur != "off":
            whole = self.recording_windows(source, fingerprint(source), analysis.media, chat_settings)
            if whole and not windows:
                warning = "В этом моменте видеочат не найден, лица не размыты. Проверьте клип или укажите окна вручную."
            elif whole != windows:
                warning = "Окна видеочата в этом моменте стоят иначе, чем в остальной записи. Проверьте размытие."
        words = [w.model_copy(update={"text": o.word_fixes[f"{w.start:.2f}"].strip()[:60]})
                 if o.word_fixes.get(f"{w.start:.2f}", "").strip() else w for w in words]
        censor = settings.censor if o.censor is None else o.censor
        # Звук закрываем по исходному распознаванию: правка текста субтитров не должна вернуть мат в звук.
        loud = profane_spans(analysis.transcript.between(start, end)) if censor else []
        shown = words if settings.cutting in ("off", "soft") else drop_repeats(words)
        clean = clean_text if censor else str
        platform = o.platform or (Platform.youtube if fmt == ClipFormat.horizontal else settings.platform)
        caption = o.caption if o.caption is not None else "\n\n".join(
            filter(None, [candidate.suggested_caption, settings.signature]))
        return EditPlan(
            source=str(source), start_time=start, end_time=end, format=fmt, platform=platform,
            shots=build_shots(analysis, keep, cuts, layout, fmt, settings.zoom_cuts, dense, chat),
            words=clean_words(shown) if censor else shown, chat=chat, privacy_warning=warning, censor=loud,
            listener=Listener(model=settings.whisper_model, language=None if settings.language == "auto"
                              else settings.language) if censor and analysis.transcript.words else None,
            hook=clean(o.hook if o.hook is not None else (hooks[0].text if hooks else "")), hook_seconds=o.hook_seconds,
            title=clean(o.title if o.title is not None else (settings.title or candidate.suggested_title)),
            caption=clean(caption), hashtags=o.hashtags if o.hashtags is not None else settings.hashtags,
            cover_text=clean(o.cover_text if o.cover_text is not None else candidate.cover_text),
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
        if plan.chat is None and any(s.layout == LayoutMode.chat for s in plan.shots):
            add("error", "chat_windows", "Не заданы окна видеочата")
        if plan.privacy_warning:
            add("warning", "privacy", plan.privacy_warning)
        doubtful = [w.text.strip(" .,!?…") for w in plan.words if w.probability < 0.35 and len(w.text) > 2]
        if len(doubtful) >= 2:
            add("warning", "subtitles", "Проверьте субтитры, программа плохо расслышала: " + ", ".join(doubtful[:8]))
        text = " ".join(w.text for w in plan.words)
        if plan.hook:
            # Свой хук пользователь вправе оставить, поэтому это предупреждение, а не запрет.
            for problem in hook_problems(plan.hook, text, plan.end_time - plan.start_time):
                add("warning", "hook", f"Хук: {problem}")
        if plan.words and plan.output_duration < 0.35 * (plan.end_time - plan.start_time):
            add("warning", "heavy_cut", "Вырезано больше 65% фрагмента, проверьте смысл")
        return PlanValidation(ok=not any(i.level == "error" for i in issues), issues=issues)

    # ---------- 6. Рендер и проверка ----------
    def render_clip(self, plan: EditPlan, media: MediaInfo, target: Path, progress: Progress = no_progress,
                    listen: bool = False) -> RenderResult:
        """listen: переслушать заменённый мат распознаванием и усилить замену, если слово ещё слышно."""
        validation = self.validate_edit_plan(plan, media)
        if not validation.ok:
            raise RekorterError("; ".join(i.message for i in validation.issues if i.level == "error"))
        with tempfile.TemporaryDirectory(prefix="rekortertik-voice-") as tmp:
            voice, hidden = None, None
            if media.has_audio and (plan.censor or (listen and plan.listener)):
                voice, hidden = censored_audio(Path(plan.source), plan.start_time, plan.shots[-1].end + 1, plan.censor,
                                               Path(tmp) / "voice.wav",
                                               self._listener(plan, Path(tmp), progress) if listen else None)
            path, encoder, spent = render(plan, media, target, self.config.music_dir, progress, voice)
        quality = self.quality_check(path, plan, media)
        if plan.privacy_warning:
            quality.checks.append(QualityCheckItem(name="Размытие собеседника", passed=False, critical=False,
                                                   detail=plan.privacy_warning))
        if hidden is not None:
            quality.checks.append(QualityCheckItem(
                name="Мат в звуке", passed=hidden, critical=False,
                detail="распознавание его не слышит" if hidden else "местами ещё можно разобрать, прослушайте клип"))
        return RenderResult(path=str(path), duration=round(probe(path).duration, 2) if quality.passed else 0,
                            encoder=encoder, seconds_spent=spent, quality=quality)

    def _listener(self, plan: EditPlan, folder: Path, progress: Progress) -> Callable[[Path], list[TimeSpan]] | None:
        if plan.listener is None:
            return None
        who = plan.listener
        try:
            recognizer = self._recognizer(ProcessingSettings.model_validate({"whisper_model": who.model}))
        except RekorterError as exc:
            log.warning("Замену мата не удалось переслушать: %s", exc)
            return None
        heard = [(s.start, s.end) for s in plan.shots]

        def listen(voice: Path) -> list[TimeSpan]:
            progress(0)
            wav = folder / "listen.wav"
            run_ffmpeg(["-i", str(voice), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)])
            _, segments = recognizer.recognize(read_wav(wav, 0, wav_duration(wav)), who.language, False, "",
                                               lambda _: progress(0))
            words = [w.model_copy(update={"start": w.start + plan.start_time, "end": w.end + plan.start_time})
                     for s in segments for w in s.words if is_profane(w.text)]
            return [s for s in profane_spans(words) if any(a < s.end and b > s.start for a, b in heard)]

        return listen

    def review(self, path: Path, plan: EditPlan, llm: LLMSettings) -> ViewerReview | None:
        """ИИ-зрители. Их молчание или ошибка не мешает клипу."""
        if available(llm) is not None or not plan.words:
            return None
        try:
            return review_clip(path, plan, lambda system, user, schema: ask_text(llm, system, user, schema))
        except RekorterError as exc:
            log.warning("ИИ-зрители не ответили: %s", exc)
            return None

    def quality_check(self, path: Path, plan: EditPlan, media: MediaInfo) -> QualityReport:
        return check_file(path, plan, media.has_audio)
