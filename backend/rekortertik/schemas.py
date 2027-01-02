"""Строгие схемы данных, которыми обмениваются все модули и Директор."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Score = Annotated[float, Field(ge=0, le=100)]
Seconds = Annotated[float, Field(ge=0)]
HexColor = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------- Источник ----------
class AudioTrack(Strict):
    index: int
    codec: str
    channels: int = 0
    sample_rate: int = 0
    language: str | None = None


class MediaInfo(Strict):
    duration: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0)
    video_codec: str
    size_bytes: int = 0
    audio_tracks: list[AudioTrack] = []

    @property
    def has_audio(self) -> bool:
        return bool(self.audio_tracks)


# ---------- Транскрипция ----------
class TimeSpan(Strict):
    start: Seconds
    end: Seconds


class Word(Strict):
    start: Seconds
    end: Seconds
    text: str
    probability: float = 1.0


class TranscriptSegment(Strict):
    start: Seconds
    end: Seconds
    text: str
    speaker: str | None = None
    words: list[Word] = []


class Transcript(Strict):
    language: str = "unknown"
    segments: list[TranscriptSegment] = []

    @property
    def words(self) -> list[Word]:
        return [w for s in self.segments for w in s.words]

    def between(self, start: float, end: float) -> list[Word]:
        return [w for w in self.words if (w.start + w.end) / 2 >= start and (w.start + w.end) / 2 <= end]

    def text_between(self, start: float, end: float) -> str:
        return " ".join(w.text.strip() for w in self.between(start, end)).strip()


# ---------- Анализ ----------
class EventKind(StrEnum):
    energy_peak = "energy_peak"
    laughter = "laughter"
    applause = "applause"
    pause = "pause"
    abrupt_stop = "abrupt_stop"
    noise = "noise"
    speaker_change = "speaker_change"
    scene_cut = "scene_cut"


class TimelineEvent(Strict):
    kind: EventKind
    start: Seconds
    end: Seconds
    strength: float = Field(default=1.0, ge=0, le=1)


class Box(Strict):
    """Прямоугольник в долях кадра (0..1)."""
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


class Area(Strict):
    """Окно на экране в долях кадра. В отличие от Box проверяется: его может прислать пользователь."""
    x: float = Field(ge=0, lt=1)
    y: float = Field(ge=0, lt=1)
    w: float = Field(ge=0.05, le=1)
    h: float = Field(ge=0.05, le=1)

    @model_validator(mode="after")
    def _inside(self) -> Area:
        if self.x + self.w > 1.001 or self.y + self.h > 1.001:
            raise ValueError("Окно выходит за край кадра")
        return self


class ChatWindows(Strict):
    """Два видеоокна видеочата: own это автор записи, guest это собеседник."""
    own: Area
    guest: Area


class FrameFaces(Strict):
    t: Seconds
    faces: list[Box]


class ScreenText(Strict):
    t: Seconds
    text: str
    box: Box


class AudioAnalysis(Strict):
    hop: float = 0.1
    loudness_db: list[float] = []
    speech_floor_db: float = -60
    events: list[TimelineEvent] = []


class VisualAnalysis(Strict):
    sample_interval: float = 1.0
    motion: list[float] = []
    faces: list[FrameFaces] = []
    texts: list[ScreenText] = []
    events: list[TimelineEvent] = []


class VideoAnalysis(Strict):
    media: MediaInfo
    transcript: Transcript = Transcript()
    audio: AudioAnalysis = AudioAnalysis()
    visual: VisualAnalysis = VisualAnalysis()

    @property
    def events(self) -> list[TimelineEvent]:
        return sorted([*self.audio.events, *self.visual.events], key=lambda e: e.start)


# ---------- Настройки пользователя ----------
class ContentType(StrEnum):
    educational = "educational"
    motivational = "motivational"
    dramatic = "dramatic"
    informational = "informational"
    controversial = "controversial"
    diy = "diy"
    entertainment = "entertainment"
    business = "business"


class Platform(StrEnum):
    tiktok = "tiktok"
    reels = "reels"
    shorts = "shorts"
    youtube = "youtube"


class ClipFormat(StrEnum):
    vertical = "9:16"
    horizontal = "16:9"


class LayoutMode(StrEnum):
    auto = "auto"
    face = "face"
    center = "center"  # type: ignore[assignment]
    fit_blur = "fit_blur"
    split = "split"  # type: ignore[assignment]
    chat = "chat"  # видеочат: собеседник сверху, автор снизу


class SubtitleStyle(Strict):
    enabled: bool = True
    template: Literal["bold", "clean", "box", "neon"] = "bold"
    font: str = Field(default="Inter", max_length=60, pattern=r"^[\w \-]+$")
    size: int = Field(default=76, ge=24, le=160)
    color: HexColor = "#FFFFFF"
    highlight_color: HexColor = "#FFD400"
    uppercase: bool = False
    max_words: int = Field(default=4, ge=1, le=8)
    position: Literal["auto", "lower", "middle"] = "auto"  # auto: внизу, а в видеочате под стыком окон


class AudioSettings(Strict):
    normalize: bool = True
    target_lufs: float = Field(default=-14, ge=-30, le=-8)
    denoise: bool = True
    volume_db: float = Field(default=0, ge=-30, le=12)
    music_file: str | None = None  # имя файла в data/music; по умолчанию музыки нет
    music_db: float = Field(default=-22, ge=-50, le=0)


class ChatSettings(Strict):
    mode: Literal["auto", "off"] = "auto"
    blur: Literal["window", "face", "off"] = "window"  # что размывать у собеседника
    windows: ChatWindows | None = None  # указаны вручную; None = искать автоматически


class LLMSettings(Strict):
    provider: Literal["heuristic", "ollama", "openrouter", "openai"] = "heuristic"
    model: str = Field(default="", max_length=120)
    language: Literal["auto", "ru", "en"] = "auto"
    send_frames: bool = False


class ProcessingSettings(Strict):
    language: str = Field(default="auto", pattern=r"^(auto|[a-z]{2,3})$")
    subtitle_language: Literal["source", "en"] = "source"
    whisper_model: Literal["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"] = "small"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    speed: Literal["fast", "balanced", "thorough"] = "balanced"
    ocr: bool = True

    min_clip: float = Field(default=15, ge=3, le=180)
    max_clip: float = Field(default=60, ge=5, le=180)
    max_clips: int = Field(default=8, ge=1, le=50)
    auto_render: int = Field(default=1, ge=0, le=10)
    min_pause: float = Field(default=0.25, ge=0, le=2)
    max_pause: float = Field(default=0.9, ge=0.2, le=10)
    cutting: Literal["off", "soft", "normal", "aggressive"] = "normal"
    content_type: ContentType = ContentType.informational
    energy: int = Field(default=50, ge=0, le=100)
    prefer_face: bool = False
    layout: LayoutMode = LayoutMode.auto
    platform: Platform = Platform.tiktok
    zoom_cuts: bool = True
    soft_transitions: bool = False
    title: str = Field(default="", max_length=150)
    signature: str = Field(default="", max_length=300)
    hashtags: list[str] = Field(default_factory=list, max_length=15)

    subtitles: SubtitleStyle = SubtitleStyle()
    audio: AudioSettings = AudioSettings()
    llm: LLMSettings = LLMSettings()
    chat: ChatSettings = ChatSettings()
    censor: bool = True  # мат: *** в текстах, неразборчиво в звуке
    viewers: bool = True  # ИИ-зрители смотрят готовый клип, если подключена модель

    @model_validator(mode="before")
    @classmethod
    def _from_v1(cls, data: Any) -> Any:
        """Настройки первой версии хранили «внизу» как значение по умолчанию, а не как выбор человека."""
        if isinstance(data, dict) and "chat" not in data and isinstance(data.get("subtitles"), dict) \
                and data["subtitles"].get("position") == "lower":
            return {**data, "subtitles": {**data["subtitles"], "position": "auto"}}
        return data

    @model_validator(mode="after")
    def _ranges(self) -> ProcessingSettings:
        if self.max_clip <= self.min_clip:
            raise ValueError("Максимальная длина клипа должна быть больше минимальной")
        if self.max_pause <= self.min_pause:
            raise ValueError("Максимальная пауза должна быть больше минимальной")
        return self


# ---------- Решения Директора ----------
class Hook(Strict):
    text: str = Field(min_length=3, max_length=90)
    style: ContentType
    source_quote: str = ""
    origin: Literal["heuristic", "llm", "user"] = "heuristic"


class Candidate(Strict):
    start_time: Seconds
    end_time: Seconds
    duration: float = Field(gt=0)
    transcript: str
    hook_score: Score
    curiosity_score: Score
    emotion_score: Score
    story_score: Score
    visual_score: Score
    pacing_score: Score
    total_score: Score
    reason: str
    recommended_format: ClipFormat
    suggested_title: str
    suggested_caption: str
    cover_text: str
    risk_flags: list[str] = []
    source_quotes: list[str] = []

    @model_validator(mode="after")
    def _times(self) -> Candidate:
        if self.end_time <= self.start_time:
            raise ValueError("end_time должен быть больше start_time")
        if abs(self.duration - (self.end_time - self.start_time)) > 0.05:
            raise ValueError("duration не совпадает с границами фрагмента")
        return self


class OutputSettings(Strict):
    height: Literal[640, 1280, 1920, 2560] = 1920  # длинная сторона кадра
    fps: Literal[24, 25, 30, 50, 60] = 30
    codec: Literal["h264", "h265"] = "h264"
    container: Literal["mp4", "mov", "mkv"] = "mp4"
    crf: int = Field(default=20, ge=0, le=40)
    bitrate_kbps: int | None = Field(default=None, ge=300, le=80000)
    preset: Literal["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower"] = "veryfast"
    use_gpu: bool = True


class TrackPoint(Strict):
    """Куда смотрит камера в момент t (секунды от начала куска)."""
    t: Seconds
    x: float = Field(ge=0, le=1)


class CropShot(Strict):
    """Кусок исходника без склеек. Если лицо движется, track плавно ведёт кадр за ним."""
    start: Seconds
    end: Seconds
    layout: LayoutMode
    focus_x: float = Field(default=0.5, ge=0, le=1)
    focus_y: float = Field(default=0.5, ge=0, le=1)
    zoom: float = Field(default=1.0, ge=1.0, le=1.5)
    track: list[TrackPoint] = Field(default_factory=list, max_length=200)

    @model_validator(mode="after")
    def _times(self) -> CropShot:
        if self.end <= self.start:
            raise ValueError("Пустой фрагмент монтажа")
        if self.layout == LayoutMode.auto:
            raise ValueError("В плане монтажа layout должен быть выбран явно")
        return self


class ChatPlan(Strict):
    windows: ChatWindows
    blur: Literal["window", "face", "off"] = "window"
    # Куда смотрит камера внутри окон (в долях окна).
    own_x: float = Field(default=0.5, ge=0, le=1)
    own_y: float = Field(default=0.45, ge=0, le=1)
    own_fit: bool = False  # люди стоят шире кадра: окно показываем целиком
    guest_x: float = Field(default=0.5, ge=0, le=1)


class Listener(Strict):
    """Чем переслушать заменённый мат."""
    model: str
    language: str | None = None


class EditPlan(Strict):
    source: str
    start_time: Seconds
    end_time: Seconds
    format: ClipFormat = ClipFormat.vertical
    platform: Platform = Platform.tiktok
    shots: list[CropShot] = Field(min_length=1, max_length=120)
    words: list[Word] = []  # время исходника
    chat: ChatPlan | None = None
    privacy_warning: str = ""  # почему собеседник может быть виден
    censor: list[TimeSpan] = []  # мат, время исходника
    listener: Listener | None = None
    viewers: bool = False  # показать клип ИИ-зрителям
    hook: str = Field(default="", max_length=90)
    hook_seconds: float = Field(default=3.0, ge=0, le=10)
    title: str = Field(default="", max_length=150)
    caption: str = Field(default="", max_length=2200)
    hashtags: list[str] = []
    cover_text: str = Field(default="", max_length=90)
    keywords: list[str] = []
    subtitles: SubtitleStyle = SubtitleStyle()
    audio: AudioSettings = AudioSettings()
    soft_transitions: bool = False
    output: OutputSettings = OutputSettings()

    @property
    def output_duration(self) -> float:
        return sum(s.end - s.start for s in self.shots)


class ValidationIssue(Strict):
    level: Literal["error", "warning"]
    code: str
    message: str


class PlanValidation(Strict):
    ok: bool
    issues: list[ValidationIssue] = []


class QualityCheckItem(Strict):
    name: str
    passed: bool
    detail: str
    critical: bool = True


class QualityReport(Strict):
    passed: bool
    checks: list[QualityCheckItem]


class ViewerIssue(Strict):
    sec: float | None = None
    problem: str
    proof: str
    fix: str = ""
    votes: int = 1  # сколько зрителей сказали об этом


class ViewerReview(Strict):
    """Мнение восьми ИИ-зрителей. Замечания без подтверждения в ролике отбрасываются."""
    viewers: int
    left_early: int  # сколько ушли бы до конца
    leave_at: float | None = None  # середина этих моментов
    issues: list[ViewerIssue] = []
    rejected: int = 0


class RenderResult(Strict):
    path: str
    duration: float
    encoder: str
    seconds_spent: float
    quality: QualityReport
    review: ViewerReview | None = None
