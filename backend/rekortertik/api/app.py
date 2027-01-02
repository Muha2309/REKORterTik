"""HTTP API. Только локальное использование: чужие сайты и чужие имена хостов отклоняются."""

import logging
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import __version__
from ..cache import CacheStore, fingerprint
from ..config import get_config
from ..database import AppSetting, CandidateRow, ClipRow, Database, Job, Video, new_id
from ..director import Director, PlanOptions
from ..errors import RekorterError
from ..export.service import report_csv
from ..ingestion.service import (
    VIDEO_EXT,
    collect_videos,
    normalize_youtube,
    probe,
    resolve_local,
    safe_name,
)
from ..layout_engine import SAFE_ZONES
from ..monitoring.system import setup_logging, system_status
from ..queue.pipeline import STAGES, analysis_key, load_analysis
from ..queue.service import ACTIVE, control, enqueue
from ..queue.supervisor import Supervisor
from ..scene_analysis.visual import grab_frame
from ..schemas import (
    Candidate,
    ChatWindows,
    EditPlan,
    Hook,
    MediaInfo,
    OutputSettings,
    PlanValidation,
    ProcessingSettings,
)
from ..scoring import Window, score_window
from ..subtitle_engine import FONTS

log = logging.getLogger(__name__)
MUSIC_EXT = {".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac"}


# ---------- Схемы запросов ----------
class LocalRequest(BaseModel):
    path: str = Field(min_length=1, max_length=4000)


class YoutubeRequest(BaseModel):
    url: str = Field(min_length=1, max_length=500)


class ProcessRequest(BaseModel):
    settings: ProcessingSettings | None = None


class WindowsRequest(BaseModel):
    windows: ChatWindows | None = None


class CandidatePatch(BaseModel):
    start_time: float = Field(ge=0)
    end_time: float = Field(gt=0)


class RenderRequest(BaseModel):
    options: PlanOptions = PlanOptions()
    outputs: list[OutputSettings] = Field(default_factory=lambda: [OutputSettings()], min_length=1, max_length=6)
    preview: bool = False
    viewers: bool = False  # показать предпросмотр ИИ-зрителям


class PlanResponse(BaseModel):
    plan: EditPlan
    validation: PlanValidation
    output_duration: float


# ---------- Представления ----------
def job_view(job: Job | None) -> dict | None:
    if job is None:
        return None
    names = STAGES[job.kind]
    stages = [{"name": n, "progress": job.stages.get(n, {}).get("progress", 0),
               "seconds": job.stages.get(n, {}).get("seconds", 0)} for n in names]
    return {"id": job.id, "kind": job.kind, "video_id": job.video_id, "clip_id": job.clip_id, "status": job.status,
            "stopping": job.control is not None, "error": job.error, "stages": stages,
            "progress": 1.0 if job.status == "done" else round(sum(x["progress"] for x in stages) / len(stages), 3),
            "created_at": job.created_at.isoformat() + "Z"}


def video_view(video: Video, job: Job | None, counts: dict[str, int]) -> dict:
    return {"id": video.id, "title": video.title, "source_kind": video.source_kind, "source_url": video.source_url,
            "status": video.status, "error": video.error, "media": video.media, "settings": video.settings,
            "candidates": counts.get(video.id, 0), "job": job_view(job),
            "created_at": video.created_at.isoformat() + "Z"}


def candidate_view(row: CandidateRow) -> dict:
    return {"id": row.id, "video_id": row.video_id, "rank": row.rank, "provisional": row.provisional,
            "edited": row.edited, **row.data, "hooks": row.hooks}


def clip_view(clip: ClipRow, job: Job | None) -> dict:
    plan = clip.plan
    return {"id": clip.id, "video_id": clip.video_id, "candidate_id": clip.candidate_id, "preview": clip.preview,
            "status": clip.status, "error": clip.error, "title": plan["title"], "hook": plan["hook"],
            "caption": plan["caption"], "hashtags": plan["hashtags"], "cover_text": plan["cover_text"],
            "platform": plan["platform"], "format": plan["format"], "output": plan["output"],
            "file": Path(clip.result["path"]).name if clip.result else None,
            "path": clip.result["path"] if clip.result else None,
            "duration": clip.result["duration"] if clip.result else None,
            "encoder": clip.result["encoder"] if clip.result else None,
            "seconds_spent": clip.result["seconds_spent"] if clip.result else None,
            "quality": clip.result["quality"] if clip.result else None,
            "review": clip.result.get("review") if clip.result else None,
            "job": job_view(job), "created_at": clip.created_at.isoformat() + "Z"}


def create_app(start_workers: bool = True, director: Director | None = None) -> FastAPI:
    config = get_config()
    setup_logging()
    db = Database(config.db_path)
    cache = CacheStore(config.cache_dir)
    boss = director or Director(config, cache)
    supervisor = Supervisor(config.worker_count if start_workers else 0)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await supervisor.start()
        yield
        await supervisor.stop()

    app = FastAPI(title="REKORterTik API", version=__version__, lifespan=lifespan,
                  description="Локальный API: загрузка видео, поиск моментов, монтаж и экспорт.")
    app.state.db = db
    hosts = {h.strip().lower() for h in config.allowed_hosts.split(",") if h.strip()}

    def host_ok(netloc: str) -> bool:
        name = netloc.lower()
        name = name[: name.index("]") + 1] if name.startswith("[") and "]" in name else name.split(":")[0]
        return "*" in hosts or name in hosts

    @app.middleware("http")
    async def local_only(request: Request, call_next):  # noqa: ANN001, ANN202
        """Защита от DNS rebinding и запросов с посторонних сайтов: авторизации у локального приложения нет."""
        origin = request.headers.get("origin")
        if not host_ok(request.headers.get("host", "")) or (origin and not host_ok(urlsplit(origin).netloc)):
            return JSONResponse({"detail": "Запрос с этого адреса запрещён"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(RekorterError)
    async def known_error(_: Request, exc: RekorterError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    def get_session():  # noqa: ANN202
        with db.session() as s:
            yield s

    S = Annotated[Session, Depends(get_session, scope="function")]

    def find(s: Session, model, item_id: str, label: str):  # noqa: ANN001, ANN202
        row = s.get(model, item_id)
        if row is None:
            raise HTTPException(404, f"{label} не найден")
        return row

    def defaults(s: Session) -> ProcessingSettings:
        row = s.get(AppSetting, "processing")
        return ProcessingSettings.model_validate(row.value) if row else ProcessingSettings()

    def latest_jobs(s: Session, column, ids: list[str], kind: str) -> dict[str, Job]:  # noqa: ANN001
        rows = s.scalars(select(Job).where(column.in_(ids), Job.kind == kind).order_by(Job.created_at))
        return {getattr(j, column.key): j for j in rows}

    def add_file(s: Session, path: Path, kind: str, title: str, video_id: str | None = None) -> dict:
        media = probe(path)
        video = Video(id=video_id or new_id(), title=title[:300], source_kind=kind, path=str(path),
                      media=media.model_dump(), settings=defaults(s).model_dump(mode="json"))
        s.add(video)
        s.flush()
        return video_view(video, None, {})

    def save_upload(file: UploadFile, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        limit, written = int(config.max_upload_gb * 1024**3), 0
        try:
            with target.open("xb") as out:
                while block := file.file.read(4 * 1024 * 1024):
                    written += len(block)
                    if written > limit:
                        raise RekorterError(f"Файл больше {config.max_upload_gb:g} ГБ")
                    out.write(block)
        except BaseException:
            target.unlink(missing_ok=True)  # только наша недокачанная копия
            raise

    # ---------- Система ----------
    @app.get("/api/health", tags=["system"])
    def health() -> dict:
        return {"status": "ok", "version": __version__, "workers_alive": supervisor.alive}

    @app.get("/api/system", tags=["system"])
    def system() -> dict:
        return {**system_status(), "workers_alive": supervisor.alive}

    @app.get("/api/metrics", tags=["system"], response_class=PlainTextResponse)
    def metrics(s: S) -> str:
        lines = ["# TYPE rekortertik_jobs gauge"]
        for kind, status, count in s.execute(select(Job.kind, Job.status, func.count()).group_by(Job.kind, Job.status)):
            lines.append(f'rekortertik_jobs{{kind="{kind}",status="{status}"}} {count}')
        spent: Counter[str] = Counter()
        for stages in s.scalars(select(Job.stages).where(Job.status == "done")):
            for name, value in stages.items():
                spent[name] += value.get("seconds", 0)
        lines.append("# TYPE rekortertik_stage_seconds_total counter")
        lines += [f'rekortertik_stage_seconds_total{{stage="{k}"}} {v:.1f}' for k, v in spent.items()]
        return "\n".join([*lines, f"rekortertik_workers_alive {supervisor.alive}", ""])

    @app.get("/api/options", tags=["system"])
    def options() -> dict:
        music = sorted(p.name for p in config.music_dir.iterdir() if p.suffix.lower() in MUSIC_EXT)
        return {"fonts": FONTS, "music": music, "safe_zones": {k.value: vars(v) for k, v in SAFE_ZONES.items()}}

    @app.get("/api/settings", tags=["system"])
    def get_settings(s: S) -> ProcessingSettings:
        return defaults(s)

    @app.put("/api/settings", tags=["system"])
    def put_settings(settings: ProcessingSettings, s: S) -> ProcessingSettings:
        s.merge(AppSetting(key="processing", value=settings.model_dump(mode="json")))
        return settings

    @app.post("/api/music", tags=["system"], status_code=201)
    def upload_music(file: Annotated[UploadFile, File()]) -> dict:
        name = safe_name(file.filename or "music.mp3")
        if Path(name).suffix.lower() not in MUSIC_EXT:
            raise RekorterError("Поддерживаются MP3, M4A, WAV, OGG, FLAC и AAC")
        target = config.music_dir / name
        if target.exists():
            raise RekorterError("Файл с таким именем уже есть")
        save_upload(file, target)
        return {"name": name}

    # ---------- Видео ----------
    @app.get("/api/videos", tags=["videos"])
    def list_videos(s: S) -> list[dict]:
        videos = s.scalars(select(Video).where(Video.hidden.is_(False)).order_by(Video.created_at.desc())).all()
        ids = [v.id for v in videos]
        jobs = latest_jobs(s, Job.video_id, ids, "process")
        counts = {vid: n for vid, n in s.execute(select(CandidateRow.video_id, func.count()).group_by(CandidateRow.video_id))}
        return [video_view(v, jobs.get(v.id), counts) for v in videos]

    @app.post("/api/videos/upload", tags=["videos"], status_code=201)
    def upload(files: Annotated[list[UploadFile], File()], s: S) -> dict:
        added, errors = [], []
        for file in files:
            name, video_id = safe_name(file.filename or "video.mp4"), new_id()
            target = config.uploads_dir / video_id / name
            try:
                if Path(name).suffix.lower() not in VIDEO_EXT:
                    raise RekorterError("Формат не поддерживается")
                save_upload(file, target)
                added.append(add_file(s, target, "upload", Path(name).stem, video_id))
            except RekorterError as exc:
                target.unlink(missing_ok=True)  # копия, созданная этим запросом; оригинал у пользователя
                errors.append({"name": name, "error": str(exc)})
        if not added:
            raise RekorterError("; ".join(f"{e['name']}: {e['error']}" for e in errors))
        return {"added": added, "errors": errors}

    @app.post("/api/videos/local", tags=["videos"], status_code=201)
    def add_local(body: LocalRequest, s: S) -> dict:
        """Файл или папка. Файлы используются на месте, без копирования."""
        roots = config.allowed_media_roots
        known = set(s.scalars(select(Video.path).where(Video.hidden.is_(False))))
        added, errors = [], []
        for path in collect_videos(resolve_local(body.path, roots), roots):
            if str(path) in known:
                errors.append({"name": path.name, "error": "Уже в списке"})
                continue
            try:
                added.append(add_file(s, path, "local", path.stem))
            except RekorterError as exc:
                errors.append({"name": path.name, "error": str(exc)})
        return {"added": added, "errors": errors}

    @app.post("/api/videos/youtube", tags=["videos"], status_code=201)
    def add_youtube(body: YoutubeRequest, s: S) -> dict:
        url = normalize_youtube(body.url)
        video = Video(title=url, source_kind="youtube", source_url=url, settings=defaults(s).model_dump(mode="json"))
        s.add(video)
        s.flush()
        return {"added": [video_view(video, None, {})], "errors": []}

    @app.get("/api/videos/{video_id}", tags=["videos"])
    def get_video(video_id: str, s: S) -> dict:
        video = find(s, Video, video_id, "Ролик")
        rows = s.scalars(select(CandidateRow).where(CandidateRow.video_id == video_id)).all()
        rows = sorted(rows, key=lambda r: -r.data["total_score"])
        job = latest_jobs(s, Job.video_id, [video_id], "process").get(video_id)
        return {**video_view(video, job, {video_id: len(rows)}), "transcript": video.transcript, "events": video.events,
                "moments": [candidate_view(r) for r in rows]}

    @app.post("/api/videos/{video_id}/process", tags=["videos"], status_code=202)
    def process(video_id: str, body: ProcessRequest, s: S) -> dict:
        video = find(s, Video, video_id, "Ролик")
        job = latest_jobs(s, Job.video_id, [video_id], "process").get(video_id)
        if job and job.status in ACTIVE:
            raise RekorterError("Ролик уже в очереди или на паузе")
        if body.settings:
            video.settings = body.settings.model_dump(mode="json")
        video.status, video.error = "queued", None
        return job_view(enqueue(s, "process", video_id)) or {}

    @app.post("/api/videos/{video_id}/hide", tags=["videos"])
    def hide(video_id: str, s: S) -> dict:
        """Убирает ролик из списка. Файлы на диске остаются."""
        job = latest_jobs(s, Job.video_id, [video_id], "process").get(video_id)
        if job and job.status in ACTIVE:
            control(s, job.id, "cancel")
        find(s, Video, video_id, "Ролик").hidden = True
        return {"hidden": True}

    @app.get("/api/videos/{video_id}/media", tags=["videos"])
    def media_file(video_id: str, s: S) -> FileResponse:
        video = find(s, Video, video_id, "Ролик")
        path = Path(video.preview_path or video.path or "")
        if not path.is_file():
            raise HTTPException(404, "Файл не найден")
        return FileResponse(path)

    @app.get("/api/videos/{video_id}/frame", tags=["videos"])
    def frame(video_id: str, s: S, t: float = 0) -> FileResponse:
        video = find(s, Video, video_id, "Ролик")
        if not video.path or not Path(video.path).is_file():
            raise HTTPException(404, "Файл не найден")
        duration = (video.media or {}).get("duration", 0)
        t = round(max(0.0, min(t, max(0.0, duration - 0.2))), 1)
        target = cache.dir_for(analysis_key(video_id)) / "thumbs" / f"{t:.1f}.jpg"
        return FileResponse(grab_frame(Path(video.path), t, target, width=480),
                            headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/videos/{video_id}/windows", tags=["videos"])
    def get_windows(video_id: str, s: S) -> dict:
        """Окна видеочата: указанные вручную или найденные автоматически."""
        video = find(s, Video, video_id, "Ролик")
        if not video.path or not Path(video.path).is_file() or not video.media:
            raise HTTPException(404, "Файл не найден")
        settings, path = ProcessingSettings.model_validate(video.settings), Path(video.path)
        found = boss.recording_windows(path, fingerprint(path), MediaInfo.model_validate(video.media), settings.chat)
        return {"manual": settings.chat.windows is not None, "windows": found.model_dump() if found else None}

    @app.put("/api/videos/{video_id}/windows", tags=["videos"])
    def put_windows(video_id: str, body: WindowsRequest, s: S) -> dict:
        """Запоминает окна для этого ролика. null возвращает автоматический поиск."""
        video = find(s, Video, video_id, "Ролик")
        settings = ProcessingSettings.model_validate(video.settings)
        chat = settings.chat.model_copy(update={"windows": body.windows})
        video.settings = settings.model_copy(update={"chat": chat}).model_dump(mode="json")
        return {"manual": body.windows is not None, "windows": body.windows.model_dump() if body.windows else None}

    # ---------- Моменты и монтаж ----------
    @app.patch("/api/candidates/{candidate_id}", tags=["editing"])
    def edit_candidate(candidate_id: str, body: CandidatePatch, s: S) -> dict:
        """Меняет границы момента и пересчитывает оценку, текст и хуки."""
        row = find(s, CandidateRow, candidate_id, "Момент")
        video = find(s, Video, row.video_id, "Ролик")
        analysis = load_analysis(cache, row.video_id)
        end = min(body.end_time, analysis.media.duration)
        if end - body.start_time < 1:
            raise RekorterError("Момент должен длиться хотя бы секунду")
        if end - body.start_time > 180:
            raise RekorterError("Момент не может быть длиннее трёх минут")
        settings = ProcessingSettings.model_validate(video.settings)
        candidate = score_window(analysis, Window(body.start_time, end), settings)
        row.data, row.edited, row.provisional = candidate.model_dump(mode="json"), True, False
        row.hooks = [h.model_dump(mode="json") for h in boss.generate_hooks(candidate, settings)]
        return candidate_view(row)

    def make_plan(s: Session, candidate_id: str, choice: PlanOptions) -> tuple[EditPlan, PlanValidation, CandidateRow]:
        row = find(s, CandidateRow, candidate_id, "Момент")
        video = find(s, Video, row.video_id, "Ролик")
        if not video.path:
            raise RekorterError("Исходный файл не найден")
        analysis = load_analysis(cache, row.video_id)
        plan = boss.create_edit_plan(Path(video.path), analysis, Candidate.model_validate(row.data),
                                     [Hook.model_validate(h) for h in row.hooks],
                                     ProcessingSettings.model_validate(video.settings), choice)
        return plan, boss.validate_edit_plan(plan, analysis.media), row

    @app.post("/api/candidates/{candidate_id}/plan", tags=["editing"])
    def plan_clip(candidate_id: str, body: PlanOptions, s: S) -> PlanResponse:
        plan, validation, _ = make_plan(s, candidate_id, body)
        return PlanResponse(plan=plan, validation=validation, output_duration=round(plan.output_duration, 2))

    @app.post("/api/candidates/{candidate_id}/render", tags=["editing"], status_code=202)
    def render_clip(candidate_id: str, body: RenderRequest, s: S) -> list[dict]:
        plan, validation, row = make_plan(s, candidate_id, body.options)
        if not validation.ok:
            raise RekorterError("; ".join(i.message for i in validation.issues if i.level == "error"))
        watch = body.viewers if body.preview else ProcessingSettings.model_validate(
            find(s, Video, row.video_id, "Ролик").settings).viewers
        outputs = [OutputSettings(height=640, preset="ultrafast", crf=28)] if body.preview else body.outputs
        result = []
        for output in outputs:
            clip = ClipRow(video_id=row.video_id, candidate_id=row.id, preview=body.preview,
                           plan=plan.model_copy(update={"output": output, "viewers": watch}).model_dump(mode="json"))
            s.add(clip)
            s.flush()
            job = enqueue(s, "render", row.video_id, clip.id, priority=10 if body.preview else 5)
            result.append(clip_view(clip, job))
        return result

    # ---------- Клипы, задачи, отчёт ----------
    def clips_of(s: Session, video_id: str | None, preview: bool) -> list[dict]:
        query = select(ClipRow).where(ClipRow.preview.is_(preview)).order_by(ClipRow.created_at.desc())
        if video_id:
            query = query.where(ClipRow.video_id == video_id)
        clips = s.scalars(query.limit(500)).all()
        jobs = latest_jobs(s, Job.clip_id, [c.id for c in clips], "render")
        return [clip_view(c, jobs.get(c.id)) for c in clips]

    @app.get("/api/clips", tags=["export"])
    def list_clips(s: S, video_id: str | None = None, preview: bool = False) -> list[dict]:
        return clips_of(s, video_id, preview)

    @app.get("/api/clips/{clip_id}", tags=["export"])
    def get_clip(clip_id: str, s: S) -> dict:
        clip = find(s, ClipRow, clip_id, "Клип")
        return clip_view(clip, latest_jobs(s, Job.clip_id, [clip_id], "render").get(clip_id))

    @app.get("/api/clips/{clip_id}/file", tags=["export"])
    def clip_file(clip_id: str, s: S, download: bool = False) -> FileResponse:
        clip = find(s, ClipRow, clip_id, "Клип")
        path = Path(clip.result["path"]) if clip.result else None
        if clip.status != "done" or path is None or not path.is_file():
            raise HTTPException(404, "Файл ещё не готов")
        return FileResponse(path, filename=path.name if download else None)

    @app.get("/api/jobs", tags=["jobs"])
    def list_jobs(s: S) -> list[dict | None]:
        return [job_view(j) for j in s.scalars(select(Job).order_by(Job.created_at.desc()).limit(200))]

    @app.post("/api/jobs/{job_id}/{action}", tags=["jobs"])
    def control_job(job_id: str, action: Literal["pause", "resume", "cancel"], s: S) -> dict:
        return job_view(control(s, job_id, action)) or {}

    @app.get("/api/report", tags=["export"])
    def report(s: S, fmt: Literal["json", "csv"] = "json") -> Response:
        names = {v.id: v.title for v in s.scalars(select(Video))}
        rows: list[dict[str, object]] = [{
            "video": names.get(c["video_id"], ""), "clip": c["title"], "platform": c["platform"], "format": c["format"],
            "status": c["status"], "duration": c["duration"], "encoder": c["encoder"], "render_seconds": c["seconds_spent"],
            "quality": None if c["quality"] is None else "ok" if c["quality"]["passed"] else "failed",
            "path": c["path"], "error": c["error"],
        } for c in clips_of(s, None, False)]
        if fmt == "csv":
            return Response(report_csv(rows), media_type="text/csv; charset=utf-8",
                            headers={"Content-Disposition": 'attachment; filename="rekortertik-report.csv"'})
        return JSONResponse(rows)

    if config.frontend_dir and config.frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=config.frontend_dir, html=True), name="web")
    return app
