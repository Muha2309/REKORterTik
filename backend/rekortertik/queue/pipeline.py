"""Связывает Директора с базой данных: что делать в задачах process и render."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import delete, select

from ..cache import CacheStore, fingerprint
from ..config import AppConfig
from ..database import CandidateRow, ClipRow, Database, Job, Video
from ..director import Director, PlanOptions
from ..errors import RekorterError
from ..export.service import export_path, write_sidecars
from ..ingestion.service import download_youtube
from ..proc import run_ffmpeg
from ..schemas import Candidate, EditPlan, Hook, MediaInfo, ProcessingSettings, VideoAnalysis
from .service import enqueue

log = logging.getLogger(__name__)

STAGES = {
    "process": ["download", "probe", "audio", "transcribe", "visual", "select", "preview"],
    "render": ["render", "viewers"],
}


class StageReporter:
    """Интерфейс отчёта о прогрессе. Может выбросить JobInterrupted, если задачу остановили."""

    def __call__(self, stage: str, value: float) -> None:
        raise NotImplementedError


def analysis_key(video_id: str) -> str:
    return f"video-{video_id}"


def load_analysis(cache: CacheStore, video_id: str) -> VideoAnalysis:
    analysis = cache.get(analysis_key(video_id), "analysis", {}, VideoAnalysis)
    if analysis is None:
        raise RekorterError("Сначала обработайте ролик")
    return analysis


class Pipeline:
    def __init__(self, config: AppConfig, db: Database, director: Director):
        self.config, self.db, self.director = config, db, director
        self.cache = director.cache

    def run(self, job_id: str, report: StageReporter) -> None:
        with self.db.session() as s:
            job = s.get_one(Job, job_id)
            kind, video_id, clip_id = job.kind, job.video_id, job.clip_id
        if kind == "process":
            self._process(video_id, report)
        elif kind == "render" and clip_id:
            self._render(clip_id, report)
        else:
            raise RekorterError(f"Неизвестная задача: {kind}")

    def _process(self, video_id: str, report: StageReporter) -> None:
        with self.db.session() as s:
            video = s.get_one(Video, video_id)
            video.status, video.error = "running", None
            settings = ProcessingSettings.model_validate(video.settings)
            path, url = video.path, video.source_url
        if not path or not Path(path).is_file():
            if not url:
                raise RekorterError("Исходный файл не найден. Возможно, его переместили.")
            file, title = download_youtube(url, self.config.uploads_dir / video_id, lambda p: report("download", p))
            path = str(file)
            with self.db.session() as s:
                video = s.get_one(Video, video_id)
                video.path, video.title = path, title[:300]
        report("download", 1)
        source = Path(path)
        key = fingerprint(source)

        def save(analysis: VideoAnalysis, found: list[tuple[Candidate, list[Hook]]], provisional: bool) -> None:
            with self.db.session() as s:
                video = s.get_one(Video, video_id)
                video.fingerprint, video.media = key, analysis.media.model_dump()
                video.transcript = analysis.transcript.model_dump(mode="json")
                video.events = [e.model_dump(mode="json") for e in analysis.events]
                # Моменты, которые человек правил или уже рендерил, не трогаем.
                used = select(ClipRow.candidate_id).where(ClipRow.candidate_id.is_not(None))
                s.execute(delete(CandidateRow).where(CandidateRow.video_id == video_id, CandidateRow.edited.is_(False),
                                                     CandidateRow.id.not_in(used)))
                kept = [Candidate.model_validate(c.data) for c in
                        s.scalars(select(CandidateRow).where(CandidateRow.video_id == video_id))]
                same = {(c.start_time, c.end_time) for c in kept}
                for rank, (candidate, hooks) in enumerate(found, 1):
                    if (candidate.start_time, candidate.end_time) not in same:
                        s.add(CandidateRow(video_id=video_id, rank=rank, provisional=provisional,
                                           data=candidate.model_dump(mode="json"),
                                           hooks=[h.model_dump(mode="json") for h in hooks]))

        def partial(analysis: VideoAnalysis, found: list[Candidate]) -> None:
            save(analysis, [(c, self.director.generate_hooks(c, settings)) for c in found], True)

        analysis = self.director.scan_video(source, key, settings, report, partial)
        analysis, moments = self.director.find_moments(source, key, analysis, settings, lambda p: report("select", p))
        self.cache.put(analysis_key(video_id), "analysis", {}, analysis)
        save(analysis, moments, False)
        report("select", 1)
        self._auto_render(video_id, source, analysis, settings)

        preview = self._browser_copy(source, key, analysis.media, lambda p: report("preview", p))
        with self.db.session() as s:
            s.get_one(Video, video_id).preview_path = str(preview)
        report("preview", 1)

    def _auto_render(self, video_id: str, source: Path, analysis: VideoAnalysis, settings: ProcessingSettings) -> None:
        with self.db.session() as s:
            if s.scalar(select(ClipRow.id).where(ClipRow.video_id == video_id, ClipRow.preview.is_(False)).limit(1)):
                return  # при повторной обработке не плодим дубли
            rows = s.scalars(select(CandidateRow).where(CandidateRow.video_id == video_id)
                             .order_by(CandidateRow.rank).limit(settings.auto_render)).all()
        for row in rows:
            candidate = Candidate.model_validate(row.data)
            plan = self.director.create_edit_plan(source, analysis, candidate,
                                                  [Hook.model_validate(h) for h in row.hooks], settings, PlanOptions())
            if self.director.validate_edit_plan(plan, analysis.media).ok:
                with self.db.session() as s:
                    clip = ClipRow(video_id=video_id, candidate_id=row.id, plan=plan.model_copy(update={"viewers": settings.viewers}).model_dump(mode="json"))
                    s.add(clip)
                    s.flush()
                    enqueue(s, "render", video_id, clip.id, priority=5)

    def _browser_copy(self, source: Path, key: str, media: MediaInfo, progress) -> Path:  # noqa: ANN001
        """Браузер не покажет MKV или HEVC, поэтому для них готовится лёгкая копия."""
        if source.suffix.lower() in (".mp4", ".m4v") and media.video_codec == "h264" and media.height <= 1440:
            return source
        target = self.cache.dir_for(key) / "preview.mp4"
        if not target.exists():
            tmp = target.with_name(f".preview-{source.stem[:20]}.part.mp4")
            run_ffmpeg(["-i", str(source), "-map", "0:v:0", "-map", "0:a:0?", "-vf", "scale=-2:'min(480,ih)'",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-b:a", "96k", "-movflags", "+faststart", str(tmp)], media.duration, progress)
            tmp.replace(target)
        return target

    def _render(self, clip_id: str, report: StageReporter) -> None:
        with self.db.session() as s:
            clip = s.get_one(ClipRow, clip_id)
            clip.status, clip.error = "running", None
            plan, preview = EditPlan.model_validate(clip.plan), clip.preview
            video = s.get_one(Video, clip.video_id)
            media = MediaInfo.model_validate(video.media)
            title, video_id = video.title, video.id
            settings = ProcessingSettings.model_validate(video.settings)
        if preview:
            target = self.cache.dir_for(analysis_key(video_id)) / "previews" / f"{clip_id}.mp4"
        else:
            target = export_path(self.config.exports_dir, title, video_id, plan)
        result = self.director.render_clip(plan, media, target, lambda p: report("render", p), listen=not preview)
        report("render", 1)
        if result.quality.passed and plan.viewers:
            result.review = self.director.review(Path(result.path), plan, settings.llm)
        report("viewers", 1)
        if not preview:
            write_sidecars(target, plan)
        with self.db.session() as s:
            s.get_one(ClipRow, clip_id).result = result.model_dump(mode="json")
        if not result.quality.passed:
            failed = "; ".join(f"{c.name}: {c.detail}" for c in result.quality.checks if c.critical and not c.passed)
            raise RekorterError(f"Клип не прошёл проверку качества. {failed}")
