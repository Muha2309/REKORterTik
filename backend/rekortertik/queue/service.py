"""Очередь задач в SQLite. Переживает перезапуск, поддерживает паузу, продолжение и отмену."""

from __future__ import annotations

import time

from sqlalchemy import text, update
from sqlalchemy.orm import Session

from ..database import ClipRow, Job, Video, now
from ..errors import RekorterError

STALE_SECONDS = 60
MAX_ATTEMPTS = 3
ACTIVE = ("queued", "running", "paused")


def enqueue(s: Session, kind: str, video_id: str, clip_id: str | None = None, priority: int = 0) -> Job:
    job = Job(kind=kind, video_id=video_id, clip_id=clip_id, priority=priority)
    s.add(job)
    s.flush()
    return job


def claim(s: Session) -> str | None:
    """Атомарно забирает следующую задачу: один UPDATE, поэтому двум воркерам она не достанется."""
    s.execute(text(
        "UPDATE jobs SET status = CASE WHEN attempts >= :max THEN 'failed' ELSE 'queued' END, "
        "error = CASE WHEN attempts >= :max THEN 'Воркер несколько раз аварийно завершился' ELSE error END "
        "WHERE status = 'running' AND heartbeat < :stale"),
        {"max": MAX_ATTEMPTS, "stale": time.time() - STALE_SECONDS})
    row = s.execute(text(
        "UPDATE jobs SET status = 'running', heartbeat = :now, attempts = attempts + 1, error = NULL "
        "WHERE id = (SELECT id FROM jobs WHERE status = 'queued' ORDER BY priority DESC, created_at LIMIT 1) "
        "RETURNING id"), {"now": time.time()}).first()
    return row[0] if row else None


def _mirror(s: Session, job: Job, status: str, error: str | None = None) -> None:
    if job.kind == "process":
        s.execute(update(Video).where(Video.id == job.video_id).values(status=status, error=error))
    elif job.clip_id:
        s.execute(update(ClipRow).where(ClipRow.id == job.clip_id).values(status=status, error=error))


def set_status(s: Session, job_id: str, status: str, error: str | None = None) -> None:
    job = s.get_one(Job, job_id)
    job.status, job.error, job.control = status, error, None
    if status in ("done", "failed", "cancelled"):
        job.finished_at = now()
    if status == "queued":
        job.attempts = max(0, job.attempts - 1)  # плановая остановка воркера не считается сбоем
    _mirror(s, job, status, error)


def control(s: Session, job_id: str, action: str) -> Job:
    job = s.get(Job, job_id)
    if job is None:
        raise RekorterError("Задача не найдена")
    if action == "resume":
        if job.status not in ("paused", "failed", "cancelled"):
            raise RekorterError("Продолжить можно только остановленную задачу")
        job.status, job.error, job.control, job.attempts, job.finished_at = "queued", None, None, 0, None
        _mirror(s, job, "queued")
    elif job.status == "running":
        job.control = action
    elif job.status in ("queued", "paused"):
        set_status(s, job_id, "paused" if action == "pause" else "cancelled")
    else:
        raise RekorterError("Задача уже завершена")
    return job
