"""Процесс-воркер: python -m rekortertik.queue.worker"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time

from sqlalchemy import update

from ..cache import CacheStore
from ..config import get_config
from ..database import Database, Job
from ..director import Director
from ..errors import JobInterrupted, RekorterError
from ..monitoring.system import setup_logging
from .pipeline import Pipeline, StageReporter
from .service import claim, set_status

log = logging.getLogger("rekortertik.worker")


class Reporter(StageReporter):
    """Пишет прогресс не чаще двух раз в секунду и замечает паузу, отмену и остановку воркера."""

    def __init__(self, db: Database, job_id: str, stopping: threading.Event):
        self.db, self.job_id, self.stopping = db, job_id, stopping
        self.reason: str | None = None
        self.stages: dict[str, dict[str, float]] = {}
        self._lock = threading.Lock()
        self._last = 0.0

    def __call__(self, stage: str, value: float) -> None:
        with self._lock:
            current = self.stages.setdefault(stage, {"progress": 0.0, "started": time.time(), "seconds": 0.0})
            finished = value >= 1 > current["progress"]
            current["progress"] = max(current["progress"], round(min(1.0, value), 3))
            if current["progress"] < 1 or finished:
                current["seconds"] = round(time.time() - current["started"], 1)
            if finished or time.monotonic() - self._last > 0.5:
                self._last = time.monotonic()
                self.flush()
        self.check()

    def flush(self) -> None:
        with self.db.session() as s:
            job = s.get_one(Job, self.job_id)
            job.stages, job.heartbeat = {k: dict(v) for k, v in self.stages.items()}, time.time()
            if job.control:
                self.reason = job.control
        if self.stopping.is_set():
            self.reason = self.reason or "shutdown"

    def check(self) -> None:
        if self.reason:
            raise JobInterrupted(self.reason)


def _heartbeat(db: Database, reporter: Reporter, done: threading.Event) -> None:
    """Отдельный поток: длинный вызов Whisper не должен выглядеть зависшей задачей."""
    while not done.wait(5):
        try:
            with db.session() as s:
                s.execute(update(Job).where(Job.id == reporter.job_id).values(heartbeat=time.time()))
        except Exception as exc:  # временная блокировка БД: попробуем на следующем такте
            log.warning("Не удалось обновить heartbeat: %s", exc)


def run_job(pipeline: Pipeline, db: Database, job_id: str, stopping: threading.Event) -> str:
    reporter = Reporter(db, job_id, stopping)
    done = threading.Event()
    threading.Thread(target=_heartbeat, args=(db, reporter, done), daemon=True).start()
    status, error = "done", None
    started = time.monotonic()
    try:
        reporter.flush()
        reporter.check()
        pipeline.run(job_id, reporter)
    except JobInterrupted:
        status = {"pause": "paused", "cancel": "cancelled"}.get(reporter.reason or "", "queued")
    except RekorterError as exc:
        status, error = "failed", str(exc)
    except Exception as exc:
        log.exception("Сбой задачи %s", job_id)
        status, error = "failed", f"Внутренняя ошибка: {type(exc).__name__}. Подробности в журнале."
    finally:
        done.set()
    if status == "done":
        with reporter._lock:
            reporter.flush()
    with db.session() as s:
        set_status(s, job_id, status, error)
    log.info("Задача %s: %s за %.1f с", job_id, status, time.monotonic() - started)
    return status


def main() -> None:
    setup_logging()
    config = get_config()
    db = Database(config.db_path)
    pipeline = Pipeline(config, db, Director(config, CacheStore(config.cache_dir)))
    stopping = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.set())
    parent = os.getppid()
    log.info("Воркер запущен")
    while not stopping.is_set():
        if os.getppid() != parent:
            break  # API завершился аварийно, не остаёмся сиротой
        with db.session() as s:
            job_id = claim(s)
        if job_id:
            run_job(pipeline, db, job_id, stopping)
        else:
            stopping.wait(0.7)
    log.info("Воркер остановлен")


if __name__ == "__main__":
    main()
