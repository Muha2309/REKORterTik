"""Держит нужное число воркеров и поднимает упавшие."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import subprocess
import sys

log = logging.getLogger(__name__)


class Supervisor:
    def __init__(self, count: int):
        self.count = count
        self.procs: list[subprocess.Popen] = []
        self._task: asyncio.Task | None = None

    def _spawn(self) -> subprocess.Popen:
        return subprocess.Popen([sys.executable, "-m", "rekortertik.queue.worker"])

    @property
    def alive(self) -> int:
        return sum(p.poll() is None for p in self.procs)

    async def start(self) -> None:
        self.procs = [self._spawn() for _ in range(self.count)]
        self._task = asyncio.create_task(self._watch())

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(3)
            for i, proc in enumerate(self.procs):
                if proc.poll() is not None:
                    log.warning("Воркер завершился с кодом %s, перезапускаю", proc.returncode)
                    self.procs[i] = self._spawn()

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        for proc in self.procs:
            proc.terminate()
        for proc in self.procs:
            try:
                await asyncio.to_thread(proc.wait, 8)
            except subprocess.TimeoutExpired:
                proc.kill()
