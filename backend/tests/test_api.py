import threading
import time
from pathlib import Path

import pytest
from conftest import FakeRecognizer
from fastapi.testclient import TestClient

from rekortertik.api.app import create_app
from rekortertik.cache import CacheStore
from rekortertik.config import get_config
from rekortertik.database import Job
from rekortertik.director import Director
from rekortertik.ingestion.service import normalize_youtube, safe_name
from rekortertik.queue.pipeline import Pipeline
from rekortertik.queue.service import claim
from rekortertik.queue.worker import run_job

SETTINGS = {"ocr": False, "min_clip": 3, "max_clip": 20}


@pytest.fixture(scope="module")
def app():
    config = get_config()
    boss = Director(config, CacheStore(config.cache_dir), recognizer_factory=lambda _: FakeRecognizer())
    app = create_app(start_workers=False, director=boss)
    app.state.pipeline = Pipeline(config, app.state.db, boss)
    return app


@pytest.fixture(scope="module")
def client(app):
    with TestClient(app) as c:
        yield c


def drain(app) -> list[str]:
    result = []
    while True:
        with app.state.db.session() as s:
            job_id = claim(s)
        if not job_id:
            return result
        result.append(run_job(app.state.pipeline, app.state.db, job_id, threading.Event()))


def add(client, path: Path) -> dict:
    with path.open("rb") as f:
        r = client.post("/api/videos/upload", files={"files": (path.name, f, "video/mp4")})
    assert r.status_code == 201, r.text
    return r.json()["added"][0]


def test_full_flow(app, client, sample_video):
    video = add(client, sample_video)
    assert video["media"]["width"] == 640
    vid = video["id"]
    assert client.post(f"/api/videos/{vid}/process", json={"settings": SETTINGS}).status_code == 202
    assert client.post(f"/api/videos/{vid}/process", json={}).status_code == 400  # уже в очереди
    assert drain(app) == ["done", "done"]  # анализ и автоматический первый клип

    detail = client.get(f"/api/videos/{vid}").json()
    assert detail["status"] == "done" and detail["transcript"]["segments"]
    assert len(detail["moments"]) >= 3
    assert all(s["progress"] == 1 for s in detail["job"]["stages"])
    [clip] = client.get("/api/clips", params={"video_id": vid}).json()
    assert clip["status"] == "done" and clip["quality"]["passed"]
    path = Path(clip["path"])
    assert path.with_suffix(".txt").exists() and path.with_suffix(".srt").exists()

    file = client.get(f"/api/clips/{clip['id']}/file", params={"download": True})
    assert file.status_code == 200 and "attachment" in file.headers["content-disposition"]
    part = client.get(f"/api/videos/{vid}/media", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    assert client.get(f"/api/videos/{vid}/frame", params={"t": 999}).headers["content-type"] == "image/jpeg"

    # Правка границ, проверка плана и экспорт в двух форматах
    moment = detail["moments"][0]
    edited = client.patch(f"/api/candidates/{moment['id']}", json={"start_time": 1, "end_time": 6}).json()
    assert edited["edited"] and edited["duration"] == 5 and len(edited["hooks"]) >= 5
    plan = client.post(f"/api/candidates/{moment['id']}/plan", json={"hook": "Заработай 1000000"}).json()
    assert plan["validation"]["ok"] and plan["validation"]["issues"][0]["level"] == "warning"
    small = {"height": 640, "preset": "ultrafast"}
    r = client.post(f"/api/candidates/{moment['id']}/render",
                    json={"options": {"title": "=1+1"}, "outputs": [small, {**small, "container": "mkv"}]})
    assert r.status_code == 202 and len(r.json()) == 2
    assert drain(app) == ["done", "done"]
    clips = client.get("/api/clips", params={"video_id": vid}).json()
    assert len({c["path"] for c in clips}) == 3
    assert "'=1+1" in client.get("/api/report", params={"fmt": "csv"}).text

    # Повторная обработка берёт кэш и сохраняет правки человека
    calls = FakeRecognizer.calls
    client.post(f"/api/videos/{vid}/process", json={"settings": SETTINGS})
    assert drain(app) == ["done"]
    assert FakeRecognizer.calls == calls
    assert any(m["id"] == moment["id"] and m["edited"] for m in client.get(f"/api/videos/{vid}").json()["moments"])
    assert 'kind="process",status="done"' in client.get("/api/metrics").text


def test_pause_resume_cancel(app, client, sample_video):
    vid = add(client, sample_video)["id"]
    job = client.post(f"/api/videos/{vid}/process", json={"settings": {**SETTINGS, "auto_render": 0}}).json()
    assert client.post(f"/api/jobs/{job['id']}/pause").json()["status"] == "paused"
    assert drain(app) == []
    client.post(f"/api/jobs/{job['id']}/resume")
    with app.state.db.session() as s:
        job_id = claim(s)
        s.get_one(Job, job_id).control = "pause"  # паузу нажали во время работы
    assert run_job(app.state.pipeline, app.state.db, job_id, threading.Event()) == "paused"
    assert client.get(f"/api/videos/{vid}").json()["status"] == "paused"
    client.post(f"/api/jobs/{job['id']}/resume")
    assert drain(app) == ["done"]
    assert client.post(f"/api/jobs/{job['id']}/cancel").status_code == 400


def test_crashed_worker_job_is_requeued(app, client, sample_video):
    vid = add(client, sample_video)["id"]
    job = client.post(f"/api/videos/{vid}/process", json={"settings": {**SETTINGS, "auto_render": 0}}).json()
    with app.state.db.session() as s:
        assert claim(s) == job["id"]
        assert claim(s) is None  # второй воркер ту же задачу не получит
        s.get_one(Job, job["id"]).heartbeat = time.time() - 600
    assert drain(app) == ["done"]


def test_hide_keeps_files(client, sample_video):
    vid = add(client, sample_video)["id"]
    client.post(f"/api/videos/{vid}/hide")
    assert vid not in [v["id"] for v in client.get("/api/videos").json()]
    assert list((get_config().uploads_dir / vid).iterdir())


def test_local_folder_and_forbidden_paths(client, sample_video):
    folder = get_config().data_dir / "media" / "серия"
    folder.mkdir(parents=True)
    for name in ("a.mp4", "b.mp4"):
        (folder / name).write_bytes(sample_video.read_bytes())
    (folder / "broken.mp4").write_bytes(b"x")
    r = client.post("/api/videos/local", json={"path": str(folder)}).json()
    assert len(r["added"]) == 2 and r["errors"][0]["name"] == "broken.mp4"
    for path in ("/etc", str(folder / "../../../../etc/passwd")):
        assert client.post("/api/videos/local", json={"path": path}).status_code == 400


def test_bad_uploads(client):
    for name in ("x.exe", "x.mp4"):
        assert client.post("/api/videos/upload", files={"files": (name, b"junk")}).status_code == 400


def test_foreign_sites_are_blocked(client):
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/health", headers={"Host": "evil.example"}).status_code == 403
    assert client.post("/api/videos/youtube", json={}, headers={"Origin": "https://evil.example"}).status_code == 403


def test_settings_are_validated_and_saved(client):
    settings = client.get("/api/settings").json()
    assert client.put("/api/settings", json={**settings, "max_clips": 4}).json()["max_clips"] == 4
    assert client.get("/api/settings").json()["max_clips"] == 4
    assert client.put("/api/settings", json={**settings, "min_clip": 50, "max_clip": 20}).status_code == 422


def test_keys_never_leave_server(client, monkeypatch):
    from pydantic import SecretStr
    monkeypatch.setattr(get_config(), "openai_api_key", SecretStr("sk-test-value"))
    response = client.get("/api/system")
    assert response.json()["providers"]["openai"] is True and "sk-test-value" not in response.text


def test_youtube_links():
    for url in ("https://youtu.be/dQw4w9WgXcQ?t=3", "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=x",
                "https://youtube.com/shorts/dQw4w9WgXcQ"):
        assert normalize_youtube(url) == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    for url in ("https://evil.com/watch?v=dQw4w9WgXcQ", "file:///etc/passwd", "https://youtube.com/watch?v=1",
                "https://youtube.com.evil.com/watch?v=dQw4w9WgXcQ"):
        with pytest.raises(Exception, match="YouTube|идентификатор"):
            normalize_youtube(url)


def test_safe_name():
    assert safe_name("../../a b?.mp4") == "a b.mp4"
    assert safe_name("???.mp4") == "video.mp4"
    assert safe_name("C:\\x\\Клип №1.mkv") == "Клип 1.mkv"


def test_chat_windows_are_saved_per_video(client, sample_video):
    video = client.post("/api/videos/upload", files={"files": ("chat.mp4", sample_video.read_bytes())}).json()["added"][0]
    url = f"/api/videos/{video['id']}/windows"
    assert client.get(url).json() == {"manual": False, "windows": None}
    own, guest = {"x": 0.5, "y": 0.1, "w": 0.4, "h": 0.6}, {"x": 0.05, "y": 0.1, "w": 0.4, "h": 0.6}
    assert client.put(url, json={"windows": {"own": own, "guest": guest}}).status_code == 200
    assert client.get(url).json() == {"manual": True, "windows": {"own": own, "guest": guest}}
    assert client.put(url, json={"windows": {"own": {**own, "w": 0.9}, "guest": guest}}).status_code == 422
    client.put(url, json={"windows": None})
    assert client.get(url).json()["manual"] is False
