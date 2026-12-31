"""Приём видео: загруженный файл, локальный путь, папка, YouTube."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..errors import RekorterError
from ..proc import ffprobe_json
from ..schemas import AudioTrack, MediaInfo

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".ts", ".mts", ".flv", ".wmv", ".mpg", ".mpeg"}
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}


def _rate(value: str) -> float:
    num, _, den = value.partition("/")
    try:
        return float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe(path: Path) -> MediaInfo:
    data = ffprobe_json(path)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise RekorterError("В файле нет видеодорожки")
    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0)
    if duration <= 0:
        raise RekorterError("Не удалось определить длительность видео")
    width, height = int(video["width"]), int(video["height"])
    rotation = next((abs(int(float(d["rotation"]))) for d in video.get("side_data_list", []) if "rotation" in d), 0)
    if rotation in (90, 270):  # FFmpeg сам поворачивает кадр при декодировании
        width, height = height, width
    return MediaInfo(
        duration=duration, width=width, height=height,
        fps=_rate(video.get("avg_frame_rate", "0")) or _rate(video.get("r_frame_rate", "0")) or 25.0,
        video_codec=video.get("codec_name", "unknown"),
        size_bytes=int(data.get("format", {}).get("size") or path.stat().st_size),
        audio_tracks=[
            AudioTrack(index=s["index"], codec=s.get("codec_name", "unknown"), channels=int(s.get("channels") or 0),
                       sample_rate=int(s.get("sample_rate") or 0), language=s.get("tags", {}).get("language"))
            for s in streams if s.get("codec_type") == "audio"
        ],
    )


def safe_name(name: str) -> str:
    """Имя файла без путей и спецсимволов. Расширение сохраняется, даже если от имени ничего не осталось."""
    raw = Path(name.replace("\\", "/")).name
    suffix = re.sub(r"[^\w.]", "", Path(raw).suffix)
    stem = " ".join(re.sub(r"[^\w\- .()]+", "", raw[: len(raw) - len(Path(raw).suffix)]).split()).strip(" .")
    return f"{stem[:100].strip(' .') or 'video'}{suffix}"


def resolve_local(raw: str, roots: list[Path]) -> Path:
    """Путь должен существовать и лежать внутри разрешённых каталогов (симлинки раскрываются)."""
    path = Path(raw).expanduser().resolve()
    if not any(path.is_relative_to(root) for root in roots):
        allowed = ", ".join(str(r) for r in roots)
        raise RekorterError(f"Путь вне разрешённых папок. Доступны: {allowed}. "
                            "Добавьте папку в REKORTERTIK_MEDIA_ROOTS.")
    if not path.exists():
        raise RekorterError(f"Путь не найден: {path}")
    return path


def collect_videos(path: Path, roots: list[Path], limit: int = 1000) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() not in VIDEO_EXT:
            raise RekorterError(f"Формат {path.suffix or 'без расширения'} не поддерживается")
        return [path]
    found = []
    for p in sorted(path.rglob("*")):
        if p.suffix.lower() in VIDEO_EXT and p.is_file() and any(p.resolve().is_relative_to(r) for r in roots):
            found.append(p.resolve())
            if len(found) >= limit:
                break
    if not found:
        raise RekorterError("В папке нет видеофайлов")
    return found


def normalize_youtube(url: str) -> str:
    """Возвращает канонический адрес одного ролика и отсекает все остальные сайты."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in YOUTUBE_HOSTS:
        raise RekorterError("Поддерживаются только ссылки YouTube")
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    elif parsed.path == "/watch":
        video_id = parse_qs(parsed.query).get("v", [""])[0]
    else:
        match = re.match(r"^/(?:shorts|live|embed)/([^/]+)", parsed.path)
        video_id = match.group(1) if match else ""
    if not re.fullmatch(r"[\w-]{11}", video_id):
        raise RekorterError("Не удалось найти идентификатор ролика в ссылке")
    return f"https://www.youtube.com/watch?v={video_id}"


def download_youtube(url: str, target_dir: Path, progress: Callable[[float], None]) -> tuple[Path, str]:
    import yt_dlp

    url = normalize_youtube(url)
    target_dir.mkdir(parents=True, exist_ok=True)

    def hook(d: dict) -> None:
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        if d.get("status") == "downloading" and total:
            progress(d.get("downloaded_bytes", 0) / total)

    options = {
        "format": "bv*[height<=1080]+ba/b[height<=1080]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(target_dir / "%(id)s.%(ext)s"),
        "noplaylist": True, "quiet": True, "no_warnings": True, "noprogress": True,
        "continuedl": True, "retries": 3, "progress_hooks": [hook],
    }
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)
            path = Path(info["requested_downloads"][0]["filepath"])
    except yt_dlp.utils.DownloadError as exc:
        raise RekorterError(f"Не удалось скачать ролик с YouTube: {str(exc)[-300:]}") from exc
    return path, str(info.get("title") or path.stem)
