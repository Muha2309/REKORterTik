"""Сборка клипа одним проходом FFmpeg."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from ..errors import RekorterError
from ..layout_engine import frame_size
from ..monitoring.system import nvenc_available
from ..proc import Progress, no_progress, run_ffmpeg
from ..scene_analysis.face_mask import MASK_FPS, MASK_SIZE, write_face_mask
from ..schemas import Area, ChatPlan, CropShot, EditPlan, LayoutMode, MediaInfo
from ..subtitle_engine import build_ass


def shot_frames(shot: CropShot, fps: int) -> int:
    return max(1, round((shot.end - shot.start) * fps))


def snap_to_frames(shots: list[CropShot], fps: int) -> list[CropShot]:
    """Длительности кратны кадру, чтобы звук и субтитры не расходились с картинкой после многих склеек."""
    return [s.model_copy(update={"end": round(s.start + shot_frames(s, fps) / fps, 6)}) for s in shots]


def _focus_x(shot: CropShot) -> str:
    """Выражение FFmpeg: ломаная по точкам трека, t это время от начала куска."""
    if len(shot.track) < 2:
        return str(shot.focus_x)
    parts = [f"lt(t,{shot.track[0].t})*{shot.track[0].x}"]
    for a, b in zip(shot.track, shot.track[1:], strict=False):
        slope = (b.x - a.x) / max(0.01, b.t - a.t)
        parts.append(f"gte(t,{a.t})*lt(t,{b.t})*({a.x}+{slope:.5f}*(t-{a.t}))")
    parts.append(f"gte(t,{shot.track[-1].t})*{shot.track[-1].x}")
    return f"({'+'.join(parts)})"


def _crop(ratio: str, shot: CropShot) -> str:
    """Кроп с заданным соотношением сторон вокруг точки фокуса; лицо держим чуть выше центра."""
    w = f"min(iw,ih*{ratio})/{shot.zoom}"
    h = f"min(ih,iw/({ratio}))/{shot.zoom}"
    return (f"crop=w='trunc({w}/2)*2':h='trunc({h}/2)*2'"
            f":x='clip({_focus_x(shot)}*iw-ow/2,0,iw-ow)':y='clip({shot.focus_y}*ih-oh*0.42,0,ih-oh)'")


def _even(value: float) -> int:
    return max(2, int(value) // 2 * 2)


def _pixels(area: Area, media: MediaInfo, grow: float = 0) -> tuple[int, int, int, int]:
    """Окно в пикселях исходника: ширина, высота, x, y. Чётные, чтобы цвет не съезжал при yuv420p."""
    x0, y0 = max(0.0, area.x - grow), max(0.0, area.y - grow)
    x1, y1 = min(1.0, area.x + area.w + grow), min(1.0, area.y + area.h + grow)
    x, y = int(x0 * media.width) // 2 * 2, int(y0 * media.height) // 2 * 2
    return min(_even(x1 * media.width - x), _even(media.width - x)), \
        min(_even(y1 * media.height - y), _even(media.height - y)), x, y


def _hide_guest(i: int, chat: ChatPlan, media: MediaInfo, mask_input: int | None, n: int, fps: int) -> list[str]:
    """Размывает собеседника ещё в исходном кадре, поэтому он закрыт при любом расположении и формате."""
    w, h, x, y = _pixels(chat.windows.guest, media, grow=0.006 if mask_input is None else 0)
    # Сжатие почти до точек необратимо: восстановить лицо из такого размытия нельзя.
    blur = (f"crop={w}:{h}:{x}:{y},scale=11:10:flags=area,scale={w}:{h}:flags=bicubic,"
            f"gblur=sigma={max(2, h / 32):.1f}")
    if mask_input is None:
        return [f"[h{i}]split[ha{i}][hb{i}]", f"[hb{i}]{blur}[hc{i}]", f"[ha{i}][hc{i}]overlay={x}:{y}[s{i}]"]
    return [
        f"[h{i}]split[ha{i}][hb{i}]", f"[hb{i}]{blur},format=yuva420p[hc{i}]",
        f"[{mask_input}:v:0]setpts=PTS-STARTPTS,fps={fps}:start_time=0,tpad=stop_mode=clone:stop_duration=2,"
        f"trim=end_frame={n},scale={w}:{h}:flags=bicubic,format=gray,gblur=sigma={max(1, h / 60):.1f}[hm{i}]",
        f"[hc{i}][hm{i}]alphamerge[hd{i}]", f"[ha{i}][hd{i}]overlay={x}:{y}:format=yuv420[s{i}]",
    ]


def _fit(name: str, source: str, target: str, width: int, height: int) -> list[str]:
    """Картинка целиком на размытом фоне."""
    small_w, small_h = max(2, width // 8 * 2), max(2, height // 8 * 2)
    return [
        f"{source}split[bg{name}][fg{name}]",
        f"[bg{name}]scale={small_w}:{small_h}:force_original_aspect_ratio=increase,crop={small_w}:{small_h},"
        f"boxblur=12:2,scale={width}:{height},eq=brightness=-0.12[bb{name}]",
        f"[fg{name}]scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2[ff{name}]",
        f"[bb{name}][ff{name}]overlay=(W-w)/2:(H-h)/2,{target}",
    ]


def _chat_chain(i: int, shot: CropShot, chat: ChatPlan, width: int, height: int, media: MediaInfo) -> list[str]:
    half = height // 2
    ow, oh, ox, oy = _pixels(chat.windows.own, media)
    gw, gh, gx, gy = _pixels(chat.windows.guest, media)

    def crop(w: int, h: int, x: float, y: float, zoom: float) -> str:
        cw, ch = min(w, h * width / half) / zoom, min(h, w * half / width) / zoom
        left, top = min(max(0, x * w - cw / 2), w - cw), min(max(0, y * h - ch * 0.42), h - ch)
        return (f"crop={_even(cw)}:{_even(ch)}:{int(left)}:{int(top)},scale={width}:{half}:flags=lanczos,setsar=1")

    graph = [f"[s{i}]split[ca{i}][cb{i}]",
             f"[ca{i}]crop={gw}:{gh}:{gx}:{gy},{crop(gw, gh, chat.guest_x, 0.45, 1)}[ct{i}]"]
    if chat.own_fit:
        graph += _fit(f"o{i}", f"[cb{i}]crop={ow}:{oh}:{ox}:{oy},", f"setsar=1[co{i}]", width, half)
    else:
        graph.append(f"[cb{i}]crop={ow}:{oh}:{ox}:{oy},{crop(ow, oh, chat.own_x, chat.own_y, shot.zoom)}[co{i}]")
    line = max(2, round(height / 320 / 2) * 2)
    graph.append(f"[ct{i}][co{i}]vstack,drawbox=x=0:y={half - line // 2}:w=iw:h={line}:color=white:t=fill,"
                 f"setsar=1,format=yuv420p[v{i}]")
    return graph


def _video_chain(i: int, shot: CropShot, width: int, height: int, fps: int, media: MediaInfo,
                 chat: ChatPlan | None = None, mask_input: int | None = None) -> list[str]:
    n = shot_frames(shot, fps)
    head = (f"[{i}:v:0]setpts=PTS-STARTPTS,fps={fps}:start_time=0,tpad=stop_mode=clone:stop_duration=2,"
            f"trim=end_frame={n},setpts=PTS-STARTPTS")
    if chat and (chat.blur != "off" or shot.layout == LayoutMode.chat):
        if chat.blur == "off":
            before = [f"{head}[s{i}]"]
        else:
            before = [f"{head},format=yuv420p[h{i}]", *_hide_guest(i, chat, media, mask_input, n, fps)]
        if shot.layout == LayoutMode.chat:
            return [*before, *_chat_chain(i, shot, chat, width, height, media)]
        return [*before, *_layout_chain(i, shot, width, height, media, f"[s{i}]")]
    return _layout_chain(i, shot, width, height, media, f"{head},")


def _layout_chain(i: int, shot: CropShot, width: int, height: int, media: MediaInfo, head: str) -> list[str]:
    tail = f"setsar=1,format=yuv420p[v{i}]"
    if shot.layout == LayoutMode.fit_blur:
        return _fit(str(i), head, tail, width, height)
    if shot.layout == LayoutMode.split:
        top = min(height // 2, round(width * media.height / media.width / 2) * 2) // 2 * 2
        bottom = height - top
        return [
            f"{head}split[sa{i}][sb{i}]",
            f"[sa{i}]scale={width}:{top}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{top}:(ow-iw)/2:(oh-ih)/2,setsar=1[st{i}]",
            f"[sb{i}]{_crop(f'{width}/{bottom}', shot)},scale={width}:{bottom}:flags=lanczos,setsar=1[sl{i}]",
            f"[st{i}][sl{i}]vstack,{tail}",
        ]
    return [f"{head}{_crop(f'{width}/{height}', shot)},scale={width}:{height}:flags=lanczos,{tail}"]


def _filter_path(path: Path) -> str:
    value = str(path).replace("\\", "/")
    # FFmpeg снимает экранирование дважды: сначала для графа, потом для параметров фильтра (важно для C:\ в Windows)
    for special in ("\\':", "\\',[];"):
        value = "".join(f"\\{c}" if c in special else c for c in value)
    return value


def build_command(plan: EditPlan, media: MediaInfo, subtitles: Path, target: Path, music: Path | None,
                  encoder: str, voice: Path | None = None, mask: Path | None = None) -> list[str]:
    width, height = frame_size(plan.format, plan.output)
    fps, total = plan.output.fps, sum(shot_frames(s, plan.output.fps) for s in plan.shots) / plan.output.fps
    args: list[str] = []
    graph: list[str] = []
    count = len(plan.shots)
    voice_at = count  # дорожка с заменённым матом идёт отдельными входами после видео, затем маски лиц
    mask_at = voice_at + (count if voice else 0)
    for i, shot in enumerate(plan.shots):
        length = shot_frames(shot, fps) / fps
        args += ["-ss", f"{shot.start:.3f}", "-t", f"{length + 0.5:.3f}", "-i", plan.source]
        graph += _video_chain(i, shot, width, height, fps, media, plan.chat, mask_at + i if mask else None)
        if media.has_audio:
            # Микрофейды убирают щелчки на склейках.
            graph.append(f"[{voice_at + i if voice else i}:a:0]aresample=48000:async=1:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                         f"apad,atrim=end={length:.6f},asetpts=PTS-STARTPTS,afade=t=in:d=0.012,"
                         f"afade=t=out:st={max(0, length - 0.012):.6f}:d=0.012[a{i}]")
        else:
            graph.append(f"anullsrc=r=48000:cl=stereo,atrim=end={length:.6f}[a{i}]")
    for file, options in ((voice, []), (mask, ["-f", "rawvideo", "-pix_fmt", "gray", "-video_size",
                                               f"{MASK_SIZE[0]}x{MASK_SIZE[1]}", "-framerate", str(MASK_FPS)])):
        if file:
            for shot in plan.shots:
                args += [*options, "-ss", f"{max(0, shot.start - plan.start_time):.3f}",
                         "-t", f"{shot_frames(shot, fps) / fps + 0.5:.3f}", "-i", str(file)]
    pads = "".join(f"[v{i}][a{i}]" for i in range(len(plan.shots)))
    graph.append(f"{pads}concat=n={len(plan.shots)}:v=1:a=1[vc][ac]")

    effects = []
    if plan.soft_transitions and total > 1:
        effects += ["fade=t=in:d=0.2", f"fade=t=out:st={total - 0.25:.3f}:d=0.25"]
    graph.append(f"[vc]{''.join(e + ',' for e in effects)}ass=filename={_filter_path(subtitles)}[vout]")

    audio = ["anull"]
    if media.has_audio:
        if plan.audio.denoise:
            audio += ["highpass=f=70", "afftdn=nr=10:nf=-40"]
        if plan.audio.normalize:
            audio.append(f"loudnorm=I={plan.audio.target_lufs}:TP=-1.5:LRA=11")
        if plan.audio.volume_db:
            audio.append(f"volume={plan.audio.volume_db}dB")
    audio.append("aresample=48000")
    if music:
        index = mask_at + (count if mask else 0)
        args += ["-stream_loop", "-1", "-i", str(music)]
        graph.append(f"[ac]{','.join(audio)},asplit[voice][key]")
        graph.append(f"[{index}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                     f"atrim=end={total:.6f},volume={plan.audio.music_db}dB,"
                     f"afade=t=out:st={max(0, total - 1):.3f}:d=1[mus]")
        graph.append("[mus][key]sidechaincompress=threshold=0.05:ratio=6:release=400[duck]")
        graph.append(f"[voice][duck]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.9,"
                     f"atrim=end={total:.6f}[aout]")
    else:
        graph.append(f"[ac]{','.join(audio)},alimiter=limit=0.95:level=0,atrim=end={total:.6f}[aout]")

    out = plan.output
    codec = ["-c:v", encoder]
    if encoder.endswith("_nvenc"):
        codec += ["-preset", "p5"]
        codec += ["-b:v", f"{out.bitrate_kbps}k"] if out.bitrate_kbps else ["-rc", "vbr", "-cq", str(out.crf), "-b:v", "0"]
    else:
        codec += ["-preset", out.preset]
        codec += (["-b:v", f"{out.bitrate_kbps}k", "-maxrate", f"{int(out.bitrate_kbps * 1.5)}k",
                   "-bufsize", f"{out.bitrate_kbps * 2}k"] if out.bitrate_kbps else ["-crf", str(out.crf)])
    if out.codec == "h265" and out.container in ("mp4", "mov"):
        codec += ["-tag:v", "hvc1"]  # без этого тега QuickTime не открывает HEVC
    if out.container in ("mp4", "mov"):
        codec += ["-movflags", "+faststart"]
    return [*args, "-filter_complex", ";".join(graph), "-map", "[vout]", "-map", "[aout]", *codec,
            "-pix_fmt", "yuv420p", "-r", str(fps), "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-map_metadata", "-1", "-t", f"{total:.6f}", str(target)]


def pick_encoder(plan: EditPlan) -> str:
    if plan.output.use_gpu and nvenc_available(plan.output.codec.replace("h265", "hevc")):
        return {"h264": "h264_nvenc", "h265": "hevc_nvenc"}[plan.output.codec]
    return {"h264": "libx264", "h265": "libx265"}[plan.output.codec]


def render(plan: EditPlan, media: MediaInfo, target: Path, music_dir: Path,
           progress: Progress = no_progress, voice: Path | None = None) -> tuple[Path, str, float]:
    """Рендерит во временный файл рядом и переименовывает, поэтому битых экспортов не остаётся."""
    started = time.monotonic()
    plan = plan.model_copy(update={"shots": snap_to_frames(plan.shots, plan.output.fps)})
    music = None
    if plan.audio.music_file:
        music = (music_dir / plan.audio.music_file).resolve()
        if music.parent != music_dir.resolve() or not music.is_file():
            raise RekorterError("Файл музыки не найден в папке music")
    target.parent.mkdir(parents=True, exist_ok=True)
    encoder = pick_encoder(plan)
    part = target.with_name(f".{target.stem}.part{target.suffix}")
    with tempfile.TemporaryDirectory(prefix="rekortertik-") as tmp:
        subtitles = Path(tmp) / "subs.ass"
        subtitles.write_text(build_ass(plan), encoding="utf-8")
        mask = None
        if plan.chat and plan.chat.blur == "face":
            mask = write_face_mask(Path(plan.source), media, plan.start_time, plan.shots[-1].end, plan.chat.windows.guest,
                                   Path(tmp) / "faces.raw", lambda p: progress(0))
        try:
            try:
                run_ffmpeg(build_command(plan, media, subtitles, part, music, encoder, voice, mask),
                           plan.output_duration, progress)
            except RekorterError:
                if not encoder.endswith("_nvenc"):
                    raise
                encoder = {"h264": "libx264", "h265": "libx265"}[plan.output.codec]  # видеокарта занята: CPU
                run_ffmpeg(build_command(plan, media, subtitles, part, music, encoder, voice, mask),
                           plan.output_duration, progress)
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)
    return target, encoder, round(time.monotonic() - started, 2)
