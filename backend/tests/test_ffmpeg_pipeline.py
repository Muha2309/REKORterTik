import os
import subprocess

import pytest

from rekortertik.cache import fingerprint
from rekortertik.director import PlanOptions
from rekortertik.errors import JobInterrupted, RekorterError
from rekortertik.ingestion.service import probe
from rekortertik.scene_analysis.visual import exact_cuts
from rekortertik.schemas import (
    AudioSettings,
    ClipFormat,
    LayoutMode,
    OutputSettings,
    ProcessingSettings,
)
from rekortertik.video_editor.render import _filter_path

pytestmark = pytest.mark.ffmpeg
SETTINGS = ProcessingSettings(ocr=False, max_pause=0.8)
FAST = OutputSettings(height=640, preset="ultrafast", crf=30)


@pytest.fixture
def scanned(director, sample_video):
    key = fingerprint(sample_video)
    analysis = director.scan_video(sample_video, key, SETTINGS)
    return director.find_moments(sample_video, key, analysis, SETTINGS)


def test_probe(sample_video):
    media = probe(sample_video)
    assert (media.width, media.height, round(media.fps)) == (640, 360, 25)
    assert abs(media.duration - 10) < 0.2 and media.audio_tracks[0].codec == "aac"


def test_subtitle_path_with_special_characters(tmp_path):
    folder = tmp_path / ("it's, [a];b" + ("" if os.name == "nt" else ":"))  # в Windows двоеточие уже есть в C:
    folder.mkdir()
    subtitles = folder / "s.ass"
    subtitles.write_text("[Script Info]\nScriptType: v4.00+\n\n[Events]\nFormat: Start, End, Text\n", encoding="utf-8")
    result = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=0.1", "-filter_complex",
                             f"[0:v]ass=filename={_filter_path(subtitles)}[v]", "-map", "[v]", "-f", "null", "-"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_exact_cut(sample_video):
    assert any(abs(c - 5) < 0.1 for c in exact_cuts(sample_video, 0, 10))


def test_scan_finds_three_moments_and_pause(scanned):
    analysis, moments = scanned
    assert len(moments) >= 3
    assert all(len(hooks) >= 5 for _, hooks in moments)
    assert any(e.kind == "pause" and 5.8 < e.start < 6.4 for e in analysis.audio.events)


@pytest.mark.parametrize("layout", [LayoutMode.auto, LayoutMode.center, LayoutMode.fit_blur, LayoutMode.split])
def test_vertical_render_passes_quality(director, sample_video, scanned, tmp_path, layout):
    analysis, moments = scanned
    plan = director.create_edit_plan(sample_video, analysis, *moments[0], SETTINGS, PlanOptions(layout=layout, output=FAST))
    seen = []
    result = director.render_clip(plan, analysis.media, tmp_path / "clip.mp4", seen.append)
    assert result.quality.passed, result.quality
    media = probe(tmp_path / "clip.mp4")
    assert (media.width, media.height) == (360, 640)
    assert abs(media.duration - plan.output_duration) < 0.15
    assert seen and [p.name for p in tmp_path.glob("*.mp4")] == ["clip.mp4"]


@pytest.mark.parametrize("output", [
    OutputSettings(height=640, codec="h265", container="mov", preset="ultrafast"),
    OutputSettings(height=640, container="mkv", bitrate_kbps=800, fps=60, preset="ultrafast"),
])
def test_formats_and_music(director, sample_video, scanned, tmp_path, output):
    analysis, moments = scanned
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=2",
                    str(director.config.music_dir / "tone.wav")], check=True)
    options = PlanOptions(format=ClipFormat.horizontal, output=output, soft_transitions=True,
                          audio=AudioSettings(music_file="tone.wav"))
    plan = director.create_edit_plan(sample_video, analysis, *moments[0], SETTINGS, options)
    result = director.render_clip(plan, analysis.media, tmp_path / f"clip.{output.container}")
    assert result.quality.passed, result.quality
    assert probe(tmp_path / f"clip.{output.container}").width == 640


def test_video_without_audio(director, sample_video, tmp_path):
    silent = tmp_path / "тихое видео, [1].mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(sample_video), "-an", "-c", "copy", str(silent)], check=True)
    analysis = director.scan_video(silent, "silent", SETTINGS)
    analysis, moments = director.find_moments(silent, "silent", analysis, SETTINGS)
    plan = director.create_edit_plan(silent, analysis, *moments[0], SETTINGS, PlanOptions(output=FAST))
    assert len(moments) >= 3
    assert director.render_clip(plan, analysis.media, tmp_path / "out.mp4").quality.passed


def test_invalid_plan_is_not_rendered(director, sample_video, scanned, tmp_path):
    analysis, moments = scanned
    plan = director.create_edit_plan(sample_video, analysis, *moments[0], SETTINGS)
    missing = plan.model_copy(update={"source": str(tmp_path / "gone.mp4")})
    assert not director.validate_edit_plan(missing, analysis.media).ok
    with pytest.raises(RekorterError, match="не найден"):
        director.render_clip(missing, analysis.media, tmp_path / "x.mp4")
    music = plan.model_copy(update={"audio": AudioSettings(music_file="../../etc/passwd")})
    assert not director.validate_edit_plan(music, analysis.media).ok


def test_interrupted_render_leaves_nothing(director, sample_video, scanned, tmp_path):
    analysis, moments = scanned
    plan = director.create_edit_plan(sample_video, analysis, *moments[0], SETTINGS, PlanOptions(output=FAST))

    def stop(_):
        raise JobInterrupted("pause")

    with pytest.raises(JobInterrupted):
        director.render_clip(plan, analysis.media, tmp_path / "clip.mp4", stop)
    assert not list(tmp_path.glob("*.mp4")) and not list(tmp_path.glob(".*.mp4"))


def test_quality_check_catches_broken_file(director, sample_video, scanned, tmp_path):
    analysis, moments = scanned
    plan = director.create_edit_plan(sample_video, analysis, *moments[0], SETTINGS, PlanOptions(output=FAST))
    (tmp_path / "bad.mp4").write_bytes(b"not a video")
    assert not director.quality_check(tmp_path / "bad.mp4", plan, analysis.media).passed
    assert not director.quality_check(sample_video, plan, analysis.media).passed  # не тот размер кадра
