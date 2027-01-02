"""Unit tests for Stage 4 Video Editor models, ASS subtitles, mask blur, and FFmpeg command builder."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hardsub_extractor.models import ReviewStatus, SubtitleSegment
from hardsub_extractor.video_editor import (
    BlurMask,
    ExportSettings,
    SubtitleStyle,
    TimelineClip,
    VideoEditorProject,
    build_ffmpeg_export_command,
    generate_ass_subtitles,
    hex_to_ass_color,
    ms_to_ass_time,
    render_masks_on_frame,
)


def test_ass_colors_timestamps_and_subtitles() -> None:
    assert hex_to_ass_color("#ffffff") == "&H00FFFFFF"
    assert hex_to_ass_color("#1234ab") == "&H00AB3412"
    assert ms_to_ass_time(65430) == "0:01:05.43"

    segs = [
        SubtitleSegment(1, 1000, 3000, "你好", 0.95, ReviewStatus.APPROVED, translated_text="Xin chào"),
        SubtitleSegment(2, 4000, 6000, "走", 0.95, ReviewStatus.APPROVED, translated_text="Đi thôi"),
    ]
    style = SubtitleStyle(
        font_family="Noto Sans",
        font_size=52,
        pos_x=0.5,
        pos_y=0.85,
        fill_color="#ffff00",
        outline_color="#0000ff",
        outline_width=3.0,
    )
    ass = generate_ass_subtitles(
        segs,
        style,
        1920,
        1080,
        timeline_offset_ms=500,
        source_in_ms=0,
        clip_duration_ms=4000,
    )
    assert "Noto Sans,52,&H0000FFFF,&H0000FFFF,&H00FF0000" in ass
    assert "{\\an5\\pos(960,918)}Xin chào" in ass
    assert "0:00:01.50,0:00:03.50" in ass
    # Second line trimmed to clip end (500 + 4000 = 4500ms) -> only 4.50s..4.50s -> dropped.
    assert "Đi thôi" not in ass


def test_build_ffmpeg_export_command_with_masks_subtitles_and_audio_mix(tmp_path: Path) -> None:
    vid = tmp_path / "clip.mp4"
    aud = tmp_path / "bgm.mp3"
    ass = tmp_path / "subs.ass"
    out = tmp_path / "final.mp4"
    vid.write_bytes(b"v")
    aud.write_bytes(b"a")
    ass.write_text("", encoding="utf-8")

    proj = VideoEditorProject(
        video_path=str(vid),
        video_width=1920,
        video_height=1080,
        video_duration_ms=10000,
        clips=[
            TimelineClip(track="V1", source_path=str(vid), start_ms=0, duration_ms=10000),
            TimelineClip(track="A1", source_path=str(vid), start_ms=0, duration_ms=10000, volume_db=-2.0),
            TimelineClip(track="A2", source_path=str(aud), start_ms=1500, duration_ms=5000, volume_db=-6.0),
        ],
        masks=[
            BlurMask(
                name="Sub Bar",
                x=0.1,
                y=0.8,
                w=0.8,
                h=0.15,
                has_blur=True,
                blur_sigma=14.0,
                opacity=0.9,
                start_ms=1000,
                end_ms=9000,
            ),
            BlurMask(name="No Effect Yet", x=0.1, y=0.1, w=0.2, h=0.1, has_blur=False),
        ],
    )
    settings = ExportSettings(
        output_path=str(out),
        encoder="auto",
        rate_mode="crf",
        crf=19,
        fps=30.0,
        resolution="720p",
    )
    cmd = build_ffmpeg_export_command(
        proj, settings, ass_path=ass, ffmpeg_bin="ffmpeg.exe", resolved_encoder="h264_nvenc"
    )
    joined = " ".join(cmd)
    assert "-c:v h264_nvenc" in joined
    assert "-cq 19" in joined
    assert "scale=1280:720" in joined
    assert "gblur=sigma=14.00" in joined
    assert "enable='between(t,1.000,9.000)'" in joined
    assert "ass='" in joined
    assert "adelay=1500|1500" in joined
    assert "amix=inputs=2" in joined
    # Mask without Gaussian Blur effect dropped must NOT appear in filtergraph
    assert joined.count("gblur=") == 1


def test_audio_filters_fade_speed_pan_normalize_ducking_and_solo(tmp_path: Path) -> None:
    vid = tmp_path / "clip.mp4"
    aud = tmp_path / "bgm.mp3"
    out = tmp_path / "out.mp4"
    vid.write_bytes(b"v")
    aud.write_bytes(b"a")

    proj = VideoEditorProject(
        video_path=str(vid),
        video_width=1920,
        video_height=1080,
        video_duration_ms=10000,
        clips=[
            TimelineClip(track="V1", source_path=str(vid), start_ms=0, duration_ms=10000),
            TimelineClip(track="A1", source_path=str(vid), start_ms=0, duration_ms=10000),
            TimelineClip(
                track="A2",
                source_path=str(aud),
                start_ms=500,
                duration_ms=8000,
                volume_db=-4.0,
                fade_in_ms=500,
                fade_out_ms=800,
                speed=1.25,
                pan=-0.5,
                normalize=True,
                duck_under_a1=True,
                duck_db=-12.0,
            ),
        ],
    )
    settings = ExportSettings(output_path=str(out), encoder="libx264")
    cmd = build_ffmpeg_export_command(proj, settings, ffmpeg_bin="ffmpeg.exe", resolved_encoder="libx264")
    joined = " ".join(cmd)
    assert "atempo=1.25" in joined
    assert "afade=t=in:st=0:d=0.500" in joined
    assert "afade=t=out:" in joined
    assert "pan=stereo|" in joined
    assert "dynaudnorm=" in joined
    assert "sidechaincompress=" in joined

    # Solo on A2 excludes A1 from mix
    proj.clips[2].solo = True
    cmd_solo = build_ffmpeg_export_command(proj, settings, ffmpeg_bin="ffmpeg.exe", resolved_encoder="libx264")
    joined_solo = " ".join(cmd_solo)
    assert "amix=" not in joined_solo
    assert "sidechaincompress=" not in joined_solo


def test_render_masks_on_frame_blurs_only_active_region() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[50:90, 20:80] = 255
    frame[60:80, 40:60] = 0  # high-contrast square inside mask

    mask = BlurMask(
        x=0.2,
        y=0.5,
        w=0.6,
        h=0.4,
        has_blur=True,
        blur_sigma=8.0,
        feather=4,
        opacity=1.0,
        start_ms=1000,
        end_ms=3000,
    )
    # Outside time range -> untouched
    untouched = render_masks_on_frame(frame, [mask], 500)
    assert np.array_equal(untouched, frame)

    # Inside time range -> blurred inside mask, untouched outside mask
    blurred = render_masks_on_frame(frame, [mask], 2000)
    assert not np.array_equal(blurred, frame)
    assert int(blurred[65, 45, 0]) > 0  # black center blurred toward white neighbors
    assert int(blurred[10, 10, 0]) == 0  # outside region untouched


def test_audio_preview_build_and_mci_load(tmp_path: Path) -> None:
    import subprocess
    import sys

    from hardsub_extractor.pipeline import find_ffmpeg
    from hardsub_extractor.video_editor import AudioPreviewPlayer, build_audio_preview_wav

    exe = find_ffmpeg()
    if not exe:
        return
    tone = tmp_path / "tone.wav"
    subprocess.run(
        [exe, "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", str(tone)],
        capture_output=True,
        check=True,
    )
    proj = VideoEditorProject(
        video_path="",
        clips=[TimelineClip(track="A1", source_path=str(tone), start_ms=0, duration_ms=1000)],
    )
    out = build_audio_preview_wav(proj, cache_dir=tmp_path)
    assert out is not None and out.exists() and out.suffix == ".wav"

    player = AudioPreviewPlayer()
    try:
        player.load(out)
        if sys.platform == "win32":
            assert player._loaded_path == str(out.resolve())
    finally:
        player.close()
