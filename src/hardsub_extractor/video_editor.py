"""Video Editor data models, FFmpeg proxy/export filtergraph builder, and preview helpers."""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .effect_plugins import get_effect_plugin
from .models import ReviewStatus, SubtitleSegment
from .native_bridge import native_composite_masks_bgr
from .pipeline import find_ffmpeg

_CACHE_ROOT = Path(__file__).resolve().parents[2] / ".hardsub_cache"
_ENCODER_PROBE_CACHE: dict[str, list[str]] = {}

VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".m4v", ".ts", ".wmv"})
AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".aac", ".m4a", ".ogg", ".flac", ".wma", ".opus"})
SUBTITLE_EXTENSIONS = frozenset({".srt"})

_FFMPEG_DUR_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_FFMPEG_AUD_RE = re.compile(r"Stream\s+#[^\n]*Audio:")
_SRT_TS_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})"
)


def classify_media_file(path: str | Path) -> str | None:
    """Return 'video', 'audio', 'subtitles', or None for unsupported files."""
    ext = Path(path).suffix.lower()
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in SUBTITLE_EXTENSIONS:
        return "subtitles"
    return None


def probe_media_info(path: str | Path) -> tuple[int, bool]:
    """Return `(duration_ms, has_audio)` using FFmpeg, falling back to `(0, False)`."""
    exe = find_ffmpeg()
    if not exe:
        return 0, False
    try:
        proc = subprocess.run(
            [exe, "-hide_banner", "-i", str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        info = proc.stderr or proc.stdout or ""
    except Exception:
        return 0, False
    dur_ms = 0
    m_dur = _FFMPEG_DUR_RE.search(info)
    if m_dur:
        hh, mm, ss = int(m_dur.group(1)), int(m_dur.group(2)), float(m_dur.group(3))
        dur_ms = max(0, int(round(((hh * 3600) + (mm * 60) + ss) * 1000.0)))
    has_audio = bool(_FFMPEG_AUD_RE.search(info))
    return dur_ms, has_audio


def parse_srt_segments(path: str | Path) -> list[SubtitleSegment]:
    """Parse an external `.srt` file into Approved SubtitleSegments for standalone editing."""
    raw = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\s*\r?\n", raw.strip())
    segments: list[SubtitleSegment] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        ts_idx = next((i for i, ln in enumerate(lines) if _SRT_TS_RE.search(ln)), -1)
        if ts_idx < 0:
            continue
        m = _SRT_TS_RE.search(lines[ts_idx])
        assert m is not None
        h1, m1, s1, ms1, h2, m2, s2, ms2 = (int(m.group(i)) for i in range(1, 9))
        start_ms = ((h1 * 3600 + m1 * 60 + s1) * 1000) + ms1
        end_ms = ((h2 * 3600 + m2 * 60 + s2) * 1000) + ms2
        text = "\n".join(lines[ts_idx + 1 :]).strip()
        if not text or end_ms <= start_ms:
            continue
        segments.append(
            SubtitleSegment(
                index=len(segments) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                text=text,
                confidence=1.0,
                status=ReviewStatus.APPROVED,
                translated_text=text,
            )
        )
    return segments


@dataclass(slots=True)
class BlurMask:
    """Normalized (0..1) rectangular blur region on the video frame."""

    mask_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    name: str = "Mask 1"
    x: float = 0.14
    y: float = 0.78
    w: float = 0.72
    h: float = 0.16
    has_blur: bool = False
    effect_id: str = "gaussian_blur"
    blur_sigma: float = 12.0
    feather: int = 4
    opacity: float = 0.95
    start_ms: int | None = None
    end_ms: int | None = None
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    def clamped(self) -> BlurMask:
        x = max(0.0, min(0.95, float(self.x)))
        y = max(0.0, min(0.95, float(self.y)))
        w = max(0.03, min(1.0 - x, float(self.w)))
        h = max(0.03, min(1.0 - y, float(self.h)))
        return BlurMask(
            mask_id=self.mask_id,
            name=self.name,
            x=x,
            y=y,
            w=w,
            h=h,
            has_blur=bool(self.has_blur),
            effect_id=str(self.effect_id or "gaussian_blur"),
            blur_sigma=max(0.0, min(60.0, float(self.blur_sigma))),
            feather=max(0, min(40, int(self.feather))),
            opacity=max(0.05, min(1.0, float(self.opacity))),
            start_ms=self.start_ms,
            end_ms=self.end_ms,
            enabled=bool(self.enabled),
            params=dict(self.params),
        )

    def is_active_at(self, time_ms: int) -> bool:
        if not self.enabled or not self.has_blur:
            return False
        if self.start_ms is not None and time_ms < self.start_ms:
            return False
        if self.end_ms is not None and time_ms > self.end_ms:
            return False
        return True

    def to_dict(self) -> dict[str, object]:
        return {
            "mask_id": self.mask_id,
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "has_blur": self.has_blur,
            "effect_id": self.effect_id,
            "blur_sigma": self.blur_sigma,
            "feather": self.feather,
            "opacity": self.opacity,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "enabled": self.enabled,
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> BlurMask:
        return cls(
            mask_id=str(data.get("mask_id") or uuid.uuid4().hex[:8]),
            name=str(data.get("name", "Mask")),
            x=float(data.get("x", 0.14)),  # type: ignore[arg-type]
            y=float(data.get("y", 0.78)),  # type: ignore[arg-type]
            w=float(data.get("w", 0.72)),  # type: ignore[arg-type]
            h=float(data.get("h", 0.16)),  # type: ignore[arg-type]
            has_blur=bool(data.get("has_blur", False)),
            effect_id=str(data.get("effect_id") or "gaussian_blur"),
            blur_sigma=float(data.get("blur_sigma", 12.0)),  # type: ignore[arg-type]
            feather=int(data.get("feather", 4)),  # type: ignore[arg-type]
            opacity=float(data.get("opacity", 0.95)),  # type: ignore[arg-type]
            start_ms=int(data["start_ms"]) if data.get("start_ms") is not None else None,  # type: ignore[arg-type]
            end_ms=int(data["end_ms"]) if data.get("end_ms") is not None else None,  # type: ignore[arg-type]
            enabled=bool(data.get("enabled", True)),
            params=dict(data["params"]) if isinstance(data.get("params"), dict) else {},
        ).clamped()


@dataclass(slots=True)
class SubtitleStyle:
    """Global styling for the translated subtitle layer on T1."""

    font_family: str = "Arial"
    font_size: int = 48
    pos_x: float = 0.50
    pos_y: float = 0.86
    fill_color: str = "#ffffff"
    outline_color: str = "#000000"
    outline_width: float = 2.5

    def to_dict(self) -> dict[str, object]:
        return {
            "font_family": self.font_family,
            "font_size": self.font_size,
            "pos_x": self.pos_x,
            "pos_y": self.pos_y,
            "fill_color": self.fill_color,
            "outline_color": self.outline_color,
            "outline_width": self.outline_width,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> SubtitleStyle:
        return cls(
            font_family=str(data.get("font_family", "Arial")),
            font_size=int(data.get("font_size", 48)),  # type: ignore[arg-type]
            pos_x=float(data.get("pos_x", 0.50)),  # type: ignore[arg-type]
            pos_y=float(data.get("pos_y", 0.86)),  # type: ignore[arg-type]
            fill_color=str(data.get("fill_color", "#ffffff")),
            outline_color=str(data.get("outline_color", "#000000")),
            outline_width=float(data.get("outline_width", 2.5)),  # type: ignore[arg-type]
        )


@dataclass(slots=True)
class TimelineClip:
    """Clip placed on V1 (video), T1 (subtitles), A1 (original audio), or A2 (imported audio)."""

    clip_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    track: str = "V1"
    label: str = ""
    source_path: str = ""
    start_ms: int = 0
    source_in_ms: int = 0
    duration_ms: int = 0
    source_duration_ms: int = 0
    volume_db: float = 0.0
    muted: bool = False
    solo: bool = False
    fade_in_ms: int = 0
    fade_out_ms: int = 0
    speed: float = 1.0
    pan: float = 0.0  # -1.0 (Left) .. +1.0 (Right)
    normalize: bool = False
    duck_under_a1: bool = False
    duck_db: float = -10.0

    @property
    def end_ms(self) -> int:
        return self.start_ms + max(0, self.duration_ms)

    def to_dict(self) -> dict[str, object]:
        return {
            "clip_id": self.clip_id,
            "track": self.track,
            "label": self.label,
            "source_path": self.source_path,
            "start_ms": self.start_ms,
            "source_in_ms": self.source_in_ms,
            "duration_ms": self.duration_ms,
            "source_duration_ms": self.source_duration_ms,
            "volume_db": self.volume_db,
            "muted": self.muted,
            "solo": self.solo,
            "fade_in_ms": self.fade_in_ms,
            "fade_out_ms": self.fade_out_ms,
            "speed": self.speed,
            "pan": self.pan,
            "normalize": self.normalize,
            "duck_under_a1": self.duck_under_a1,
            "duck_db": self.duck_db,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> TimelineClip:
        return cls(
            clip_id=str(data.get("clip_id") or uuid.uuid4().hex[:8]),
            track=str(data.get("track", "V1")),
            label=str(data.get("label", "")),
            source_path=str(data.get("source_path", "")),
            start_ms=int(data.get("start_ms", 0)),  # type: ignore[arg-type]
            source_in_ms=int(data.get("source_in_ms", 0)),  # type: ignore[arg-type]
            duration_ms=int(data.get("duration_ms", 0)),  # type: ignore[arg-type]
            source_duration_ms=int(data.get("source_duration_ms", 0)),  # type: ignore[arg-type]
            volume_db=float(data.get("volume_db", 0.0)),  # type: ignore[arg-type]
            muted=bool(data.get("muted", False)),
            solo=bool(data.get("solo", False)),
            fade_in_ms=max(0, int(data.get("fade_in_ms", 0))),  # type: ignore[arg-type]
            fade_out_ms=max(0, int(data.get("fade_out_ms", 0))),  # type: ignore[arg-type]
            speed=max(0.5, min(2.0, float(data.get("speed", 1.0)))),  # type: ignore[arg-type]
            pan=max(-1.0, min(1.0, float(data.get("pan", 0.0)))),  # type: ignore[arg-type]
            normalize=bool(data.get("normalize", False)),
            duck_under_a1=bool(data.get("duck_under_a1", False)),
            duck_db=max(-24.0, min(-1.0, float(data.get("duck_db", -10.0)))),  # type: ignore[arg-type]
        )


@dataclass(slots=True)
class ExportSettings:
    """Full MP4 render configuration."""

    output_path: str = ""
    encoder: str = "auto"  # auto | h264_nvenc | h264_amf | h264_qsv | libx264
    rate_mode: str = "crf"  # crf | bitrate
    crf: int = 20
    bitrate_kbps: int = 4500
    preset: str = "medium"
    fps: float = 0.0  # 0.0 = keep source fps
    resolution: str = "original"  # original | 1080p | 720p


@dataclass(slots=True)
class ExportProgress:
    """Live FFmpeg render progress update."""

    percent: float = 0.0
    frame: int = 0
    total_frames: int = 0
    speed: str = ""
    bitrate: str = ""
    total_size_bytes: int = 0
    out_time_ms: int = 0
    total_ms: int = 0
    eta_sec: float = 0.0
    encoder: str = ""
    status: str = "running"


@dataclass(slots=True)
class ExportResult:
    """Final stats returned after a successful MP4 export."""

    output_path: str
    encoder: str
    elapsed_sec: float
    file_size_bytes: int
    frames_encoded: int
    duration_ms: int
    resolution: str
    avg_speed: str = ""


@dataclass(slots=True)
class VideoEditorProject:
    """In-memory state for the 4 Edit & Export workspace."""

    video_path: str = ""
    video_width: int = 1920
    video_height: int = 1080
    video_fps: float = 30.0
    video_duration_ms: int = 0
    proxy_path: str = ""
    use_proxy: bool = True
    video_assets: list[str] = field(default_factory=list)
    audio_assets: list[str] = field(default_factory=list)
    clips: list[TimelineClip] = field(default_factory=list)
    masks: list[BlurMask] = field(default_factory=list)
    subtitle_style: SubtitleStyle = field(default_factory=SubtitleStyle)
    subtitles: list[SubtitleSegment] = field(default_factory=list)
    track_muted: dict[str, bool] = field(
        default_factory=lambda: {"V1": False, "T1": False, "A1": False, "A2": False}
    )
    track_volume_db: dict[str, float] = field(
        default_factory=lambda: {"A1": 0.0, "A2": 0.0}
    )

    def total_duration_ms(self) -> int:
        max_end = self.video_duration_ms
        for c in self.clips:
            max_end = max(max_end, c.end_ms)
        return max(1000, max_end)

    def active_video_clip(self) -> TimelineClip | None:
        for c in self.clips:
            if c.track == "V1" and not c.muted:
                return c
        return None

    def active_subtitle_clip(self) -> TimelineClip | None:
        for c in self.clips:
            if c.track == "T1" and not c.muted:
                return c
        return None

    def export_state_dict(self) -> dict[str, object]:
        return {
            "use_proxy": self.use_proxy,
            "video_assets": list(self.video_assets),
            "audio_assets": list(self.audio_assets),
            "clips": [c.to_dict() for c in self.clips],
            "masks": [m.to_dict() for m in self.masks],
            "subtitle_style": self.subtitle_style.to_dict(),
            "track_muted": dict(self.track_muted),
            "track_volume_db": dict(self.track_volume_db),
        }

    def apply_state_dict(self, data: dict[str, object]) -> None:
        if not isinstance(data, dict) or not data:
            return
        self.use_proxy = bool(data.get("use_proxy", self.use_proxy))
        raw_video = data.get("video_assets")
        if isinstance(raw_video, list):
            self.video_assets = [str(p) for p in raw_video if isinstance(p, str)]
        raw_audio = data.get("audio_assets")
        if isinstance(raw_audio, list):
            self.audio_assets = [str(p) for p in raw_audio if isinstance(p, str)]
        raw_clips = data.get("clips")
        if isinstance(raw_clips, list):
            self.clips = [TimelineClip.from_dict(c) for c in raw_clips if isinstance(c, dict)]
        raw_masks = data.get("masks")
        if isinstance(raw_masks, list):
            self.masks = [BlurMask.from_dict(m) for m in raw_masks if isinstance(m, dict)]
        raw_style = data.get("subtitle_style")
        if isinstance(raw_style, dict):
            self.subtitle_style = SubtitleStyle.from_dict(raw_style)
        raw_muted = data.get("track_muted")
        if isinstance(raw_muted, dict):
            for k, v in raw_muted.items():
                self.track_muted[str(k)] = bool(v)
        raw_vol = data.get("track_volume_db")
        if isinstance(raw_vol, dict):
            for k, v in raw_vol.items():
                self.track_volume_db[str(k)] = float(v)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- ASS Subtitle helpers


def hex_to_ass_color(hex_rgb: str, alpha_0_255: int = 0) -> str:
    """Convert `#RRGGBB` into ASS `&HAABBGGRR` format (AA=00 is opaque)."""
    cleaned = hex_rgb.strip().lstrip("#")
    if len(cleaned) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", cleaned):
        cleaned = "ffffff"
    rr = cleaned[0:2].upper()
    gg = cleaned[2:4].upper()
    bb = cleaned[4:6].upper()
    aa = f"{max(0, min(255, int(alpha_0_255))):02X}"
    return f"&H{aa}{bb}{gg}{rr}"


def ms_to_ass_time(ms: int) -> str:
    """Format milliseconds as ASS timestamp `H:MM:SS.cc`."""
    total_cs = max(0, int(round(ms / 10.0)))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\r\n", "\\N").replace("\n", "\\N")


def generate_ass_subtitles(
    segments: list[SubtitleSegment],
    style: SubtitleStyle,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    *,
    timeline_offset_ms: int = 0,
    source_in_ms: int = 0,
    clip_duration_ms: int | None = None,
) -> str:
    """Build a UTF-8 ASS subtitle script honoring position, scale, and fill/outline colors."""
    primary = hex_to_ass_color(style.fill_color, 0)
    outline = hex_to_ass_color(style.outline_color, 0)
    px = int(round(max(0.05, min(0.95, style.pos_x)) * play_res_x))
    py = int(round(max(0.05, min(0.95, style.pos_y)) * play_res_y))
    font_name = style.font_family.strip() or "Arial"
    font_size = max(12, min(140, int(style.font_size)))
    outline_w = max(0.0, min(10.0, float(style.outline_width)))

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {play_res_x}",
        f"PlayResY: {play_res_y}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font_name},{font_size},{primary},{primary},{outline},"
        f"&H80000000,-1,0,0,0,100,100,0,0,1,{outline_w:.1f},1.0,5,40,40,20,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    clip_end_ms = (
        timeline_offset_ms + clip_duration_ms if clip_duration_ms is not None else None
    )
    for seg in segments:
        txt = (seg.translated_text or "").strip()
        if not txt:
            continue
        adj_start = seg.start_ms - source_in_ms + timeline_offset_ms
        adj_end = seg.end_ms - source_in_ms + timeline_offset_ms
        if adj_end <= 0 or adj_end <= adj_start:
            continue
        adj_start = max(0, adj_start)
        if clip_end_ms is not None:
            if adj_start >= clip_end_ms:
                continue
            adj_end = min(adj_end, clip_end_ms)
            if adj_end <= adj_start:
                continue
        ev_txt = f"{{\\an5\\pos({px},{py})}}{_escape_ass_text(txt)}"
        lines.append(
            f"Dialogue: 0,{ms_to_ass_time(adj_start)},{ms_to_ass_time(adj_end)},"
            f"Default,,0,0,0,,{ev_txt}"
        )

    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- Encoder & FFmpeg helpers


def detect_available_h264_encoders(ffmpeg_bin: str | None = None) -> list[str]:
    """Return usable H.264 encoders ordered by hardware preference, ending with libx264 (cached)."""
    exe = ffmpeg_bin or find_ffmpeg()
    if not exe:
        return ["libx264"]
    cached = _ENCODER_PROBE_CACHE.get(exe)
    if cached is not None:
        return list(cached)
    try:
        proc = subprocess.run(
            [exe, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        listed = proc.stdout or ""
    except Exception:
        return ["libx264"]

    candidates = [enc for enc in ("h264_nvenc", "h264_amf", "h264_qsv") if enc in listed]
    usable: list[str] = []
    for enc in candidates:
        try:
            probe = subprocess.run(
                [
                    exe,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=256x144:d=0.05",
                    "-c:v",
                    enc,
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                timeout=6,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if probe.returncode == 0:
                usable.append(enc)
        except Exception:
            continue
    if "libx264" in listed or not usable:
        usable.append("libx264")
    _ENCODER_PROBE_CACHE[exe] = list(usable)
    return usable


def resolve_export_encoder(requested: str, ffmpeg_bin: str | None = None) -> str:
    """Resolve `auto` to the best available GPU encoder or `libx264`."""
    if requested and requested != "auto":
        return requested
    avail = detect_available_h264_encoders(ffmpeg_bin)
    return avail[0] if avail else "libx264"


def _escape_ffmpeg_filter_path(path: str | Path) -> str:
    s = str(path).replace("\\", "/")
    s = s.replace(":", "\\:")
    s = s.replace("'", "\\'")
    return s


def _target_dimensions(src_w: int, src_h: int, resolution: str) -> tuple[int, int]:
    if resolution == "1080p" and src_h > 0:
        h = 1080
        w = max(2, int(round(src_w * (h / src_h) / 2.0)) * 2)
        return w, h
    if resolution == "720p" and src_h > 0:
        h = 720
        w = max(2, int(round(src_w * (h / src_h) / 2.0)) * 2)
        return w, h
    return max(2, src_w - (src_w % 2)), max(2, src_h - (src_h % 2))


def build_ffmpeg_export_command(
    project: VideoEditorProject,
    settings: ExportSettings,
    *,
    ass_path: Path | None = None,
    ffmpeg_bin: str | None = None,
    resolved_encoder: str | None = None,
) -> list[str]:
    """Build the full FFmpeg command for V1 + BlurMasks + ASS Subtitles + A1/A2 Audio."""
    exe = ffmpeg_bin or find_ffmpeg() or "ffmpeg"
    v_clip = project.active_video_clip()
    video_src = (v_clip.source_path if v_clip else project.video_path) or project.video_path
    out_w, out_h = _target_dimensions(
        project.video_width or 1920, project.video_height or 1080, settings.resolution
    )

    inputs: list[str] = ["-i", video_src]
    audio_clips: list[tuple[int, TimelineClip]] = []
    seen_sources: dict[str, int] = {os.path.abspath(video_src): 0}

    for c in project.clips:
        if c.track in ("A1", "A2") and not c.muted and not project.track_muted.get(c.track, False):
            src = c.source_path or video_src
            abs_src = os.path.abspath(src)
            if abs_src not in seen_sources:
                idx = len(inputs) // 2
                seen_sources[abs_src] = idx
                inputs.extend(["-i", src])
            audio_clips.append((seen_sources[abs_src], c))

    fc_parts: list[str] = []
    v_in = "[0:v]"
    v_ops: list[str] = []
    if v_clip and (v_clip.source_in_ms > 0 or v_clip.duration_ms > 0):
        start_s = max(0.0, v_clip.source_in_ms / 1000.0)
        end_s = (v_clip.source_in_ms + v_clip.duration_ms) / 1000.0
        v_ops.append(f"trim=start={start_s:.3f}:end={end_s:.3f},setpts=PTS-STARTPTS")
    else:
        v_ops.append("setpts=PTS-STARTPTS")

    if settings.fps and settings.fps > 0:
        v_ops.append(f"fps={settings.fps:.3f}")
    if settings.resolution in ("1080p", "720p"):
        v_ops.append(f"scale={out_w}:{out_h}")
    v_ops.append("format=yuv420p")

    fc_parts.append(f"{v_in}{','.join(v_ops)}[vbase]")
    cur_v = "[vbase]"

    # Chain active effect plugin masks from Plugs-In/
    active_masks = [m.clamped() for m in project.masks if m.has_blur and m.enabled]
    for i, m in enumerate(active_masks):
        plugin = get_effect_plugin(m.effect_id or "gaussian_blur")
        if plugin is None:
            continue
        mx = max(0, min(out_w - 4, int(round(m.x * out_w))))
        my = max(0, min(out_h - 4, int(round(m.y * out_h))))
        mw = max(4, min(out_w - mx, int(round(m.w * out_w))))
        mh = max(4, min(out_h - my, int(round(m.h * out_h))))
        mw -= mw % 2
        mh -= mh % 2
        main_lbl = f"[vm{i}]"
        blur_lbl = f"[vb{i}]"
        out_lbl = f"[vo{i}]"
        fc_parts.append(f"{cur_v}split=2{main_lbl}{blur_lbl}")
        filter_expr = plugin.build_ffmpeg_filter(m)
        blur_chain = f"{blur_lbl}crop={mw}:{mh}:{mx}:{my},{filter_expr}"
        if m.opacity < 0.999:
            blur_chain += f",format=yuva420p,colorchannelmixer=aa={m.opacity:.2f}"
        blur_chain += f"[bpatch{i}]"
        fc_parts.append(blur_chain)

        ov_opts = f"x={mx}:y={my}"
        if m.start_ms is not None or m.end_ms is not None:
            s_t = (m.start_ms or 0) / 1000.0
            e_t = (m.end_ms if m.end_ms is not None else project.total_duration_ms()) / 1000.0
            ov_opts += f":enable='between(t,{s_t:.3f},{e_t:.3f})'"
        fc_parts.append(f"{main_lbl}[bpatch{i}]overlay={ov_opts}{out_lbl}")
        cur_v = out_lbl

    # Burn in translated ASS subtitles after masks
    if ass_path is not None and not project.track_muted.get("T1", False):
        escaped = _escape_ffmpeg_filter_path(ass_path)
        fc_parts.append(f"{cur_v}ass='{escaped}'[vout]")
        cur_v = "[vout]"

    # Audio graph (respecting Solo, Speed, Fade, Volume, Pan, Normalize, and A1/A2 Ducking)
    map_audio: list[str] = []
    out_audio_lbl = _append_audio_filtergraph(project, audio_clips, fc_parts, prefix="a")
    if out_audio_lbl is not None:
        map_audio = ["-map", out_audio_lbl, "-c:a", "aac", "-b:a", "192k"]
    else:
        map_audio = ["-an"]

    enc = resolved_encoder or resolve_export_encoder(settings.encoder, exe)
    v_enc_args: list[str] = ["-c:v", enc]
    if enc == "libx264":
        v_enc_args.extend(["-preset", settings.preset])
        if settings.rate_mode == "bitrate":
            v_enc_args.extend(["-b:v", f"{int(settings.bitrate_kbps)}k"])
        else:
            v_enc_args.extend(["-crf", str(int(settings.crf))])
    elif enc == "h264_nvenc":
        v_enc_args.extend(["-preset", "p4"])
        if settings.rate_mode == "bitrate":
            v_enc_args.extend(["-b:v", f"{int(settings.bitrate_kbps)}k"])
        else:
            v_enc_args.extend(["-rc", "vbr", "-cq", str(int(settings.crf))])
    elif enc in ("h264_amf", "h264_qsv"):
        if settings.rate_mode == "bitrate":
            v_enc_args.extend(["-b:v", f"{int(settings.bitrate_kbps)}k"])
        else:
            v_enc_args.extend(["-global_quality", str(int(settings.crf))])

    cmd = [
        exe,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-progress",
        "pipe:1",
        *inputs,
        "-filter_complex",
        ";".join(fc_parts),
        "-map",
        cur_v,
        *map_audio,
        *v_enc_args,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        settings.output_path,
    ]
    return cmd


# --------------------------------------------------------------------------- Proxy & Preview


def generate_proxy_video(
    source_path: str | Path,
    cache_dir: Path | None = None,
    *,
    height: int = 540,
    stop_event: threading.Event | None = None,
) -> Path:
    """Create (or reuse) a fast-seek local proxy MP4 inside E:\\...\\.hardsub_cache\\proxies."""
    src = Path(source_path)
    out_dir = (cache_dir or _CACHE_ROOT) / "proxies"
    out_dir.mkdir(parents=True, exist_ok=True)
    sig = hashlib.sha256(
        f"{src.resolve()}|{src.stat().st_size}|{src.stat().st_mtime_ns}|{height}|v2".encode()
    ).hexdigest()[:12]
    proxy_path = out_dir / f"{src.stem}_{height}p_{sig}.mp4"
    if proxy_path.exists() and proxy_path.stat().st_size > 0:
        return proxy_path

    exe = find_ffmpeg()
    if not exe:
        return src

    # Prune oldest proxies when cache exceeds 2 GB (protects long 7-10h video workflows).
    try:
        cached = [p for p in out_dir.glob("*.mp4") if p.is_file() and not p.name.endswith(".tmp.mp4")]
        total_sz = sum(p.stat().st_size for p in cached)
        if total_sz > 2 * 1024 * 1024 * 1024:
            cached.sort(key=lambda p: p.stat().st_mtime)
            for old_p in cached:
                if total_sz <= 1500 * 1024 * 1024:
                    break
                sz = old_p.stat().st_size
                old_p.unlink(missing_ok=True)
                total_sz -= sz
    except Exception:
        pass

    tmp_path = out_dir / f"{proxy_path.stem}.tmp.mp4"
    # Keyframe every 15 frames (-g 15) + no B-frames (-bf 0) makes scrubbing 10-20x faster.
    crf = "28" if src.stat().st_size > 1500 * 1024 * 1024 else "26"
    cmd = [
        exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vf",
        f"scale=-2:min({height}\\,ih)",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "fastdecode",
        "-g",
        "15",
        "-bf",
        "0",
        "-crf",
        crf,
        "-an",
        str(tmp_path),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    while proc.poll() is None:
        if stop_event is not None and stop_event.is_set():
            proc.terminate()
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError("Proxy generation cancelled")
        threading.Event().wait(0.05)

    if proc.returncode != 0 or not tmp_path.exists():
        tmp_path.unlink(missing_ok=True)
        return src
    tmp_path.replace(proxy_path)
    return proxy_path


def render_masks_on_frame(
    frame_bgr: np.ndarray,
    masks: list[BlurMask],
    time_ms: int,
) -> np.ndarray:
    """Apply active mask effect plugins (with feather & opacity) to an OpenCV BGR frame."""
    active = [m.clamped() for m in masks if m.is_active_at(time_ms)]
    if not active or frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    if all((m.effect_id or "gaussian_blur") == "gaussian_blur" for m in active):
        native_out = native_composite_masks_bgr(frame_bgr, active, time_ms)
        if native_out is not None:
            return native_out

    out = frame_bgr.copy()
    fh, fw = out.shape[:2]
    for m in active:
        plugin = get_effect_plugin(m.effect_id or "gaussian_blur")
        if plugin is None:
            continue
        x1 = max(0, min(fw - 1, int(round(m.x * fw))))
        y1 = max(0, min(fh - 1, int(round(m.y * fh))))
        x2 = max(x1 + 1, min(fw, int(round((m.x + m.w) * fw))))
        y2 = max(y1 + 1, min(fh, int(round((m.y + m.h) * fh))))
        roi = out[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        blurred = plugin.apply_preview_roi(roi, m)

        if m.feather <= 0 and m.opacity >= 0.99:
            out[y1:y2, x1:x2] = blurred
            continue
        if m.feather <= 0:
            cv2.addWeighted(blurred, float(m.opacity), roi, 1.0 - float(m.opacity), 0.0, dst=out[y1:y2, x1:x2])
            continue

        f = min(int(m.feather), roi.shape[0] // 2, roi.shape[1] // 2)
        if f <= 0:
            cv2.addWeighted(blurred, float(m.opacity), roi, 1.0 - float(m.opacity), 0.0, dst=out[y1:y2, x1:x2])
            continue

        wy = np.ones(roi.shape[0], dtype=np.float32)
        wx = np.ones(roi.shape[1], dtype=np.float32)
        ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
        wy[:f] = ramp
        wy[-f:] = ramp[::-1]
        wx[:f] = ramp
        wx[-f:] = ramp[::-1]
        alpha = (float(m.opacity) * np.outer(wy, wx))[:, :, None]
        blended = (
            blurred.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
        ).astype(np.uint8)
        out[y1:y2, x1:x2] = blended
    return out


def _append_audio_filtergraph(
    project: VideoEditorProject,
    audio_clips: list[tuple[int, TimelineClip]],
    fc_parts: list[str],
    *,
    prefix: str = "a",
) -> str | None:
    """Build shared FFmpeg audio filtergraph (Solo, Speed, Fade, Volume, Pan, Normalize, Ducking)."""
    if not audio_clips:
        return None
    any_solo = any(c.solo for _in_idx, c in audio_clips)
    active = [(in_idx, c) for in_idx, c in audio_clips if not any_solo or c.solo]
    if not active:
        return None

    labels: list[tuple[TimelineClip, str]] = []
    for idx, (in_idx, c) in enumerate(active):
        lbl = f"[{prefix}{idx}]"
        ops: list[str] = []
        if c.source_in_ms > 0 or c.duration_ms > 0:
            s_s = max(0.0, c.source_in_ms / 1000.0)
            e_s = (c.source_in_ms + c.duration_ms) / 1000.0
            ops.append(f"atrim=start={s_s:.3f}:end={e_s:.3f},asetpts=PTS-STARTPTS")
        else:
            ops.append("asetpts=PTS-STARTPTS")

        spd = max(0.5, min(2.0, float(c.speed)))
        if abs(spd - 1.0) > 0.01:
            ops.append(f"atempo={spd:.2f}")

        eff_dur_s = max(0.1, (c.duration_ms / 1000.0) / spd) if c.duration_ms > 0 else 0.0
        if c.fade_in_ms > 0:
            fi_s = c.fade_in_ms / 1000.0
            ops.append(f"afade=t=in:st=0:d={fi_s:.3f}")
        if c.fade_out_ms > 0 and eff_dur_s > 0.05:
            fo_s = min(eff_dur_s * 0.9, c.fade_out_ms / 1000.0)
            fo_st = max(0.0, eff_dur_s - fo_s)
            ops.append(f"afade=t=out:st={fo_st:.3f}:d={fo_s:.3f}")

        vol_db = c.volume_db + project.track_volume_db.get(c.track, 0.0)
        if abs(vol_db) > 0.05:
            ops.append(f"volume={vol_db:.1f}dB")

        if abs(c.pan) > 0.02:
            left_g = max(0.0, min(1.0, 1.0 - c.pan))
            right_g = max(0.0, min(1.0, 1.0 + c.pan))
            ops.append(f"pan=stereo|c0={left_g:.2f}*c0|c1={right_g:.2f}*c1")

        if c.normalize:
            ops.append("dynaudnorm=f=150:g=15")

        if c.start_ms > 0:
            ops.append(f"adelay={int(c.start_ms)}|{int(c.start_ms)}")

        fc_parts.append(f"[{in_idx}:a]{','.join(ops)}{lbl}")
        labels.append((c, lbl))

    a1_idx = next((i for i, (c, _l) in enumerate(labels) if c.track == "A1"), None)
    duck_targets = [i for i, (c, _l) in enumerate(labels) if c.track == "A2" and c.duck_under_a1]
    if a1_idx is not None and duck_targets:
        _a1_clip, a1_lbl = labels[a1_idx]
        split_lbls = [f"[{prefix}sc{k}]" for k in range(len(duck_targets) + 1)]
        fc_parts.append(f"{a1_lbl}asplit={len(split_lbls)}{''.join(split_lbls)}")
        labels[a1_idx] = (_a1_clip, split_lbls[0])
        for k, ti in enumerate(duck_targets):
            tc, t_lbl = labels[ti]
            out_duck = f"[{prefix}dk{k}]"
            ratio = max(2.0, min(12.0, abs(tc.duck_db) / 2.0))
            fc_parts.append(
                f"{t_lbl}{split_lbls[k + 1]}sidechaincompress=threshold=0.03:ratio={ratio:.1f}:attack=80:release=450{out_duck}"
            )
            labels[ti] = (tc, out_duck)

    final_lbls = [lbl for _c, lbl in labels]
    if len(final_lbls) == 1:
        return final_lbls[0]
    out_lbl = f"[{prefix}out]"
    fc_parts.append(
        f"{''.join(final_lbls)}amix=inputs={len(final_lbls)}:duration=first:normalize=0{out_lbl}"
    )
    return out_lbl


def build_audio_preview_wav(
    project: VideoEditorProject,
    cache_dir: Path | None = None,
) -> Path | None:
    """Mix active A1/A2 timeline clips into a cached WAV for synced preview playback."""
    exe = find_ffmpeg()
    if not exe:
        return None
    v_clip = project.active_video_clip()
    video_src = (v_clip.source_path if v_clip else project.video_path) or project.video_path
    audio_clips: list[tuple[int, TimelineClip]] = []
    inputs: list[str] = []
    seen: dict[str, int] = {}

    for c in project.clips:
        if c.track in ("A1", "A2") and not c.muted and not project.track_muted.get(c.track, False):
            src = c.source_path or video_src
            if not src or not Path(src).exists():
                continue
            ab = os.path.abspath(src)
            if ab not in seen:
                seen[ab] = len(inputs) // 2
                inputs.extend(["-i", src])
            audio_clips.append((seen[ab], c))

    if not audio_clips:
        return None

    out_dir = (cache_dir or _CACHE_ROOT) / "proxies"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "editor_audio_preview.m4a").unlink(missing_ok=True)

    fc: list[str] = []
    map_lbl = _append_audio_filtergraph(project, audio_clips, fc, prefix="ap")
    if map_lbl is None:
        return None

    est_dur_ms = max((c.start_ms + c.duration_ms for _i, c in audio_clips), default=60_000)
    mix_timeout = max(60, min(600, int(est_dur_ms // 5000)))
    # Use fast WAV for <= 30 min timelines (exact waveaudio MCI seek), and compact CBR MP3
    # (mpegvideo MCI) for long 30m-10h timelines so disk usage stays ~420 MB instead of 6.35 GB.
    use_mp3 = est_dur_ms > 30 * 60 * 1000
    out_audio = out_dir / ("editor_audio_preview.mp3" if use_mp3 else "editor_audio_preview.wav")
    codec_args = ["-c:a", "libmp3lame", "-b:a", "96k"] if use_mp3 else []
    cmd = [
        exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        *inputs,
        "-filter_complex",
        ";".join(fc),
        "-map",
        map_lbl,
        *codec_args,
        "-ar",
        "22050",
        "-ac",
        "2",
        str(out_audio),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        timeout=mix_timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode == 0 and out_audio.exists() and out_audio.stat().st_size > 0:
        return out_audio
    return None


class AudioPreviewPlayer:
    """Zero-dependency Windows MCI WAV player for timeline audio preview."""

    def __init__(self) -> None:
        self._alias = f"harsub_aud_{uuid.uuid4().hex[:6]}"
        self._loaded_path: str = ""
        self._winmm = getattr(ctypes, "windll", None)
        if self._winmm is not None:
            self._winmm = getattr(self._winmm, "winmm", None)

    def _mci(self, command: str) -> int:
        if self._winmm is None:
            return -1
        try:
            return int(self._winmm.mciSendStringW(command, None, 0, None))
        except Exception:
            return -1

    def load(self, wav_path: Path | None) -> None:
        self.close()
        if wav_path is None or not wav_path.exists():
            return
        resolved = str(wav_path.resolve())
        mci_type = "waveaudio" if wav_path.suffix.lower() == ".wav" else "mpegvideo"
        rc = self._mci(f'open "{resolved}" type {mci_type} alias {self._alias}')
        if rc != 0:
            self._loaded_path = ""
            return
        self._loaded_path = resolved
        self._mci(f"set {self._alias} time format milliseconds")

    def play_from(self, pos_ms: int) -> None:
        if not self._loaded_path:
            return
        self._mci(f"play {self._alias} from {max(0, int(pos_ms))}")

    def pause(self) -> None:
        if not self._loaded_path:
            return
        self._mci(f"pause {self._alias}")

    def stop(self) -> None:
        if not self._loaded_path:
            return
        self._mci(f"stop {self._alias}")

    def close(self) -> None:
        if self._loaded_path:
            self._mci(f"close {self._alias}")
            self._loaded_path = ""


def run_ffmpeg_export(
    project: VideoEditorProject,
    settings: ExportSettings,
    *,
    progress_cb: Callable[[ExportProgress], None] | None = None,
    stop_event: threading.Event | None = None,
) -> ExportResult:
    """Execute the FFmpeg render pipeline, streaming progress and cleaning partial files on cancel."""
    out_path = Path(settings.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    sub_clip = project.active_subtitle_clip()
    ass_path: Path | None = None
    if sub_clip is not None and project.subtitles and not project.track_muted.get("T1", False):
        ass_text = generate_ass_subtitles(
            project.subtitles,
            project.subtitle_style,
            play_res_x=project.video_width or 1920,
            play_res_y=project.video_height or 1080,
            timeline_offset_ms=sub_clip.start_ms,
            source_in_ms=sub_clip.source_in_ms,
            clip_duration_ms=sub_clip.duration_ms,
        )
        ass_path = _CACHE_ROOT / f"export_subs_{uuid.uuid4().hex[:6]}.ass"
        ass_path.write_text(ass_text, encoding="utf-8")

    exe = find_ffmpeg() or "ffmpeg"
    resolved_enc = resolve_export_encoder(settings.encoder, exe)
    cmd = build_ffmpeg_export_command(
        project,
        settings,
        ass_path=ass_path,
        ffmpeg_bin=exe,
        resolved_encoder=resolved_enc,
    )

    v_clip = project.active_video_clip()
    total_ms = max(
        1,
        v_clip.duration_ms if (v_clip and v_clip.duration_ms > 0) else project.total_duration_ms(),
    )
    fps_val = settings.fps if (settings.fps and settings.fps > 0) else (project.video_fps or 30.0)
    total_frames = max(1, int(round((total_ms / 1000.0) * fps_val)))
    out_w, out_h = _target_dimensions(
        project.video_width or 1920, project.video_height or 1080, settings.resolution
    )

    t0 = time.monotonic()
    stderr_tail: deque[str] = deque(maxlen=120)
    proc: subprocess.Popen[str] | None = None
    done_evt = threading.Event()

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        # Drain stderr continuously so FFmpeg never deadlocks on a full pipe buffer.
        def _drain_stderr() -> None:
            assert proc is not None and proc.stderr is not None
            try:
                for line in proc.stderr:
                    s = line.strip()
                    if s:
                        stderr_tail.append(s)
            except Exception:
                pass

        # Watch stop_event asynchronously so Cancel terminates FFmpeg immediately even if blocked.
        def _watch_cancel() -> None:
            assert proc is not None
            while not done_evt.is_set() and proc.poll() is None:
                if stop_event is not None and stop_event.is_set():
                    try:
                        proc.terminate()
                        proc.wait(timeout=0.8)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    return
                done_evt.wait(0.05)

        t_err = threading.Thread(target=_drain_stderr, daemon=True)
        t_cancel = threading.Thread(target=_watch_cancel, daemon=True)
        t_err.start()
        t_cancel.start()

        cur_frame = 0
        cur_speed = ""
        cur_bitrate = ""
        cur_size = 0
        cur_ms = 0

        assert proc.stdout is not None
        for raw_line in proc.stdout:
            if stop_event is not None and stop_event.is_set():
                break
            line = raw_line.strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k == "frame" and v.isdigit():
                cur_frame = int(v)
            elif k == "speed":
                cur_speed = v.strip()
            elif k == "bitrate":
                cur_bitrate = v.strip()
            elif k == "total_size" and v.isdigit():
                cur_size = int(v)
            elif k == "out_time_us" and v.isdigit():
                cur_ms = int(v) // 1000
            elif k == "progress":
                pct = min(99.5, (cur_ms / total_ms) * 100.0)
                if v == "end":
                    pct = 100.0
                elapsed = max(0.01, time.monotonic() - t0)
                eta_s = (
                    ((total_ms - cur_ms) / 1000.0) / max(0.05, cur_ms / 1000.0 / elapsed)
                    if cur_ms > 200 and v != "end"
                    else 0.0
                )
                if progress_cb is not None:
                    progress_cb(
                        ExportProgress(
                            percent=pct,
                            frame=cur_frame,
                            total_frames=total_frames,
                            speed=cur_speed,
                            bitrate=cur_bitrate,
                            total_size_bytes=cur_size,
                            out_time_ms=cur_ms,
                            total_ms=total_ms,
                            eta_sec=max(0.0, eta_s),
                            encoder=resolved_enc,
                            status=v,
                        )
                    )

        done_evt.set()
        rc = proc.wait()
        t_err.join(timeout=1.5)
        t_cancel.join(timeout=0.5)

        if stop_event is not None and stop_event.is_set():
            out_path.unlink(missing_ok=True)
            raise RuntimeError("Export cancelled by user.")

        if rc != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            err = "\n".join(list(stderr_tail)[-12:]).strip()
            out_path.unlink(missing_ok=True)
            raise RuntimeError(err[-800:] if err else f"FFmpeg exited with code {rc}")

        elapsed = time.monotonic() - t0
        return ExportResult(
            output_path=str(out_path),
            encoder=resolved_enc,
            elapsed_sec=elapsed,
            file_size_bytes=out_path.stat().st_size,
            frames_encoded=cur_frame or total_frames,
            duration_ms=total_ms,
            resolution=f"{out_w}x{out_h}",
            avg_speed=cur_speed or f"{(total_ms / 1000.0) / max(0.01, elapsed):.2f}x",
        )
    finally:
        done_evt.set()
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=1)
            except Exception:
                pass
        if ass_path is not None:
            ass_path.unlink(missing_ok=True)
