"""SRT, TXT, and JSON session exporters with atomic writes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Iterable

from .models import ExtractionConfig, ReviewStatus, SubtitleSegment


def _atomic_write_text(path: Path, content: str) -> None:
    """Write UTF-8 text atomically via a temp file in the destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        raise


def format_srt_timestamp(ms: int) -> str:
    """Format milliseconds as HH:MM:SS,mmm for SRT subtitles."""
    ms = max(0, int(ms))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def format_txt_timestamp(ms: int) -> str:
    """Format milliseconds as [HH:MM:SS] for timestamped TXT exports."""
    ms = max(0, int(ms))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds = rem // 1_000
    return f"[{hours:02d}:{minutes:02d}:{seconds:02d}]"


def _visible_segments(segments: Iterable[SubtitleSegment]) -> list[SubtitleSegment]:
    return [seg for seg in segments if seg.status != ReviewStatus.IGNORED and seg.text.strip()]


def export_srt(segments: Iterable[SubtitleSegment], output_path: str | Path) -> Path:
    """Export non-ignored segments to UTF-8 SRT file without mutating user-edited text."""
    path = Path(output_path)
    items = _visible_segments(segments)
    blocks: list[str] = []
    for idx, seg in enumerate(items, start=1):
        start_str = format_srt_timestamp(seg.start_ms)
        end_str = format_srt_timestamp(max(seg.start_ms + 50, seg.end_ms))
        blocks.append(f"{idx}\n{start_str} --> {end_str}\n{seg.text.strip()}\n")
    _atomic_write_text(path, "\n".join(blocks))
    return path


def export_txt(
    segments: Iterable[SubtitleSegment],
    output_path: str | Path,
    *,
    include_timestamps: bool = False,
) -> Path:
    """Export non-ignored segments to UTF-8 TXT file without mutating user-edited text."""
    path = Path(output_path)
    items = _visible_segments(segments)
    lines: list[str] = []
    for seg in items:
        clean = seg.text.strip()
        if include_timestamps:
            lines.append(f"{format_txt_timestamp(seg.start_ms)} {clean}")
        else:
            lines.append(clean)
    content = "\n".join(lines)
    if content:
        content += "\n"
    _atomic_write_text(path, content)
    return path


def save_session(
    output_path: str | Path,
    *,
    video_path: str,
    config: ExtractionConfig,
    segments: list[SubtitleSegment],
) -> Path:
    """Save extraction session JSON atomically so long runs can be reviewed later."""
    path = Path(output_path)
    payload = {
        "version": 1,
        "video_path": video_path,
        "config": config.to_dict(),
        "segments": [s.to_dict() for s in segments],
    }
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))
    return path


def load_session(session_path: str | Path) -> tuple[str, ExtractionConfig, list[SubtitleSegment]]:
    """Load and validate a previously saved extraction session JSON."""
    path = Path(session_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Invalid session file: expected a JSON object.")
    raw_cfg = payload.get("config", {})
    raw_segs = payload.get("segments", [])
    if not isinstance(raw_cfg, dict) or not isinstance(raw_segs, list):
        raise ValueError("Invalid session file: malformed 'config' or 'segments'.")
    video_path = str(payload.get("video_path", ""))
    config = ExtractionConfig.from_dict(raw_cfg)
    segments = [SubtitleSegment.from_dict(item) for item in raw_segs if isinstance(item, dict)]
    return video_path, config, segments
