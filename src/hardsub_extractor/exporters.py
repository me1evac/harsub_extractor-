"""SRT, TXT, and JSON session exporters with atomic writes."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

from .models import ExtractionConfig, ReviewStatus, SrtExportMode, SubtitleSegment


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


def _format_segment_text(
    seg: SubtitleSegment,
    mode: SrtExportMode,
    *,
    fallback_to_original: bool = True,
) -> str:
    zh = seg.text.strip()
    vi = seg.translated_text.strip()
    if mode == SrtExportMode.ORIGINAL:
        return zh
    if mode == SrtExportMode.TRANSLATED:
        return vi or (zh if fallback_to_original else "")
    # Bilingual: Chinese on top + translated line below
    if zh and vi:
        return f"{zh}\n{vi}"
    return zh or vi


def export_srt(
    segments: Iterable[SubtitleSegment],
    output_path: str | Path,
    *,
    mode: SrtExportMode | str = SrtExportMode.ORIGINAL,
    fallback_to_original: bool = True,
) -> Path:
    """Export non-ignored segments to UTF-8 SRT file without mutating user-edited text."""
    path = Path(output_path)
    export_mode = SrtExportMode(mode)
    items = _visible_segments(segments)
    blocks: list[str] = []
    out_idx = 1
    for seg in items:
        cue_text = _format_segment_text(
            seg, export_mode, fallback_to_original=fallback_to_original
        )
        if not cue_text:
            continue
        start_str = format_srt_timestamp(seg.start_ms)
        end_str = format_srt_timestamp(max(seg.start_ms + 50, seg.end_ms))
        blocks.append(f"{out_idx}\n{start_str} --> {end_str}\n{cue_text}\n")
        out_idx += 1
    _atomic_write_text(path, "\n".join(blocks))
    return path


def export_txt(
    segments: Iterable[SubtitleSegment],
    output_path: str | Path,
    *,
    include_timestamps: bool = False,
    mode: SrtExportMode | str = SrtExportMode.ORIGINAL,
) -> Path:
    """Export non-ignored segments to UTF-8 TXT file without mutating user-edited text."""
    path = Path(output_path)
    export_mode = SrtExportMode(mode)
    items = _visible_segments(segments)
    lines: list[str] = []
    for seg in items:
        clean = _format_segment_text(seg, export_mode, fallback_to_original=True)
        if not clean:
            continue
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
    translation_meta: dict[str, object] | None = None,
    editor_state: dict[str, object] | None = None,
) -> Path:
    """Save extraction, translation, and editor session JSON atomically."""
    path = Path(output_path)
    payload: dict[str, object] = {
        "version": 2,
        "video_path": video_path,
        "config": config.to_dict(),
        "segments": [s.to_dict() for s in segments],
    }
    if translation_meta:
        payload["translation"] = dict(translation_meta)
    if editor_state:
        payload["editor"] = dict(editor_state)
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))
    return path


def load_session_full(
    session_path: str | Path,
) -> tuple[str, ExtractionConfig, list[SubtitleSegment], dict[str, object], dict[str, object]]:
    """Load session JSON including translation metadata and Stage 4 editor state."""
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
    tr_meta = payload.get("translation", {})
    ed_state = payload.get("editor", {})
    return (
        video_path,
        config,
        segments,
        tr_meta if isinstance(tr_meta, dict) else {},
        ed_state if isinstance(ed_state, dict) else {},
    )


def load_session(session_path: str | Path) -> tuple[str, ExtractionConfig, list[SubtitleSegment]]:
    """Load and validate a previously saved extraction session JSON."""
    video_path, config, segments, _tr, _ed = load_session_full(session_path)
    return video_path, config, segments
