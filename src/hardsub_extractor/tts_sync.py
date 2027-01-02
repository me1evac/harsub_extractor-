"""Timeline-synced Text-to-Speech integration powered by a fork of K07VN/capcut-tts-api (https://github.com/K07VN/capcut-tts-api)."""

from __future__ import annotations

import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from capcut_tts_api import CapCutAPIError, CapCutClient, Utterance, VoiceInfo
from capcut_tts_api.timeline import build_synced_timeline, resolve_ffmpeg

from .models import SubtitleSegment

_CACHE_ROOT = Path(__file__).resolve().parents[2] / ".hardsub_cache"


@dataclass(slots=True)
class TTSOptions:
    """User-selected options for generating timeline-synced SRT speech."""

    language: str = "vi-VN"
    voice: str = "BV074_streaming"
    max_speed: float | None = None  # None = unlimited (always fit slot)
    allow_gap_spill: bool = False
    output_path: str = ""
    batch_size: int = 30


@dataclass(slots=True)
class TTSProgress:
    """Live batch & cue progress emitted while generating TTS."""

    percent: float = 0.0
    cues_done: int = 0
    total_cues: int = 0
    current_batch: int = 0
    total_batches: int = 0
    message: str = ""


@dataclass(slots=True)
class TTSResult:
    """Completed summary after building the timeline-synced TTS MP3."""

    audio_path: str
    voice: str
    total_cues: int
    sped_up_cues: int
    duration_ms: int
    elapsed_sec: float


def list_tts_languages() -> list[str]:
    """Return available TTS languages from bundled Voice.json, prioritizing vi-VN."""
    voices = CapCutClient().list_voices()
    langs = sorted({v.lang for v in voices if v.lang})
    if "vi-VN" in langs:
        langs.remove("vi-VN")
        langs.insert(0, "vi-VN")
    return langs


def list_tts_voices(lang: str | None = "vi-VN") -> list[VoiceInfo]:
    """Return catalog voices filtered by language (or all when lang is None/'all')."""
    target = None if (not lang or lang.lower() == "all") else lang
    return CapCutClient().list_voices(lang=target)


def segments_to_utterances(
    segments: list[SubtitleSegment],
    *,
    timeline_offset_ms: int = 0,
    source_in_ms: int = 0,
    clip_duration_ms: int | None = None,
) -> list[Utterance]:
    """Convert approved subtitles to CapCut Utterances aligned to T1 timeline timestamps."""
    clip_end_ms = (
        timeline_offset_ms + clip_duration_ms if clip_duration_ms is not None else None
    )
    out: list[Utterance] = []
    for seg in segments:
        txt = (seg.translated_text or seg.text or "").replace("\r\n", " ").replace("\n", " ").strip()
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
        out.append(Utterance(text=txt, start_time=int(adj_start), end_time=int(adj_end)))
    return out


def _is_rate_limit(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "3100" in msg or "rate limit" in msg or "429" in msg


def run_timeline_synced_tts(
    segments: list[SubtitleSegment],
    options: TTSOptions,
    *,
    timeline_offset_ms: int = 0,
    source_in_ms: int = 0,
    clip_duration_ms: int | None = None,
    progress_cb: Callable[[TTSProgress], None] | None = None,
    stop_event: threading.Event | None = None,
) -> TTSResult:
    """Batch-generate per-cue TTS audio via CapCut API and mix a timeline-synced MP3."""
    utterances = segments_to_utterances(
        segments,
        timeline_offset_ms=timeline_offset_ms,
        source_in_ms=source_in_ms,
        clip_duration_ms=clip_duration_ms,
    )
    if not utterances:
        raise ValueError("No subtitle lines with text found on the subtitle layer.")
    if not options.output_path:
        raise ValueError("Output MP3 path is required.")

    resolve_ffmpeg()
    t0 = time.monotonic()
    client = CapCutClient(timeout=60)
    batch_sz = max(1, min(60, int(options.batch_size)))
    batches = [utterances[i : i + batch_sz] for i in range(0, len(utterances), batch_sz)]
    total_cues = len(utterances)
    total_batches = len(batches)

    tmp_root = _CACHE_ROOT / "tts_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    out_path = Path(options.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="tts_cues_", dir=tmp_root) as tmp_dir:
        tmp_p = Path(tmp_dir)
        cue_paths: list[Path] = []
        done = 0

        for b_idx, batch in enumerate(batches, start=1):
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("TTS cancelled by user.")

            if progress_cb is not None:
                progress_cb(
                    TTSProgress(
                        percent=(done / total_cues) * 90.0,
                        cues_done=done,
                        total_cues=total_cues,
                        current_batch=b_idx,
                        total_batches=total_batches,
                        message=f"Batch {b_idx}/{total_batches}: generating {len(batch)} cues...",
                    )
                )

            response = None
            for attempt in range(4):
                if stop_event is not None and stop_event.is_set():
                    raise RuntimeError("TTS cancelled by user.")
                try:
                    response = client.generate_speech(
                        [u.text for u in batch],
                        voice=options.voice,
                        poll_interval=2.0,
                        timeout=180.0,
                    )
                    break
                except CapCutAPIError as exc:
                    if not _is_rate_limit(exc) or attempt >= 3:
                        raise
                    delay = 2.0 * (attempt + 1)
                    if progress_cb is not None:
                        progress_cb(
                            TTSProgress(
                                percent=(done / total_cues) * 90.0,
                                cues_done=done,
                                total_cues=total_cues,
                                current_batch=b_idx,
                                total_batches=total_batches,
                                message=f"Rate-limited (ret=3100), retrying batch {b_idx} in {delay:.0f}s...",
                            )
                        )
                    if stop_event is not None and stop_event.wait(delay):
                        raise RuntimeError("TTS cancelled by user.") from exc

            assert response is not None
            artifacts = client.extract_tts_artifacts(response)
            if len(artifacts) < len(batch):
                raise RuntimeError(
                    f"TTS returned {len(artifacts)} audio clip(s) for {len(batch)} subtitle cues."
                )

            for i in range(len(batch)):
                if stop_event is not None and stop_event.is_set():
                    raise RuntimeError("TTS cancelled by user.")
                cue_file = tmp_p / f"{done + 1:04d}.mp3"
                client.download_tts_audio(response, cue_file, artifact_index=i)
                cue_paths.append(cue_file)
                done += 1

            if progress_cb is not None:
                progress_cb(
                    TTSProgress(
                        percent=(done / total_cues) * 90.0,
                        cues_done=done,
                        total_cues=total_cues,
                        current_batch=b_idx,
                        total_batches=total_batches,
                        message=f"Downloaded {done}/{total_cues} cues (batch {b_idx}/{total_batches})",
                    )
                )

            if b_idx < total_batches:
                if stop_event is not None and stop_event.wait(0.8):
                    raise RuntimeError("TTS cancelled by user.")
                elif stop_event is None:
                    time.sleep(0.8)

        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("TTS cancelled by user.")

        if progress_cb is not None:
            progress_cb(
                TTSProgress(
                    percent=92.0,
                    cues_done=total_cues,
                    total_cues=total_cues,
                    current_batch=total_batches,
                    total_batches=total_batches,
                    message="Syncing & mixing all TTS cues to SRT timestamps...",
                )
            )

        synced = build_synced_timeline(
            utterances,
            cue_paths,
            out_path,
            max_speed=options.max_speed,
            allow_gap_spill=options.allow_gap_spill,
        )

    sped_up = sum(1 for c in synced["cues"] if float(c.get("speed", 1.0)) > 1.005)
    elapsed = time.monotonic() - t0
    if progress_cb is not None:
        progress_cb(
            TTSProgress(
                percent=100.0,
                cues_done=total_cues,
                total_cues=total_cues,
                current_batch=total_batches,
                total_batches=total_batches,
                message=f"Done: {total_cues} cues synced ({sped_up} sped up) in {elapsed:.1f}s.",
            )
        )
    return TTSResult(
        audio_path=str(synced["audio_path"]),
        voice=options.voice,
        total_cues=total_cues,
        sped_up_cues=sped_up,
        duration_ms=int(synced["timeline_duration_ms"]),
        elapsed_sec=elapsed,
    )
