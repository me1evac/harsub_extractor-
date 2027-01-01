"""
Timeline alignment and audio speed-fitting utilities for SRT-based TTS.
"""

from array import array
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Union

from capcut_tts_api.exceptions import CapCutError
from capcut_tts_api.models import Utterance


DEFAULT_SAMPLE_RATE = 24000


def resolve_ffmpeg() -> str:
    """Locate bundled ffmpeg first, then PATH or optional imageio-ffmpeg."""
    try:
        from hardsub_extractor.pipeline import find_ffmpeg

        bundled = find_ffmpeg()
        if bundled:
            return bundled
    except Exception:
        pass
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe:
            return exe
    except ImportError:
        pass
    raise CapCutError(
        "ffmpeg is required for timeline-synced SRT TTS. "
        "Install ffmpeg on PATH or install the optional 'imageio-ffmpeg' package."
    )


def build_atempo_filter(speed: float) -> str:
    """Build an ffmpeg atempo filter chain supporting arbitrary positive speed factors."""
    if speed <= 0 or not math.isfinite(speed):
        raise ValueError(f"speed must be a finite positive number, got {speed!r}")
    if abs(speed - 1.0) < 1e-6:
        return "atempo=1.0"

    stages: List[str] = []
    remaining = float(speed)
    while remaining > 2.0:
        stages.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        stages.append("atempo=0.5")
        remaining /= 0.5
    stages.append(f"atempo={remaining:.6f}")
    return ",".join(stages)


def decode_mp3_pcm(
    ffmpeg_exe: str,
    path: Union[str, Path],
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    speed: float = 1.0,
) -> bytes:
    """Decode an audio file into mono 16-bit signed little-endian PCM bytes."""
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
    ]
    if abs(speed - 1.0) >= 1e-4:
        cmd.extend(["-filter:a", build_atempo_filter(speed)])
    cmd.extend([
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-f",
        "s16le",
        "pipe:1",
    ])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise CapCutError(f"ffmpeg failed decoding {path}: {err or proc.returncode}")
    return proc.stdout


def _trim_and_fade_pcm(
    pcm: bytes,
    max_samples: int,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> bytes:
    """Trim PCM to max_samples and apply a brief tail fade to avoid clicks."""
    total_samples = len(pcm) // 2
    if max_samples <= 0:
        return b""
    if total_samples <= max_samples:
        return pcm

    samples = array("h")
    samples.frombytes(pcm[: max_samples * 2])
    fade_samples = min(len(samples), max(1, int(round(sample_rate * 0.005))))
    start = len(samples) - fade_samples
    for idx in range(fade_samples):
        scale = (fade_samples - idx - 1) / fade_samples
        samples[start + idx] = int(round(samples[start + idx] * scale))
    return samples.tobytes()


def _mix_pcm_at(dst: bytearray, src: bytes, start_sample: int) -> None:
    """Mix mono s16le PCM src into dst starting at start_sample with int16 clamping."""
    src_samples = len(src) // 2
    if src_samples == 0 or start_sample < 0:
        return
    byte_offset = start_sample * 2
    byte_end = byte_offset + src_samples * 2
    if byte_end > len(dst):
        dst.extend(b"\x00" * (byte_end - len(dst)))

    dst_arr = array("h")
    dst_arr.frombytes(dst[byte_offset:byte_end])
    src_arr = array("h")
    src_arr.frombytes(src[: src_samples * 2])

    for i, sample in enumerate(src_arr):
        mixed = dst_arr[i] + sample
        if mixed > 32767:
            mixed = 32767
        elif mixed < -32768:
            mixed = -32768
        dst_arr[i] = mixed

    dst[byte_offset:byte_end] = dst_arr.tobytes()


def encode_pcm_mp3(
    ffmpeg_exe: str,
    pcm: Union[bytes, bytearray],
    output_path: Union[str, Path],
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Path:
    """Encode mono s16le PCM bytes to an MP3 file."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "160k",
        str(output),
    ]
    proc = subprocess.run(
        cmd,
        input=bytes(pcm),
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise CapCutError(f"ffmpeg failed encoding {output}: {err or proc.returncode}")
    if not output.exists() or output.stat().st_size == 0:
        raise CapCutError(f"ffmpeg produced an empty output file: {output}")
    return output


def build_synced_timeline(
    cues: Sequence[Utterance],
    cue_audio_paths: Sequence[Union[str, Path]],
    output_path: Union[str, Path],
    max_speed: Optional[float] = None,
    allow_gap_spill: bool = False,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Dict[str, Any]:
    """Align per-cue audio files to SRT timestamps, speeding up long cues to fit."""
    if len(cues) != len(cue_audio_paths):
        raise ValueError("cues and cue_audio_paths must have the same length")
    if not cues:
        raise CapCutError("SRT contains no subtitle cues to align")
    if max_speed is not None and max_speed < 1.0:
        raise ValueError("max_speed must be >= 1.0 when provided")

    ffmpeg_exe = resolve_ffmpeg()
    timeline_end_ms = max(cue.end_time for cue in cues)
    total_samples = max(1, int(round(timeline_end_ms * sample_rate / 1000.0)))
    timeline = bytearray(total_samples * 2)

    cue_reports: List[Dict[str, Any]] = []
    for index, (cue, audio_path) in enumerate(zip(cues, cue_audio_paths)):
        slot_ms = max(0, cue.end_time - cue.start_time)
        available_ms = slot_ms
        if allow_gap_spill and index + 1 < len(cues):
            until_next = cues[index + 1].start_time - cue.start_time
            if until_next > available_ms:
                available_ms = until_next

        pcm = decode_mp3_pcm(ffmpeg_exe, audio_path, sample_rate=sample_rate, speed=1.0)
        raw_samples = len(pcm) // 2
        raw_ms = raw_samples * 1000.0 / sample_rate

        applied_speed = 1.0
        if available_ms > 0 and raw_ms > available_ms:
            needed_speed = raw_ms / available_ms
            applied_speed = needed_speed if max_speed is None else min(needed_speed, max_speed)
            if applied_speed > 1.005:
                pcm = decode_mp3_pcm(
                    ffmpeg_exe,
                    audio_path,
                    sample_rate=sample_rate,
                    speed=applied_speed,
                )
            if max_speed is None or needed_speed <= max_speed:
                max_samples = int(round(available_ms * sample_rate / 1000.0))
                pcm = _trim_and_fade_pcm(pcm, max_samples, sample_rate=sample_rate)

        fitted_samples = len(pcm) // 2
        fitted_ms = int(round(fitted_samples * 1000.0 / sample_rate))
        start_sample = max(0, int(round(cue.start_time * sample_rate / 1000.0)))
        _mix_pcm_at(timeline, pcm, start_sample)

        cue_reports.append({
            "index": index + 1,
            "text": cue.text,
            "start_time": cue.start_time,
            "end_time": cue.end_time,
            "slot_duration_ms": slot_ms,
            "available_duration_ms": available_ms,
            "raw_duration_ms": int(round(raw_ms)),
            "fitted_duration_ms": fitted_ms,
            "speed": round(applied_speed, 4),
        })

    output_file = encode_pcm_mp3(ffmpeg_exe, timeline, output_path, sample_rate=sample_rate)
    final_duration_ms = int(round((len(timeline) // 2) * 1000.0 / sample_rate))
    return {
        "audio_path": str(output_file),
        "timeline_duration_ms": final_duration_ms,
        "cues": cue_reports,
    }
