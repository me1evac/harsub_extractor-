"""Fast 2-pass streaming video extraction pipeline for 7-min to 10-hour videos.

Key optimizations for low-end CPUs (2–4 cores, 4–8 GB RAM, no GPU):
1. White/yellow outlined subtitle-stroke mask gate rejects moving background,
   feet, clothing, and foliage BEFORE RapidOCR is ever invoked.
2. Event-based single-OCR extraction: consecutive frames sharing the same
   subtitle mask are grouped into one event and OCR runs ONLY ONCE on the
   sharpest representative frame (3–6× fewer OCR calls, flat RAM usage).
3. Optional FFmpeg raw-ROI pipe streams pre-cropped/scaled frames when FFmpeg
   is available (bundled next to exe or on PATH), with automatic OpenCV fallback.
4. ±1-frame binary-search boundary refinement pins exact start/end timestamps
   with zero extra OCR calls.
5. Non-CJK hallucination filter drops stray artifacts like feet misread as "M".
"""

from __future__ import annotations

import gc
import hashlib
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from rapidfuzz import fuzz

from .exporters import save_session
from .models import (
    ExtractionConfig,
    ExtractionStats,
    RawDetection,
    ReviewStatus,
    SubtitleSegment,
)
from .native_bridge import (
    NativeEventStream,
    clamp_ram_budget_mb,
    is_native_available,
)
from .ocr_engine import RapidOCREngine
from .postprocess import (
    _compare_key,
    _pick_best_text,
    clean_subtitle_text,
    coalesce_segments,
    evaluate_segment_flags,
    is_hallucinated_non_cjk,
    merge_detections,
)
from .preprocessing import (
    build_subtitle_mask,
    compute_diff_signature,
    compute_sharpness,
    crop_roi,
    has_subtitle_like_content,
    measure_change,
    measure_mask_change,
    preprocess_for_ocr,
)

ProgressCallback = Callable[[ExtractionStats], None]


@dataclass
class VideoInfo:
    """Basic metadata for a video file."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_ms: int


def inspect_video(video_path: str | Path) -> VideoInfo:
    """Read video metadata without decoding frames."""
    path_str = str(video_path)
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {path_str}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or np.isnan(fps) or np.isinf(fps):
            fps = 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_ms = int(round((frame_count / fps) * 1000.0)) if frame_count > 0 else 0
        return VideoInfo(
            path=path_str,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_ms=duration_ms,
        )
    finally:
        cap.release()


def read_frame_with_cap(cap: cv2.VideoCapture, timestamp_ms: int) -> np.ndarray | None:
    """Seek and decode a single BGR frame using an already-open VideoCapture."""
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, int(timestamp_ms)))
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    return frame if ok and frame is not None else None


def read_frame_at(video_path: str | Path, timestamp_ms: int) -> np.ndarray:
    """Seek and decode a single BGR frame for preview/ROI selection."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")
    try:
        frame = read_frame_with_cap(cap, timestamp_ms)
        if frame is None:
            raise ValueError(f"Failed to read frame at {timestamp_ms}ms from {video_path}")
        return frame
    finally:
        cap.release()


def find_ffmpeg() -> str | None:
    """Locate bundled FFmpeg (frozen exe / repo bin/) or system PATH."""
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend([exe_dir / "ffmpeg.exe", exe_dir / "ffmpeg"])
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            mp = Path(meipass)
            candidates.extend([mp / "ffmpeg.exe", mp / "ffmpeg"])
    # Repo-local bin/ directory (keeps everything self-contained without global installs)
    repo_root = Path(__file__).resolve().parents[2]
    candidates.extend(
        [
            repo_root / "bin" / "ffmpeg.exe",
            repo_root / "bin" / "ffmpeg",
            Path.cwd() / "bin" / "ffmpeg.exe",
            Path.cwd() / "bin" / "ffmpeg",
        ]
    )
    for c in candidates:
        if c.exists():
            return str(c)
    return shutil.which("ffmpeg")


def _find_ffmpeg() -> str | None:
    return find_ffmpeg()


def _safe_frame_timestamp_ms(
    cap: cv2.VideoCapture,
    frame_idx: int,
    fps: float,
    last_valid_ms: int = -1,
) -> int:
    """Read accurate frame PTS in ms (handles VFR drift), falling back to frame_idx/fps."""
    est_ms = int(round((frame_idx / fps) * 1000.0))
    pts = cap.get(cv2.CAP_PROP_POS_MSEC)
    if pts is not None and not np.isnan(pts) and pts >= 0.0:
        pts_ms = int(round(pts))
        if pts_ms >= max(0, last_valid_ms) and (
            est_ms == 0 or abs(pts_ms - est_ms) <= max(2000, int(est_ms * 0.25))
        ):
            return pts_ms
    return max(est_ms, last_valid_ms if last_valid_ms >= 0 else 0)


def _refine_transition_ms(
    refine_cap: cv2.VideoCapture | None,
    frame_a: int,
    frame_b: int,
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    roi,
    fps: float,
    fallback_ms: int,
    *,
    max_steps: int = 10,
) -> int:
    """Binary-search exact frame where ROI switches from sig_a to sig_b (0 extra OCR)."""
    if refine_cap is None or frame_a < 0 or frame_b <= frame_a + 1:
        return fallback_ms

    lo = frame_a
    hi = frame_b
    hi_ms = fallback_ms
    best_frame = frame_b
    best_ms = fallback_ms

    for _ in range(max(1, max_steps)):
        if hi - lo <= 1:
            break
        mid = (lo + hi) // 2
        refine_cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ok, frame = refine_cap.read()
        if not ok or frame is None:
            break
        mid_ms = _safe_frame_timestamp_ms(refine_cap, mid, fps)
        mid_sig = compute_diff_signature(crop_roi(frame, roi))
        dist_a = measure_change(sig_a, mid_sig)
        dist_b = measure_change(sig_b, mid_sig)
        if dist_b <= dist_a:
            hi = mid
            hi_ms = mid_ms
            best_frame = mid
            best_ms = mid_ms
        else:
            lo = mid

    return hi_ms if best_frame == frame_b else best_ms


def _make_thumb_dir(video_path: str) -> Path:
    digest = hashlib.sha1(video_path.encode("utf-8", errors="ignore")).hexdigest()[:10]
    thumb_dir = Path.cwd() / ".hardsub_cache" / f"thumbs_{digest}"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    return thumb_dir


def _save_thumbnail(roi_bgr: np.ndarray, thumb_dir: Path, timestamp_ms: int) -> str:
    h, w = roi_bgr.shape[:2]
    max_h = 96
    if h > max_h:
        scale = max_h / float(h)
        roi_bgr = cv2.resize(
            roi_bgr,
            (max(16, int(round(w * scale))), max_h),
            interpolation=cv2.INTER_AREA,
        )
    out_path = thumb_dir / f"f_{timestamp_ms}.jpg"
    cv2.imwrite(str(out_path), roi_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return str(out_path)


def hwaccel_args() -> tuple[list[str], str]:
    """Select best FFmpeg hardware-decode flags for the current OS."""
    if sys.platform == "win32":
        # Keep decoded frames on GPU until AFTER fps sampling (3x+ faster on 1080p!).
        return ["-hwaccel", "d3d11va", "-hwaccel_output_format", "d3d11"], "D3D11VA"
    if sys.platform.startswith("linux") and Path("/dev/dri/renderD128").exists():
        return [
            "-hwaccel",
            "vaapi",
            "-hwaccel_device",
            "/dev/dri/renderD128",
            "-hwaccel_output_format",
            "vaapi",
        ], "VA-API"
    if sys.platform == "darwin":
        return ["-hwaccel", "videotoolbox"], "VideoToolbox"
    return ["-hwaccel", "auto"], "HWAccel"


def _hwaccel_args() -> tuple[list[str], str]:
    return hwaccel_args()


def diagnose_hwaccel_decode(ffmpeg_bin: str | None = None) -> tuple[bool, str, str]:
    """Verify FFmpeg hardware-accelerated decoding by decoding a tiny synthetic clip.

    Returns `(ok, label, detail)`. Temporary probe file lives inside `.hardsub_cache/_probe`
    so nothing is written to system temp drives.
    """
    ff = ffmpeg_bin or find_ffmpeg()
    if not ff:
        return False, "CPU", "FFmpeg not found (using OpenCV CPU decode)."

    hw_flags, hw_name = hwaccel_args()
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    probe_dir = Path.cwd() / ".hardsub_cache" / "_probe"
    probe_clip = probe_dir / "hw_probe.mp4"
    hw_vf = (
        "fps=2,hwdownload,format=nv12"
        if hw_name in ("D3D11VA", "VA-API")
        else "fps=2"
    )
    try:
        probe_dir.mkdir(parents=True, exist_ok=True)
        # Generate a tiny H.264 clip (uses libx264 if present, falls back to mpeg4).
        enc_ok = False
        for codec in ("libx264", "mpeg4"):
            gen = subprocess.run(
                [
                    ff,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=0.25:size=320x180:rate=10",
                    "-c:v",
                    codec,
                    "-pix_fmt",
                    "yuv420p",
                    "-y",
                    str(probe_clip),
                ],
                capture_output=True,
                text=True,
                timeout=10,
                creationflags=creationflags,
            )
            if gen.returncode == 0 and probe_clip.exists():
                enc_ok = True
                break
        if not enc_ok:
            return False, "CPU", "FFmpeg probe clip encode failed."

        dec = subprocess.run(
            [
                ff,
                "-hide_banner",
                "-loglevel",
                "error",
                *hw_flags,
                "-i",
                str(probe_clip),
                "-vf",
                hw_vf,
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=creationflags,
        )
        if dec.returncode == 0:
            return True, hw_name, f"{hw_name} ready via FFmpeg."
        err_tail = (dec.stderr or dec.stdout or "").strip().splitlines()
        msg = err_tail[-1] if err_tail else f"exit code {dec.returncode}"
        return False, "CPU", f"{hw_name} unavailable ({msg})."
    except subprocess.TimeoutExpired:
        return False, "CPU", f"{hw_name} check timed out."
    except Exception as exc:
        return False, "CPU", f"{hw_name} check error: {exc}"
    finally:
        try:
            if probe_clip.exists():
                probe_clip.unlink()
            if probe_dir.exists() and not any(probe_dir.iterdir()):
                probe_dir.rmdir()
        except Exception:
            pass


_PTS_TIME_RE = re.compile(r"pts_time:(-?[0-9]+(?:\.[0-9]+)?)")
_SHOWINFO_N_RE = re.compile(r"\bn:\s*(\d+)\b")


def _iter_roi_frames_ffmpeg(
    ffmpeg_bin: str,
    video_path: str,
    info: VideoInfo,
    config: ExtractionConfig,
    start_ms: int,
    end_ms: int,
    sample_fps: float,
    stop_event: threading.Event | None,
    *,
    use_hwaccel: bool = False,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield (frame_idx, timestamp_ms, roi_bgr) using FFmpeg fast crop+scale pipe.

    Uses FFmpeg's `showinfo=checksum=0` with `-nostats` to match each rawvideo frame
    against its exact container PTS by frame index `n`, preventing permanent queue
    desync if stderr stalls transiently and avoiding VFR drift.
    """
    x1, y1, x2, y2 = config.roi.to_pixels(info.width, info.height)
    crop_w = min(info.width, max(16, x2 - x1))
    crop_h = min(info.height, max(16, y2 - y1))
    x1 = max(0, min(x1, info.width - crop_w))
    y1 = max(0, min(y1, info.height - crop_h))
    out_h = config.target_roi_height if config.target_roi_height > 0 and crop_h > config.target_roi_height else crop_h
    out_w = max(16, int(round(crop_w * (out_h / float(crop_h)))))
    out_w += out_w % 2
    out_h += out_h % 2

    cmd = [ffmpeg_bin, "-hide_banner", "-nostats", "-loglevel", "info"]
    hw_name = ""
    if use_hwaccel:
        hw_flags, hw_name = _hwaccel_args()
        cmd += hw_flags
    if start_ms > 0:
        cmd += ["-accurate_seek", "-ss", f"{start_ms / 1000.0:.3f}"]
    cmd += ["-i", video_path]
    if end_ms > start_ms:
        cmd += ["-t", f"{(end_ms - start_ms) / 1000.0:.3f}"]

    if use_hwaccel and hw_name in ("D3D11VA", "VA-API"):
        vf = (
            f"fps={sample_fps:.4f},showinfo=checksum=0,"
            f"hwdownload,format=nv12,crop={crop_w}:{crop_h}:{x1}:{y1},scale={out_w}:{out_h}"
        )
    else:
        vf = (
            f"fps={sample_fps:.4f},showinfo=checksum=0,"
            f"crop={crop_w}:{crop_h}:{x1}:{y1},scale={out_w}:{out_h}"
        )
    cmd += [
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    pts_queue: queue.Queue[tuple[int, float]] = queue.Queue()

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        try:
            for raw_line in iter(proc.stderr.readline, b""):
                if b"pts_time:" in raw_line:
                    line = raw_line.decode("ascii", errors="ignore")
                    m_pts = _PTS_TIME_RE.search(line)
                    if m_pts:
                        m_n = _SHOWINFO_N_RE.search(line)
                        f_n = int(m_n.group(1)) if m_n else -1
                        pts_queue.put((f_n, float(m_pts.group(1))))
        except Exception:
            pass

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()
    frame_bytes = out_w * out_h * 3
    step_ms = 1000.0 / sample_fps
    idx = 0
    pts_base_ms: int | None = None
    pending_pts: tuple[int, float] | None = None
    try:
        assert proc.stdout is not None
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            fallback_ms = start_ms + int(round(idx * step_ms))
            ts_ms = fallback_ms

            # Match frame index `idx` cleanly against `showinfo` (dropping stale entries).
            deadline = time.monotonic() + 0.05
            while True:
                item = pending_pts
                pending_pts = None
                if item is None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    try:
                        item = pts_queue.get(timeout=rem)
                    except queue.Empty:
                        break
                f_n, pts_sec = item
                if f_n >= 0 and f_n < idx:
                    # Stale delayed PTS for an earlier frame: discard instead of shifting!
                    continue
                if f_n >= 0 and f_n > idx:
                    # Ahead of current frame: hold for later frame.
                    pending_pts = item
                    break
                raw_ms = int(round(pts_sec * 1000.0))
                if pts_base_ms is None:
                    # Detect whether container emitted 0-based or stream-absolute PTS.
                    if start_ms > 2000 and raw_ms > start_ms // 2:
                        pts_base_ms = 0
                    else:
                        pts_base_ms = start_ms
                ts_ms = max(0, pts_base_ms + raw_ms)
                break

            frame_idx = int(round((ts_ms / 1000.0) * info.fps))
            roi_bgr = np.frombuffer(raw, dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
            yield frame_idx, ts_ms, roi_bgr
            idx += 1
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        stderr_thread.join(timeout=1)


def _iter_roi_frames_opencv(
    video_path: str,
    info: VideoInfo,
    config: ExtractionConfig,
    start_ms: int,
    end_ms: int,
    sample_fps: float,
    stop_event: threading.Event | None,
    pause_event: threading.Event | None,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Fallback streaming ROI frame reader using OpenCV `cap.grab()`."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")
    frame_step = max(1, int(round(info.fps / sample_fps)))
    start_frame = int(round((start_ms / 1000.0) * info.fps))
    end_frame = int(round((end_ms / 1000.0) * info.fps)) if end_ms > 0 else info.frame_count
    last_valid_ms = -1
    try:
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_idx = start_frame
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            while pause_event is not None and pause_event.is_set():
                if stop_event is not None and stop_event.is_set():
                    break
                time.sleep(0.1)
            if stop_event is not None and stop_event.is_set():
                break
            if end_frame > 0 and frame_idx > end_frame:
                break
            if (frame_idx - start_frame) % frame_step != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ts_ms = _safe_frame_timestamp_ms(cap, frame_idx, info.fps, last_valid_ms)
            last_valid_ms = ts_ms
            # Copy the cropped ROI so full 1080p/4K frames are never pinned in event_queue!
            yield frame_idx, ts_ms, crop_roi(frame, config.roi).copy()
            frame_idx += 1
    finally:
        cap.release()


SHORT_VIDEO_THRESHOLD_MS = 180_000  # 3 minutes: run single-stream below this threshold
CHUNK_OVERLAP_MS = 2500


def resolve_optimize_workers(
    duration_ms: int,
    profile: str = "balanced",
    *,
    has_hw_decode: bool = False,
    cpu_count: int | None = None,
) -> int:
    """Choose safe decode worker count automatically based on video length & profile.

    - Videos shorter than 3 minutes always use 1 worker (no chunk/overlap overhead).
    - Eco: 1 worker (cool/quiet, low RAM/CPU).
    - Balanced: auto 1–2 workers (2 on >= 4 logical cores).
    - Turbo: 2–4 workers (capped at 2 when using hwaccel decode on < 8 cores to avoid
      single-decoder contention on integrated GPUs).
    """
    if duration_ms < SHORT_VIDEO_THRESHOLD_MS:
        return 1
    prof = (profile or "balanced").strip().lower()
    if prof == "eco":
        return 1
    cpus = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 2)))
    if prof == "turbo":
        workers = min(4, max(2, cpus // 2))
        if has_hw_decode and cpus < 8:
            workers = min(workers, 2)
        return workers
    return 2 if cpus >= 4 else 1


def build_video_chunks(
    start_ms: int,
    end_ms: int,
    chunk_count: int,
    overlap_ms: int = CHUNK_OVERLAP_MS,
    *,
    step_ms: int | None = None,
) -> list[tuple[int, int]]:
    """Split [start_ms, end_ms] into equal chunks with trailing overlap.

    When `step_ms` is given, every non-initial chunk start is snapped onto the
    same sampling grid as `start_ms` to prevent systematic timestamp offset
    (e.g. +66ms drift across chunks).
    """
    total = max(0, end_ms - start_ms)
    n = max(1, int(chunk_count))
    if n == 1 or total <= 0:
        return [(start_ms, end_ms)]
    span = total / float(n)
    chunks: list[tuple[int, int]] = []
    for i in range(n):
        raw_start = start_ms + int(round(i * span))
        if i > 0 and step_ms and step_ms > 0:
            offset = raw_start - start_ms
            c_start = start_ms + int(round(offset / float(step_ms))) * step_ms
        else:
            c_start = raw_start
        c_end = (
            end_ms
            if i == n - 1
            else min(end_ms, start_ms + int(round((i + 1) * span)) + overlap_ms)
        )
        if c_end > c_start:
            chunks.append((c_start, c_end))
    return chunks


def _strip_edge_punct(text: str) -> str:
    return text.strip().strip("。.…·,，!！?？ ")


_MAX_LOW_CONF_CACHE = 1500


def _encode_jpeg_bytes(img_bgr: np.ndarray, quality: int = 88) -> bytes | None:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else None


def _decode_jpeg_bytes(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _safe_queue_put(
    q: queue.Queue,
    item: Any,
    stop_event: threading.Event | None,
    worker_error: list[BaseException],
) -> bool:
    """Put onto a bounded queue without deadlocking if OCR worker(s) crashed or stopped."""
    while True:
        if worker_error:
            return False
        if stop_event is not None and stop_event.is_set():
            return False
        try:
            q.put(item, timeout=0.25)
            return True
        except queue.Full:
            continue


def _safe_queue_send_sentinels(q: queue.Queue, count: int) -> None:
    """Drain backlog if needed and push shutdown sentinels without blocking forever."""
    for _ in range(max(1, count)):
        while True:
            try:
                q.put_nowait(None)
                break
            except queue.Full:
                try:
                    q.get_nowait()
                    q.task_done()
                except queue.Empty:
                    break


def _in_overlap_windows(ts_ms: int, windows: list[tuple[int, int]]) -> bool:
    return any(w_s <= ts_ms <= w_e for w_s, w_e in windows)


def _dedupe_overlap_detections(
    detections: list[RawDetection],
    overlap_windows: list[tuple[int, int]] | None = None,
) -> list[RawDetection]:
    """Merge near-duplicate detections STRICTLY inside chunk overlap windows.

    Leaving `overlap_windows=None` falls back to global deduplication for direct callers.
    """
    from rapidfuzz import fuzz

    deduped: list[RawDetection] = []
    for det in detections:
        if deduped and det.text and deduped[-1].text:
            prev = deduped[-1]
            in_scope = overlap_windows is None or (
                _in_overlap_windows(prev.timestamp_ms, overlap_windows)
                and _in_overlap_windows(det.timestamp_ms, overlap_windows)
            )
            if in_scope and abs(det.timestamp_ms - prev.timestamp_ms) <= 1200:
                a = _strip_edge_punct(prev.text)
                b = _strip_edge_punct(det.text)
                is_dup = (
                    det.text == prev.text
                    or (a and b and fuzz.ratio(a, b) >= 65.0)
                    or (
                        a
                        and b
                        and min(len(a), len(b)) >= 2
                        and (min(len(a), len(b)) / float(max(len(a), len(b)))) >= 0.6
                        and (a in b or b in a)
                    )
                )
                if is_dup:
                    keep_new = (
                        (len(b) > len(a) and det.confidence >= prev.confidence - 0.08)
                        or (len(b) == len(a) and det.confidence > prev.confidence)
                    )
                    best = det if keep_new else prev
                    deduped[-1] = RawDetection(
                        timestamp_ms=min(prev.timestamp_ms, det.timestamp_ms),
                        text=best.text,
                        confidence=max(prev.confidence, det.confidence),
                        thumbnail_path=best.thumbnail_path or prev.thumbnail_path,
                        end_timestamp_ms=max(
                            prev.end_timestamp_ms or prev.timestamp_ms,
                            det.end_timestamp_ms or det.timestamp_ms,
                        ),
                    )
                    continue
        deduped.append(det)
    return deduped


def _run_pass1_ocr(ocr_engine: Any, prep: np.ndarray) -> Any:
    """Invoke fast Pass 1 OCR without running the slow server fallback inline."""
    try:
        return ocr_engine.recognize(prep, allow_fallback=False)
    except TypeError:
        return ocr_engine.recognize(prep)


def _select_multiframe_consensus(
    candidates: list[tuple[str, float]],
) -> tuple[str, float] | None:
    """Choose the cleanest consensus text across multiple frames of one segment.

    Prefers a clean core substring when edge-leaked variants (e.g. '小人什么？' vs '什么？')
    appear only on minority or lower-confidence frames, without dropping real longer lines.
    """
    if not candidates:
        return None
    by_key: dict[str, list[tuple[str, float]]] = {}
    for txt, conf in candidates:
        key = _compare_key(txt)
        if not key:
            continue
        by_key.setdefault(key, []).append((txt, float(conf)))
    if not by_key:
        return None

    key_stats = {
        k: (
            len(v),
            max(c for _, c in v),
            sum(c for _, c in v) / len(v),
            max(v, key=lambda x: x[1])[0],
        )
        for k, v in by_key.items()
    }

    best_key = _compare_key(_pick_best_text(candidates))
    if best_key in key_stats:
        b_votes, b_max, _, _ = key_stats[best_key]
        for k_a, (a_votes, a_max, _, _) in key_stats.items():
            if k_a == best_key or len(k_a) < 2:
                continue
            diff = len(best_key) - len(k_a)
            if 1 <= diff <= 4 and (best_key.startswith(k_a) or best_key.endswith(k_a)):
                if (a_votes >= 2 and a_votes >= b_votes) or (
                    a_max >= b_max + 0.05 and a_max >= 0.85
                ):
                    best_key = k_a
                    b_votes, b_max = a_votes, a_max

    matched = by_key[best_key]
    best_txt = max(matched, key=lambda x: x[1])[0]
    best_conf = round(sum(c for _, c in matched) / len(matched), 4)
    return best_txt, best_conf


def _run_pass2_server_verify(
    segments: list[SubtitleSegment],
    low_conf_rois: dict[int, bytes | np.ndarray],
    ocr_engine: Any,
    config: ExtractionConfig,
    stats: ExtractionStats,
    *,
    conf_threshold: float | None = None,
    stop_event: threading.Event | None = None,
    video_path: str | Path | None = None,
    progress_cb: ProgressCallback | None = None,
) -> None:
    """Pass 2: verify uncertain/short segments via PP-OCRv5 server + multi-frame consensus.

    Samples additional interior frames from `video_path` when available so transient
    character-art edge leaks ('小人什么？') and standalone character glitches are resolved
    across neighboring frames cleanly. Reports live progress via `progress_cb`.
    """
    acc = (getattr(config, "accuracy_mode", "balanced") or "balanced").strip().lower()
    if acc == "fast":
        return
    if conf_threshold is None:
        conf_threshold = 0.94 if acc == "accurate" else 0.84
    short_len = 3 if acc == "accurate" else 2
    short_thr = 0.96 if acc == "accurate" else 0.88
    server_thr = 0.86 if acc == "accurate" else 0.78

    has_fast_rec = callable(getattr(ocr_engine, "recognize", None))
    has_fb_attr = hasattr(ocr_engine, "verify_with_server")
    has_fb = getattr(ocr_engine, "has_server_fallback", None)
    use_server = bool(has_fb_attr and (not callable(has_fb) or has_fb()))
    if not use_server and video_path is None:
        return
    if not low_conf_rois and video_path is None:
        return

    targets: list[int] = []
    for i, seg in enumerate(segments):
        stripped = _strip_edge_punct(seg.text)
        needs_verify = (
            seg.confidence < conf_threshold
            or (len(stripped) <= short_len and seg.confidence < short_thr)
            or (seg.ocr_count <= 2 and seg.duration_ms <= 1200 and seg.confidence < 0.86)
        )
        if needs_verify:
            targets.append(i)
    if not targets:
        return

    t0 = time.monotonic()
    calls = 0
    cap: cv2.VideoCapture | None = None
    cap_fps = 30.0
    cap_pos = -1
    if video_path is not None:
        c = cv2.VideoCapture(str(video_path))
        if c.isOpened():
            cap = c
            raw_fps = float(c.get(cv2.CAP_PROP_FPS) or 0.0)
            if 1.0 <= raw_fps <= 240.0:
                cap_fps = raw_fps
        else:
            c.release()

    def _run_fast_ocr(img_bgr: np.ndarray):
        nonlocal calls
        calls += 1
        if has_fast_rec:
            try:
                return ocr_engine.recognize(img_bgr, allow_fallback=False)
            except TypeError:
                return ocr_engine.recognize(img_bgr)
        if use_server:
            return ocr_engine.verify_with_server(img_bgr)
        return None

    def _run_server_ocr(img_bgr: np.ndarray):
        nonlocal calls
        calls += 1
        return ocr_engine.verify_with_server(img_bgr)

    def _read_frame_at_ms(ts_ms: int) -> np.ndarray | None:
        nonlocal cap_pos
        if cap is None:
            return None
        target_f = max(0, int(round((ts_ms / 1000.0) * cap_fps)))
        if cap_pos >= 0 and cap_pos <= target_f <= cap_pos + 120:
            while cap_pos < target_f:
                if not cap.grab():
                    cap_pos = -1
                    break
                cap_pos += 1
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
            cap_pos = target_f
        ok, frame = cap.read()
        if ok and frame is not None:
            cap_pos = target_f + 1
            return frame
        cap_pos = -1
        return None

    drop_indices: set[int] = set()
    total_targets = len(targets)
    try:
        for step_idx, seg_idx in enumerate(targets, start=1):
            if stop_event is not None and stop_event.is_set():
                break
            seg = segments[seg_idx]
            stats.stage = "verify"
            stats.stage_curr = step_idx
            stats.stage_total = total_targets
            stats.pass2_calls = calls
            if progress_cb is not None:
                progress_cb(stats)

            all_candidates: list[tuple[str, float]] = []
            best_prep: np.ndarray | None = None
            best_prep_sharp = -1.0

            def _track_best_prep(img_bgr: np.ndarray) -> None:
                nonlocal best_prep, best_prep_sharp
                sh = compute_sharpness(img_bgr)
                if best_prep is None or sh > best_prep_sharp:
                    best_prep = img_bgr
                    best_prep_sharp = sh

            # 1) Cached frame from Pass 1 if available.
            candidate_ts = [
                ts for ts in low_conf_rois if seg.start_ms - 600 <= ts <= seg.end_ms + 600
            ]
            if candidate_ts:
                best_ts = min(candidate_ts, key=lambda ts: abs(ts - seg.start_ms))
                cached = low_conf_rois.get(best_ts)
                if cached is not None:
                    prep = (
                        _decode_jpeg_bytes(cached)
                        if isinstance(cached, (bytes, bytearray))
                        else cached
                    )
                    if prep is not None:
                        _track_best_prep(prep)
                        res = _run_fast_ocr(prep)
                        if res is not None and res.text and not is_hallucinated_non_cjk(res.text):
                            all_candidates.append((clean_subtitle_text(res.text), res.confidence))

            # 2) Multi-frame interior sampling with fast mobile OCR first (defeats leg leaks & glitches).
            video_readings: list[tuple[str, float]] = []
            empty_video_frames = 0
            video_sample_times: list[int] = []
            if cap is not None:
                dur = max(0, seg.end_ms - seg.start_ms)
                if dur >= 200:
                    raw_times = [
                        seg.start_ms + int(round(dur * 0.25)),
                        seg.start_ms + int(round(dur * 0.50)),
                        seg.start_ms + int(round(dur * 0.75)),
                    ]
                else:
                    raw_times = [seg.start_ms + dur // 2]
                video_sample_times = list(dict.fromkeys(max(0, int(t)) for t in raw_times))
                for ts_ms in video_sample_times:
                    if stop_event is not None and stop_event.is_set():
                        break
                    frame = _read_frame_at_ms(ts_ms)
                    if frame is None:
                        continue
                    roi_raw = crop_roi(frame, config.roi)
                    prep_v = preprocess_for_ocr(
                        roi_raw,
                        target_height=config.target_roi_height,
                        enhance_contrast=config.enhance_contrast,
                        binarize=config.binarize,
                    )
                    _track_best_prep(prep_v)
                    res_v = _run_fast_ocr(prep_v)
                    if res_v is not None and res_v.text and not is_hallucinated_non_cjk(res_v.text):
                        cleaned_v = clean_subtitle_text(res_v.text)
                        if cleaned_v:
                            video_readings.append((cleaned_v, res_v.confidence))
                            all_candidates.append((cleaned_v, res_v.confidence))
                            continue
                    empty_video_frames += 1

            # Reject clear standalone character-art hallucinations that vanish or scramble inside the segment.
            if len(video_sample_times) >= 3:
                if empty_video_frames == len(video_sample_times):
                    drop_indices.add(seg_idx)
                    continue
                if (
                    empty_video_frames >= len(video_sample_times) - 1
                    and len(video_readings) == 1
                    and video_readings[0][1] < 0.78
                    and len(_strip_edge_punct(video_readings[0][0])) <= 2
                ):
                    drop_indices.add(seg_idx)
                    continue
                if len(video_readings) >= 2 and all(
                    len(_strip_edge_punct(t)) <= 2 for t, _ in video_readings
                ):
                    sims = [
                        fuzz.ratio(_compare_key(video_readings[a][0]), _compare_key(video_readings[b][0]))
                        for a in range(len(video_readings))
                        for b in range(a + 1, len(video_readings))
                    ]
                    if sims and max(sims) < 45.0:
                        drop_indices.add(seg_idx)
                        continue

            winner = _select_multiframe_consensus(all_candidates)
            # 3) Targeted heavy PP-OCRv5_server_rec escalation (at most 1x on sharpest crop)
            #    ONLY when fast mobile multi-frame consensus failed to agree or stayed low.
            agree_count = 0
            if winner is not None:
                win_key = _compare_key(winner[0])
                agree_count = sum(1 for txt, _ in all_candidates if _compare_key(txt) == win_key)
            unanimous_mobile = (
                winner is not None
                and agree_count >= 2
                and winner[1] >= (0.85 if acc == "accurate" else 0.72)
            )
            if (
                has_fast_rec
                and use_server
                and best_prep is not None
                and not unanimous_mobile
                and (winner is None or winner[1] < server_thr)
            ):
                srv_res = _run_server_ocr(best_prep)
                if srv_res is not None and srv_res.text and not is_hallucinated_non_cjk(srv_res.text):
                    srv_txt = clean_subtitle_text(srv_res.text)
                    if srv_txt:
                        all_candidates.append((srv_txt, srv_res.confidence))
                        winner = _select_multiframe_consensus(all_candidates)

            if winner is not None:
                win_text, win_conf = winner
                if win_conf >= max(0.35, seg.confidence - 0.15):
                    seg.text = clean_subtitle_text(win_text)
                    seg.confidence = win_conf
                    extra = [
                        r
                        for r in seg.reasons
                        if "Low confidence" not in r
                        and "Short duration" not in r
                    ]
                    seg.reasons = evaluate_segment_flags(
                        text=seg.text,
                        confidence=seg.confidence,
                        duration_ms=seg.duration_ms,
                        config=config,
                        extra_reasons=extra,
                    )
                    seg.status = (
                        ReviewStatus.NEEDS_REVIEW if seg.reasons else ReviewStatus.APPROVED
                    )
    finally:
        if cap is not None:
            cap.release()

    if drop_indices:
        segments[:] = [s for idx, s in enumerate(segments) if idx not in drop_indices]
    if len(segments) > 1:
        segments[:] = coalesce_segments(segments, config)
    stats.pass2_calls = calls
    stats.pass2_sec = time.monotonic() - t0


def _refine_segment_boundaries(
    video_path: str,
    segments: list[SubtitleSegment],
    info: VideoInfo,
    config: ExtractionConfig,
    stats: ExtractionStats,
    *,
    max_steps: int = 5,
    stop_event: threading.Event | None = None,
    progress_cb: ProgressCallback | None = None,
) -> None:
    """Post-OCR boundary refinement (runs on idle CPU, cancellable via `stop_event`)."""
    if not segments or not config.refine_timestamps:
        return
    if (getattr(config, "accuracy_mode", "balanced") or "balanced").strip().lower() == "fast":
        return
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return
    t0 = time.monotonic()
    step_ms = int(round(1000.0 / max(0.25, config.sample_fps)))
    fps = max(1.0, info.fps)
    has_frame_count = info.frame_count > 0
    cap_pos = -1
    mask_cache: dict[int, tuple[np.ndarray, int]] = {}

    def _ms_to_frame(ms: int) -> int:
        f = max(0, int(round((ms / 1000.0) * fps)))
        return min(info.frame_count - 1, f) if has_frame_count else f

    def _read_mask_and_ts(f_idx: int) -> tuple[np.ndarray | None, int]:
        nonlocal cap_pos
        cached = mask_cache.get(f_idx)
        if cached is not None:
            return cached
        if cap_pos >= 0 and cap_pos <= f_idx <= cap_pos + 120:
            while cap_pos < f_idx:
                if not cap.grab():
                    cap_pos = -1
                    break
                cap_pos += 1
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            cap_pos = f_idx
        ok, frame = cap.read()
        if not ok or frame is None:
            cap_pos = -1
            return None, int(round((f_idx / fps) * 1000.0))
        cap_pos = f_idx + 1
        ts = _safe_frame_timestamp_ms(cap, f_idx, fps)
        sig = build_subtitle_mask(crop_roi(frame, config.roi))
        if len(mask_cache) >= 16:
            mask_cache.pop(next(iter(mask_cache)))
        mask_cache[f_idx] = (sig, ts)
        return sig, ts

    def _scan_transition_forward(
        f_lo: int,
        f_hi: int,
        m_lo: np.ndarray,
        fallback_ms: int,
    ) -> tuple[bool, int]:
        """Strictly monotonic forward transition scan (zero backward keyframe seeks!)."""
        if f_hi <= f_lo + 1:
            return False, fallback_ms
        # For normal 1..5fps windows (<=45 frames), scan sequentially at stride=1 (or 2 if wide)
        # without ever decoding f_hi first (avoiding backward GOP seeks).
        span = f_hi - f_lo
        step = 1 if span <= 24 else 2
        f = f_lo + step
        while f <= f_hi:
            sig, ts = _read_mask_and_ts(f)
            if sig is None:
                break
            if measure_mask_change(m_lo, sig) >= 25.0:
                if step == 2 and f - 1 > f_lo:
                    # Wait: step == 2 only happens on >24 frame windows; check exact frame via 1 step
                    # only if needed, otherwise ±1 frame (33ms) is already within tolerance.
                    pass
                return True, ts
            f += step
        return False, fallback_ms

    try:
        prev_end_ms = 0
        snapped_starts: set[int] = set()
        total_segs = len(segments)
        for idx, seg in enumerate(segments):
            if stop_event is not None and stop_event.is_set():
                break
            if progress_cb is not None and (idx == 0 or (idx + 1) % 10 == 0 or idx + 1 == total_segs):
                stats.stage = "refine"
                stats.stage_curr = idx + 1
                stats.stage_total = total_segs
                progress_cb(stats)
            next_start_ms = segments[idx + 1].start_ms if idx + 1 < len(segments) else None
            # 1. Start boundary: search strictly forward in [max(prev_end, start - step), start].
            if idx not in snapped_starts:
                f_hi = _ms_to_frame(seg.start_ms)
                f_lo = _ms_to_frame(max(prev_end_ms, seg.start_ms - step_ms))
                if f_hi > f_lo + 1:
                    m_lo, _ = _read_mask_and_ts(f_lo)
                    if m_lo is not None:
                        hit, new_start = _scan_transition_forward(f_lo, f_hi, m_lo, seg.start_ms)
                        if hit:
                            seg.start_ms = max(prev_end_ms, min(seg.end_ms - 50, new_start))

            # 2. End boundary: check [end - step, end] first when `end_ms` already marks a
            #    blank/next-sub transition, falling back forward [end, end + step] if still active.
            old_end_ms = seg.end_ms
            direct_switch = next_start_ms is not None and abs(next_start_ms - old_end_ms) <= 2
            end_refined = False

            back_lo_ms = max(seg.start_ms + 50, old_end_ms - step_ms)
            f_back_lo = _ms_to_frame(back_lo_ms)
            f_back_hi = _ms_to_frame(old_end_ms)
            if f_back_hi > f_back_lo + 1:
                m_lo, _ = _read_mask_and_ts(f_back_lo)
                if m_lo is not None:
                    hit, new_end = _scan_transition_forward(f_back_lo, f_back_hi, m_lo, old_end_ms)
                    if hit:
                        seg.end_ms = max(seg.start_ms + 50, new_end)
                        if direct_switch and idx + 1 < total_segs and seg.end_ms < segments[idx + 1].end_ms - 50:
                            segments[idx + 1].start_ms = seg.end_ms
                            snapped_starts.add(idx + 1)
                        end_refined = True

            if not end_refined and not direct_switch:
                end_cap_ms = (
                    min(next_start_ms, old_end_ms + step_ms)
                    if next_start_ms is not None
                    else old_end_ms + step_ms
                )
                if info.duration_ms > 0:
                    end_cap_ms = min(end_cap_ms, info.duration_ms)
                f_end_lo = _ms_to_frame(old_end_ms)
                f_end_hi = _ms_to_frame(max(old_end_ms, end_cap_ms))
                if f_end_hi > f_end_lo + 1:
                    m_lo, _ = _read_mask_and_ts(f_end_lo)
                    if m_lo is not None:
                        hit, new_end = _scan_transition_forward(f_end_lo, f_end_hi, m_lo, old_end_ms)
                        if hit:
                            if next_start_ms is not None:
                                new_end = min(next_start_ms, new_end)
                            seg.end_ms = max(seg.start_ms + 50, new_end)
            prev_end_ms = seg.end_ms
    finally:
        cap.release()
        stats.refine_sec += time.monotonic() - t0


def _change_threshold_to_mask_diff(change_threshold: float) -> float:
    """Convert config.change_threshold (~0.5..10.0) to binary mask IoU change % (12..55%)."""
    # Lower change_threshold (higher Sensitivity) -> smaller mask change needed to split events
    return max(12.0, min(55.0, change_threshold * 5.0 + 10.0))


def extract_subtitles(
    video_path: str | Path,
    config: ExtractionConfig,
    *,
    ocr_engine: RapidOCREngine | None = None,
    progress_cb: Callable[[ExtractionStats], None] | None = None,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_interval_sec: float = 30.0,
    prefer_ffmpeg: bool = True,
) -> tuple[list[SubtitleSegment], ExtractionStats]:
    """Extract Chinese subtitles using fast event grouping + single OCR per unique line.

    When `prefer_ffmpeg=True` and FFmpeg is available, uses the fast raw-ROI pipe;
    otherwise uses OpenCV streaming with `cap.grab()`.
    """
    path_str = str(video_path)
    info = inspect_video(path_str)

    if ocr_engine is None:
        ocr_engine = RapidOCREngine(
            script_mode=config.script_mode,
            custom_rec_model_path=config.custom_rec_model_path,
            custom_rec_keys_path=config.custom_rec_keys_path,
            enhance_decoding=config.enhance_decoding,
        )

    start_ms = max(0, int(round(config.start_sec * 1000.0)))
    end_ms = (
        int(round(config.end_sec * 1000.0))
        if config.end_sec is not None and config.end_sec > 0
        else info.duration_ms
    )
    if info.duration_ms > 0:
        end_ms = min(end_ms, info.duration_ms)

    sample_fps = max(0.25, float(config.sample_fps))
    frame_step = max(1, int(round(info.fps / sample_fps)))
    sample_step_ms = max(50, int(round(1000.0 / sample_fps)))
    mask_diff_thr = _change_threshold_to_mask_diff(config.change_threshold)
    refine_max_steps = 5 if config.optimize_mode else 10

    total_span_ms = max(0, end_ms - start_ms)
    ffmpeg_bin = _find_ffmpeg() if prefer_ffmpeg else None
    workers = (
        resolve_optimize_workers(
            total_span_ms,
            config.optimize_profile,
            has_hw_decode=bool(config.enhance_decoding and ffmpeg_bin is not None),
        )
        if config.optimize_mode
        else 1
    )
    chunks = (
        build_video_chunks(start_ms, end_ms, workers, step_ms=sample_step_ms)
        if config.optimize_mode and workers > 1
        else [(start_ms, end_ms)]
    )

    thumb_dir = _make_thumb_dir(path_str) if config.save_thumbnails else None
    ram_budget_mb = clamp_ram_budget_mb(getattr(config, "max_ram_mb", 2048))
    stats = ExtractionStats(
        total_duration_ms=total_span_ms,
        workers_used=workers,
        chunk_count=len(chunks),
        ram_limit_mb=ram_budget_mb,
        native_core=bool(ffmpeg_bin is not None and is_native_available()),
    )

    if ffmpeg_bin is not None and is_native_available():
        return _extract_subtitles_native(
            path_str=path_str,
            info=info,
            config=config,
            ocr_engine=ocr_engine,
            ffmpeg_bin=ffmpeg_bin,
            chunks=chunks,
            workers=workers,
            sample_fps=sample_fps,
            mask_diff_thr=mask_diff_thr,
            refine_max_steps=refine_max_steps,
            thumb_dir=thumb_dir,
            stats=stats,
            ram_budget_mb=ram_budget_mb,
            progress_cb=progress_cb,
            stop_event=stop_event,
            pause_event=pause_event,
            checkpoint_path=checkpoint_path,
            checkpoint_interval_sec=checkpoint_interval_sec,
        )

    if config.optimize_mode and len(chunks) > 1:
        return _extract_subtitles_chunked(
            path_str=path_str,
            info=info,
            config=config,
            ocr_engine=ocr_engine,
            ffmpeg_bin=ffmpeg_bin,
            chunks=chunks,
            workers=workers,
            sample_fps=sample_fps,
            mask_diff_thr=mask_diff_thr,
            refine_max_steps=refine_max_steps,
            thumb_dir=thumb_dir,
            stats=stats,
            progress_cb=progress_cb,
            stop_event=stop_event,
            pause_event=pause_event,
            checkpoint_path=checkpoint_path,
            checkpoint_interval_sec=checkpoint_interval_sec,
        )

    detections: list[RawDetection] = []

    # Dedicated lazy decoder for ±1-frame binary-search boundary refinement.
    # Optimize Mode skips OpenCV keyframe seeks because they contend heavily with OCR on CPU.
    refine_cap: cv2.VideoCapture | None = None
    if config.refine_timestamps and frame_step > 1 and not config.optimize_mode:
        rc = cv2.VideoCapture(path_str)
        if rc.isOpened():
            refine_cap = rc

    # Active subtitle event state (holds ONLY 1 sharpest frame -> flat RAM for 10h videos!)
    ev_start_ms = 0
    ev_end_ms = 0
    ev_mask: np.ndarray | None = None
    ev_best_roi: np.ndarray | None = None
    ev_best_sharp = -1.0
    ev_last_frame_idx = -1
    prev_blank_mask: np.ndarray | None = None
    prev_blank_frame_idx = -1

    last_progress_time = 0.0
    last_checkpoint_time = time.monotonic()
    t0 = time.monotonic()

    # Bounded RAM event queue: lets GPU video decode & mask scanning run continuously
    # in parallel with the OCR worker while keeping RAM flat even on 7-10h videos.
    # 128 cropped ROI events is ~20-120 MB RAM max.
    event_queue: queue.Queue[tuple[int, int, np.ndarray | None] | None] = queue.Queue(maxsize=128)
    det_lock = threading.Lock()
    low_conf_rois: dict[int, bytes] = {}
    worker_error: list[BaseException] = []

    def _ocr_worker() -> None:
        try:
            while True:
                item = event_queue.get()
                if item is None:
                    event_queue.task_done()
                    break
                ev_s, ev_e, roi_img = item
                stats.queue_depth = event_queue.qsize()
                if roi_img is None:
                    with det_lock:
                        detections.append(
                            RawDetection(timestamp_ms=ev_s, text="", confidence=0.0)
                        )
                    event_queue.task_done()
                    continue
                prep = preprocess_for_ocr(
                    roi_img,
                    target_height=config.target_roi_height,
                    enhance_contrast=config.enhance_contrast,
                    binarize=config.binarize,
                )
                t_ocr = time.monotonic()
                res = _run_pass1_ocr(ocr_engine, prep)
                stats.ocr_sec += time.monotonic() - t_ocr
                stats.ocr_calls += 1
                cache_thr = 0.98 if config.accuracy_mode == "accurate" else 0.92
                if (
                    res.text
                    and config.accuracy_mode != "fast"
                    and res.confidence < cache_thr
                    and len(low_conf_rois) < _MAX_LOW_CONF_CACHE
                ):
                    jpg = _encode_jpeg_bytes(prep)
                    if jpg is not None:
                        with det_lock:
                            low_conf_rois[ev_s] = jpg
                live_ocr_label = getattr(ocr_engine, "active_provider_label", "CPU")
                stats.accel_label = (
                    f"{decode_label} + {live_ocr_label}"
                    if decode_label != "CPU" or live_ocr_label != "CPU"
                    else "CPU"
                )
                if res.text and not is_hallucinated_non_cjk(res.text):
                    thumb_path = (
                        _save_thumbnail(roi_img, thumb_dir, ev_s)
                        if thumb_dir is not None
                        else None
                    )
                    with det_lock:
                        detections.append(
                            RawDetection(
                                timestamp_ms=ev_s,
                                text=res.text,
                                confidence=res.confidence,
                                thumbnail_path=thumb_path,
                                end_timestamp_ms=ev_e,
                            )
                        )
                else:
                    with det_lock:
                        detections.append(
                            RawDetection(timestamp_ms=ev_s, text="", confidence=0.0)
                        )
                event_queue.task_done()
        except BaseException as exc:
            worker_error.append(exc)

    def flush_active_event(next_start_ms: int | None = None) -> None:
        nonlocal ev_mask, ev_best_roi, ev_best_sharp, ev_start_ms, ev_end_ms
        if ev_best_roi is None:
            ev_mask = None
            return
        final_end = next_start_ms if next_start_ms is not None else ev_end_ms
        if final_end <= ev_start_ms:
            final_end = ev_start_ms + max(50, int(round(1000.0 / sample_fps)))
        # Hand off the sharpest event frame safely (never deadlocks on OCR worker crash).
        _safe_queue_put(event_queue, (ev_start_ms, final_end, ev_best_roi), stop_event, worker_error)
        stats.queue_depth = event_queue.qsize()
        ev_mask = None
        ev_best_roi = None
        ev_best_sharp = -1.0

    ffmpeg_bin = _find_ffmpeg() if prefer_ffmpeg else None
    decode_label = "CPU"
    if ffmpeg_bin is not None:
        if config.enhance_decoding:
            _, hw_name = _hwaccel_args()
            decode_label = hw_name
            hw_iter = _iter_roi_frames_ffmpeg(
                ffmpeg_bin,
                path_str,
                info,
                config,
                start_ms,
                end_ms,
                sample_fps,
                stop_event,
                use_hwaccel=True,
            )
            # Peek first frame safely: if GPU hwaccel fails on this codec/driver, fall back to CPU
            first_item = next(hw_iter, None)
            if first_item is not None:
                def _chain_first():
                    yield first_item
                    yield from hw_iter

                frame_iter = _chain_first()
            else:
                decode_label = "CPU"
                frame_iter = _iter_roi_frames_ffmpeg(
                    ffmpeg_bin,
                    path_str,
                    info,
                    config,
                    start_ms,
                    end_ms,
                    sample_fps,
                    stop_event,
                    use_hwaccel=False,
                )
        else:
            frame_iter = _iter_roi_frames_ffmpeg(
                ffmpeg_bin,
                path_str,
                info,
                config,
                start_ms,
                end_ms,
                sample_fps,
                stop_event,
                use_hwaccel=False,
            )
    else:
        frame_iter = _iter_roi_frames_opencv(
            path_str, info, config, start_ms, end_ms, sample_fps, stop_event, pause_event
        )

    ocr_label = getattr(ocr_engine, "active_provider_label", "CPU")
    stats.accel_label = f"{decode_label} + {ocr_label}" if decode_label != "CPU" or ocr_label != "CPU" else "CPU"

    ocr_thread = threading.Thread(target=_ocr_worker, daemon=True)
    ocr_thread.start()

    try:
        for frame_idx, timestamp_ms, roi_bgr in frame_iter:
            if worker_error:
                raise worker_error[0]
            if stop_event is not None and stop_event.is_set():
                break
            while pause_event is not None and pause_event.is_set():
                if stop_event is not None and stop_event.is_set():
                    break
                time.sleep(0.1)
            if stop_event is not None and stop_event.is_set():
                break
            stats.current_ms = max(0, timestamp_ms - start_ms)
            stats.sampled_frames += 1

            mask = build_subtitle_mask(roi_bgr)
            has_text = has_subtitle_like_content(mask)

            if not has_text:
                if ev_best_roi is not None and ev_mask is not None:
                    t_ref = time.monotonic()
                    close_ms = _refine_transition_ms(
                        refine_cap,
                        ev_last_frame_idx,
                        frame_idx,
                        ev_mask,
                        mask,
                        config.roi,
                        info.fps,
                        timestamp_ms,
                        max_steps=refine_max_steps,
                    )
                    stats.refine_sec += time.monotonic() - t_ref
                    flush_active_event(next_start_ms=close_ms)
                    _safe_queue_put(event_queue, (close_ms, close_ms, None), stop_event, worker_error)
                stats.skipped_unchanged += 1
                prev_blank_mask = mask
                prev_blank_frame_idx = frame_idx
            else:
                if ev_best_roi is None:
                    # Transition: blank -> subtitle event
                    if prev_blank_mask is not None and prev_blank_frame_idx >= 0:
                        t_ref = time.monotonic()
                        start_refined = _refine_transition_ms(
                            refine_cap,
                            prev_blank_frame_idx,
                            frame_idx,
                            prev_blank_mask,
                            mask,
                            config.roi,
                            info.fps,
                            timestamp_ms,
                            max_steps=refine_max_steps,
                        )
                        stats.refine_sec += time.monotonic() - t_ref
                    else:
                        start_refined = timestamp_ms
                    ev_start_ms = start_refined
                    ev_end_ms = timestamp_ms
                    ev_mask = mask
                    ev_best_roi = roi_bgr
                    ev_best_sharp = compute_sharpness(roi_bgr)
                    ev_last_frame_idx = frame_idx
                else:
                    # Compare subtitle masks (ignores moving background/feet completely!)
                    change_pct = measure_mask_change(ev_mask, mask)
                    if change_pct < mask_diff_thr:
                        # Same subtitle event: skip OCR, keep sharpest frame
                        stats.skipped_unchanged += 1
                        ev_end_ms = timestamp_ms
                        ev_last_frame_idx = frame_idx
                        sharp = compute_sharpness(roi_bgr)
                        if sharp > ev_best_sharp:
                            ev_best_sharp = sharp
                            ev_best_roi = roi_bgr
                    else:
                        # Transition: subtitle A -> subtitle B
                        t_ref = time.monotonic()
                        split_ms = _refine_transition_ms(
                            refine_cap,
                            ev_last_frame_idx,
                            frame_idx,
                            ev_mask,
                            mask,
                            config.roi,
                            info.fps,
                            timestamp_ms,
                            max_steps=refine_max_steps,
                        )
                        stats.refine_sec += time.monotonic() - t_ref
                        flush_active_event(next_start_ms=split_ms)
                        ev_start_ms = split_ms
                        ev_end_ms = timestamp_ms
                        ev_mask = mask
                        ev_best_roi = roi_bgr
                        ev_best_sharp = compute_sharpness(roi_bgr)
                        ev_last_frame_idx = frame_idx

            now = time.monotonic()
            stats.elapsed_sec = now - t0
            if progress_cb is not None and (now - last_progress_time >= 0.25):
                last_progress_time = now
                progress_cb(stats)

            if (
                checkpoint_path is not None
                and checkpoint_interval_sec > 0
                and (now - last_checkpoint_time >= checkpoint_interval_sec)
            ):
                last_checkpoint_time = now
                with det_lock:
                    snap = sorted(detections, key=lambda d: (d.timestamp_ms, 0 if d.text else 1))
                partial_segments = merge_detections(snap, config, last_frame_ms=timestamp_ms)
                save_session(
                    checkpoint_path,
                    video_path=path_str,
                    config=config,
                    segments=partial_segments,
                )

        # Flush final subtitle event at end of video (also refine its exact end frame!)
        if ev_best_roi is not None and ev_mask is not None:
            eof_ms: int | None = None
            last_idx = max(0, info.frame_count - 1)
            if refine_cap is not None and last_idx > ev_last_frame_idx:
                refine_cap.set(cv2.CAP_PROP_POS_FRAMES, last_idx)
                ok_end, frame_end = refine_cap.read()
                if ok_end and frame_end is not None:
                    end_mask = build_subtitle_mask(crop_roi(frame_end, config.roi))
                    if measure_mask_change(ev_mask, end_mask) >= mask_diff_thr:
                        eof_ms = _refine_transition_ms(
                            refine_cap,
                            ev_last_frame_idx,
                            last_idx,
                            ev_mask,
                            end_mask,
                            config.roi,
                            info.fps,
                            end_ms if end_ms > 0 else ev_end_ms,
                        )
            flush_active_event(next_start_ms=eof_ms)
    finally:
        # Signal OCR worker without ever deadlocking on a full queue.
        _safe_queue_send_sentinels(event_queue, 1)
        ocr_thread.join(timeout=300)
        stats.queue_depth = 0
        if refine_cap is not None:
            refine_cap.release()

    if worker_error:
        raise worker_error[0]

    with det_lock:
        detections.sort(key=lambda d: (d.timestamp_ms, 0 if d.text else 1))

    segments = merge_detections(
        detections,
        config,
        last_frame_ms=end_ms if end_ms > 0 else None,
    )
    _run_pass2_server_verify(
        segments,
        low_conf_rois,
        ocr_engine,
        config,
        stats,
        stop_event=stop_event,
        video_path=path_str,
        progress_cb=progress_cb,
    )
    low_conf_rois.clear()
    # Run post-OCR boundary refinement on idle CPU (zero contention with OCR workers!).
    if config.optimize_mode:
        _refine_segment_boundaries(
            path_str,
            segments,
            info,
            config,
            stats,
            max_steps=5,
            stop_event=stop_event,
            progress_cb=progress_cb,
        )
    stats.stage = ""
    stats.segments_found = len(segments)
    stats.flagged_count = sum(1 for s in segments if s.needs_review)
    stats.elapsed_sec = time.monotonic() - t0
    stats.decode_sec = max(0.0, stats.elapsed_sec - stats.refine_sec)

    if progress_cb is not None:
        progress_cb(stats)

    return segments, stats


def _extract_subtitles_chunked(
    *,
    path_str: str,
    info: VideoInfo,
    config: ExtractionConfig,
    ocr_engine: RapidOCREngine,
    ffmpeg_bin: str | None,
    chunks: list[tuple[int, int]],
    workers: int,
    sample_fps: float,
    mask_diff_thr: float,
    refine_max_steps: int,
    thumb_dir: Path | None,
    stats: ExtractionStats,
    progress_cb: Callable[[ExtractionStats], None] | None,
    stop_event: threading.Event | None,
    pause_event: threading.Event | None,
    checkpoint_path: str | Path | None,
    checkpoint_interval_sec: float,
) -> tuple[list[SubtitleSegment], ExtractionStats]:
    """Hybrid smart chunking: parallel decode/mask workers feeding one shared OCR worker."""
    detections: list[RawDetection] = []
    det_lock = threading.Lock()
    stats_lock = threading.Lock()
    low_conf_rois: dict[int, bytes] = {}
    worker_error: list[BaseException] = []
    event_queue: queue.Queue[tuple[int, int, np.ndarray | None] | None] = queue.Queue(maxsize=128)
    decode_label = hwaccel_args()[1] if (ffmpeg_bin is not None and config.enhance_decoding) else "CPU"
    stats.accel_label = decode_label
    t0 = time.monotonic()
    last_progress_time = t0

    chunk_dir = Path.cwd() / ".hardsub_cache" / "chunks"
    if checkpoint_path is not None:
        chunk_dir.mkdir(parents=True, exist_ok=True)

    # In Optimize Mode on >=2 CPU cores WITHOUT active DirectML GPU OCR, use 2
    # lightweight t=1 CPU OCR workers (measured 1.55x faster than 1x t=2 on dual-core CPUs).
    # Never duplicate DirectML GPU sessions on the same adapter.
    using_gpu_ocr = bool(
        config.enhance_decoding
        and isinstance(ocr_engine, RapidOCREngine)
        and (ocr_engine.use_gpu_det or ocr_engine.use_gpu_rec)
    )
    ocr_workers: list[Any] = [ocr_engine]
    if (
        config.optimize_mode
        and not using_gpu_ocr
        and isinstance(ocr_engine, RapidOCREngine)
        and (os.cpu_count() or 2) >= 2
    ):
        e_a = RapidOCREngine(
            script_mode=config.script_mode,
            custom_rec_model_path=config.custom_rec_model_path,
            custom_rec_keys_path=config.custom_rec_keys_path,
            enhance_decoding=False,
            use_gpu_det=False,
            use_gpu_rec=False,
            intra_op_num_threads=1,
            text_score=ocr_engine.text_score,
        )
        e_b = RapidOCREngine(
            script_mode=config.script_mode,
            custom_rec_model_path=config.custom_rec_model_path,
            custom_rec_keys_path=config.custom_rec_keys_path,
            enhance_decoding=False,
            use_gpu_det=False,
            use_gpu_rec=False,
            intra_op_num_threads=1,
            text_score=ocr_engine.text_score,
        )
        ocr_workers = [e_a, e_b]

    def _make_ocr_worker(worker_eng: Any) -> Callable[[], None]:
        def _worker() -> None:
            try:
                while True:
                    item = event_queue.get()
                    if item is None:
                        event_queue.task_done()
                        break
                    ev_s, ev_e, roi_img = item
                    with stats_lock:
                        stats.queue_depth = event_queue.qsize()
                    if roi_img is None:
                        with det_lock:
                            detections.append(RawDetection(timestamp_ms=ev_s, text="", confidence=0.0))
                        event_queue.task_done()
                        continue
                    prep = preprocess_for_ocr(
                        roi_img,
                        target_height=config.target_roi_height,
                        enhance_contrast=config.enhance_contrast,
                        binarize=config.binarize,
                    )
                    t_ocr = time.monotonic()
                    res = _run_pass1_ocr(worker_eng, prep)
                    ocr_dt = time.monotonic() - t_ocr
                    cache_thr = 0.98 if config.accuracy_mode == "accurate" else 0.92
                    if (
                        res.text
                        and config.accuracy_mode != "fast"
                        and res.confidence < cache_thr
                        and len(low_conf_rois) < _MAX_LOW_CONF_CACHE
                    ):
                        jpg = _encode_jpeg_bytes(prep)
                        if jpg is not None:
                            with det_lock:
                                low_conf_rois[ev_s] = jpg
                    live_ocr_label = getattr(worker_eng, "active_provider_label", "CPU")
                    with stats_lock:
                        stats.ocr_sec += ocr_dt
                        stats.ocr_calls += 1
                        stats.accel_label = (
                            f"{decode_label} + {live_ocr_label}"
                            if decode_label != "CPU" or live_ocr_label != "CPU"
                            else "CPU"
                        )
                    if res.text and not is_hallucinated_non_cjk(res.text):
                        thumb_path = (
                            _save_thumbnail(roi_img, thumb_dir, ev_s)
                            if thumb_dir is not None
                            else None
                        )
                        with det_lock:
                            detections.append(
                                RawDetection(
                                    timestamp_ms=ev_s,
                                    text=res.text,
                                    confidence=res.confidence,
                                    thumbnail_path=thumb_path,
                                    end_timestamp_ms=ev_e,
                                )
                            )
                    else:
                        with det_lock:
                            detections.append(RawDetection(timestamp_ms=ev_s, text="", confidence=0.0))
                    event_queue.task_done()
            except BaseException as exc:
                worker_error.append(exc)
        return _worker

    def _run_chunk(chunk_idx: int, c_start_ms: int, c_end_ms: int) -> None:
        nonlocal last_progress_time
        if ffmpeg_bin is not None:
            use_hw = bool(config.enhance_decoding)
            frame_iter = _iter_roi_frames_ffmpeg(
                ffmpeg_bin, path_str, info, config, c_start_ms, c_end_ms, sample_fps, stop_event, use_hwaccel=use_hw
            )
            if use_hw:
                raw_iter = frame_iter
                first = next(raw_iter, None)
                if first is not None:
                    def _chain(first_item=first, rest_iter=raw_iter):
                        yield first_item
                        yield from rest_iter
                    frame_iter = _chain()
                else:
                    frame_iter = _iter_roi_frames_ffmpeg(
                        ffmpeg_bin, path_str, info, config, c_start_ms, c_end_ms, sample_fps, stop_event, use_hwaccel=False
                    )
        else:
            frame_iter = _iter_roi_frames_opencv(
                path_str, info, config, c_start_ms, c_end_ms, sample_fps, stop_event, pause_event
            )

        ev_mask: np.ndarray | None = None
        ev_best_roi: np.ndarray | None = None
        ev_best_sharp = -1.0
        ev_start_ms = c_start_ms
        ev_end_ms = c_start_ms

        def _flush(next_ms: int | None = None) -> None:
            nonlocal ev_mask, ev_best_roi, ev_best_sharp
            if ev_best_roi is None:
                ev_mask = None
                return
            final_end = next_ms if next_ms is not None else ev_end_ms
            if final_end <= ev_start_ms:
                final_end = ev_start_ms + max(50, int(round(1000.0 / sample_fps)))
            _safe_queue_put(event_queue, (ev_start_ms, final_end, ev_best_roi), stop_event, worker_error)
            ev_mask = None
            ev_best_roi = None
            ev_best_sharp = -1.0

        for _frame_idx, ts_ms, roi_bgr in frame_iter:
            if worker_error:
                break
            if stop_event is not None and stop_event.is_set():
                break
            while pause_event is not None and pause_event.is_set():
                if stop_event is not None and stop_event.is_set():
                    break
                time.sleep(0.1)
            if stop_event is not None and stop_event.is_set():
                break
            mask = build_subtitle_mask(roi_bgr)
            has_text = has_subtitle_like_content(mask)
            with stats_lock:
                stats.sampled_frames += 1
                stats.current_ms = max(stats.current_ms, ts_ms - chunks[0][0])
            if not has_text:
                if ev_best_roi is not None:
                    _flush(next_ms=ts_ms)
                    _safe_queue_put(event_queue, (ts_ms, ts_ms, None), stop_event, worker_error)
                with stats_lock:
                    stats.skipped_unchanged += 1
            elif ev_best_roi is None:
                ev_start_ms = ts_ms
                ev_end_ms = ts_ms
                ev_mask = mask
                ev_best_roi = roi_bgr
                ev_best_sharp = compute_sharpness(roi_bgr)
            else:
                if measure_mask_change(ev_mask, mask) < mask_diff_thr:
                    with stats_lock:
                        stats.skipped_unchanged += 1
                    ev_end_ms = ts_ms
                    sharp = compute_sharpness(roi_bgr)
                    if sharp > ev_best_sharp:
                        ev_best_sharp = sharp
                        ev_best_roi = roi_bgr
                else:
                    _flush(next_ms=ts_ms)
                    ev_start_ms = ts_ms
                    ev_end_ms = ts_ms
                    ev_mask = mask
                    ev_best_roi = roi_bgr
                    ev_best_sharp = compute_sharpness(roi_bgr)

            now = time.monotonic()
            if progress_cb is not None and (now - last_progress_time >= 0.25):
                with stats_lock:
                    if now - last_progress_time >= 0.25:
                        last_progress_time = now
                        stats.elapsed_sec = now - t0
                        progress_cb(stats)

        _flush()
        if checkpoint_path is not None:
            try:
                marker = chunk_dir / f"chunk_{chunk_idx:02d}.json"
                marker.write_text(
                    f'{{"chunk": {chunk_idx}, "start_ms": {c_start_ms}, "end_ms": {c_end_ms}, "done": true}}',
                    encoding="utf-8",
                )
            except Exception:
                pass

    ocr_threads = [
        threading.Thread(target=_make_ocr_worker(eng), daemon=True)
        for eng in ocr_workers
    ]
    for th in ocr_threads:
        th.start()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_chunk, i, cs, ce) for i, (cs, ce) in enumerate(chunks)]
            for fut in futs:
                fut.result()
    finally:
        _safe_queue_send_sentinels(event_queue, len(ocr_threads))
        for th in ocr_threads:
            th.join(timeout=300)
        stats.queue_depth = 0

    if worker_error:
        raise worker_error[0]

    with det_lock:
        detections.sort(key=lambda d: (d.timestamp_ms, 0 if d.text else 1))

    # Restrict overlap dedup strictly to the actual chunk boundary overlap windows!
    overlap_windows = [
        (chunks[i + 1][0] - 250, chunks[i][1] + 250)
        for i in range(len(chunks) - 1)
    ]
    deduped = _dedupe_overlap_detections(detections, overlap_windows=overlap_windows)

    segments = merge_detections(
        deduped,
        config,
        last_frame_ms=chunks[-1][1] if chunks else None,
    )
    _run_pass2_server_verify(
        segments,
        low_conf_rois,
        ocr_engine,
        config,
        stats,
        stop_event=stop_event,
        video_path=path_str,
        progress_cb=progress_cb,
    )
    low_conf_rois.clear()
    # Run post-OCR boundary refinement on idle CPU (zero contention with OCR workers!).
    _refine_segment_boundaries(
        path_str,
        segments,
        info,
        config,
        stats,
        max_steps=5,
        stop_event=stop_event,
        progress_cb=progress_cb,
    )
    stats.stage = ""
    stats.segments_found = len(segments)
    stats.flagged_count = sum(1 for s in segments if s.needs_review)
    stats.elapsed_sec = time.monotonic() - t0
    stats.decode_sec = max(0.0, stats.elapsed_sec - stats.refine_sec)
    if checkpoint_path is not None:
        save_session(checkpoint_path, video_path=path_str, config=config, segments=segments)
    if progress_cb is not None:
        progress_cb(stats)
    return segments, stats


def _extract_subtitles_native(
    *,
    path_str: str,
    info: VideoInfo,
    config: ExtractionConfig,
    ocr_engine: RapidOCREngine,
    ffmpeg_bin: str,
    chunks: list[tuple[int, int]],
    workers: int,
    sample_fps: float,
    mask_diff_thr: float,
    refine_max_steps: int,
    thumb_dir: Path | None,
    stats: ExtractionStats,
    ram_budget_mb: int,
    progress_cb: ProgressCallback | None,
    stop_event: threading.Event | None,
    pause_event: threading.Event | None,
    checkpoint_path: str | Path | None,
    checkpoint_interval_sec: float,
) -> tuple[list[SubtitleSegment], ExtractionStats]:
    """Native C++ multi-chunk FFmpeg decoder + mask scanner feeding Python OCR."""
    x1, y1, x2, y2 = config.roi.to_pixels(info.width, info.height)
    crop_w = min(info.width, max(16, x2 - x1))
    crop_h = min(info.height, max(16, y2 - y1))
    crop_x = max(0, min(x1, info.width - crop_w))
    crop_y = max(0, min(y1, info.height - crop_h))
    out_h = (
        config.target_roi_height
        if config.target_roi_height > 0 and crop_h > config.target_roi_height
        else crop_h
    )
    out_w = max(16, int(round(crop_w * (out_h / float(crop_h)))))
    out_w += out_w % 2
    out_h += out_h % 2

    hw_flags, hw_name = _hwaccel_args() if config.enhance_decoding else ([], "CPU")
    decode_label = hw_name if config.enhance_decoding else "CPU"
    ocr_label = getattr(ocr_engine, "active_provider_label", "CPU")
    stats.accel_label = f"{decode_label} + {ocr_label}" if (decode_label != "CPU" or ocr_label != "CPU") else "CPU"

    detections: list[RawDetection] = []
    det_lock = threading.Lock()
    stats_lock = threading.Lock()
    low_conf_rois: dict[int, bytes] = {}
    low_conf_bytes = 0
    max_low_conf_bytes = min(
        64 * 1024 * 1024,
        max(8 * 1024 * 1024, (ram_budget_mb // 32) * 1024 * 1024),
    )
    worker_error: list[BaseException] = []
    t0 = time.monotonic()

    using_gpu_ocr = bool(
        config.enhance_decoding
        and isinstance(ocr_engine, RapidOCREngine)
        and (ocr_engine.use_gpu_det or ocr_engine.use_gpu_rec)
    )
    ocr_workers: list[Any] = [ocr_engine]
    if (
        config.optimize_mode
        and len(chunks) > 1
        and not using_gpu_ocr
        and isinstance(ocr_engine, RapidOCREngine)
        and (os.cpu_count() or 2) >= 2
        and ram_budget_mb >= 1024
    ):
        ocr_workers = [
            RapidOCREngine(
                script_mode=config.script_mode,
                custom_rec_model_path=config.custom_rec_model_path,
                custom_rec_keys_path=config.custom_rec_keys_path,
                enhance_decoding=False,
                use_gpu_det=False,
                use_gpu_rec=False,
                intra_op_num_threads=1,
                text_score=ocr_engine.text_score,
            )
            for _ in range(2)
        ]

    with NativeEventStream(
        ffmpeg_bin=ffmpeg_bin,
        video_path=path_str,
        chunks=chunks,
        crop_x=crop_x,
        crop_y=crop_y,
        crop_w=crop_w,
        crop_h=crop_h,
        out_w=out_w,
        out_h=out_h,
        sample_fps=sample_fps,
        mask_diff_thr=mask_diff_thr,
        ram_budget_mb=ram_budget_mb,
        use_hwaccel=bool(config.enhance_decoding),
        hw_flags=hw_flags,
        hw_name=hw_name,
    ) as stream:

        def _make_consumer(worker_eng: Any) -> Callable[[], None]:
            def _run() -> None:
                nonlocal low_conf_bytes
                try:
                    while True:
                        if stop_event is not None and stop_event.is_set():
                            stream.request_stop()
                            break
                        if pause_event is not None and pause_event.is_set():
                            stream.set_paused(True)
                            time.sleep(0.08)
                            continue
                        stream.set_paused(False)
                        status, payload = stream.next_event(timeout_ms=100)
                        if status == "timeout":
                            continue
                        if status != "event" or payload is None:
                            break
                        _chunk_idx, ev_s, ev_e, roi_img = payload
                        if roi_img is None:
                            with det_lock:
                                detections.append(RawDetection(timestamp_ms=ev_s, text="", confidence=0.0))
                            continue

                        prep = preprocess_for_ocr(
                            roi_img,
                            target_height=config.target_roi_height,
                            enhance_contrast=config.enhance_contrast,
                            binarize=config.binarize,
                        )
                        t_ocr = time.monotonic()
                        res = _run_pass1_ocr(worker_eng, prep)
                        ocr_dt = time.monotonic() - t_ocr

                        cache_thr = 0.98 if config.accuracy_mode == "accurate" else 0.92
                        if (
                            res.text
                            and config.accuracy_mode != "fast"
                            and res.confidence < cache_thr
                            and len(low_conf_rois) < _MAX_LOW_CONF_CACHE
                            and low_conf_bytes < max_low_conf_bytes
                        ):
                            jpg = _encode_jpeg_bytes(prep)
                            if jpg is not None:
                                with det_lock:
                                    if low_conf_bytes + len(jpg) <= max_low_conf_bytes:
                                        low_conf_rois[ev_s] = jpg
                                        low_conf_bytes += len(jpg)

                        live_ocr_label = getattr(worker_eng, "active_provider_label", "CPU")
                        with stats_lock:
                            stats.ocr_sec += ocr_dt
                            stats.ocr_calls += 1
                            stats.accel_label = (
                                f"{decode_label} + {live_ocr_label}"
                                if decode_label != "CPU" or live_ocr_label != "CPU"
                                else "CPU"
                            )

                        if res.text and not is_hallucinated_non_cjk(res.text):
                            thumb_path = (
                                _save_thumbnail(roi_img, thumb_dir, ev_s)
                                if thumb_dir is not None
                                else None
                            )
                            with det_lock:
                                detections.append(
                                    RawDetection(
                                        timestamp_ms=ev_s,
                                        text=res.text,
                                        confidence=res.confidence,
                                        thumbnail_path=thumb_path,
                                        end_timestamp_ms=ev_e,
                                    )
                                )
                        else:
                            with det_lock:
                                detections.append(RawDetection(timestamp_ms=ev_s, text="", confidence=0.0))
                except BaseException as exc:
                    worker_error.append(exc)
                    stream.request_stop()

            return _run

        threads = [
            threading.Thread(target=_make_consumer(eng), daemon=True)
            for eng in ocr_workers
        ]
        for th in threads:
            th.start()

        last_checkpoint_time = time.monotonic()
        while any(th.is_alive() for th in threads):
            if stop_event is not None and stop_event.is_set():
                stream.request_stop()
            stream.set_paused(bool(pause_event is not None and pause_event.is_set()))
            prog = stream.get_progress()
            now = time.monotonic()
            if prog is not None:
                with stats_lock:
                    stats.current_ms = prog.current_ms
                    stats.sampled_frames = prog.sampled_frames
                    stats.skipped_unchanged = prog.skipped_unchanged
                    stats.queue_depth = prog.queue_depth
                    stats.ram_used_mb = prog.process_rss_mb
                    stats.ram_limit_mb = prog.budget_mb
                    stats.elapsed_sec = now - t0
                if progress_cb is not None:
                    progress_cb(stats)

            if (
                checkpoint_path is not None
                and checkpoint_interval_sec > 0
                and (now - last_checkpoint_time >= checkpoint_interval_sec)
            ):
                last_checkpoint_time = now
                with det_lock:
                    snap = sorted(detections, key=lambda d: (d.timestamp_ms, 0 if d.text else 1))
                partial_segments = merge_detections(
                    snap,
                    config,
                    last_frame_ms=chunks[0][0] + stats.current_ms,
                )
                save_session(
                    checkpoint_path,
                    video_path=path_str,
                    config=config,
                    segments=partial_segments,
                )
            time.sleep(0.12)

        for th in threads:
            th.join(timeout=300)

        prog = stream.get_progress()
        if prog is not None:
            stats.current_ms = prog.current_ms
            stats.sampled_frames = prog.sampled_frames
            stats.skipped_unchanged = prog.skipped_unchanged
            stats.queue_depth = 0
            stats.ram_used_mb = prog.process_rss_mb
            stats.ram_limit_mb = prog.budget_mb

    if worker_error:
        raise worker_error[0]

    with det_lock:
        detections.sort(key=lambda d: (d.timestamp_ms, 0 if d.text else 1))

    if len(chunks) > 1:
        overlap_windows = [
            (chunks[i + 1][0] - 250, chunks[i][1] + 250)
            for i in range(len(chunks) - 1)
        ]
        detections = _dedupe_overlap_detections(detections, overlap_windows=overlap_windows)

    segments = merge_detections(
        detections,
        config,
        last_frame_ms=chunks[-1][1] if chunks else None,
    )
    _run_pass2_server_verify(
        segments,
        low_conf_rois,
        ocr_engine,
        config,
        stats,
        stop_event=stop_event,
        video_path=path_str,
        progress_cb=progress_cb,
    )
    had_cache = len(low_conf_rois) > 100
    low_conf_rois.clear()
    if had_cache:
        gc.collect()

    frame_step = max(1, int(round(info.fps / sample_fps)))
    if config.refine_timestamps and frame_step > 1 and config.accuracy_mode != "fast":
        _refine_segment_boundaries(
            path_str,
            segments,
            info,
            config,
            stats,
            max_steps=refine_max_steps,
            stop_event=stop_event,
            progress_cb=progress_cb,
        )

    stats.stage = ""
    stats.segments_found = len(segments)
    stats.flagged_count = sum(1 for s in segments if s.needs_review)
    stats.elapsed_sec = time.monotonic() - t0
    stats.decode_sec = max(0.0, stats.elapsed_sec - stats.refine_sec)
    if checkpoint_path is not None:
        save_session(checkpoint_path, video_path=path_str, config=config, segments=segments)
    if progress_cb is not None:
        progress_cb(stats)
    return segments, stats
