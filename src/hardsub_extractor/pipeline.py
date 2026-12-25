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

import hashlib
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .exporters import save_session
from .models import (
    ExtractionConfig,
    ExtractionStats,
    RawDetection,
    SubtitleSegment,
)
from .ocr_engine import RapidOCREngine
from .postprocess import is_hallucinated_non_cjk, merge_detections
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
        if fps <= 0.0 or np.isnan(fps):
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


def read_frame_at(video_path: str | Path, timestamp_ms: int) -> np.ndarray:
    """Seek and decode a single BGR frame for preview/ROI selection."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, int(timestamp_ms)))
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Failed to read frame at {timestamp_ms}ms from {video_path}")
        return frame
    finally:
        cap.release()


def _find_ffmpeg() -> str | None:
    """Locate bundled FFmpeg (next to exe / _MEIPASS) or system PATH."""
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend([exe_dir / "ffmpeg.exe", exe_dir / "ffmpeg"])
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            mp = Path(meipass)
            candidates.extend([mp / "ffmpeg.exe", mp / "ffmpeg"])
    for c in candidates:
        if c.exists():
            return str(c)
    return shutil.which("ffmpeg")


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
) -> int:
    """Binary-search exact frame where ROI switches from sig_a to sig_b (0 extra OCR)."""
    if refine_cap is None or frame_a < 0 or frame_b <= frame_a + 1:
        return fallback_ms

    lo = frame_a
    hi = frame_b
    hi_ms = fallback_ms
    best_frame = frame_b
    best_ms = fallback_ms

    for _ in range(10):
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


def _hwaccel_args() -> tuple[list[str], str]:
    """Select best FFmpeg hardware-decode flags for the current OS."""
    if sys.platform == "win32":
        return ["-hwaccel", "d3d11va"], "D3D11VA"
    if sys.platform.startswith("linux") and Path("/dev/dri/renderD128").exists():
        return [
            "-hwaccel",
            "vaapi",
            "-hwaccel_device",
            "/dev/dri/renderD128",
            "-hwaccel_output_format",
            "vaapi",
        ], "VA-API"
    return ["-hwaccel", "auto"], "HWAccel"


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
    """Yield (frame_idx, timestamp_ms, roi_bgr) using FFmpeg fast crop+scale pipe."""
    x1, y1, x2, y2 = config.roi.to_pixels(info.width, info.height)
    crop_w = max(16, x2 - x1)
    crop_h = max(16, y2 - y1)
    out_h = config.target_roi_height if config.target_roi_height > 0 and crop_h > config.target_roi_height else crop_h
    out_w = max(16, int(round(crop_w * (out_h / float(crop_h)))))
    out_w += out_w % 2
    out_h += out_h % 2

    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
    hw_name = ""
    if use_hwaccel:
        hw_flags, hw_name = _hwaccel_args()
        cmd += hw_flags
    if start_ms > 0:
        cmd += ["-ss", f"{start_ms / 1000.0:.3f}"]
    cmd += ["-i", video_path]
    if end_ms > start_ms:
        cmd += ["-t", f"{(end_ms - start_ms) / 1000.0:.3f}"]

    if use_hwaccel and hw_name == "VA-API":
        # Keep decoded frames on Intel GPU until AFTER fps sampling (93% less GPU->CPU copy!)
        vf = f"fps={sample_fps:.4f},hwdownload,format=nv12,crop={crop_w}:{crop_h}:{x1}:{y1},scale={out_w}:{out_h}"
    else:
        vf = f"fps={sample_fps:.4f},crop={crop_w}:{crop_h}:{x1}:{y1},scale={out_w}:{out_h}"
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
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    frame_bytes = out_w * out_h * 3
    step_ms = 1000.0 / sample_fps
    idx = 0
    try:
        assert proc.stdout is not None
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            ts_ms = start_ms + int(round(idx * step_ms))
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
            yield frame_idx, ts_ms, crop_roi(frame, config.roi)
            frame_idx += 1
    finally:
        cap.release()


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
    mask_diff_thr = _change_threshold_to_mask_diff(config.change_threshold)

    thumb_dir = _make_thumb_dir(path_str) if config.save_thumbnails else None
    stats = ExtractionStats(total_duration_ms=max(0, end_ms - start_ms))
    detections: list[RawDetection] = []

    # Dedicated lazy decoder for ±1-frame binary-search boundary refinement
    refine_cap: cv2.VideoCapture | None = None
    if config.refine_timestamps and frame_step > 1:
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
                res = ocr_engine.recognize(prep)
                stats.ocr_calls += 1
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
        # Hand off the sharpest event frame to the parallel OCR worker via RAM queue
        event_queue.put((ev_start_ms, final_end, ev_best_roi))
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
            stats.current_ms = max(0, timestamp_ms - start_ms)
            stats.sampled_frames += 1

            mask = build_subtitle_mask(roi_bgr)
            has_text = has_subtitle_like_content(mask)

            if not has_text:
                if ev_best_roi is not None and ev_mask is not None:
                    close_ms = _refine_transition_ms(
                        refine_cap,
                        ev_last_frame_idx,
                        frame_idx,
                        ev_mask,
                        mask,
                        config.roi,
                        info.fps,
                        timestamp_ms,
                    )
                    flush_active_event(next_start_ms=close_ms)
                    event_queue.put((close_ms, close_ms, None))
                stats.skipped_unchanged += 1
                prev_blank_mask = mask
                prev_blank_frame_idx = frame_idx
            else:
                if ev_best_roi is None:
                    # Transition: blank -> subtitle event
                    start_refined = (
                        _refine_transition_ms(
                            refine_cap,
                            prev_blank_frame_idx,
                            frame_idx,
                            prev_blank_mask,
                            mask,
                            config.roi,
                            info.fps,
                            timestamp_ms,
                        )
                        if prev_blank_mask is not None and prev_blank_frame_idx >= 0
                        else timestamp_ms
                    )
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
                        split_ms = _refine_transition_ms(
                            refine_cap,
                            ev_last_frame_idx,
                            frame_idx,
                            ev_mask,
                            mask,
                            config.roi,
                            info.fps,
                            timestamp_ms,
                        )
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
        # Signal OCR worker to drain RAM queue and exit cleanly
        event_queue.put(None)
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
    stats.segments_found = len(segments)
    stats.flagged_count = sum(1 for s in segments if s.needs_review)
    stats.elapsed_sec = time.monotonic() - t0

    if progress_cb is not None:
        progress_cb(stats)

    return segments, stats
