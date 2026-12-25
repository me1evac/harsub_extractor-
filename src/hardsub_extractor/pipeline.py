"""Streaming video extraction pipeline designed for long clips on low-end CPUs."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable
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
from .postprocess import merge_detections
from .preprocessing import (
    compute_diff_signature,
    crop_roi,
    is_likely_blank,
    measure_change,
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
            # Fallback to frame 0 if seeking past end
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Failed to read frame at {timestamp_ms}ms from {video_path}")
        return frame
    finally:
        cap.release()


def _make_thumb_dir(video_path: str) -> Path:
    digest = hashlib.sha1(video_path.encode("utf-8", errors="ignore")).hexdigest()[:10]
    thumb_dir = Path.cwd() / ".hardsub_cache" / f"thumbs_{digest}"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    return thumb_dir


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
        # Guard against OpenCV backends that return 0 for every frame or slight jitter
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
    """Binary-search the exact frame where the ROI switches from sig_a to sig_b.

    Uses only grayscale ROI diffing (zero extra OCR calls).
    For a 30fps video sampled at 2fps (step=15), this probes at most ~4 frames
    and improves timestamp precision from ±500ms to ±1 frame (~33ms).
    """
    if refine_cap is None or frame_a < 0 or frame_b <= frame_a + 1:
        return fallback_ms

    lo = frame_a
    hi = frame_b
    hi_ms = fallback_ms
    best_frame = frame_b
    best_ms = fallback_ms

    # Bound iterations defensively for extreme steps
    max_iters = 10
    iters = 0
    while hi - lo > 1 and iters < max_iters:
        iters += 1
        mid = (lo + hi) // 2
        refine_cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ok, frame = refine_cap.read()
        if not ok or frame is None:
            break
        mid_ms = _safe_frame_timestamp_ms(refine_cap, mid, fps)
        mid_sig = compute_diff_signature(crop_roi(frame, roi))
        dist_a = measure_change(sig_a, mid_sig)
        dist_b = measure_change(sig_b, mid_sig)

        # Midpoint classifier: if mid is closer to (or equal to) the new state B,
        # the subtitle transition happened at or before `mid`.
        if dist_b <= dist_a:
            hi = mid
            hi_ms = mid_ms
            best_frame = mid
            best_ms = mid_ms
        else:
            lo = mid

    if best_frame == frame_b:
        return hi_ms
    return best_ms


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
) -> tuple[list[SubtitleSegment], ExtractionStats]:
    """Extract subtitle segments from a video file using streaming frame sampling.

    - Uses `cap.grab()` to skip non-sampled frames cheaply.
    - Crops to ROI first and runs fast grayscale change detection to skip RapidOCR
      whenever the subtitle strip hasn't changed.
    - Stores tiny JPEG thumbnails on disk only for OCR'd frames so RAM stays low.
    """
    path_str = str(video_path)
    info = inspect_video(path_str)
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {path_str}")

    if ocr_engine is None:
        ocr_engine = RapidOCREngine(
            script_mode=config.script_mode,
            custom_rec_model_path=config.custom_rec_model_path,
            custom_rec_keys_path=config.custom_rec_keys_path,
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
    start_frame = int(round((start_ms / 1000.0) * info.fps))
    end_frame = int(round((end_ms / 1000.0) * info.fps)) if end_ms > 0 else info.frame_count

    thumb_dir = _make_thumb_dir(path_str) if config.save_thumbnails else None

    stats = ExtractionStats(total_duration_ms=max(0, end_ms - start_ms))
    detections: list[RawDetection] = []
    prev_sig: np.ndarray | None = None
    prev_frame_idx = -1
    last_valid_ms = -1
    last_ocr_text = ""
    last_ocr_conf = 0.0
    last_thumb_path: str | None = None
    last_progress_time = 0.0
    last_checkpoint_time = time.monotonic()
    t0 = time.monotonic()

    # Dedicated lazy decoder for ±1-frame binary-search boundary refinement
    refine_cap: cv2.VideoCapture | None = None
    if config.refine_timestamps and frame_step > 1:
        rc = cv2.VideoCapture(path_str)
        if rc.isOpened():
            refine_cap = rc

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

            # Cheaply skip intermediate frames without decoding pixel data
            if (frame_idx - start_frame) % frame_step != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            timestamp_ms = _safe_frame_timestamp_ms(cap, frame_idx, info.fps, last_valid_ms)
            last_valid_ms = timestamp_ms
            stats.current_ms = max(0, timestamp_ms - start_ms)
            stats.sampled_frames += 1

            roi_bgr = crop_roi(frame, config.roi)
            sig = compute_diff_signature(roi_bgr)

            if is_likely_blank(sig):
                # Refine exact disappearance frame (text -> blank)
                close_ms = timestamp_ms
                if (
                    last_ocr_text
                    and prev_sig is not None
                    and prev_frame_idx >= 0
                    and refine_cap is not None
                ):
                    close_ms = _refine_transition_ms(
                        refine_cap,
                        prev_frame_idx,
                        frame_idx,
                        prev_sig,
                        sig,
                        config.roi,
                        info.fps,
                        timestamp_ms,
                    )
                prev_sig = sig
                prev_frame_idx = frame_idx
                last_ocr_text = ""
                last_ocr_conf = 0.0
                last_thumb_path = None
                stats.skipped_unchanged += 1
                detections.append(RawDetection(timestamp_ms=close_ms, text="", confidence=0.0))
            else:
                diff_score = measure_change(prev_sig, sig)
                if prev_sig is not None and diff_score < config.change_threshold:
                    # ROI unchanged: reuse previous OCR output without calling RapidOCR
                    stats.skipped_unchanged += 1
                    detections.append(
                        RawDetection(
                            timestamp_ms=timestamp_ms,
                            text=last_ocr_text,
                            confidence=last_ocr_conf,
                            thumbnail_path=last_thumb_path,
                        )
                    )
                    prev_frame_idx = frame_idx
                else:
                    # Refine exact appearance/switch frame (prev_sig -> sig) with 0 extra OCR
                    refined_ms = timestamp_ms
                    if prev_sig is not None and prev_frame_idx >= 0 and refine_cap is not None:
                        refined_ms = _refine_transition_ms(
                            refine_cap,
                            prev_frame_idx,
                            frame_idx,
                            prev_sig,
                            sig,
                            config.roi,
                            info.fps,
                            timestamp_ms,
                        )
                    prev_sig = sig
                    prev_frame_idx = frame_idx
                    prep = preprocess_for_ocr(
                        roi_bgr,
                        target_height=config.target_roi_height,
                        enhance_contrast=config.enhance_contrast,
                        binarize=config.binarize,
                    )
                    res = ocr_engine.recognize(prep)
                    stats.ocr_calls += 1
                    last_ocr_text = res.text
                    last_ocr_conf = res.confidence
                    if thumb_dir is not None and res.text:
                        last_thumb_path = _save_thumbnail(roi_bgr, thumb_dir, refined_ms)
                    else:
                        last_thumb_path = None
                    detections.append(
                        RawDetection(
                            timestamp_ms=refined_ms,
                            text=res.text,
                            confidence=res.confidence,
                            thumbnail_path=last_thumb_path,
                        )
                    )

            frame_idx += 1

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
                partial_segments = merge_detections(
                    detections, config, last_frame_ms=timestamp_ms
                )
                save_session(
                    checkpoint_path,
                    video_path=path_str,
                    config=config,
                    segments=partial_segments,
                )
    finally:
        cap.release()
        if refine_cap is not None:
            refine_cap.release()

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
