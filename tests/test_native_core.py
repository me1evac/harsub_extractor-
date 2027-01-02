"""Tests for the Phase 1 C++ native engine, RAM Governor, and Python parity."""

from __future__ import annotations

import threading

import cv2
import numpy as np

from hardsub_extractor.models import ExtractionConfig, ROIRect
from hardsub_extractor.native_bridge import (
    clamp_ram_budget_mb,
    get_memory_stats,
    is_native_available,
    native_build_subtitle_mask,
    native_compute_sharpness,
    native_has_subtitle_like_content,
    native_measure_mask_change,
    native_measure_mask_change_stable,
)
from hardsub_extractor.ocr_engine import OCRResult
from hardsub_extractor.pipeline import extract_subtitles


def test_ram_governor_enforces_fifty_percent_ceiling() -> None:
    stats = get_memory_stats(0)
    assert stats.total_phys_mb >= 1024
    expected_cap = max(512, stats.total_phys_mb // 2)
    assert stats.max_allowed_cap_mb == expected_cap
    # Default budget stays <= 2048 MB and <= 50% physical RAM
    assert 512 <= stats.budget_mb <= min(2048, expected_cap)

    # Requesting 99999 MB is clamped strictly to 50% of physical RAM
    assert clamp_ram_budget_mb(999_999) == expected_cap
    # Requesting tiny 64 MB is clamped safely up to 512 MB floor
    assert clamp_ram_budget_mb(64) == 512


def test_native_mask_and_sharpness_parity() -> None:
    assert is_native_available()

    rng = np.random.default_rng(123)
    roi = rng.integers(30, 120, size=(120, 640, 3), dtype=np.uint8)
    # Draw outlined white Chinese-like subtitle band + yellow outlined accent
    roi[40:78, 120:520] = (15, 15, 15)
    roi[45:72, 130:510] = (252, 252, 252)
    roi[82:98, 220:420] = (10, 10, 10)
    roi[85:95, 225:415] = (30, 235, 240)

    c_mask = native_build_subtitle_mask(roi)
    assert c_mask is not None
    assert c_mask.shape[0] == 48
    assert native_has_subtitle_like_content(c_mask) is True

    # Identical mask has 0% diff
    assert native_measure_mask_change(c_mask, c_mask) == 0.0
    assert native_measure_mask_change_stable(c_mask, c_mask) == 0.0

    # Shifted blank mask has 100% diff
    blank = np.zeros_like(c_mask)
    assert native_has_subtitle_like_content(blank) is False
    assert native_measure_mask_change(blank, c_mask) == 100.0

    # Sharpness of crisp frame must exceed Gaussian-blurred frame
    blurred = cv2.GaussianBlur(roi, (9, 9), 2.5)
    sharp_c = native_compute_sharpness(roi)
    blur_c = native_compute_sharpness(blurred)
    assert sharp_c is not None and blur_c is not None
    assert sharp_c > blur_c * 2.0


def test_native_stream_cancellation_and_stats(tmp_path) -> None:
    video_path = str(tmp_path / "native_stream_test.mp4")
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (320, 120))
    assert writer.isOpened()
    for i in range(96):  # 4 seconds
        frame = np.zeros((120, 320, 3), dtype=np.uint8)
        if 12 <= i < 48:
            frame[78:112, 30:290] = 0
            frame[84:106, 40:280] = 255
        writer.write(frame)
    writer.release()

    class _DummyOCR:
        def recognize(self, image_bgr: np.ndarray) -> OCRResult:
            return OCRResult(text="测试字幕", confidence=0.95)

    cfg = ExtractionConfig(
        sample_fps=2.0,
        roi=ROIRect(x=0.0, y=0.6, w=1.0, h=0.4),
        save_thumbnails=False,
        max_ram_mb=99_999,  # intentionally huge to verify clamping
    )
    segs, stats = extract_subtitles(video_path, cfg, ocr_engine=_DummyOCR(), prefer_ffmpeg=True)
    assert stats.native_core is True
    assert stats.ram_limit_mb == clamp_ram_budget_mb(99_999)
    assert len(segs) >= 1

    # Immediate stop_event cancellation must return promptly without hanging FFmpeg
    stop_ev = threading.Event()
    stop_ev.set()
    segs2, _ = extract_subtitles(
        video_path, cfg, ocr_engine=_DummyOCR(), stop_event=stop_ev, prefer_ffmpeg=True
    )
    assert segs2 == []


def test_ctypes_ffi_fuzz_noncontiguous_and_edge_shapes() -> None:
    """Property/FFI fuzz Python->C++ native_bridge across edge & non-contiguous arrays."""
    rng = np.random.default_rng(999)
    for idx in range(250):
        w = int(rng.integers(1, 320))
        h = int(rng.integers(1, 120))
        raw = rng.integers(0, 256, size=(w, h, 3), dtype=np.uint8)
        # Alternate between transposed non-contiguous view and standard C-contiguous ROI
        roi = raw.transpose(1, 0, 2) if (idx % 2 == 0) else raw[: max(1, h // 2), : max(1, w // 2), :]
        if roi.ndim != 3 or roi.shape[2] != 3 or roi.size == 0:
            continue
        mask = native_build_subtitle_mask(roi)
        assert mask is not None and mask.shape[0] == 48
        _ = native_has_subtitle_like_content(mask, min_ratio=float("nan"))
        sharp = native_compute_sharpness(roi)
        assert sharp is not None and np.isfinite(sharp) and sharp >= 0.0
