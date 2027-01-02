"""Tests for the Phase 1 C++ native engine, RAM Governor, and Python parity."""

from __future__ import annotations

import threading

import cv2
import numpy as np

from hardsub_extractor.models import ExtractionConfig, ROIRect
from hardsub_extractor.native_bridge import (
    NativeGLCompositor,
    clamp_ram_budget_mb,
    get_memory_stats,
    is_native_available,
    native_build_subtitle_mask,
    native_composite_masks_bgr,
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


def test_phase2_cpp_and_glsl_shader_compositor() -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
    from PySide6.QtWidgets import QApplication

    from hardsub_extractor.effect_plugins import get_effect_plugin
    from hardsub_extractor.video_editor import BlurMask

    # 1. Verify gaussian_blur plugin exports GLSL fragment shader
    plugin = get_effect_plugin("gaussian_blur")
    assert plugin is not None
    assert "#version 330 core" in plugin.glsl_fragment

    # 2. Verify C++ CPU compositor blurs inside active mask & leaves outside pixels untouched
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[50:90, 20:140] = 255
    frame[60:80, 60:100] = 0
    masks = [
        BlurMask(
            x=0.125,
            y=0.416,
            w=0.75,
            h=0.333,
            has_blur=True,
            blur_sigma=10.0,
            feather=4,
            opacity=1.0,
            start_ms=0,
            end_ms=5000,
        )
    ]
    comp = native_composite_masks_bgr(frame, masks, 1000)
    assert comp is not None
    assert int(comp[70, 80, 0]) > 0  # black square center blurred toward white neighbors
    assert int(comp[10, 10, 0]) == 0  # outside mask untouched

    # 3. Verify real OpenGL 3.3 Core GLSL shader compilation, upload, and FBO render
    app = QApplication.instance() or QApplication([])
    assert app is not None
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
    ctx = QOpenGLContext()
    ctx.setFormat(fmt)
    if not ctx.create():
        return
    surf = QOffscreenSurface()
    surf.setFormat(ctx.format())
    surf.create()
    if not ctx.makeCurrent(surf):
        return
    try:
        gl_comp = NativeGLCompositor()
        try:
            assert gl_comp.ready is True, gl_comp.last_error
            custom_frag = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
void main() { fragColor = vec4(1.0 - texture(u_tex, v_uv).rgb, 1.0); }
"""
            assert gl_comp.compile_effect("invert_test", custom_frag) is True
            assert gl_comp.upload_frame(frame) is True
            assert gl_comp.render(
                target_fbo=0, vp_x=0, vp_y=0, vp_w=160, vp_h=120, masks=masks, time_ms=1000
            ) is True
        finally:
            gl_comp.close()
    finally:
        ctx.doneCurrent()
        _ = Qt.WidgetAttribute.WA_DontShowOnScreen
