"""End-to-end tests for ±1-frame binary-search timestamp refinement."""

import cv2
import numpy as np

from hardsub_extractor.models import ExtractionConfig, ROIRect
from hardsub_extractor.ocr_engine import OCRResult
from hardsub_extractor.pipeline import extract_subtitles


class _FakeOCREngine:
    """Identifies three distinct bright bar patterns drawn on synthetic frames."""

    def recognize(self, image_bgr: np.ndarray) -> OCRResult:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        # Check which horizontal segment has white pixels
        left = np.mean(gray[:, : w // 3])
        mid = np.mean(gray[:, w // 3 : 2 * w // 3])
        right = np.mean(gray[:, 2 * w // 3 :])
        scores = [("第一句", left), ("第二句", mid), ("第三句", right)]
        label, val = max(scores, key=lambda kv: kv[1])
        if val < 10:
            return OCRResult(text="", confidence=0.0)
        return OCRResult(text=label, confidence=0.96)


def _make_test_video(path: str, fps: float = 30.0, total_frames: int = 160) -> None:
    writer = cv2.VideoWriter(
        path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (320, 120),
    )
    assert writer.isOpened()
    for i in range(total_frames):
        frame = np.zeros((120, 320, 3), dtype=np.uint8)
        if 23 <= i < 52:
            # Subtitle 1: [767ms, 1733ms)
            frame[80:110, 15:95] = 255
        elif 79 <= i < 113:
            # Subtitle 2: [2633ms, 3767ms)
            frame[80:110, 120:200] = 255
        elif 113 <= i < 142:
            # Subtitle 3: [3767ms, 4733ms) — direct switch with NO blank gap
            frame[80:110, 225:305] = 255
        writer.write(frame)
    writer.release()


def test_binary_search_refinement_hits_within_one_frame(tmp_path):
    video_path = str(tmp_path / "timing_test.mp4")
    _make_test_video(video_path, fps=30.0, total_frames=160)

    # Sample at only 1.0 FPS (every 1000ms) -> coarse timestamps would be off by up to ~770ms!
    cfg_refined = ExtractionConfig(
        sample_fps=1.0,
        change_threshold=3.0,
        roi=ROIRect(x=0.0, y=0.6, w=1.0, h=0.4),
        save_thumbnails=False,
        refine_timestamps=True,
    )
    cfg_coarse = ExtractionConfig(
        sample_fps=1.0,
        change_threshold=3.0,
        roi=ROIRect(x=0.0, y=0.6, w=1.0, h=0.4),
        save_thumbnails=False,
        refine_timestamps=False,
    )

    segs_refined, stats_r = extract_subtitles(video_path, cfg_refined, ocr_engine=_FakeOCREngine())
    segs_coarse, stats_c = extract_subtitles(video_path, cfg_coarse, ocr_engine=_FakeOCREngine())

    assert len(segs_refined) == 3
    assert stats_r.ocr_calls == stats_c.ocr_calls  # ZERO extra OCR calls!

    expected = [
        ("第一句", round(23 / 30 * 1000), round(52 / 30 * 1000)),
        ("第二句", round(79 / 30 * 1000), round(113 / 30 * 1000)),
        ("第三句", round(113 / 30 * 1000), round(142 / 30 * 1000)),
    ]
    one_frame_ms = 35  # 33.33ms at 30 fps

    max_err_refined = 0
    for seg, (txt, exp_s, exp_e) in zip(segs_refined, expected, strict=True):
        assert seg.text == txt
        err_s = abs(seg.start_ms - exp_s)
        err_e = abs(seg.end_ms - exp_e)
        max_err_refined = max(max_err_refined, err_s, err_e)
        assert err_s <= one_frame_ms, f"{txt} start {seg.start_ms} != {exp_s}"
        assert err_e <= one_frame_ms, f"{txt} end {seg.end_ms} != {exp_e}"

    # Verify strict improvement over coarse sampling
    max_err_coarse = 0
    for seg, (_, exp_s, exp_e) in zip(segs_coarse, expected, strict=True):
        max_err_coarse = max(max_err_coarse, abs(seg.start_ms - exp_s), abs(seg.end_ms - exp_e))
    assert max_err_refined < max_err_coarse
    print(f"Max error refined: {max_err_refined}ms vs coarse: {max_err_coarse}ms")
