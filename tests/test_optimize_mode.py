"""Tests for Optimize Mode worker selection, smart chunking, and config compatibility."""

from hardsub_extractor.models import (
    ExtractionConfig,
    ExtractionStats,
    RawDetection,
    ReviewStatus,
    SubtitleSegment,
)
from hardsub_extractor.ocr_engine import OCRResult, find_local_ocr_models
from hardsub_extractor.pipeline import (
    CHUNK_OVERLAP_MS,
    SHORT_VIDEO_THRESHOLD_MS,
    _dedupe_overlap_detections,
    _run_pass2_server_verify,
    build_video_chunks,
    resolve_optimize_workers,
)


def test_resolve_optimize_workers_short_video_uses_one() -> None:
    assert resolve_optimize_workers(44_000, "turbo", has_hw_decode=False, cpu_count=16) == 1
    assert resolve_optimize_workers(SHORT_VIDEO_THRESHOLD_MS - 1, "balanced", cpu_count=8) == 1


def test_resolve_optimize_workers_profiles() -> None:
    long_ms = 600_000  # 10 min
    assert resolve_optimize_workers(long_ms, "eco", cpu_count=16) == 1
    assert resolve_optimize_workers(long_ms, "balanced", cpu_count=2) == 1
    assert resolve_optimize_workers(long_ms, "balanced", cpu_count=4) == 2
    assert resolve_optimize_workers(long_ms, "balanced", cpu_count=12) == 2
    assert resolve_optimize_workers(long_ms, "turbo", has_hw_decode=False, cpu_count=8) == 4
    # Integrated/low-core hw decode stays capped at 2 to prevent single-decoder contention.
    assert resolve_optimize_workers(long_ms, "turbo", has_hw_decode=True, cpu_count=4) == 2


def test_build_video_chunks_with_overlap() -> None:
    chunks = build_video_chunks(0, 600_000, 3, overlap_ms=CHUNK_OVERLAP_MS)
    assert len(chunks) == 3
    assert chunks[0] == (0, 200_000 + CHUNK_OVERLAP_MS)
    assert chunks[1] == (200_000, 400_000 + CHUNK_OVERLAP_MS)
    assert chunks[2] == (400_000, 600_000)


def test_build_video_chunks_single_chunk() -> None:
    assert build_video_chunks(5_000, 49_000, 1) == [(5_000, 49_000)]


def test_extraction_config_optimize_defaults_and_roundtrip() -> None:
    legacy = ExtractionConfig.from_dict({"sample_fps": 2.0})
    assert legacy.optimize_mode is False
    assert legacy.optimize_profile == "balanced"

    cfg = ExtractionConfig(optimize_mode=True, optimize_profile="turbo")
    data = cfg.to_dict()
    assert data["optimize_mode"] is True
    assert data["optimize_profile"] == "turbo"
    rebuilt = ExtractionConfig.from_dict(data)
    assert rebuilt.optimize_mode is True
    assert rebuilt.optimize_profile == "turbo"


def test_dedupe_overlap_detections_merges_fuzzy_boundary() -> None:
    raw = [
        RawDetection(timestamp_ms=213500, text="蚁..", confidence=0.72, end_timestamp_ms=214000),
        RawDetection(timestamp_ms=214000, text="蝼蚁。", confidence=0.79, end_timestamp_ms=214066),
        RawDetection(timestamp_ms=214066, text="蚁.", confidence=0.70, end_timestamp_ms=214500),
        RawDetection(timestamp_ms=214500, text="蚁...", confidence=0.77, end_timestamp_ms=214566),
    ]
    out = _dedupe_overlap_detections(raw)
    assert len(out) == 1
    assert "蝼蚁" in out[0].text
    assert out[0].timestamp_ms == 213500
    assert out[0].end_timestamp_ms == 214566


def test_find_local_ocr_models_detects_ppocrv5() -> None:
    from pathlib import Path

    import pytest

    if not (Path("models/PP-OCRv5_mobile_rec.onnx").exists() and Path("models/ppocrv5_dict.txt").exists()):
        pytest.skip("Optional gitignored PP-OCRv5 models not present")
    mobile, server, dict_path = find_local_ocr_models()
    assert mobile is not None and mobile.endswith("PP-OCRv5_mobile_rec.onnx")
    assert server is not None and server.endswith("PP-OCRv5_server_rec.onnx")
    assert dict_path is not None and dict_path.endswith("ppocrv5_dict.txt")


def test_pass2_server_verify_upgrades_and_coalesces() -> None:
    import numpy as np

    class _FakeEngine:
        def has_server_fallback(self) -> bool:
            return True

        def verify_with_server(self, _img):
            return OCRResult(text="蝼蚁。", confidence=0.84)

    segs = [
        SubtitleSegment(
            index=1,
            start_ms=213500,
            end_ms=214066,
            text="缕蚁",
            confidence=0.69,
            status=ReviewStatus.NEEDS_REVIEW,
            reasons=["Low confidence (0.69 < 0.80)"],
        ),
        SubtitleSegment(
            index=2,
            start_ms=214066,
            end_ms=214566,
            text="蚁.",
            confidence=0.70,
            status=ReviewStatus.NEEDS_REVIEW,
            reasons=["Low confidence (0.70 < 0.80)"],
        ),
        SubtitleSegment(
            index=3,
            start_ms=220566,
            end_ms=221566,
            text="既然相遇",
            confidence=0.98,
            status=ReviewStatus.APPROVED,
            reasons=[],
        ),
    ]
    rois = {
        213500: np.zeros((32, 128, 3), dtype=np.uint8),
        214066: np.zeros((32, 128, 3), dtype=np.uint8),
    }
    stats = ExtractionStats()
    cfg = ExtractionConfig(confidence_threshold=0.80, min_duration_ms=350)
    _run_pass2_server_verify(segs, rois, _FakeEngine(), cfg, stats)
    assert stats.pass2_calls == 2
    assert len(segs) == 2
    assert segs[0].text == "蝼蚁。"
    assert segs[0].start_ms == 213500
    assert segs[0].end_ms == 214566
    assert segs[0].status == ReviewStatus.APPROVED
    assert segs[1].text == "既然相遇"


def test_build_video_chunks_snaps_to_sampling_grid() -> None:
    # 425133ms (7m05s) split into 2 chunks at 2.0fps (step_ms=500) must NOT drift +66ms!
    chunks = build_video_chunks(0, 425_133, 2, overlap_ms=2500, step_ms=500)
    assert len(chunks) == 2
    assert chunks[0][0] == 0
    assert chunks[1][0] % 500 == 0


def test_scoped_overlap_dedupe_keeps_distinct_lines_outside_window() -> None:
    raw = [
        RawDetection(timestamp_ms=10_000, text="不", confidence=0.95, end_timestamp_ms=10_500),
        RawDetection(timestamp_ms=10_600, text="不要啊", confidence=0.95, end_timestamp_ms=11_500),
    ]
    # Outside overlap window [210_000, 215_000] -> MUST remain 2 separate lines!
    out = _dedupe_overlap_detections(raw, overlap_windows=[(210_000, 215_000)])
    assert len(out) == 2


def test_safe_queue_put_aborts_on_worker_error() -> None:
    import queue

    from hardsub_extractor.pipeline import _safe_queue_put

    q: queue.Queue = queue.Queue(maxsize=1)
    q.put("full")
    worker_error = [RuntimeError("boom")]
    assert _safe_queue_put(q, "next", None, worker_error) is False


def test_extraction_config_from_dict_ignores_unknown_keys() -> None:
    cfg = ExtractionConfig.from_dict({"sample_fps": 1.5, "future_field": 123, "script_mode": "invalid"})
    assert cfg.sample_fps == 1.5
    assert cfg.script_mode.value == "auto"
