"""Unit tests for subtitle merging, fuzzy dedup, and review flagging."""

from hardsub_extractor.models import ExtractionConfig, RawDetection, ReviewStatus
from hardsub_extractor.postprocess import merge_detections


def test_merge_identical_and_slightly_jittery_chinese():
    cfg = ExtractionConfig(sample_fps=2.0, confidence_threshold=0.85, similarity_threshold=80.0)
    dets = [
        RawDetection(timestamp_ms=0, text="你好世界", confidence=0.92),
        RawDetection(timestamp_ms=500, text="你好世界", confidence=0.95),
        RawDetection(timestamp_ms=1000, text="你好世界。", confidence=0.88),
        RawDetection(timestamp_ms=1500, text="", confidence=0.0),
        RawDetection(timestamp_ms=2000, text="歡迎光臨", confidence=0.91),
        RawDetection(timestamp_ms=2500, text="歡迎光臨", confidence=0.93),
    ]
    segs = merge_detections(dets, cfg, last_frame_ms=3000)
    assert len(segs) == 2
    assert segs[0].text == "你好世界"
    assert segs[0].start_ms == 0
    assert segs[0].end_ms == 1500
    assert segs[0].status == ReviewStatus.APPROVED
    assert segs[1].text == "歡迎光臨"
    assert segs[1].start_ms == 2000
    assert segs[1].end_ms == 3000
    assert segs[1].status == ReviewStatus.APPROVED


def test_low_confidence_and_noise_flagged():
    cfg = ExtractionConfig(sample_fps=2.0, confidence_threshold=0.85)
    dets = [
        RawDetection(timestamp_ms=0, text="模糊字幕", confidence=0.62),
        RawDetection(timestamp_ms=500, text="---", confidence=0.99),
    ]
    segs = merge_detections(dets, cfg, last_frame_ms=1000)
    assert len(segs) == 2
    assert segs[0].status == ReviewStatus.NEEDS_REVIEW
    assert any("Low confidence" in r for r in segs[0].reasons)
    assert segs[1].status == ReviewStatus.NEEDS_REVIEW
    assert any("noisy" in r.lower() for r in segs[1].reasons)
