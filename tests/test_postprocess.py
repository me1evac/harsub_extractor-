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


def test_clean_subtitle_text_chinese_and_mixed():
    from hardsub_extractor.postprocess import clean_subtitle_text

    assert clean_subtitle_text("蝼蚁..") == "蝼蚁…"
    assert clean_subtitle_text("蝼蚁....") == "蝼蚁…"
    assert clean_subtitle_text("你好世界.") == "你好世界"
    assert clean_subtitle_text("你好。。!!") == "你好。!!"
    # Preserve normal English periods/abbreviations
    assert clean_subtitle_text("Dr. Smith.") == "Dr. Smith."
    assert clean_subtitle_text("  我们人族讲究入土为安  ") == "我们人族讲究入土为安"


def test_fuzzy_merge_bridges_short_blank_gap_and_ignores_punct():
    cfg = ExtractionConfig(sample_fps=2.0, confidence_threshold=0.80, merge_gap_ms=600)
    dets = [
        RawDetection(timestamp_ms=0, text="蝼蚁..", confidence=0.72),
        RawDetection(timestamp_ms=500, text="", confidence=0.0),  # 1 glitched blank frame (500ms gap)
        RawDetection(timestamp_ms=1000, text="蝼蚁", confidence=0.79),
    ]
    segs = merge_detections(dets, cfg, last_frame_ms=1500)
    assert len(segs) == 1
    assert segs[0].start_ms == 0
    assert segs[0].end_ms == 1500
    assert segs[0].text == "蝼蚁"
    assert segs[0].status == ReviewStatus.NEEDS_REVIEW


def test_adaptive_threshold_short_vs_long_chinese():
    cfg = ExtractionConfig(
        sample_fps=2.0,
        similarity_threshold=84.0,
        similarity_threshold_long=80.0,
        confidence_threshold=0.80,
    )
    # Short 5-char line with 1 different char (80% match) MUST stay separate under 84%!
    short_dets = [
        RawDetection(timestamp_ms=0, text="你吃饭了吗", confidence=0.95),
        RawDetection(timestamp_ms=500, text="我吃饭了吗", confidence=0.95),
    ]
    short_segs = merge_detections(short_dets, cfg, last_frame_ms=1000)
    assert len(short_segs) == 2

    # Longer 6-char line with 1 OCR typo (~83.3% match) SHOULD merge under 80%!
    long_dets = [
        RawDetection(timestamp_ms=0, text="我们人族讲究入土", confidence=0.95),
        RawDetection(timestamp_ms=500, text="我们人族讲究入士", confidence=0.90),
    ]
    long_segs = merge_detections(long_dets, cfg, last_frame_ms=1000)
    assert len(long_segs) == 1
    assert long_segs[0].text == "我们人族讲究入土"


def test_two_tier_confidence_filter():
    cfg = ExtractionConfig(
        sample_fps=2.0,
        confidence_threshold=0.80,
        hard_drop_confidence=0.40,
    )
    dets = [
        RawDetection(timestamp_ms=0, text="垃圾噪点", confidence=0.25),      # < 0.40 -> hard dropped
        RawDetection(timestamp_ms=500, text="蝼蚁。", confidence=0.72),      # 0.40..0.80 -> flagged
        RawDetection(timestamp_ms=1500, text="既然相遇", confidence=0.98),   # >= 0.80 -> approved
    ]
    segs = merge_detections(dets, cfg, last_frame_ms=2000)
    assert len(segs) == 2
    assert segs[0].text == "蝼蚁。"
    assert segs[0].status == ReviewStatus.NEEDS_REVIEW
    assert segs[1].text == "既然相遇"
    assert segs[1].status == ReviewStatus.APPROVED


def test_majority_voting_prefers_consistent_frames():
    from hardsub_extractor.postprocess import _pick_best_text

    # Two frames reading '诸邪' (0.88, 0.89 -> sum 1.77) beat one glitched '诺邪' (0.91).
    candidates = [
        ("赤凤燃炎火焚诺邪", 0.91),
        ("赤凤燃炎火焚诸邪", 0.88),
        ("赤凤燃炎火焚诸邪", 0.89),
    ]
    assert _pick_best_text(candidates) == "赤凤燃炎火焚诸邪"


def test_apply_typo_map_replaces_known_ocr_confusions():
    from hardsub_extractor.postprocess import apply_typo_map

    mapping = {"诺邪": "诸邪", "怨天无人": "怨天尤人", "威筋": "威胁"}
    assert apply_typo_map("赤凤燃炎火焚诺邪！", typo_map=mapping) == "赤凤燃炎火焚诸邪！"
    assert apply_typo_map("与其怨天无人", typo_map=mapping) == "与其怨天尤人"
    assert apply_typo_map("威筋太大", typo_map=mapping) == "威胁太大"
    # '自色' must NOT be silently rewritten to '自己' (often a misread of '白色'!).
    assert apply_typo_map("自色的衣服") == "自色的衣服"


def test_coalesce_preserves_distinct_short_substring_and_weighted_conf():
    from hardsub_extractor.models import SubtitleSegment
    from hardsub_extractor.postprocess import coalesce_segments

    cfg = ExtractionConfig(sample_fps=2.0, confidence_threshold=0.80, merge_gap_ms=600)
    distinct = [
        SubtitleSegment(1, 0, 500, "对", 0.95, ReviewStatus.APPROVED, [], ocr_count=1),
        SubtitleSegment(2, 600, 1500, "对不起", 0.95, ReviewStatus.APPROVED, [], ocr_count=1),
    ]
    out_distinct = coalesce_segments(distinct, cfg)
    assert len(out_distinct) == 2

    same = [
        SubtitleSegment(1, 0, 500, "你好世界", 0.90, ReviewStatus.APPROVED, [], ocr_count=3),
        SubtitleSegment(2, 600, 1100, "你好世界", 0.50, ReviewStatus.NEEDS_REVIEW, ["Low confidence (0.50 < 0.80)"], ocr_count=1),
    ]
    out_same = coalesce_segments(same, cfg)
    assert len(out_same) == 1
    assert out_same[0].confidence == 0.80  # (0.90*3 + 0.50*1) / 4 = 0.80, NOT max(0.90, 0.50)!


def test_export_srt_preserves_manual_user_edits(tmp_path):
    from hardsub_extractor.exporters import export_srt
    from hardsub_extractor.models import SubtitleSegment

    segs = [
        SubtitleSegment(1, 0, 1000, "手动保留..", 0.99, ReviewStatus.APPROVED, []),
    ]
    out = export_srt(segs, tmp_path / "manual.srt")
    assert "手动保留.." in out.read_text(encoding="utf-8")


def test_watermark_and_orphan_prefix_removal():
    from hardsub_extractor.ocr_engine import assemble_lines
    from hardsub_extractor.postprocess import clean_subtitle_text, is_watermark_text

    assert is_watermark_text("版权视频，禁止商用") is True
    assert is_watermark_text("再来一颗极品灵石") is False
    assert clean_subtitle_text("版权视频，禁止商用 再来一颗极品灵石") == "再来一颗极品灵石"
    assert clean_subtitle_text("止商用 桃夭夭不是挺好的吗？") == "桃夭夭不是挺好的吗？"
    assert clean_subtitle_text("a 行吧") == "行吧"

    # assemble_lines drops watermark boxes, drops orphan 1-letter ASCII, and omits spaces between CJK boxes.
    raw_items = [
        [[[10, 10], [100, 10], [100, 30], [10, 30]], "版权视频，禁止商用", 0.99],
        [[[10, 50], [20, 50], [20, 75], [10, 75]], "a", 0.60],
        [[[30, 50], [120, 50], [120, 75], [30, 75]], "行吧", 0.98],
    ]
    res = assemble_lines(raw_items)
    assert res.text == "行吧"
    assert round(res.confidence, 2) == 0.98

    cjk_pair = [
        [[[10, 50], [60, 50], [60, 75], [10, 75]], "你好", 0.95],
        [[[62, 50], [110, 50], [110, 75], [62, 75]], "世界", 0.95],
    ]
    assert assemble_lines(cjk_pair).text == "你好世界"


def test_merge_two_segments_keeps_target_text_and_resolves_short_and_borderline_flags():
    from hardsub_extractor.models import SubtitleSegment
    from hardsub_extractor.postprocess import merge_two_segments

    segs = [
        SubtitleSegment(
            1, 1000, 1200, "你好！", 0.92,
            ReviewStatus.APPROVED, [], thumbnail_path="thumb_a.jpg", ocr_count=2,
        ),
        SubtitleSegment(
            2, 1250, 1500, "你仔", 0.65,
            ReviewStatus.NEEDS_REVIEW,
            ["Low confidence (0.65 < 0.80)", "Short duration (250ms)", "Borderline change (67% match with prev)"],
            thumbnail_path="thumb_b.jpg", ocr_count=1,
        ),
        SubtitleSegment(3, 2000, 3000, "再见", 0.95, ReviewStatus.APPROVED, []),
    ]

    # Drag duplicate #2 (source_idx=1) onto #1 (target_idx=0): keeps target text & APPROVED status.
    merged, m_idx = merge_two_segments(segs, source_idx=1, target_idx=0)
    assert len(merged) == 2
    assert m_idx == 0
    assert merged[0].index == 1
    assert merged[0].start_ms == 1000
    assert merged[0].end_ms == 1500
    assert merged[0].text == "你好！"
    assert merged[0].confidence == 0.92
    assert merged[0].ocr_count == 3
    assert merged[0].status == ReviewStatus.APPROVED
    assert merged[0].reasons == []
    assert merged[1].index == 2

    # Drag #1 onto #2 when #2 was NEEDS_REVIEW: clears resolved Borderline / Short / Low conf flags.
    merged_rev, m_idx_rev = merge_two_segments(segs, source_idx=0, target_idx=1)
    assert len(merged_rev) == 2
    assert m_idx_rev == 0
    assert merged_rev[0].start_ms == 1000
    assert merged_rev[0].end_ms == 1500
    assert merged_rev[0].text == "你仔"
    assert merged_rev[0].status == ReviewStatus.APPROVED
    assert merged_rev[0].reasons == []
    # Original input list must remain unmodified.
    assert len(segs) == 3


def test_assemble_lines_word_ctc_edge_trim_and_top_clutter_filter():
    from hardsub_extractor.ocr_engine import assemble_lines

    # Leading extreme junk ('人' at 0.22 < 0.30) gets trimmed when core is strong;
    # separate top-edge clutter ('红' at y=0..18, 'VV') above real CJK dialogue is dropped.
    items = [
        [[[10, 0], [32, 0], [32, 18], [10, 18]], "红", 0.90],
        [[[400, 1], [435, 1], [435, 16], [400, 16]], "VV", 0.85],
        [
            [[200, 35], [400, 35], [400, 75], [200, 75]],
            "人什么？",
            0.644,
            [],
            ["人", "什", "么", "？"],
            [0.226, 0.856, 0.990, 0.503],
        ],
    ]
    res = assemble_lines(items, roi_height=87)
    assert res.text == "什么？"
    assert res.confidence > 0.75

    # Moderate low edge (0.36..0.42) is NOT deleted (preserves real faded edge chars like '成')
    # and caps confidence <= 0.78 so Pass 2 / Review catches it instead of falsely auto-approving.
    mod_items = [
        [
            [[100, 30], [500, 30], [500, 75], [100, 75]],
            "直这素未谋面的癖好不方",
            0.937,
            [],
            ["直", "这", "素", "未", "谋", "面", "的", "癖", "好", "不", "方"],
            [0.36, 0.99, 1.0, 1.0, 0.98, 0.99, 1.0, 0.96, 1.0, 1.0, 0.42],
        ]
    ]
    mod_res = assemble_lines(mod_items, roi_height=87)
    assert mod_res.text == "直这素未谋面的癖好不方"
    assert mod_res.confidence <= 0.78


def test_core_palette_edge_trim_and_multiframe_consensus():
    import numpy as np

    from hardsub_extractor.ocr_engine import _refine_box_from_word_scores
    from hardsub_extractor.pipeline import _select_multiframe_consensus

    # Synthetic 80x240 dark background ROI:
    # '小' box (x=10..50) is bright orange robe (BGR ~ (30, 130, 230));
    # '什','么' boxes (x=60..140) are white text (BGR ~ (250, 250, 250)).
    roi = np.full((80, 240, 3), 25, dtype=np.uint8)
    roi[20:60, 18:42] = (30, 130, 230)
    roi[20:60, 68:95] = (250, 250, 250)
    roi[20:60, 108:135] = (250, 250, 250)

    wboxes = [
        [[10, 20], [50, 20], [50, 60], [10, 60]],
        [[60, 20], [100, 20], [100, 60], [60, 60]],
        [[100, 20], [140, 20], [140, 60], [100, 60]],
        [[140, 20], [170, 20], [170, 60], [140, 60]],
    ]
    out_text, _out_score = _refine_box_from_word_scores(
        "小什么？",
        0.90,
        ["小", "什", "么", "？"],
        [0.85, 0.99, 0.99, 0.80],
        word_boxes=wboxes,
        roi_bgr=roi,
    )
    assert out_text == "什么？"

    # Multi-frame consensus prefers clean '什么？' over minority edge-leaked '小人什么？'
    winner = _select_multiframe_consensus(
        [
            ("小人什么？", 0.72),
            ("什么？", 0.92),
            ("什么？", 0.90),
        ]
    )
    assert winner is not None
    assert winner[0] == "什么？"
    assert winner[1] >= 0.90


def test_coalesce_merges_touching_low_conf_positional_glitch_only():
    cfg = ExtractionConfig(confidence_threshold=0.80, min_duration_ms=350)
    # Touching split from background flash: '福狂!' (0.58) -> '猖狂！' (0.89)
    raw = [
        RawDetection(timestamp_ms=359500, text="福狂!", confidence=0.58, end_timestamp_ms=360133),
        RawDetection(timestamp_ms=360133, text="猖狂！", confidence=0.89, end_timestamp_ms=360933),
    ]
    segs = merge_detections(raw, cfg, last_frame_ms=361000)
    assert len(segs) == 1
    assert segs[0].text == "猖狂！"
    assert segs[0].start_ms == 359500
    assert segs[0].end_ms == 360933
    assert segs[0].confidence == 0.89
    assert segs[0].status == ReviewStatus.APPROVED

    # Distinct confident short lines sharing 1 character must NOT merge
    distinct_raw = [
        RawDetection(timestamp_ms=1000, text="对啊", confidence=0.91, end_timestamp_ms=1600),
        RawDetection(timestamp_ms=1600, text="对吧", confidence=0.92, end_timestamp_ms=2200),
    ]
    distinct_segs = merge_detections(distinct_raw, cfg, last_frame_ms=2300)
    assert len(distinct_segs) == 2

    # Flashy background micro-split (100ms + 500ms, both >= 0.80, differing by 1 radical) merges cleanly
    flash_raw = [
        RawDetection(timestamp_ms=111433, text="好端端的", confidence=0.92, end_timestamp_ms=111533),
        RawDetection(timestamp_ms=111533, text="好瑞端的", confidence=0.88, end_timestamp_ms=112033),
    ]
    flash_segs = merge_detections(flash_raw, cfg, last_frame_ms=112100)
    assert len(flash_segs) == 1
    assert flash_segs[0].text == "好端端的"
    assert flash_segs[0].start_ms == 111433
    assert flash_segs[0].end_ms == 112033

    # Distinct normal-length confident lines differing by 1 char must NOT merge
    normal_raw = [
        RawDetection(timestamp_ms=1000, text="第一名", confidence=0.95, end_timestamp_ms=2000),
        RawDetection(timestamp_ms=2000, text="第二名", confidence=0.95, end_timestamp_ms=3000),
    ]
    normal_segs = merge_detections(normal_raw, cfg, last_frame_ms=3100)
    assert len(normal_segs) == 2
