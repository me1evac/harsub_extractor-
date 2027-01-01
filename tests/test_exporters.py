"""Unit tests for SRT, TXT (plain & timestamped), and JSON session exporters."""

from hardsub_extractor.exporters import (
    export_srt,
    export_txt,
    format_srt_timestamp,
    format_txt_timestamp,
    load_session,
    load_session_full,
    save_session,
)
from hardsub_extractor.models import (
    ExtractionConfig,
    ReviewStatus,
    ROIRect,
    SrtExportMode,
    SubtitleSegment,
)


def test_timestamps_and_exporters(tmp_path):
    assert format_srt_timestamp(3_723_045) == "01:02:03,045"
    assert format_txt_timestamp(3_723_045) == "[01:02:03]"

    segs = [
        SubtitleSegment(1, 1000, 2500, "第一句字幕", 0.95, ReviewStatus.VERIFIED),
        SubtitleSegment(2, 2600, 3200, "ignore me", 0.40, ReviewStatus.IGNORED),
        SubtitleSegment(3, 4000, 5500, "第二句繁體", 0.90, ReviewStatus.APPROVED),
    ]

    srt_path = export_srt(segs, tmp_path / "out.srt")
    srt_text = srt_path.read_text(encoding="utf-8")
    assert "00:00:01,000 --> 00:00:02,500" in srt_text
    assert "第一句字幕" in srt_text
    assert "第二句繁體" in srt_text
    assert "ignore me" not in srt_text

    txt_plain = export_txt(segs, tmp_path / "plain.txt", include_timestamps=False)
    assert txt_plain.read_text(encoding="utf-8") == "第一句字幕\n第二句繁體\n"

    txt_ts = export_txt(segs, tmp_path / "ts.txt", include_timestamps=True)
    assert txt_ts.read_text(encoding="utf-8") == "[00:00:01] 第一句字幕\n[00:00:04] 第二句繁體\n"

    cfg = ExtractionConfig(roi=ROIRect(0.1, 0.8, 0.8, 0.15))
    sess_path = save_session(
        tmp_path / "session.json", video_path="demo.mp4", config=cfg, segments=segs
    )
    vp, loaded_cfg, loaded_segs = load_session(sess_path)
    assert vp == "demo.mp4"
    assert loaded_cfg.roi.y == 0.8
    assert len(loaded_segs) == 3
    assert loaded_segs[2].status == ReviewStatus.APPROVED


def test_bilingual_and_translated_srt_export_and_session_roundtrip(tmp_path):
    segs = [
        SubtitleSegment(
            1, 0, 700, "什么？", 0.90, ReviewStatus.APPROVED, translated_text="Cái gì?"
        ),
        SubtitleSegment(
            2, 700, 2000, "你把小师弟杀了？", 0.88, ReviewStatus.APPROVED,
            translated_text="Ngươi giết Tiểu sư đệ rồi sao?",
        ),
    ]

    bi_path = export_srt(segs, tmp_path / "bi.srt", mode=SrtExportMode.BILINGUAL)
    bi_txt = bi_path.read_text(encoding="utf-8")
    # Bilingual format MUST place Chinese on top + Vietnamese below.
    assert "什么？\nCái gì?" in bi_txt
    assert "你把小师弟杀了？\nNgươi giết Tiểu sư đệ rồi sao?" in bi_txt

    vi_path = export_srt(segs, tmp_path / "vi.srt", mode=SrtExportMode.TRANSLATED)
    vi_txt = vi_path.read_text(encoding="utf-8")
    assert "Cái gì?" in vi_txt
    assert "什么？" not in vi_txt

    sess = save_session(
        tmp_path / "sess_tr.json",
        video_path="ep2.mp4",
        config=ExtractionConfig(),
        segments=segs,
        translation_meta={"provider": "openrouter", "model": "google/gemini-2.5-flash"},
        editor_state={
            "masks": [{"name": "Mask 1", "x": 0.1, "y": 0.8, "w": 0.8, "h": 0.15, "has_blur": True}],
            "subtitle_style": {"font_size": 52, "fill_color": "#ffff00"},
        },
    )
    _, _, loaded = load_session(sess)
    assert loaded[0].translated_text == "Cái gì?"
    assert loaded[1].translated_text == "Ngươi giết Tiểu sư đệ rồi sao?"

    _, _, loaded2, tr_meta, ed_state = load_session_full(sess)
    assert len(loaded2) == 2
    assert tr_meta == {"provider": "openrouter", "model": "google/gemini-2.5-flash"}
    assert ed_state["masks"][0]["has_blur"] is True
    assert ed_state["subtitle_style"]["font_size"] == 52
