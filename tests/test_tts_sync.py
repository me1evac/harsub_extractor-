"""Unit and GUI tests for timeline-synced CapCut TTS integration."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtWidgets import QApplication, QMenu

from capcut_tts_api import CapCutAPIError
from hardsub_extractor.gui.app import HardSubApp
from hardsub_extractor.gui.tts_dialog import TTSOptionsDialog
from hardsub_extractor.models import ReviewStatus, SubtitleSegment
from hardsub_extractor.tts_sync import (
    TTSOptions,
    TTSResult,
    list_tts_languages,
    list_tts_voices,
    run_timeline_synced_tts,
    segments_to_utterances,
)
from hardsub_extractor.video_editor import TimelineClip


def _get_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_list_tts_languages_and_vi_vn_voices() -> None:
    langs = list_tts_languages()
    assert langs[0] == "vi-VN"

    vi_voices = list_tts_voices("vi-VN")
    assert len(vi_voices) == 24
    assert any(v.voice_type == "BV074_streaming" for v in vi_voices)


def test_segments_to_utterances_respects_trim_and_offset() -> None:
    segs = [
        SubtitleSegment(1, 500, 1500, "你好", 0.95, ReviewStatus.APPROVED, translated_text="Xin chào"),
        SubtitleSegment(2, 2000, 3500, "谢谢", 0.95, ReviewStatus.APPROVED, translated_text="Cảm ơn"),
        SubtitleSegment(3, 4000, 4800, "", 0.95, ReviewStatus.APPROVED, translated_text=""),
        SubtitleSegment(4, 5000, 6200, "再见", 0.95, ReviewStatus.APPROVED, translated_text="Tạm biệt"),
    ]
    utts = segments_to_utterances(
        segs,
        timeline_offset_ms=1000,
        source_in_ms=500,
        clip_duration_ms=4000,  # timeline window [1000, 5000) -> drops seg 4 (5500..6700)
    )
    assert [(u.text, u.start_time, u.end_time) for u in utts] == [
        ("Xin chào", 1000, 2000),
        ("Cảm ơn", 2500, 4000),
    ]


def test_run_timeline_synced_tts_batches_rate_limit_retry_and_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import hardsub_extractor.tts_sync as mod

    segs = [
        SubtitleSegment(i, i * 1000, i * 1000 + 800, f"orig{i}", 0.95, ReviewStatus.APPROVED, translated_text=f"Câu {i}")
        for i in range(1, 6)
    ]

    calls: list[list[str]] = []
    fail_once = {"done": False}

    class _FakeClient:
        def __init__(self, timeout: int = 60) -> None:
            self.timeout = timeout

        def generate_speech(self, texts, *, voice, poll_interval=2.0, timeout=180.0):
            if len(calls) == 1 and not fail_once["done"]:
                fail_once["done"] = True
                raise CapCutAPIError("ret=3100: task rate limit")
            calls.append(list(texts))
            return {"texts": list(texts), "voice": voice}

        def extract_tts_artifacts(self, response):
            return [{"url": f"http://fake/{idx}"} for idx, _ in enumerate(response["texts"])]

        def download_tts_audio(self, response, dest: Path, artifact_index: int = 0) -> Path:
            dest.write_bytes(b"ID3fake-cue")
            return dest

    def _fake_synced(utterances, cue_paths, out_path: Path, *, max_speed=None, allow_gap_spill=False):
        assert len(utterances) == len(cue_paths) == 5
        assert max_speed == 1.8
        assert allow_gap_spill is True
        out_path.write_bytes(b"ID3fake-final-mp3")
        return {
            "audio_path": str(out_path),
            "cues": [
                {"speed": 1.25},
                {"speed": 1.0},
                {"speed": 1.5},
                {"speed": 1.0},
                {"speed": 1.0},
            ],
            "timeline_duration_ms": 6200,
        }

    monkeypatch.setattr(mod, "CapCutClient", _FakeClient)
    monkeypatch.setattr(mod, "resolve_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(mod, "build_synced_timeline", _fake_synced)
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)

    out_mp3 = tmp_path / "synced_out.mp3"
    progress_events = []
    res = run_timeline_synced_tts(
        segs,
        TTSOptions(
            language="vi-VN",
            voice="BV074_streaming",
            max_speed=1.8,
            allow_gap_spill=True,
            output_path=str(out_mp3),
            batch_size=2,
        ),
        progress_cb=progress_events.append,
    )

    assert calls == [["Câu 1", "Câu 2"], ["Câu 3", "Câu 4"], ["Câu 5"]]
    assert out_mp3.exists()
    assert res.total_cues == 5
    assert res.sped_up_cues == 2
    assert res.duration_ms == 6200
    assert progress_events[-1].percent == 100.0

    # Cancel immediately via stop_event
    ev = threading.Event()
    ev.set()
    with pytest.raises(RuntimeError, match="cancelled"):
        run_timeline_synced_tts(
            segs,
            TTSOptions(output_path=str(tmp_path / "cancel.mp3")),
            stop_event=ev,
        )


def test_tts_dialog_and_editor_tab_a2_placement_with_undo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _get_app()

    segs = [
        SubtitleSegment(1, 0, 1400, "你好", 0.95, ReviewStatus.APPROVED, translated_text="Xin chào"),
        SubtitleSegment(2, 1600, 3000, "走吧", 0.92, ReviewStatus.APPROVED, translated_text="Đi thôi"),
    ]

    dlg = TTSOptionsDialog(
        segments=segs,
        default_output_path=str(tmp_path / "demo_tts.mp3"),
    )
    dlg.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        assert dlg._lang_combo.currentData() == "vi-VN"
        assert dlg._selected_voice_type() == "BV074_streaming"
        assert dlg._voice_combo.count() == 24

        # Speed options & gap spill checkbox map cleanly into TTSOptions
        idx_18 = dlg._speed_combo.findData(1.8)
        assert idx_18 >= 0
        dlg._speed_combo.setCurrentIndex(idx_18)
        dlg._gap_spill_check.setChecked(True)
        opts = dlg._build_options()
        assert opts.max_speed == 1.8
        assert opts.allow_gap_spill is True
        assert opts.voice == "BV074_streaming"

        # Switching language updates voice list
        all_idx = dlg._lang_combo.findData("All")
        dlg._lang_combo.setCurrentIndex(all_idx)
        assert dlg._voice_combo.count() > 24
    finally:
        dlg.close()

    # Verify T1 context menu label (EN/VI) and A2 clip placement + Audio Edit + Undo
    win = HardSubApp()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        win._video_path = str(tmp_path / "clip.mp4")
        win._segments = segs
        win._switch_tab("editor")
        app.processEvents()
        ed = win._editor_tab

        # Ensure T1 subtitle layer exists on timeline
        if ed._project.active_subtitle_clip() is None:
            ed._project.clips.append(
                TimelineClip(track="T1", label="Subtitles", start_ms=0, duration_ms=4000)
            )
        t1_clip = ed._project.active_subtitle_clip()
        assert t1_clip is not None

        # Spy on QMenu inside editor_tab so contextMenuEvent doesn't block interactively
        import hardsub_extractor.gui.editor_tab as editor_tab_mod

        seen_actions: list[str] = []

        class _SpyMenu(QMenu):
            def exec(self, *_args, **_kwargs):
                seen_actions.clear()
                seen_actions.extend(a.text() for a in self.actions() if a.text())
                return None

        monkeypatch.setattr(editor_tab_mod, "QMenu", _SpyMenu)
        rect_center = ed._timeline._clip_rect(t1_clip).center().toPoint()
        ed._timeline.contextMenuEvent(
            QContextMenuEvent(QContextMenuEvent.Reason.Mouse, rect_center, QPoint(0, 0))
        )
        assert "Text to Speech" in seen_actions

        win._i18n.set_language("vi")
        win._apply_translations()
        ed._timeline.contextMenuEvent(
            QContextMenuEvent(QContextMenuEvent.Reason.Mouse, rect_center, QPoint(0, 0))
        )
        assert "Chuyển thành giọng nói" in seen_actions

        # Apply completed TTSResult -> inserts A2 at 0ms, opens Audio Edit, supports Undo
        tts_mp3 = tmp_path / "clip_tts_vi.mp3"
        tts_mp3.write_bytes(b"ID3fake")
        a1_before = [c for c in ed._project.clips if c.track == "A1"]

        ed._apply_tts_result(
            TTSResult(
                audio_path=str(tts_mp3),
                voice="BV074_streaming",
                total_cues=2,
                sped_up_cues=1,
                duration_ms=3200,
                elapsed_sec=0.5,
            )
        )
        app.processEvents()

        a2_clips = [c for c in ed._project.clips if c.track == "A2"]
        assert len(a2_clips) == 1
        assert a2_clips[0].start_ms == 0
        assert a2_clips[0].source_path == str(tts_mp3)
        assert [c for c in ed._project.clips if c.track == "A1"] == a1_before
        assert str(tts_mp3) in ed._project.audio_assets
        assert ed._left_stack.currentIndex() == 4
        assert ed._panel_btns[4].isEnabled()

        # Undo restores previous timeline (no A2 clip)
        ed.undo()
        app.processEvents()
        assert [c for c in ed._project.clips if c.track == "A2"] == []
    finally:
        win.close()
