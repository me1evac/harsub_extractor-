"""GUI tests for Stage 4 Premiere Pro-style 4-panel Video Editor (`4 Edit & Export`)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from hardsub_extractor.gui.app import HardSubApp
from hardsub_extractor.models import ReviewStatus, SubtitleSegment


def _get_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_editor_tab_syncs_session_masks_gaussian_blur_and_text_controls() -> None:
    app = _get_app()
    win = HardSubApp()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        win._video_path = "demo_clip.mp4"
        win._segments = [
            SubtitleSegment(1, 0, 1500, "你好", 0.95, ReviewStatus.APPROVED, translated_text="Xin chào"),
            SubtitleSegment(2, 1600, 2500, "走", 0.60, ReviewStatus.NEEDS_REVIEW, ["Low conf"]),
        ]
        win._switch_tab("editor")
        app.processEvents()

        ed = win._editor_tab
        assert win._active_tab == "editor"
        # Only Approved subtitles are loaded onto the editor project
        assert len(ed._project.subtitles) == 1
        assert ed._project.subtitles[0].translated_text == "Xin chào"

        # Add two masks independent of Stage 1 ROI, drop Gaussian Blur onto mask 1
        ed._add_mask_rect(0.12, 0.78, 0.75, 0.16)
        ed._add_mask_rect(0.70, 0.05, 0.25, 0.10)
        assert len(ed._project.masks) == 2
        assert not ed._project.masks[0].has_blur

        # Drop Gaussian Blur onto Mask 1 via Timeline layer -> auto-switches to Effect Controls (index 2).
        first_id = ed._project.masks[0].mask_id
        ed._on_timeline_effect_dropped(first_id, "gaussian_blur")
        assert ed._project.masks[0].has_blur
        assert not ed._project.masks[1].has_blur
        assert ed._left_stack.currentIndex() == 2

        # Timeline exposes each Mask as its own layer above T1/V1/A1/A2 and allows timing edits.
        rows = ed._timeline._rows()
        assert rows[0][0] == "mask" and rows[1][0] == "mask"
        ed._project.masks[0].start_ms = 1000
        ed._project.masks[0].end_ms = 4000
        ed._timeline.mask_timing_changed.emit(first_id)
        assert ed._spin_m_start.value() == 1000
        assert ed._spin_m_end.value() == 4000

        # Text Edit is locked while Mask Layer is selected, and Effect Controls is active (index 2).
        assert ed._panel_btns[2].isEnabled()
        assert not ed._panel_btns[3].isEnabled()
        assert ed._left_stack.currentIndex() == 2

        # Effect Controls adjust blurriness & opacity on selected mask.
        ed._sl_blur.setValue(18)
        ed._sl_opacity.setValue(80)
        assert ed._project.masks[0].blur_sigma == 18.0
        assert abs(ed._project.masks[0].opacity - 0.80) < 0.01

        # Selecting Text Layer (T1) switches to Text Edit (index 3) and locks Effect Controls.
        ed._on_text_layer_selected()
        assert ed._panel_btns[3].isEnabled()
        assert not ed._panel_btns[2].isEnabled()
        assert ed._left_stack.currentIndex() == 3

        # Text Edit uses numeric spinboxes (X/Y %) with up/down controls + Scale.
        ed._spin_font_size.setValue(54)
        ed._spin_text_x.setValue(45)
        ed._spin_text_y.setValue(82)
        assert ed._project.subtitle_style.font_size == 54
        assert abs(ed._project.subtitle_style.pos_x - 0.45) < 0.01
        assert abs(ed._project.subtitle_style.pos_y - 0.82) < 0.01

        # Selecting other layers (V1/A1) locks both Mask Effect Controls and Text Edit.
        ed._on_other_layer_selected()
        assert not ed._panel_btns[2].isEnabled()
        assert not ed._panel_btns[3].isEnabled()
        assert not ed._panel_btns[4].isEnabled()

        # Selecting Audio layer (A1) opens Audio Edit (index 4) and locks Effect Controls + Text Edit.
        a1_clip = next(c for c in ed._project.clips if c.track == "A1")
        ed._on_audio_layer_selected(a1_clip.clip_id)
        assert ed._panel_btns[4].isEnabled()
        assert not ed._panel_btns[2].isEnabled()
        assert not ed._panel_btns[3].isEnabled()
        assert ed._left_stack.currentIndex() == 4

        ed._spin_aud_vol.setValue(-6.5)
        ed._spin_aud_fade_in.setValue(400)
        ed._spin_aud_speed.setValue(1.25)
        ed._chk_aud_norm.setChecked(True)
        assert a1_clip.volume_db == -6.5
        assert a1_clip.fade_in_ms == 400
        assert a1_clip.speed == 1.25
        assert a1_clip.normalize is True
        ed._reset_audio_volume()
        assert a1_clip.volume_db == 0.0
        assert ed.undo() is True
        restored_a1 = next(c for c in ed._project.clips if c.track == "A1")
        assert restored_a1.volume_db == -6.5

        # Right-click / Delete Layer removes a mask or clip, and Ctrl+Z Undo / Redo restores it.
        second_id = ed._project.masks[1].mask_id
        ed._delete_mask_by_id(second_id)
        assert len(ed._project.masks) == 1
        assert ed.undo() is True
        assert len(ed._project.masks) == 2
        assert ed.redo() is True
        assert len(ed._project.masks) == 1

        t1_clip = ed._project.active_subtitle_clip()
        assert t1_clip is not None
        ed._delete_clip_by_id(t1_clip.clip_id)
        assert ed._project.active_subtitle_clip() is None
        assert ed.undo() is True
        assert ed._project.active_subtitle_clip() is not None

        # Max Undo setting in top-right Settings popover is visible ONLY on Stage 4.
        assert not win._editor_settings_group.isHidden()
        win._spin_max_undo.setValue(10)
        assert ed._max_undo == 10
        win._switch_tab("review")
        assert win._editor_settings_group.isHidden()

        # Track mute toggles A1/A2 cleanly.
        ed._btn_mute_a2.setChecked(True)
        assert ed._project.track_muted["A2"] is True
    finally:
        win.close()


def test_export_dialog_displays_stats_and_cancels_safely(monkeypatch, tmp_path) -> None:
    import time

    from hardsub_extractor.gui.app import _THEMES
    from hardsub_extractor.gui.export_dialog import ExportVideoDialog
    from hardsub_extractor.video_editor import ExportProgress, ExportResult, VideoEditorProject

    app = _get_app()
    src_vid = tmp_path / "src.mp4"
    src_vid.write_bytes(b"v")
    out_vid = tmp_path / "out.mp4"

    proj = VideoEditorProject(video_path=str(src_vid), video_width=1280, video_height=720, video_duration_ms=2000)

    def _fake_export(project, settings, *, progress_cb=None, stop_event=None):
        if progress_cb is not None:
            progress_cb(
                ExportProgress(
                    percent=42.0,
                    frame=25,
                    total_frames=60,
                    speed="3.5x",
                    bitrate="2200kbps",
                    total_size_bytes=524288,
                    out_time_ms=840,
                    total_ms=2000,
                    eta_sec=1.0,
                    encoder="h264_qsv",
                    status="continue",
                )
            )
        for _ in range(20):
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("Export cancelled by user.")
            time.sleep(0.02)
        return ExportResult(
            output_path=settings.output_path,
            encoder="h264_qsv",
            elapsed_sec=0.5,
            file_size_bytes=1048576,
            frames_encoded=60,
            duration_ms=2000,
            resolution="1280x720",
            avg_speed="4.0x",
        )

    monkeypatch.setattr("hardsub_extractor.gui.export_dialog.detect_available_h264_encoders", lambda: ["h264_qsv", "libx264"])
    monkeypatch.setattr("hardsub_extractor.gui.export_dialog.run_ffmpeg_export", _fake_export)

    dlg = ExportVideoDialog(project=proj, t_fn=lambda k, **kw: k, theme_tokens=_THEMES["dark"])
    dlg.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    dlg._path_edit.setText(str(out_vid))
    dlg.show()
    try:
        # 1) Test Cancel mid-export does not hang or crash
        dlg._start_export()
        t0 = time.monotonic()
        while dlg._progress_bar.value() < 40 and time.monotonic() - t0 < 2.0:
            app.processEvents()
            time.sleep(0.01)
        assert "h264_qsv" in dlg._result_box.toPlainText()
        dlg._on_cancel()
        while dlg._worker is not None and dlg._worker.isRunning() and time.monotonic() - t0 < 2.0:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert not dlg._worker.isRunning()
        assert "cancelled" in dlg._status_lbl.text().lower()

        # 2) Test full completion shows detailed stats
        dlg._start_export()
        t1 = time.monotonic()
        while dlg._worker is not None and dlg._worker.isRunning() and time.monotonic() - t1 < 3.0:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert dlg._progress_bar.value() == 100
        assert "1.00 MB" in dlg._result_box.toPlainText()
        assert "1280x720" in dlg._result_box.toPlainText()
    finally:
        dlg.close()
