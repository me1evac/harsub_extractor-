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


def test_editor_standalone_plus_import_and_external_drag_drop(monkeypatch, tmp_path) -> None:
    import cv2
    import numpy as np
    from PySide6.QtCore import QMimeData, QPointF, QUrl
    from PySide6.QtGui import QDropEvent
    from PySide6.QtWidgets import QFileDialog

    import hardsub_extractor.gui.editor_tab as ed_mod
    from hardsub_extractor.pipeline import VideoInfo

    app = _get_app()
    vid_a = tmp_path / "standalone_a.mp4"
    vid_b = tmp_path / "standalone_b.mp4"
    aud_1 = tmp_path / "bgm.mp3"
    aud_2 = tmp_path / "sfx.wav"
    srt_1 = tmp_path / "subs.srt"

    # Write a real tiny 2-frame MP4 so OpenCV capture/preview opens cleanly too
    writer = cv2.VideoWriter(str(vid_a), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    for _ in range(10):
        writer.write(np.zeros((180, 320, 3), dtype=np.uint8))
    writer.release()
    vid_b.write_bytes(b"fake-vid-b")
    aud_1.write_bytes(b"ID3bgm")
    aud_2.write_bytes(b"RIFFsfx")
    srt_1.write_text("1\n00:00:00,200 --> 00:00:01,500\nHello Standalone\n", encoding="utf-8")

    monkeypatch.setattr(
        ed_mod,
        "inspect_video",
        lambda p: VideoInfo(str(p), 1280, 720, 30.0, 120, 4000),
    )
    monkeypatch.setattr(
        ed_mod,
        "probe_media_info",
        lambda p: (6500, True) if Path_suffix_is_audio(p) else (4000, True),
    )

    def Path_suffix_is_audio(p) -> bool:
        return str(p).lower().endswith((".mp3", ".wav"))

    win = HardSubApp()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        # Enter Stage 4 directly without loading anything in Stage 1-3
        assert win._video_path == ""
        win._switch_tab("editor")
        app.processEvents()
        ed = win._editor_tab

        assert ed._btn_add_media.text() == "+"

        # 1) '+' button opens multi-media picker (video + audio + srt)
        monkeypatch.setattr(
            QFileDialog,
            "getOpenFileNames",
            lambda *_a, **_kw: ([str(vid_a), str(aud_1), str(srt_1)], ""),
        )
        ed._btn_add_media.click()
        app.processEvents()

        assert ed._project.video_path == str(vid_a)
        assert ed._project.active_video_clip() is not None
        assert any(c.track == "A1" for c in ed._project.clips)
        a2_clips = [c for c in ed._project.clips if c.track == "A2"]
        assert len(a2_clips) == 1 and a2_clips[0].duration_ms == 6500
        assert ed._project.active_subtitle_clip() is not None
        assert len(ed._project.subtitles) == 1
        assert ed._project.subtitles[0].translated_text == "Hello Standalone"

        # 2) Drag-and-drop external files onto Project Bin (_DraggableAssetList)
        mime_bin = QMimeData()
        mime_bin.setUrls([QUrl.fromLocalFile(str(vid_b)), QUrl.fromLocalFile(str(aud_2))])
        drop_bin = QDropEvent(
            QPointF(10, 10),
            Qt.DropAction.CopyAction,
            mime_bin,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        ed._asset_list.dropEvent(drop_bin)
        app.processEvents()
        assert str(vid_b) in ed._project.video_assets
        assert str(aud_2) in ed._project.audio_assets

        # 3) Drag-and-drop external audio directly onto Timeline A2 row
        rows = ed._timeline._rows()
        a2_row_idx = next(i for i, (kind, val) in enumerate(rows) if kind == "track" and val == "A2")
        a2_y = ed._timeline._RULER_H + a2_row_idx * ed._timeline._ROW_H + 10
        drop_x = ed._timeline._ms_to_x(2500)
        mime_tl = QMimeData()
        mime_tl.setUrls([QUrl.fromLocalFile(str(aud_2))])
        drop_tl = QDropEvent(
            QPointF(drop_x, a2_y),
            Qt.DropAction.CopyAction,
            mime_tl,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        ed._timeline.dropEvent(drop_tl)
        app.processEvents()

        sfx_clip = next(c for c in ed._project.clips if c.track == "A2" and c.source_path == str(aud_2))
        assert sfx_clip.start_ms >= 2000

        # 4) Switching away to Stage 1 (empty session) and back to Stage 4 keeps standalone work
        win._switch_tab("extract")
        win._switch_tab("editor")
        app.processEvents()
        assert ed._project.video_path == str(vid_a)
        assert ed._project.active_video_clip() is not None
        assert len(ed._project.subtitles) == 1
    finally:
        win.close()


def test_premiere_scrub_number_control_and_spinbox_chevrons() -> None:
    from pathlib import Path

    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent

    from hardsub_extractor.gui.app import _ensure_chevron_icons
    from hardsub_extractor.gui.editor_tab import ScrubNumberControl
    from hardsub_extractor.models import ReviewStatus, SubtitleSegment

    app = _get_app()

    # 1) SpinBox/ComboBox chevron PNGs live strictly in local .hardsub_cache (never C:)
    up_url, dn_url = _ensure_chevron_icons("dark")
    assert ".hardsub_cache" in up_url and Path(up_url).exists()
    assert ".hardsub_cache" in dn_url and Path(dn_url).exists()

    # 2) ScrubNumberControl: hover cursor = SizeHorCursor, drag scrubs, click edits inline
    ctrl = ScrubNumberControl(value=50, minimum=5, maximum=95, step=1, decimals=0, suffix="%")
    ctrl.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    ctrl.show()
    app.processEvents()
    try:
        assert ctrl.cursor().shape() == Qt.CursorShape.SizeHorCursor
        assert ctrl.value() == 50

        # Horizontal drag +40px -> +10 steps -> value 60
        press_evt = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            QPointF(10, 10),
            QPointF(100, 100),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        move_evt = QMouseEvent(
            QMouseEvent.Type.MouseMove,
            QPointF(50, 10),
            QPointF(140, 100),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        rel_evt = QMouseEvent(
            QMouseEvent.Type.MouseButtonRelease,
            QPointF(50, 10),
            QPointF(140, 100),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        ctrl.mousePressEvent(press_evt)
        ctrl.mouseMoveEvent(move_evt)
        ctrl.mouseReleaseEvent(rel_evt)
        assert ctrl.value() == 60
        assert not ctrl._edit.isVisible()

        # Click without dragging opens inline editor and commits typed text
        ctrl.mousePressEvent(press_evt)
        ctrl.mouseReleaseEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonRelease,
                QPointF(10, 10),
                QPointF(100, 100),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert ctrl._edit.isVisible()
        ctrl._edit.setText("72")
        ctrl._commit_inline_edit()
        assert ctrl.value() == 72
        assert not ctrl._edit.isVisible()
    finally:
        ctrl.close()

    # 3) Reset row buttons in Text Edit restore defaults cleanly
    win = HardSubApp()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        win._video_path = "demo.mp4"
        win._segments = [
            SubtitleSegment(1, 0, 1000, "你好", 0.95, ReviewStatus.APPROVED, translated_text="Xin chào")
        ]
        win._switch_tab("editor")
        app.processEvents()
        ed = win._editor_tab
        ed._on_text_layer_selected()
        ed._spin_text_x.setValue(30)
        ed._spin_font_size.setValue(72)
        ed._reset_text_style("pos")
        assert ed._spin_text_x.value() == 50
        assert ed._spin_text_y.value() == 86
        assert ed._spin_font_size.value() == 72
        ed._reset_text_style("all")
        assert ed._spin_font_size.value() == 48
    finally:
        win.close()


def test_editor_omits_untranslated_subtitles_until_translated() -> None:
    app = _get_app()
    win = HardSubApp()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        win._video_path = "demo_clip.mp4"
        win._segments = [
            SubtitleSegment(1, 0, 1500, "你好", 0.95, ReviewStatus.APPROVED, translated_text=""),
            SubtitleSegment(2, 1600, 3000, "走吧", 0.95, ReviewStatus.APPROVED, translated_text="   "),
        ]
        win._switch_tab("editor")
        app.processEvents()

        ed = win._editor_tab
        assert ed._project.subtitles == []
        assert not any(c.track == "T1" for c in ed._project.clips)
        labels = [ed._asset_list.item(i).text() for i in range(ed._asset_list.count())]
        assert not any("Translated Subtitles" in lbl for lbl in labels)

        # After user translates in Stage 3 and switches back to Stage 4, T1 + asset appear cleanly
        win._segments[0].translated_text = "Xin chào"
        win._switch_tab("review")
        win._switch_tab("editor")
        app.processEvents()
        assert len(ed._project.subtitles) == 1
        assert any(c.track == "T1" for c in ed._project.clips)
        labels = [ed._asset_list.item(i).text() for i in range(ed._asset_list.count())]
        assert any("Translated Subtitles" in lbl for lbl in labels)
    finally:
        win.close()


def test_editor_delete_project_panel_source_with_undo(tmp_path) -> None:
    app = _get_app()
    win = HardSubApp()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        vid = tmp_path / "clip.mp4"
        aud = tmp_path / "bgm.mp3"
        vid.write_bytes(b"v")
        aud.write_bytes(b"a")

        win._video_path = str(vid)
        win._segments = [
            SubtitleSegment(1, 0, 1500, "你好", 0.95, ReviewStatus.APPROVED, translated_text="Xin chào")
        ]
        win._switch_tab("editor")
        app.processEvents()

        ed = win._editor_tab
        ed.import_media_files([str(aud)], auto_place=True, replace_existing=False)
        assert len(ed._project.audio_assets) == 1
        assert len(ed._project.subtitles) == 1
        assert len(ed._project.video_assets) == 1

        # Delete audio source -> removed from Project Panel and A2 timeline, restorable via Ctrl+Z
        aud_item = next(
            ed._asset_list.item(i)
            for i in range(ed._asset_list.count())
            if "[AUD]" in ed._asset_list.item(i).text()
        )
        ed._delete_project_source(aud_item.data(Qt.ItemDataRole.UserRole))
        assert ed._project.audio_assets == []
        assert not any(c.track == "A2" for c in ed._project.clips)

        assert ed.undo() is True
        assert len(ed._project.audio_assets) == 1
        assert any(c.track == "A2" for c in ed._project.clips)

        # Delete Translated Subtitles source -> clears T1 + subtitles, restorable via Ctrl+Z
        srt_item = next(
            ed._asset_list.item(i)
            for i in range(ed._asset_list.count())
            if "[SRT]" in ed._asset_list.item(i).text()
        )
        ed._delete_project_source(srt_item.data(Qt.ItemDataRole.UserRole))
        assert ed._project.subtitles == []
        assert not any(c.track == "T1" for c in ed._project.clips)
        assert ed.undo() is True
        assert len(ed._project.subtitles) == 1

        # Delete primary video source -> clears video_path, V1, A1
        vid_item = next(
            ed._asset_list.item(i)
            for i in range(ed._asset_list.count())
            if "[VID]" in ed._asset_list.item(i).text()
        )
        ed._delete_project_source(vid_item.data(Qt.ItemDataRole.UserRole))
        assert ed._project.video_path == ""
        assert ed._project.video_assets == []
        assert not any(c.track in ("V1", "A1") for c in ed._project.clips)
    finally:
        win.close()


def test_monitor_mask_title_grab_and_gripping_cursor() -> None:
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent

    app = _get_app()
    win = HardSubApp()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        win._video_path = "demo.mp4"
        win._switch_tab("editor")
        app.processEvents()
        ed = win._editor_tab
        ed._monitor.resize(640, 360)
        ed._add_mask_rect(0.20, 0.50, 0.40, 0.20)
        mask = ed._project.masks[0]
        orig_x, orig_y = mask.x, mask.y

        vr = ed._monitor._video_rect()
        title_center = ed._monitor._mask_title_rect_px(mask, vr).center()

        # Hover over title badge shows OpenHandCursor
        ed._monitor.mouseMoveEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseMove,
                title_center,
                Qt.MouseButton.NoButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert ed._monitor.cursor().shape() == Qt.CursorShape.OpenHandCursor

        # Press on title badge sets ClosedHandCursor (gripping hand) and drags mask
        ed._monitor.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                title_center,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert ed._monitor.cursor().shape() == Qt.CursorShape.ClosedHandCursor

        moved_pt = title_center + QPointF(64.0, -36.0)
        ed._monitor.mouseMoveEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseMove,
                moved_pt,
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert mask.x > orig_x
        assert mask.y < orig_y

        ed._monitor.mouseReleaseEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonRelease,
                moved_pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert ed._monitor.cursor().shape() == Qt.CursorShape.OpenHandCursor

        # Top-left and top-right corner masks smartly flip the title badge below the mask
        ed._add_mask_rect(0.0, 0.0, 0.20, 0.15)
        tl_mask = ed._project.masks[-1]
        tl_r = ed._monitor._mask_rect_px(tl_mask, vr)
        tl_title = ed._monitor._mask_title_rect_px(tl_mask, vr)
        assert tl_title.top() >= tl_r.bottom() - 1e-6
        assert tl_title.left() >= vr.left() - 1e-6

        ed._add_mask_rect(0.85, 0.0, 0.15, 0.15)
        tr_mask = ed._project.masks[-1]
        tr_r = ed._monitor._mask_rect_px(tr_mask, vr)
        tr_title = ed._monitor._mask_title_rect_px(tr_mask, vr)
        assert tr_title.top() >= tr_r.bottom() - 1e-6
        assert tr_title.right() <= vr.right() + 1e-6
    finally:
        win.close()


def test_click_empty_area_deselects_mask_and_lists() -> None:
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent

    app = _get_app()
    win = HardSubApp()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        win._video_path = "demo.mp4"
        win._switch_tab("editor")
        app.processEvents()
        ed = win._editor_tab
        ed._monitor.resize(640, 360)
        ed._timeline.resize(640, 220)
        ed._add_mask_rect(0.10, 0.10, 0.20, 0.20)
        mask = ed._project.masks[0]
        assert ed._selected_mask_id == mask.mask_id

        # 1) Click empty space in Program Monitor -> deselects mask
        vr = ed._monitor._video_rect()
        empty_mon = QPointF(vr.left() + vr.width() * 0.85, vr.top() + vr.height() * 0.85)
        ed._monitor.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                empty_mon,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert ed._selected_mask_id is None
        assert ed._monitor._selected_mask_id is None
        assert ed._timeline._selected_mask_id is None

        # 2) Re-select mask, then click empty area in Timeline -> deselects mask
        ed._on_mask_layer_selected(mask.mask_id)
        assert ed._selected_mask_id == mask.mask_id
        ed._timeline.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                QPointF(250.0, 200.0),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert ed._selected_mask_id is None
        assert ed._monitor._selected_mask_id is None

        # 3) Click empty space in Effects list -> clears list selection
        ed._effects_list.setCurrentRow(0)
        assert ed._effects_list.currentItem() is not None
        ed._effects_list.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                QPointF(10.0, 180.0),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert ed._effects_list.currentItem() is None

        # 4) Selecting T1 on timeline does NOT show monitor blue border; clicking text on monitor DOES
        ed._monitor._subtitle_text = "Xin chao"
        ed._on_text_layer_selected()
        assert ed._monitor._text_selected is False
        text_pt = ed._monitor._text_hit_rect(vr).center()
        ed._monitor.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                text_pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert ed._monitor._text_selected is True
        assert ed._selected_mask_id is None
        ed._monitor.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                empty_mon,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert ed._monitor._text_selected is False
    finally:
        win.close()
