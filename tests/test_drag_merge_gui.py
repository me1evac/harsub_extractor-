"""Tests for drag-and-drop duplicate subtitle merging in the Review table UI."""

from __future__ import annotations

from types import SimpleNamespace

from PySide6.QtCore import QMimeData, QPointF, Qt
from PySide6.QtGui import QDropEvent
from PySide6.QtWidgets import QApplication

from hardsub_extractor.gui.app import _SEG_MIME, HardSubApp
from hardsub_extractor.models import ReviewStatus, SubtitleSegment


def _get_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_drag_merge_filtered_table_and_undo(monkeypatch):
    app = _get_app()
    win = HardSubApp()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        win._segments = [
            SubtitleSegment(1, 0, 800, "第一句", 0.95, ReviewStatus.APPROVED, []),
            SubtitleSegment(
                2, 850, 1100, "第二句？", 0.65, ReviewStatus.NEEDS_REVIEW,
                ["Low confidence (0.65 < 0.80)", "Short duration (250ms)"],
            ),
            SubtitleSegment(
                3, 1150, 1600, "第二句", 0.72, ReviewStatus.NEEDS_REVIEW,
                ["Low confidence (0.72 < 0.80)"],
            ),
        ]
        # Test while "To check" filter is active so visible rows != segment indices.
        win._set_filter("check")
        assert win._row_to_seg_idx == [1, 2]
        assert win._table.rowCount() == 2

        win.show()
        win._switch_tab("review")
        app.processEvents()

        # Simulate dragging visible row 0 (seg idx 1) onto visible row 1 (seg idx 2).
        mime = QMimeData()
        mime.setData(_SEG_MIME, b"0")
        row1_center = QPointF(win._table.visualItemRect(win._table.item(1, 0)).center())

        accepted = {"val": False}
        fake_move = SimpleNamespace(
            source=lambda: win._table,
            mimeData=lambda: mime,
            position=lambda: row1_center,
            acceptProposedAction=lambda: accepted.__setitem__("val", True),
            ignore=lambda: accepted.__setitem__("val", False),
        )
        win._table.dragMoveEvent(fake_move)
        assert accepted["val"] is True
        assert win._table._drop_target_row == 1

        drop_ev = QDropEvent(
            row1_center,
            Qt.DropAction.MoveAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        monkeypatch.setattr(drop_ev, "source", lambda: win._table)
        win._table.dropEvent(drop_ev)
        app.processEvents()

        assert drop_ev.isAccepted()
        assert win._table._drop_target_row == -1
        assert len(win._segments) == 2
        assert win._segments[0].text == "第一句"
        assert win._segments[1].text == "第二句"
        assert win._segments[1].start_ms == 850
        assert win._segments[1].end_ms == 1600
        assert win._segments[1].index == 2
        assert win._btn_undo_merge.isEnabled()

        # Undo restores all 3 segments and clears undo button.
        win._undo_merge()
        app.processEvents()
        assert len(win._segments) == 3
        assert win._segments[1].text == "第二句？"
        assert win._segments[2].text == "第二句"
        assert not win._btn_undo_merge.isEnabled()
    finally:
        win.close()


def test_subtitle_table_drop_validation_rejects_external_or_same_row(monkeypatch):
    app = _get_app()
    win = HardSubApp()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        win._segments = [
            SubtitleSegment(1, 0, 1000, "A", 0.95, ReviewStatus.APPROVED, []),
            SubtitleSegment(2, 1100, 2000, "B", 0.95, ReviewStatus.APPROVED, []),
        ]
        win._refresh_table()
        win.show()
        win._switch_tab("review")
        app.processEvents()

        emitted: list[tuple[int, int]] = []
        win._table.rowMergeRequested.connect(lambda s, t: emitted.append((s, t)))

        mime_same = QMimeData()
        mime_same.setData(_SEG_MIME, b"0")
        row0_center = QPointF(win._table.visualItemRect(win._table.item(0, 0)).center())

        # Same row (0 -> 0) must be rejected even when source is self.
        drop_same = QDropEvent(
            row0_center,
            Qt.DropAction.MoveAction,
            mime_same,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        monkeypatch.setattr(drop_same, "source", lambda: win._table)
        win._table.dropEvent(drop_same)
        assert not drop_same.isAccepted()

        # External source (source() is None) onto row 1 must be rejected.
        row1_center = QPointF(win._table.visualItemRect(win._table.item(1, 0)).center())
        drop_ext = QDropEvent(
            row1_center,
            Qt.DropAction.MoveAction,
            mime_same,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win._table.dropEvent(drop_ext)
        assert not drop_ext.isAccepted()
        assert emitted == []
    finally:
        win.close()
