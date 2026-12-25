"""Interactive PySide6 widget for selecting and adjusting the rectangular green subtitle ROI."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from ..models import ROIRect

_HANDLE_SIZE = 10.0


class ROICanvas(QWidget):
    """Displays a video frame with a draggable/resizable green rectangular ROI overlay."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        on_roi_change: Callable[[ROIRect], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_roi_change = on_roi_change
        self._roi = ROIRect()
        self._pixmap: QPixmap | None = None
        self._frame_w = 0
        self._frame_h = 0
        self._img_rect = QRectF(0, 0, 1, 1)

        self._drag_mode: str | None = None  # "new", "move", "nw", "ne", "sw", "se"
        self._drag_start = QPointF()
        self._drag_start_roi = ROIRect()

        self._dark_mode = True
        self._placeholder_text = (
            "Open a video file to preview frames\nand draw the subtitle extraction box"
        )
        self._badge_template = "SUBTITLE AREA  {w}×{h}px"

        self.setMinimumSize(480, 300)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_theme(self, dark: bool) -> None:
        self._dark_mode = dark
        self.update()

    def set_texts(self, placeholder: str, badge_template: str) -> None:
        self._placeholder_text = placeholder
        self._badge_template = badge_template
        self.update()

    @property
    def roi(self) -> ROIRect:
        return self._roi.clamped()

    def set_roi(self, roi: ROIRect, *, notify: bool = False) -> None:
        self._roi = roi.clamped()
        self.update()
        if notify and self._on_roi_change is not None:
            self._on_roi_change(self._roi)

    def set_frame(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self._frame_w = w
        self._frame_h = h
        self._pixmap = QPixmap.fromImage(qimg)
        self.update()

    def _compute_image_rect(self) -> QRectF:
        if self._pixmap is None or self._frame_w <= 0 or self._frame_h <= 0:
            return QRectF(self.rect())
        cw = float(max(1, self.width()))
        ch = float(max(1, self.height()))
        scale = min(cw / self._frame_w, ch / self._frame_h)
        dw = self._frame_w * scale
        dh = self._frame_h * scale
        return QRectF((cw - dw) / 2.0, (ch - dh) / 2.0, dw, dh)

    def _roi_to_rect(self, roi: ROIRect, img_rect: QRectF) -> QRectF:
        r = roi.clamped()
        return QRectF(
            img_rect.x() + r.x * img_rect.width(),
            img_rect.y() + r.y * img_rect.height(),
            r.w * img_rect.width(),
            r.h * img_rect.height(),
        )

    def _pos_to_norm(self, pt: QPointF) -> tuple[float, float]:
        r = self._img_rect
        nx = (pt.x() - r.x()) / max(1.0, r.width())
        ny = (pt.y() - r.y()) / max(1.0, r.height())
        return max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))

    def _hit_test(self, pt: QPointF) -> str:
        box = self._roi_to_rect(self._roi, self._img_rect)
        tol = _HANDLE_SIZE + 5.0
        corners = {
            "nw": box.topLeft(),
            "ne": box.topRight(),
            "sw": box.bottomLeft(),
            "se": box.bottomRight(),
        }
        for name, c in corners.items():
            if abs(pt.x() - c.x()) <= tol and abs(pt.y() - c.y()) <= tol:
                return name
        if box.contains(pt):
            return "move"
        return "new"

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        bg = QColor("#0b0d10") if self._dark_mode else QColor("#e5e7eb")
        painter.fillRect(self.rect(), bg)

        if self._pixmap is None:
            font = QFont("Arial", 13, QFont.Weight.Bold)
            painter.setFont(font)
            painter.setPen(QColor("#8b949e") if self._dark_mode else QColor("#4b5563"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                self._placeholder_text,
            )
            return

        self._img_rect = self._compute_image_rect()
        painter.drawPixmap(self._img_rect.toRect(), self._pixmap)

        box = self._roi_to_rect(self._roi, self._img_rect)
        ir = self._img_rect

        # Darken areas outside the subtitle band
        shade = QColor(0, 0, 0, 120)
        painter.fillRect(QRectF(ir.left(), ir.top(), ir.width(), max(0.0, box.top() - ir.top())), shade)
        painter.fillRect(
            QRectF(ir.left(), box.bottom(), ir.width(), max(0.0, ir.bottom() - box.bottom())), shade
        )
        painter.fillRect(QRectF(ir.left(), box.top(), max(0.0, box.left() - ir.left()), box.height()), shade)
        painter.fillRect(
            QRectF(box.right(), box.top(), max(0.0, ir.right() - box.right()), box.height()), shade
        )

        # Apple HIG green rectangular border & corner handles
        border_col = QColor("#30d158") if self._dark_mode else QColor("#1e8e3e")
        painter.setPen(QPen(border_col, 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(box, 4.0, 4.0)

        hs = _HANDLE_SIZE
        painter.setBrush(QColor("#ffffff"))
        painter.setPen(QPen(border_col, 2))
        for c in (box.topLeft(), box.topRight(), box.bottomLeft(), box.bottomRight()):
            painter.drawRoundedRect(QRectF(c.x() - hs / 2, c.y() - hs / 2, hs, hs), 2.5, 2.5)

        # Readable pill badge behind dimensions text
        px1, py1, px2, py2 = self._roi.to_pixels(self._frame_w, self._frame_h)
        label = self._badge_template.format(w=px2 - px1, h=py2 - py1)
        font = QFont("Arial", 10, QFont.Weight.Bold)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(label) + 14.0
        th = fm.height() + 6.0
        by = box.top() - th - 6.0 if box.top() - th - 10.0 > ir.top() else box.top() + 8.0
        badge_rect = QRectF(box.left() + 4.0, by, tw, th)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 175))
        painter.drawRoundedRect(badge_rect, 5.0, 5.0)
        painter.setPen(QColor("#30d158") if self._dark_mode else QColor("#86efac"))
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, label)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is None or event.button() != Qt.MouseButton.LeftButton:
            return
        pt = event.position()
        self._drag_mode = self._hit_test(pt)
        self._drag_start = pt
        self._drag_start_roi = self._roi.clamped()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is None:
            return
        pt = event.position()
        if self._drag_mode is None:
            mode = self._hit_test(pt)
            cursor_map = {
                "nw": Qt.CursorShape.SizeFDiagCursor,
                "se": Qt.CursorShape.SizeFDiagCursor,
                "ne": Qt.CursorShape.SizeBDiagCursor,
                "sw": Qt.CursorShape.SizeBDiagCursor,
                "move": Qt.CursorShape.SizeAllCursor,
                "new": Qt.CursorShape.CrossCursor,
            }
            self.setCursor(cursor_map.get(mode, Qt.CursorShape.CrossCursor))
            return

        nx0, ny0 = self._pos_to_norm(self._drag_start)
        nx1, ny1 = self._pos_to_norm(pt)
        r0 = self._drag_start_roi

        if self._drag_mode == "new":
            x = min(nx0, nx1)
            y = min(ny0, ny1)
            w = max(0.02, abs(nx1 - nx0))
            h = max(0.02, abs(ny1 - ny0))
            self._roi = ROIRect(x=x, y=y, w=w, h=h).clamped()
        elif self._drag_mode == "move":
            x = max(0.0, min(1.0 - r0.w, r0.x + (nx1 - nx0)))
            y = max(0.0, min(1.0 - r0.h, r0.y + (ny1 - ny0)))
            self._roi = ROIRect(x=x, y=y, w=r0.w, h=r0.h).clamped()
        else:
            x1, y1 = r0.x, r0.y
            x2, y2 = r0.x + r0.w, r0.y + r0.h
            if "w" in self._drag_mode:
                x1 = min(nx1, x2 - 0.02)
            if "e" in self._drag_mode:
                x2 = max(nx1, x1 + 0.02)
            if "n" in self._drag_mode:
                y1 = min(ny1, y2 - 0.02)
            if "s" in self._drag_mode:
                y2 = max(ny1, y1 + 0.02)
            self._roi = ROIRect(x=x1, y=y1, w=x2 - x1, h=y2 - y1).clamped()

        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_mode is not None and event.button() == Qt.MouseButton.LeftButton:
            self._drag_mode = None
            if self._on_roi_change is not None:
                self._on_roi_change(self._roi.clamped())
