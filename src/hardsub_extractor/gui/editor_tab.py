"""Premiere Pro-style Stage 4 Video Editor workspace (`4 Edit & Export`)."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QDrag,
    QFont,
    QImage,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QShortcut,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..models import ReviewStatus, SubtitleSegment
from ..pipeline import inspect_video
from ..tts_sync import TTSResult
from ..video_editor import (
    AudioPreviewPlayer,
    BlurMask,
    TimelineClip,
    VideoEditorProject,
    build_audio_preview_wav,
    classify_media_file,
    generate_proxy_video,
    parse_srt_segments,
    probe_media_info,
    render_masks_on_frame,
)
from .export_dialog import ExportVideoDialog
from .tts_dialog import TTSOptionsDialog

_MIME_ASSET = "application/x-harsub-asset"
_MIME_EFFECT = "application/x-harsub-effect"


def _extract_supported_drop_paths(mime: Any) -> list[str]:
    if mime is None or not mime.hasUrls():
        return []
    paths: list[str] = []
    for url in mime.urls():
        if not url.isLocalFile():
            continue
        p = url.toLocalFile()
        if p and Path(p).is_file() and classify_media_file(p) is not None:
            paths.append(str(Path(p)))
    return paths


def _fmt_timecode(ms: int, fps: float = 30.0) -> str:
    ms = max(0, int(ms))
    total_s, rem_ms = divmod(ms, 1000)
    h, rem_s = divmod(total_s, 3600)
    m, s = divmod(rem_s, 60)
    ff = int(round((rem_ms / 1000.0) * max(1.0, fps))) % max(1, int(round(fps)))
    return f"{h:02d}:{m:02d}:{s:02d}:{ff:02d}"


class _ProxyBuildWorker(QThread):
    done = Signal(str)

    def __init__(self, source_path: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._src = source_path
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        try:
            out = generate_proxy_video(self._src, height=540, stop_event=self._stop)
            self.done.emit(str(out))
        except Exception:
            self.done.emit(self._src)


class _AudioMixWorker(QThread):
    done = Signal(object)

    def __init__(self, project: VideoEditorProject, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._project = project

    def run(self) -> None:
        wav = build_audio_preview_wav(self._project)
        self.done.emit(wav)


class _DraggableAssetList(QListWidget):
    """Project Bin list that drags JSON asset descriptors to the Timeline and accepts OS file drops."""

    external_files_dropped = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)

    def startDrag(self, supportedActions: Qt.DropAction) -> None:  # noqa: N802
        item = self.currentItem()
        if item is None:
            return
        payload = item.data(Qt.ItemDataRole.UserRole)
        if not payload:
            return
        from PySide6.QtCore import QMimeData

        mime = QMimeData()
        mime.setData(_MIME_ASSET, json.dumps(payload).encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)

    def dragEnterEvent(self, event: Any) -> None:  # noqa: N802
        if _extract_supported_drop_paths(event.mimeData()):
            event.acceptProposedAction()
            return
        event.ignore()

    def dragMoveEvent(self, event: Any) -> None:  # noqa: N802
        if _extract_supported_drop_paths(event.mimeData()):
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event: Any) -> None:  # noqa: N802
        paths = _extract_supported_drop_paths(event.mimeData())
        if paths:
            self.external_files_dropped.emit(paths)
            event.acceptProposedAction()
            return
        event.ignore()


class _DraggableEffectList(QListWidget):
    """Effects list that drags Gaussian Blur onto Monitor masks or Effect Controls."""

    def startDrag(self, supportedActions: Qt.DropAction) -> None:  # noqa: N802
        item = self.currentItem()
        if item is None:
            return
        eff_id = item.data(Qt.ItemDataRole.UserRole)
        if not eff_id:
            return
        from PySide6.QtCore import QMimeData

        mime = QMimeData()
        mime.setData(_MIME_EFFECT, str(eff_id).encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)


class _ProgramCanvas(QWidget):
    """Interactive 16:9 Program Monitor displaying live blurred frames, masks, and subtitle overlay."""

    interaction_started = Signal()
    mask_changed = Signal(str)
    mask_selected = Signal(str)
    text_selected = Signal()
    effect_dropped_on_mask = Signal(str, str)
    text_moved = Signal(float, float)
    draw_mask_created = Signal(float, float, float, float)
    external_files_dropped = Signal(list)

    def __init__(self, project: VideoEditorProject, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._project = project
        self._frame_bgr: np.ndarray | None = None
        self._cached_qimg: QImage | None = None
        self._cached_rgb_buf: np.ndarray | None = None
        self._time_ms: int = 0
        self._subtitle_text: str = ""
        self._selected_mask_id: str | None = None
        self._draw_mode: bool = False

        self._drag_kind: str | None = None  # mask_move | mask_resize | mask_draw | text_move
        self._resize_corner: str = ""
        self._drag_start_norm: tuple[float, float] = (0.0, 0.0)
        self._orig_rect: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._draw_cur_norm: tuple[float, float] | None = None

        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setMinimumHeight(240)

    def set_draw_mode(self, enabled: bool) -> None:
        self._draw_mode = enabled
        self.setCursor(
            Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor
        )

    def set_selected_mask(self, mask_id: str | None) -> None:
        self._selected_mask_id = mask_id
        self.update()

    def invalidate_mask_cache(self) -> None:
        self._cached_qimg = None
        self.update()

    def _rebuild_qimage(self) -> None:
        if self._frame_bgr is None or self._frame_bgr.size == 0:
            self._cached_qimg = None
            self._cached_rgb_buf = None
            return
        frame = self._frame_bgr
        fh, fw = frame.shape[:2]
        if fw > 640:
            nh = max(2, int(round(fh * (640.0 / fw))))
            frame = cv2.resize(frame, (640, nh), interpolation=cv2.INTER_AREA)
        rendered = render_masks_on_frame(frame, self._project.masks, self._time_ms)
        rgb = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
        self._cached_rgb_buf = np.ascontiguousarray(rgb)
        h, w, ch = self._cached_rgb_buf.shape
        self._cached_qimg = QImage(
            self._cached_rgb_buf.data, w, h, ch * w, QImage.Format.Format_RGB888
        )

    def set_frame(self, frame_bgr: np.ndarray | None, time_ms: int, subtitle_text: str) -> None:
        frame_changed = frame_bgr is not self._frame_bgr or (
            frame_bgr is not None and time_ms != self._time_ms and any(
                m.start_ms is not None or m.end_ms is not None for m in self._project.masks
            )
        )
        self._frame_bgr = frame_bgr
        self._time_ms = time_ms
        self._subtitle_text = subtitle_text
        if frame_bgr is None:
            self._cached_qimg = None
            self._cached_rgb_buf = None
        elif frame_changed or self._cached_qimg is None:
            self._rebuild_qimage()
        self.update()

    def _video_rect(self) -> QRectF:
        w = max(1, self.width())
        h = max(1, self.height())
        aspect = (
            (self._project.video_width / max(1, self._project.video_height))
            if self._project.video_width > 0
            else (16.0 / 9.0)
        )
        if w / h > aspect:
            vh = float(h)
            vw = vh * aspect
        else:
            vw = float(w)
            vh = vw / aspect
        return QRectF((w - vw) / 2.0, (h - vh) / 2.0, vw, vh)

    def _to_norm(self, pos: QPointF) -> tuple[float, float]:
        vr = self._video_rect()
        nx = max(0.0, min(1.0, (pos.x() - vr.left()) / max(1.0, vr.width())))
        ny = max(0.0, min(1.0, (pos.y() - vr.top()) / max(1.0, vr.height())))
        return nx, ny

    def _mask_rect_px(self, mask: BlurMask, vr: QRectF) -> QRectF:
        return QRectF(
            vr.left() + mask.x * vr.width(),
            vr.top() + mask.y * vr.height(),
            mask.w * vr.width(),
            mask.h * vr.height(),
        )

    def _text_hit_rect(self, vr: QRectF) -> QRectF:
        cx = vr.left() + self._project.subtitle_style.pos_x * vr.width()
        cy = vr.top() + self._project.subtitle_style.pos_y * vr.height()
        bw = min(vr.width() * 0.85, max(180.0, len(self._subtitle_text) * 10.0))
        bh = max(34.0, self._project.subtitle_style.font_size * (vr.height() / 1080.0) * 1.6)
        return QRectF(cx - bw / 2.0, cy - bh / 2.0, bw, bh)

    def paintEvent(self, event: Any) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#09090b"))

        vr = self._video_rect()
        if self._frame_bgr is not None and self._frame_bgr.size > 0:
            if self._cached_qimg is None:
                self._rebuild_qimage()
            if self._cached_qimg is not None:
                painter.drawImage(vr, self._cached_qimg)
        else:
            painter.fillRect(vr, QColor("#141418"))
            painter.setPen(QColor("#71717a"))
            painter.drawText(
                vr,
                Qt.AlignmentFlag.AlignCenter,
                "Drop Video onto V1 or open a session to preview",
            )

        # Draw mask rectangles & handles
        for m in self._project.masks:
            r = self._mask_rect_px(m, vr)
            is_sel = m.mask_id == self._selected_mask_id
            color = QColor("#38bdf8" if m.has_blur else "#f59e0b")
            pen = QPen(color, 2.0 if is_sel else 1.2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRect(r)
            tag = f"{m.name}{' [Blur]' if m.has_blur else ' [No Effect]'}"
            painter.fillRect(QRectF(r.left(), max(vr.top(), r.top() - 16), 145, 16), color)
            painter.setPen(QColor("#09090b"))
            f_tag = painter.font()
            f_tag.setPointSize(8)
            f_tag.setBold(True)
            painter.setFont(f_tag)
            painter.drawText(
                QRectF(r.left() + 3, max(vr.top(), r.top() - 16), 140, 16),
                Qt.AlignmentFlag.AlignVCenter,
                tag,
            )
            if is_sel:
                for pt in (r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight()):
                    painter.fillRect(QRectF(pt.x() - 4, pt.y() - 4, 8, 8), color)

        if self._draw_mode and self._drag_kind == "mask_draw" and self._draw_cur_norm is not None:
            sx, sy = self._drag_start_norm
            ex, ey = self._draw_cur_norm
            rx, ry = min(sx, ex), min(sy, ey)
            rw, rh = abs(ex - sx), abs(ey - sy)
            painter.setPen(QPen(QColor("#38bdf8"), 2.0, Qt.PenStyle.DotLine))
            painter.drawRect(
                QRectF(vr.left() + rx * vr.width(), vr.top() + ry * vr.height(), rw * vr.width(), rh * vr.height())
            )

        # Draw live styled translated subtitle overlay
        if self._subtitle_text and not self._project.track_muted.get("T1", False):
            st = self._project.subtitle_style
            scale_px = max(11, int(round(st.font_size * (vr.height() / 1080.0))))
            font = QFont(st.font_family or "Arial")
            font.setPixelSize(scale_px)
            font.setBold(True)
            cx = vr.left() + st.pos_x * vr.width()
            cy = vr.top() + st.pos_y * vr.height()

            painter.setFont(font)
            fm = painter.fontMetrics()
            lines = self._subtitle_text.splitlines() or [self._subtitle_text]
            line_h = fm.height() + 2
            total_h = line_h * len(lines)
            y0 = cy - total_h / 2.0 + fm.ascent()

            path = QPainterPath()
            for idx, line in enumerate(lines):
                lw = fm.horizontalAdvance(line)
                path.addText(cx - lw / 2.0, y0 + idx * line_h, font, line)

            out_w = max(0.0, float(st.outline_width) * (vr.height() / 540.0))
            if out_w > 0.2:
                painter.strokePath(path, QPen(QColor(st.outline_color), out_w * 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.fillPath(path, QColor(st.fill_color))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        vr = self._video_rect()
        pos = event.position()
        nx, ny = self._to_norm(pos)

        if self._draw_mode:
            self._drag_kind = "mask_draw"
            self._drag_start_norm = (nx, ny)
            self._draw_cur_norm = (nx, ny)
            return

        # 1) Mask corner resize handles take top priority
        for m in reversed(self._project.masks):
            r = self._mask_rect_px(m, vr)
            corners = {
                "tl": r.topLeft(),
                "tr": r.topRight(),
                "bl": r.bottomLeft(),
                "br": r.bottomRight(),
            }
            for cname, cpt in corners.items():
                if (pos - cpt).manhattanLength() <= 10:
                    self.interaction_started.emit()
                    self._selected_mask_id = m.mask_id
                    self._drag_kind = "mask_resize"
                    self._resize_corner = cname
                    self._orig_rect = (m.x, m.y, m.w, m.h)
                    self.mask_selected.emit(m.mask_id)
                    self.update()
                    return

        # 2) Subtitle text overlay sits above masks visually
        if self._subtitle_text and self._text_hit_rect(vr).contains(pos):
            self.interaction_started.emit()
            self._drag_kind = "text_move"
            self._drag_start_norm = (nx, ny)
            st = self._project.subtitle_style
            self._orig_rect = (st.pos_x, st.pos_y, 0.0, 0.0)
            self.text_selected.emit()
            return

        # 3) Mask interior move
        for m in reversed(self._project.masks):
            r = self._mask_rect_px(m, vr)
            if r.contains(pos):
                self.interaction_started.emit()
                self._selected_mask_id = m.mask_id
                self._drag_kind = "mask_move"
                self._drag_start_norm = (nx, ny)
                self._orig_rect = (m.x, m.y, m.w, m.h)
                self.mask_selected.emit(m.mask_id)
                self.update()
                return

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if not self._drag_kind:
            return
        nx, ny = self._to_norm(event.position())
        if self._drag_kind == "mask_draw":
            self._draw_cur_norm = (nx, ny)
            self.update()
            return

        if self._drag_kind == "text_move":
            dx = nx - self._drag_start_norm[0]
            dy = ny - self._drag_start_norm[1]
            px = max(0.05, min(0.95, self._orig_rect[0] + dx))
            py = max(0.05, min(0.95, self._orig_rect[1] + dy))
            self._project.subtitle_style.pos_x = px
            self._project.subtitle_style.pos_y = py
            self.text_moved.emit(px, py)
            self.update()
            return

        mask = next((m for m in self._project.masks if m.mask_id == self._selected_mask_id), None)
        if mask is None:
            return
        ox, oy, ow, oh = self._orig_rect
        if self._drag_kind == "mask_move":
            mask.x = max(0.0, min(1.0 - ow, ox + (nx - self._drag_start_norm[0])))
            mask.y = max(0.0, min(1.0 - oh, oy + (ny - self._drag_start_norm[1])))
        elif self._drag_kind == "mask_resize":
            x1, y1, x2, y2 = ox, oy, ox + ow, oy + oh
            if "l" in self._resize_corner:
                x1 = min(x2 - 0.03, nx)
            if "r" in self._resize_corner:
                x2 = max(x1 + 0.03, nx)
            if "t" in self._resize_corner:
                y1 = min(y2 - 0.03, ny)
            if "b" in self._resize_corner:
                y2 = max(y1 + 0.03, ny)
            mask.x, mask.y, mask.w, mask.h = x1, y1, x2 - x1, y2 - y1
        self._cached_qimg = None
        self.mask_changed.emit(mask.mask_id)
        self.update()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_kind == "mask_draw" and self._draw_cur_norm is not None:
            sx, sy = self._drag_start_norm
            ex, ey = self._draw_cur_norm
            rx, ry = min(sx, ex), min(sy, ey)
            rw, rh = abs(ex - sx), abs(ey - sy)
            if rw >= 0.03 and rh >= 0.03:
                self.draw_mask_created.emit(rx, ry, rw, rh)
            self._draw_cur_norm = None
            self.set_draw_mode(False)
        self._drag_kind = None
        self.update()

    def dragEnterEvent(self, event: Any) -> None:  # noqa: N802
        if event.mimeData().hasFormat(_MIME_EFFECT) or _extract_supported_drop_paths(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event: Any) -> None:  # noqa: N802
        ext_paths = _extract_supported_drop_paths(event.mimeData())
        if ext_paths:
            self.external_files_dropped.emit(ext_paths)
            event.acceptProposedAction()
            return
        if not event.mimeData().hasFormat(_MIME_EFFECT):
            return
        eff_id = bytes(event.mimeData().data(_MIME_EFFECT)).decode("utf-8")
        vr = self._video_rect()
        pos = event.position()
        target_id = self._selected_mask_id
        for m in reversed(self._project.masks):
            if self._mask_rect_px(m, vr).contains(pos):
                target_id = m.mask_id
                break
        if target_id:
            self.effect_dropped_on_mask.emit(target_id, eff_id)
            event.acceptProposedAction()


class _TimelineCanvas(QWidget):
    """Multi-track Premiere Pro timeline supporting Mask layers, Asset/Effect drops, context delete, move, trim, and scrub."""

    interaction_started = Signal()
    playhead_moved = Signal(int)
    clip_selected = Signal(str)
    mask_selected = Signal(str)
    text_layer_selected = Signal()
    audio_layer_selected = Signal(str)
    other_layer_selected = Signal()
    delete_mask_requested = Signal(str)
    delete_clip_requested = Signal(str)
    tts_requested = Signal()
    mask_timing_changed = Signal(str)
    timeline_changed = Signal()
    asset_dropped = Signal(dict, str, int)
    effect_dropped = Signal(str, str)
    external_files_dropped = Signal(list, str, int)

    _BASE_TRACKS = ("T1", "V1", "A1", "A2")
    _RULER_H = 24
    _ROW_H = 30
    _HEADER_W = 114

    def __init__(
        self,
        project: VideoEditorProject,
        tts_label_fn: Callable[[], str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._project = project
        self._tts_label_fn = tts_label_fn
        self._playhead_ms: int = 0
        self._zoom: float = 1.0
        self._snap: bool = True
        self._selected_clip_id: str | None = None
        self._selected_mask_id: str | None = None

        self._drag_mode: str | None = None  # scrub | move | trim_l | trim_r | mask_move | mask_trim_l | mask_trim_r
        self._drag_clip_id: str | None = None
        self._drag_mask_id: str | None = None
        self._drag_start_x: float = 0.0
        self._orig_clip: tuple[int, int, int] = (0, 0, 0)  # start_ms, source_in_ms/end_ms, duration_ms

        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self._sync_height()
        self.setMinimumWidth(680)

    def _rows(self) -> list[tuple[str, Any]]:
        rows: list[tuple[str, Any]] = [("mask", m) for m in self._project.masks]
        for tr in self._BASE_TRACKS:
            rows.append(("track", tr))
        return rows

    def _sync_height(self) -> None:
        h = self._RULER_H + len(self._rows()) * self._ROW_H + 6
        if self.minimumHeight() != h:
            self.setMinimumHeight(h)

    def set_selected_mask(self, mask_id: str | None) -> None:
        self._selected_mask_id = mask_id
        self.update()

    def set_playhead(self, ms: int) -> None:
        self._playhead_ms = max(0, int(ms))
        self.update()

    def set_zoom(self, zoom: float) -> None:
        self._zoom = max(0.5, min(5.0, float(zoom)))
        self.update()

    def set_snap(self, enabled: bool) -> None:
        self._snap = bool(enabled)

    def _px_per_sec(self) -> float:
        total_s = max(5.0, self._project.total_duration_ms() / 1000.0)
        avail = max(360.0, float(self.width() - self._HEADER_W - 18))
        return (avail / total_s) * self._zoom

    def _ms_to_x(self, ms: int) -> float:
        return self._HEADER_W + (ms / 1000.0) * self._px_per_sec()

    def _x_to_ms(self, x: float) -> int:
        px_s = max(1.0, self._px_per_sec())
        return max(0, int(round(((x - self._HEADER_W) / px_s) * 1000.0)))

    def _snap_ms(self, ms: int, ignore_id: str | None = None) -> int:
        if not self._snap:
            return max(0, ms)
        thresh_ms = int(round((8.0 / max(1.0, self._px_per_sec())) * 1000.0))
        targets = [0, self._playhead_ms]
        for c in self._project.clips:
            if c.clip_id != ignore_id:
                targets.extend([c.start_ms, c.end_ms])
        total_ms = self._project.total_duration_ms()
        for m in self._project.masks:
            if m.mask_id != ignore_id:
                targets.extend([m.start_ms or 0, m.end_ms if m.end_ms is not None else total_ms])
        for t in targets:
            if abs(ms - t) <= thresh_ms:
                return max(0, t)
        return max(0, ms)

    def _row_at_y(self, y: float) -> tuple[str, Any] | None:
        if y < self._RULER_H:
            return None
        rows = self._rows()
        idx = int((y - self._RULER_H) // self._ROW_H)
        if 0 <= idx < len(rows):
            return rows[idx]
        return None

    def _mask_span_ms(self, m: BlurMask) -> tuple[int, int]:
        total_ms = self._project.total_duration_ms()
        s = max(0, m.start_ms if m.start_ms is not None else 0)
        e = max(s + 300, m.end_ms if m.end_ms is not None else total_ms)
        return s, e

    def _mask_rect(self, row_idx: int, m: BlurMask) -> QRectF:
        s, e = self._mask_span_ms(m)
        y = self._RULER_H + row_idx * self._ROW_H + 4
        x1 = self._ms_to_x(s)
        w = max(16.0, ((e - s) / 1000.0) * self._px_per_sec())
        return QRectF(x1, y, w, self._ROW_H - 8)

    def _clip_rect(self, clip: TimelineClip) -> QRectF:
        rows = self._rows()
        idx = next(
            (i for i, (kind, val) in enumerate(rows) if kind == "track" and val == clip.track),
            len(self._project.masks) + 1,
        )
        y = self._RULER_H + idx * self._ROW_H + 4
        x1 = self._ms_to_x(clip.start_ms)
        w = max(16.0, ((clip.duration_ms) / 1000.0) * self._px_per_sec())
        return QRectF(x1, y, w, self._ROW_H - 8)

    def paintEvent(self, _event: Any) -> None:  # noqa: N802
        self._sync_height()
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#111114"))

        # Ruler
        p.fillRect(0, 0, self.width(), self._RULER_H, QColor("#18181b"))
        p.setPen(QColor("#27272a"))
        p.drawLine(0, self._RULER_H, self.width(), self._RULER_H)
        p.setPen(QColor("#a1a1aa"))
        f = p.font()
        f.setPointSize(8)
        p.setFont(f)
        p.drawText(8, 16, "Layer / Track")

        total_ms = self._project.total_duration_ms()
        step_s = max(1, int(round(total_ms / 1000.0 / 8.0)))
        for s in range(0, int(total_ms / 1000.0) + step_s, step_s):
            tx = self._ms_to_x(s * 1000)
            p.setPen(QColor("#3f3f46"))
            p.drawLine(int(tx), self._RULER_H - 6, int(tx), self._RULER_H)
            mm, ss = divmod(s, 60)
            p.setPen(QColor("#a1a1aa"))
            p.drawText(int(tx) + 3, 15, f"{mm:02d}:{ss:02d}")

        colors = {
            "T1": QColor("#10b981"),
            "V1": QColor("#3b82f6"),
            "A1": QColor("#22c55e"),
            "A2": QColor("#a855f7"),
        }
        names = {"T1": "T1 · Sub", "V1": "V1 · Video", "A1": "A1 · Orig", "A2": "A2 · Audio"}

        rows = self._rows()
        for idx, (kind, val) in enumerate(rows):
            y = self._RULER_H + idx * self._ROW_H
            p.fillRect(0, y, self._HEADER_W, self._ROW_H, QColor("#16161a"))
            p.setPen(QColor("#27272a"))
            p.drawLine(0, y + self._ROW_H, self.width(), y + self._ROW_H)
            p.drawLine(self._HEADER_W, y, self._HEADER_W, y + self._ROW_H)

            if kind == "mask":
                m: BlurMask = val
                m_idx = idx + 1
                col = QColor("#38bdf8" if m.has_blur else "#f59e0b")
                p.setPen(QColor("#71717a") if not m.enabled else col)
                p.drawText(8, y + 19, f"M{m_idx} · {m.name}")

                r = self._mask_rect(idx, m)
                fill = QColor(col.red(), col.green(), col.blue(), 65 if m.enabled else 22)
                p.fillRect(r, fill)
                p.setPen(QPen(QColor("#ffffff") if m.mask_id == self._selected_mask_id else col, 1.5))
                p.drawRect(r)
                p.setPen(QColor("#f4f4f5"))
                lbl = f"{m.name} [{'Gaussian Blur' if m.has_blur else 'Drop Effect'}]"
                p.drawText(r.adjusted(6, 0, -6, 0), Qt.AlignmentFlag.AlignVCenter, lbl)
            else:
                tr: str = val
                muted = self._project.track_muted.get(tr, False)
                p.setPen(QColor("#71717a") if muted else colors[tr])
                p.drawText(8, y + 19, f"{names[tr]}{' [M]' if muted else ''}")

        # Clips on T1, V1, A1, A2
        for c in self._project.clips:
            r = self._clip_rect(c)
            col = colors.get(c.track, QColor("#3b82f6"))
            fill = QColor(col.red(), col.green(), col.blue(), 65 if not c.muted else 22)
            p.fillRect(r, fill)
            p.setPen(QPen(QColor("#ffffff") if c.clip_id == self._selected_clip_id else col, 1.5))
            p.drawRect(r)
            p.setPen(QColor("#f4f4f5"))
            p.drawText(r.adjusted(6, 0, -6, 0), Qt.AlignmentFlag.AlignVCenter, c.label or c.track)

        # T1 individual subtitle block markers
        t1_row = len(self._project.masks)
        sub_clip = self._project.active_subtitle_clip()
        if sub_clip is not None:
            for seg in self._project.subtitles:
                s_ms = sub_clip.start_ms + max(0, seg.start_ms - sub_clip.source_in_ms)
                e_ms = sub_clip.start_ms + max(0, seg.end_ms - sub_clip.source_in_ms)
                if e_ms > sub_clip.start_ms and s_ms < sub_clip.end_ms:
                    x1 = self._ms_to_x(s_ms)
                    x2 = max(x1 + 3, self._ms_to_x(min(e_ms, sub_clip.end_ms)))
                    p.fillRect(
                        QRectF(x1, self._RULER_H + t1_row * self._ROW_H + 5, x2 - x1, 4),
                        QColor("#34d399"),
                    )

        # Playhead line
        px = self._ms_to_x(self._playhead_ms)
        p.setPen(QPen(QColor("#38bdf8"), 2.0))
        p.drawLine(int(px), 0, int(px), self.height())
        p.fillRect(QRectF(px - 5, 0, 10, 10), QColor("#38bdf8"))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        if pos.x() < self._HEADER_W:
            row = self._row_at_y(pos.y())
            if row and row[0] == "mask":
                m: BlurMask = row[1]
                self._selected_mask_id = m.mask_id
                self.mask_selected.emit(m.mask_id)
                self.update()
            elif row and row[0] == "track":
                if row[1] == "T1":
                    self.text_layer_selected.emit()
                elif row[1] in ("A1", "A2"):
                    ac = next((c for c in self._project.clips if c.track == row[1]), None)
                    if ac is not None:
                        self._selected_clip_id = ac.clip_id
                        self.audio_layer_selected.emit(ac.clip_id)
                        self.update()
                    else:
                        self.other_layer_selected.emit()
                else:
                    self.other_layer_selected.emit()
            return

        if pos.y() <= self._RULER_H:
            self._drag_mode = "scrub"
            ms = self._x_to_ms(pos.x())
            self._playhead_ms = ms
            self.playhead_moved.emit(ms)
            self.update()
            return

        # Hit-test Mask bars first
        for idx, m in enumerate(self._project.masks):
            r = self._mask_rect(idx, m)
            if r.contains(pos):
                self.interaction_started.emit()
                s_ms, e_ms = self._mask_span_ms(m)
                self._selected_mask_id = m.mask_id
                self._drag_mask_id = m.mask_id
                self._drag_start_x = pos.x()
                self._orig_clip = (s_ms, e_ms, e_ms - s_ms)
                if abs(pos.x() - r.left()) <= 7:
                    self._drag_mode = "mask_trim_l"
                elif abs(pos.x() - r.right()) <= 7:
                    self._drag_mode = "mask_trim_r"
                else:
                    self._drag_mode = "mask_move"
                self.mask_selected.emit(m.mask_id)
                self.update()
                return

        for c in reversed(self._project.clips):
            r = self._clip_rect(c)
            if r.contains(pos):
                self.interaction_started.emit()
                self._selected_clip_id = c.clip_id
                self._drag_clip_id = c.clip_id
                self._drag_start_x = pos.x()
                self._orig_clip = (c.start_ms, c.source_in_ms, c.duration_ms)
                if abs(pos.x() - r.left()) <= 7:
                    self._drag_mode = "trim_l"
                elif abs(pos.x() - r.right()) <= 7:
                    self._drag_mode = "trim_r"
                else:
                    self._drag_mode = "move"
                self.clip_selected.emit(c.clip_id)
                if c.track == "T1":
                    self.text_layer_selected.emit()
                elif c.track in ("A1", "A2"):
                    self.audio_layer_selected.emit(c.clip_id)
                else:
                    self.other_layer_selected.emit()
                self.update()
                return

        self._drag_mode = "scrub"
        ms = self._x_to_ms(pos.x())
        self._playhead_ms = ms
        self.playhead_moved.emit(ms)
        self.update()

    def contextMenuEvent(self, event: Any) -> None:  # noqa: N802
        pos = QPointF(event.pos())
        row = self._row_at_y(pos.y())
        target_mask: BlurMask | None = None
        target_clip: TimelineClip | None = None

        if row is not None and row[0] == "mask":
            target_mask = row[1]
        else:
            for c in reversed(self._project.clips):
                if self._clip_rect(c).contains(pos):
                    target_clip = c
                    break
            if target_clip is None and row is not None and row[0] == "track":
                target_clip = next(
                    (c for c in self._project.clips if c.track == row[1]),
                    None,
                )

        if target_mask is None and target_clip is None:
            return

        menu = QMenu(self)
        if target_mask is not None:
            act_del = QAction(f"Delete Layer ({target_mask.name})", menu)
            act_del.triggered.connect(
                lambda _=False, mid=target_mask.mask_id: self.delete_mask_requested.emit(mid)
            )
            menu.addAction(act_del)
        elif target_clip is not None:
            if target_clip.track == "T1":
                tts_label = (
                    self._tts_label_fn()
                    if self._tts_label_fn is not None
                    else "Text to Speech"
                )
                act_tts = QAction(tts_label, menu)
                act_tts.triggered.connect(lambda _=False: self.tts_requested.emit())
                menu.addAction(act_tts)
                menu.addSeparator()
            act_del = QAction(
                f"Delete Layer ({target_clip.track} · {target_clip.label or 'Clip'})", menu
            )
            act_del.triggered.connect(
                lambda _=False, cid=target_clip.clip_id: self.delete_clip_requested.emit(cid)
            )
            menu.addAction(act_del)
        menu.exec(event.globalPos())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position()
        if not self._drag_mode:
            hovered_trim = False
            for idx, m in enumerate(self._project.masks):
                r = self._mask_rect(idx, m)
                if r.contains(pos) and (abs(pos.x() - r.left()) <= 7 or abs(pos.x() - r.right()) <= 7):
                    hovered_trim = True
                    break
            if not hovered_trim:
                for c in self._project.clips:
                    r = self._clip_rect(c)
                    if r.contains(pos) and (abs(pos.x() - r.left()) <= 7 or abs(pos.x() - r.right()) <= 7):
                        hovered_trim = True
                        break
            self.setCursor(Qt.CursorShape.SizeHorCursor if hovered_trim else Qt.CursorShape.ArrowCursor)
            return

        if self._drag_mode == "scrub":
            ms = self._x_to_ms(pos.x())
            self._playhead_ms = ms
            self.playhead_moved.emit(ms)
            self.update()
            return

        delta_ms = int(round(((pos.x() - self._drag_start_x) / max(1.0, self._px_per_sec())) * 1000.0))

        if self._drag_mode in ("mask_move", "mask_trim_l", "mask_trim_r"):
            m = next((x for x in self._project.masks if x.mask_id == self._drag_mask_id), None)
            if m is None:
                return
            o_s, o_e, o_dur = self._orig_clip
            total_ms = self._project.total_duration_ms()
            if self._drag_mode == "mask_move":
                ns = self._snap_ms(max(0, min(max(0, total_ms - o_dur), o_s + delta_ms)), m.mask_id)
                m.start_ms = ns
                m.end_ms = ns + o_dur
            elif self._drag_mode == "mask_trim_l":
                ns = self._snap_ms(max(0, min(o_e - 300, o_s + delta_ms)), m.mask_id)
                m.start_ms = min(ns, o_e - 300)
                m.end_ms = o_e
            elif self._drag_mode == "mask_trim_r":
                ne = self._snap_ms(max(o_s + 300, min(total_ms, o_e + delta_ms)), m.mask_id)
                m.start_ms = o_s
                m.end_ms = max(o_s + 300, ne)
            self.mask_timing_changed.emit(m.mask_id)
            self.update()
            return

        clip = next((c for c in self._project.clips if c.clip_id == self._drag_clip_id), None)
        if clip is None:
            return
        o_start, o_in, o_dur = self._orig_clip
        if self._drag_mode == "move":
            clip.start_ms = self._snap_ms(max(0, o_start + delta_ms), clip.clip_id)
        elif self._drag_mode == "trim_l":
            max_delta = o_dur - 500
            d = max(-o_in, min(max_delta, delta_ms))
            clip.start_ms = o_start + d
            clip.source_in_ms = o_in + d
            clip.duration_ms = o_dur - d
        elif self._drag_mode == "trim_r":
            max_dur = max(500, (clip.source_duration_ms or (o_in + o_dur)) - o_in)
            clip.duration_ms = max(500, min(max_dur, o_dur + delta_ms))
        self.timeline_changed.emit()
        self.update()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:  # noqa: N802
        self._drag_mode = None
        self._drag_clip_id = None
        self._drag_mask_id = None

    def dragEnterEvent(self, event: Any) -> None:  # noqa: N802
        if (
            event.mimeData().hasFormat(_MIME_ASSET)
            or event.mimeData().hasFormat(_MIME_EFFECT)
            or _extract_supported_drop_paths(event.mimeData())
        ):
            event.acceptProposedAction()

    def dragMoveEvent(self, event: Any) -> None:  # noqa: N802
        if (
            event.mimeData().hasFormat(_MIME_ASSET)
            or event.mimeData().hasFormat(_MIME_EFFECT)
            or _extract_supported_drop_paths(event.mimeData())
        ):
            event.acceptProposedAction()

    def dropEvent(self, event: Any) -> None:  # noqa: N802
        pos = event.position()
        row = self._row_at_y(pos.y())
        ext_paths = _extract_supported_drop_paths(event.mimeData())
        if ext_paths:
            drop_ms = self._snap_ms(self._x_to_ms(pos.x()))
            track = row[1] if (row is not None and row[0] == "track") else ""
            self.external_files_dropped.emit(ext_paths, track, drop_ms)
            event.acceptProposedAction()
            return
        if event.mimeData().hasFormat(_MIME_EFFECT):
            eff_id = bytes(event.mimeData().data(_MIME_EFFECT)).decode("utf-8")
            target_mask_id = row[1].mask_id if (row is not None and row[0] == "mask") else ""
            self.effect_dropped.emit(target_mask_id, eff_id)
            event.acceptProposedAction()
            return
        if not event.mimeData().hasFormat(_MIME_ASSET):
            return
        payload = json.loads(bytes(event.mimeData().data(_MIME_ASSET)).decode("utf-8"))
        drop_ms = self._snap_ms(self._x_to_ms(pos.x()))
        track = row[1] if (row is not None and row[0] == "track") else "V1"
        self.asset_dropped.emit(payload, track, drop_ms)
        event.acceptProposedAction()


class VideoEditorTab(QWidget):
    """Premiere Pro-inspired 4-panel Video Editor (`4 Edit & Export`)."""

    def __init__(
        self,
        *,
        t_fn: Callable[..., str],
        theme_tokens: dict[str, str],
        on_toast: Callable[[bool, str], None] | None = None,
        max_undo: int = 20,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._t = t_fn
        self._p = theme_tokens
        self._on_toast = on_toast
        self._project = VideoEditorProject()
        self._cap: cv2.VideoCapture | None = None
        self._cap_path: str = ""
        self._cap_cursor_ms: int | None = None
        self._play_wall_origin: float = 0.0
        self._play_ms_origin: int = 0
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_play_tick)
        self._scrub_pending_ms: int | None = None
        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(16)
        self._scrub_timer.timeout.connect(self._flush_scrub_seek)
        self._playing = False
        self._playhead_ms = 0
        self._last_session_video_path: str = ""
        self._selected_mask_id: str | None = None
        self._selected_audio_clip_id: str | None = None
        self._active_layer_kind: str | None = None  # "mask" | "text" | "audio" | None
        self._audio_player = AudioPreviewPlayer()
        self._proxy_worker: _ProxyBuildWorker | None = None
        self._audio_worker: _AudioMixWorker | None = None

        self._max_undo = max(5, min(200, int(max_undo)))
        self._undo_stack: list[dict[str, Any]] = []
        self._redo_stack: list[dict[str, Any]] = []
        self._baseline_snap: dict[str, Any] = {}
        self._ctrl_undo_timer = QTimer(self)
        self._ctrl_undo_timer.setSingleShot(True)
        self._ctrl_undo_timer.setInterval(350)
        self._ctrl_undo_timer.timeout.connect(self._commit_ctrl_debounce)

        self._build_ui()
        self._setup_shortcuts()
        self._baseline_snap = self._capture_snapshot()
        self._apply_layer_tab_rules(auto_switch=False)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)

        v_split = QSplitter(Qt.Orientation.Vertical)
        top_split = QSplitter(Qt.Orientation.Horizontal)

        # ---- TOP-LEFT: Project | Effects | Effect Controls | Text Edit
        left_card = QFrame()
        left_card.setObjectName("Card")
        ll = QVBoxLayout(left_card)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)

        tab_bar = QHBoxLayout()
        tab_bar.setContentsMargins(6, 6, 6, 6)
        tab_bar.setSpacing(4)
        self._panel_btns: list[QPushButton] = []
        for idx, title in enumerate(
            ("Project", "Effects", "Effect Controls", "Text Edit", "Audio Edit")
        ):
            btn = QPushButton(title)
            btn.setObjectName("SegBtnActive" if idx == 0 else "SegBtn")
            btn.clicked.connect(lambda _=False, i=idx: self._switch_panel(i))
            tab_bar.addWidget(btn, 1)
            self._panel_btns.append(btn)
        ll.addLayout(tab_bar)

        self._left_stack = QStackedWidget()
        self._left_stack.addWidget(self._build_project_pane())
        self._left_stack.addWidget(self._build_effects_pane())
        self._left_stack.addWidget(self._build_controls_pane())
        self._left_stack.addWidget(self._build_text_pane())
        self._left_stack.addWidget(self._build_audio_pane())
        ll.addWidget(self._left_stack, 1)
        top_split.addWidget(left_card)

        # ---- TOP-RIGHT: Program Monitor
        right_card = QFrame()
        right_card.setObjectName("Card")
        rl = QVBoxLayout(right_card)
        rl.setContentsMargins(10, 8, 10, 8)
        rl.setSpacing(8)

        mon_hdr = QHBoxLayout()
        mon_title = QLabel(self._t("ed_program_title"))
        mon_title.setObjectName("CardTitle")
        mon_hdr.addWidget(mon_title)
        mon_hdr.addStretch(1)

        self._chk_proxy = QCheckBox("Pre-Proxy (540p)")
        self._chk_proxy.setChecked(True)
        self._chk_proxy.toggled.connect(self._on_proxy_toggled)
        mon_hdr.addWidget(self._chk_proxy)

        self._proxy_badge = QLabel("Source")
        self._proxy_badge.setObjectName("Muted")
        mon_hdr.addWidget(self._proxy_badge)

        self._btn_draw_mask = QPushButton("+ Draw Mask")
        self._btn_draw_mask.setCheckable(True)
        self._btn_draw_mask.toggled.connect(self._on_draw_mode_toggled)
        mon_hdr.addWidget(self._btn_draw_mask)

        self._btn_export = QPushButton(self._t("ed_export_btn"))
        self._btn_export.setObjectName("Primary")
        self._btn_export.clicked.connect(self._open_export_dialog)
        mon_hdr.addWidget(self._btn_export)
        rl.addLayout(mon_hdr)

        self._monitor = _ProgramCanvas(self._project)
        self._monitor.interaction_started.connect(self._push_undo_snapshot)
        self._monitor.mask_selected.connect(self._on_mask_layer_selected)
        self._monitor.text_selected.connect(self._on_text_layer_selected)
        self._monitor.mask_changed.connect(lambda _id: self._sync_mask_controls())
        self._monitor.effect_dropped_on_mask.connect(self._apply_effect_to_mask)
        self._monitor.text_moved.connect(self._on_canvas_text_moved)
        self._monitor.draw_mask_created.connect(self._add_mask_rect)
        self._monitor.external_files_dropped.connect(
            lambda paths: self.import_media_files(paths, auto_place=True, replace_existing=True)
        )
        rl.addWidget(self._monitor, 1)

        trans = QHBoxLayout()
        self._lbl_tc = QLabel("00:00:00:00")
        trans.addWidget(self._lbl_tc)
        trans.addStretch(1)
        btn_prev = QPushButton("◀|")
        btn_prev.clicked.connect(lambda: self._step_frame(-1))
        trans.addWidget(btn_prev)
        self._btn_play = QPushButton("▶ Play")
        self._btn_play.clicked.connect(self._toggle_play)
        trans.addWidget(self._btn_play)
        btn_next = QPushButton("|▶")
        btn_next.clicked.connect(lambda: self._step_frame(1))
        trans.addWidget(btn_next)
        trans.addStretch(1)
        self._lbl_dur = QLabel("00:00:00:00")
        self._lbl_dur.setObjectName("Muted")
        trans.addWidget(self._lbl_dur)
        rl.addLayout(trans)

        top_split.addWidget(right_card)
        top_split.setSizes([450, 650])
        v_split.addWidget(top_split)

        # ---- BOTTOM: Multi-track Timeline
        tl_card = QFrame()
        tl_card.setObjectName("Card")
        tll = QVBoxLayout(tl_card)
        tll.setContentsMargins(10, 8, 10, 8)
        tll.setSpacing(6)

        tl_hdr = QHBoxLayout()
        tl_title = QLabel(self._t("ed_timeline_title"))
        tl_title.setObjectName("CardTitle")
        tl_hdr.addWidget(tl_title)
        tl_hdr.addStretch(1)

        btn_add_mask_tl = QPushButton("+ Mask Layer")
        btn_add_mask_tl.clicked.connect(lambda: self._add_mask_rect(0.14, 0.78, 0.72, 0.16))
        tl_hdr.addWidget(btn_add_mask_tl)

        self._btn_mute_a1 = QPushButton("Mute A1")
        self._btn_mute_a1.setCheckable(True)
        self._btn_mute_a1.toggled.connect(lambda v: self._toggle_track_mute("A1", v))
        tl_hdr.addWidget(self._btn_mute_a1)

        self._btn_mute_a2 = QPushButton("Mute A2")
        self._btn_mute_a2.setCheckable(True)
        self._btn_mute_a2.toggled.connect(lambda v: self._toggle_track_mute("A2", v))
        tl_hdr.addWidget(self._btn_mute_a2)

        self._chk_snap = QCheckBox("Snap")
        self._chk_snap.setChecked(True)
        self._chk_snap.toggled.connect(lambda v: self._timeline.set_snap(v))
        tl_hdr.addWidget(self._chk_snap)

        tl_hdr.addWidget(QLabel("Zoom"))
        zoom_sl = QSlider(Qt.Orientation.Horizontal)
        zoom_sl.setRange(5, 40)
        zoom_sl.setValue(10)
        zoom_sl.setFixedWidth(90)
        zoom_sl.valueChanged.connect(lambda v: self._timeline.set_zoom(v / 10.0))
        tl_hdr.addWidget(zoom_sl)
        tll.addLayout(tl_hdr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._timeline = _TimelineCanvas(
            self._project,
            tts_label_fn=lambda: self._t("ed_tts_action"),
        )
        self._timeline.interaction_started.connect(self._push_undo_snapshot)
        self._timeline.playhead_moved.connect(self._on_timeline_playhead_moved)
        self._timeline.asset_dropped.connect(self._on_asset_dropped)
        self._timeline.external_files_dropped.connect(self._on_external_timeline_drop)
        self._timeline.effect_dropped.connect(self._on_timeline_effect_dropped)
        self._timeline.mask_selected.connect(self._on_mask_layer_selected)
        self._timeline.text_layer_selected.connect(self._on_text_layer_selected)
        self._timeline.audio_layer_selected.connect(self._on_audio_layer_selected)
        self._timeline.other_layer_selected.connect(self._on_other_layer_selected)
        self._timeline.delete_mask_requested.connect(self._delete_mask_by_id)
        self._timeline.delete_clip_requested.connect(self._delete_clip_by_id)
        self._timeline.tts_requested.connect(self._open_tts_dialog)
        self._timeline.mask_timing_changed.connect(self._on_timeline_mask_timing_changed)
        self._timeline.timeline_changed.connect(self._on_timeline_modified)
        scroll.setWidget(self._timeline)
        tll.addWidget(scroll, 1)

        v_split.addWidget(tl_card)
        v_split.setSizes([415, 225])
        outer.addWidget(v_split, 1)

    def _build_project_pane(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(8)
        top = QHBoxLayout()
        hint = QLabel(self._t("ed_project_hint"))
        hint.setObjectName("Muted")
        hint.setWordWrap(True)
        top.addWidget(hint, 1)
        self._btn_add_media = QPushButton("+")
        self._btn_add_media.setFixedSize(32, 28)
        self._btn_add_media.setToolTip(self._t("ed_add_media_tip"))
        self._btn_add_media.clicked.connect(self._import_media)
        top.addWidget(self._btn_add_media)
        lay.addLayout(top)

        self._asset_list = _DraggableAssetList()
        self._asset_list.itemDoubleClicked.connect(self._on_asset_double_clicked)
        self._asset_list.external_files_dropped.connect(
            lambda paths: self.import_media_files(paths, auto_place=True, replace_existing=False)
        )
        lay.addWidget(self._asset_list, 1)
        return w

    def _build_effects_pane(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(8)
        hint = QLabel("Drag 'Gaussian Blur' onto a mask on Program Monitor")
        hint.setObjectName("Muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        self._effects_list = _DraggableEffectList()
        self._effects_list.setDragEnabled(True)
        item = QListWidgetItem("Gaussian Blur  (Video Effects → Blur)")
        item.setData(Qt.ItemDataRole.UserRole, "gaussian_blur")
        self._effects_list.addItem(item)
        self._effects_list.setCurrentRow(0)
        lay.addWidget(self._effects_list, 1)

        btn_apply = QPushButton("Apply Gaussian Blur to Selected Mask")
        btn_apply.setObjectName("Primary")
        btn_apply.clicked.connect(self._apply_blur_selected_mask)
        lay.addWidget(btn_apply)
        return w

    def _build_controls_pane(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(8)

        m_row = QHBoxLayout()
        self._mask_combo = QComboBox()
        self._mask_combo.currentIndexChanged.connect(self._on_mask_combo_changed)
        m_row.addWidget(self._mask_combo, 1)
        btn_add = QPushButton("+ Mask")
        btn_add.clicked.connect(lambda: self._add_mask_rect(0.14, 0.78, 0.72, 0.16))
        m_row.addWidget(btn_add)
        btn_del = QPushButton("Delete")
        btn_del.setObjectName("Danger")
        btn_del.clicked.connect(self._delete_selected_mask)
        m_row.addWidget(btn_del)
        lay.addLayout(m_row)

        self._lbl_mask_fx = QLabel("Effect: Gaussian Blur")
        lay.addWidget(self._lbl_mask_fx)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        self._chk_mask_enabled = QCheckBox("Mask Active")
        self._chk_mask_enabled.toggled.connect(self._on_mask_ctrl_edited)
        grid.addWidget(self._chk_mask_enabled, 0, 0, 1, 2)

        grid.addWidget(QLabel("Blurriness"), 1, 0)
        self._sl_blur = QSlider(Qt.Orientation.Horizontal)
        self._sl_blur.setRange(0, 40)
        self._sl_blur.valueChanged.connect(self._on_mask_ctrl_edited)
        grid.addWidget(self._sl_blur, 1, 1)

        grid.addWidget(QLabel("Mask Feather"), 2, 0)
        self._sl_feather = QSlider(Qt.Orientation.Horizontal)
        self._sl_feather.setRange(0, 30)
        self._sl_feather.valueChanged.connect(self._on_mask_ctrl_edited)
        grid.addWidget(self._sl_feather, 2, 1)

        grid.addWidget(QLabel("Mask Opacity"), 3, 0)
        self._sl_opacity = QSlider(Qt.Orientation.Horizontal)
        self._sl_opacity.setRange(10, 100)
        self._sl_opacity.valueChanged.connect(self._on_mask_ctrl_edited)
        grid.addWidget(self._sl_opacity, 3, 1)

        self._chk_mask_timerange = QCheckBox("Limit to Time Range (ms)")
        self._chk_mask_timerange.toggled.connect(self._on_mask_ctrl_edited)
        grid.addWidget(self._chk_mask_timerange, 4, 0, 1, 2)

        tr_row = QHBoxLayout()
        self._spin_m_start = QSpinBox()
        self._spin_m_start.setRange(0, 36000000)
        self._spin_m_start.setSingleStep(500)
        self._spin_m_start.valueChanged.connect(self._on_mask_ctrl_edited)
        tr_row.addWidget(self._spin_m_start, 1)
        tr_row.addWidget(QLabel("→"))
        self._spin_m_end = QSpinBox()
        self._spin_m_end.setRange(0, 36000000)
        self._spin_m_end.setSingleStep(500)
        self._spin_m_end.valueChanged.connect(self._on_mask_ctrl_edited)
        tr_row.addWidget(self._spin_m_end, 1)
        grid.addLayout(tr_row, 5, 0, 1, 2)

        lay.addLayout(grid)
        lay.addStretch(1)
        return w

    def _build_text_pane(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(6)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        grid.addWidget(QLabel("Font"), 0, 0)
        self._font_combo = QComboBox()
        for f in ("Arial", "Segoe UI", "Noto Sans", "Tahoma", "Verdana"):
            self._font_combo.addItem(f, f)
        self._font_combo.currentIndexChanged.connect(self._on_text_style_edited)
        grid.addWidget(self._font_combo, 0, 1)

        grid.addWidget(QLabel("Scale / Size"), 1, 0)
        self._spin_font_size = QSpinBox()
        self._spin_font_size.setRange(16, 120)
        self._spin_font_size.setValue(48)
        self._spin_font_size.valueChanged.connect(self._on_text_style_edited)
        grid.addWidget(self._spin_font_size, 1, 1)

        grid.addWidget(QLabel("Position X / Y"), 2, 0)
        xy_row = QHBoxLayout()
        xy_row.setSpacing(8)
        self._spin_text_x = QSpinBox()
        self._spin_text_x.setRange(5, 95)
        self._spin_text_x.setValue(50)
        self._spin_text_x.setPrefix("X ")
        self._spin_text_x.setSuffix("%")
        self._spin_text_x.valueChanged.connect(self._on_text_style_edited)
        xy_row.addWidget(self._spin_text_x, 1)
        self._spin_text_y = QSpinBox()
        self._spin_text_y.setRange(5, 95)
        self._spin_text_y.setValue(86)
        self._spin_text_y.setPrefix("Y ")
        self._spin_text_y.setSuffix("%")
        self._spin_text_y.valueChanged.connect(self._on_text_style_edited)
        xy_row.addWidget(self._spin_text_y, 1)
        grid.addLayout(xy_row, 2, 1)

        grid.addWidget(QLabel("Colors & Outline"), 3, 0)
        col_row = QHBoxLayout()
        self._btn_fill_col = QPushButton("Inside #FFFFFF")
        self._btn_fill_col.clicked.connect(lambda: self._pick_color("fill"))
        col_row.addWidget(self._btn_fill_col)
        self._btn_out_col = QPushButton("Outline #000000")
        self._btn_out_col.clicked.connect(lambda: self._pick_color("outline"))
        col_row.addWidget(self._btn_out_col)
        self._spin_out_w = QDoubleSpinBox()
        self._spin_out_w.setRange(0.0, 8.0)
        self._spin_out_w.setSingleStep(0.5)
        self._spin_out_w.setValue(2.5)
        self._spin_out_w.valueChanged.connect(self._on_text_style_edited)
        col_row.addWidget(self._spin_out_w)
        grid.addLayout(col_row, 3, 1)
        lay.addLayout(grid)

        lay.addWidget(QLabel("Active Line Text (at Playhead)"))
        self._edit_line_text = QTextEdit()
        self._edit_line_text.setMaximumHeight(58)
        lay.addWidget(self._edit_line_text)
        btn_save_line = QPushButton("Update Subtitle Text")
        btn_save_line.clicked.connect(self._save_active_line_text)
        lay.addWidget(btn_save_line)
        lay.addStretch(1)
        return w

    def _build_audio_pane(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(6)

        hdr_row = QHBoxLayout()
        self._lbl_audio_clip = QLabel("No audio layer selected")
        hdr_row.addWidget(self._lbl_audio_clip, 1)
        self._chk_aud_mute = QCheckBox("Mute")
        self._chk_aud_mute.toggled.connect(self._on_audio_ctrl_edited)
        hdr_row.addWidget(self._chk_aud_mute)
        self._chk_aud_solo = QCheckBox("Solo")
        self._chk_aud_solo.toggled.connect(self._on_audio_ctrl_edited)
        hdr_row.addWidget(self._chk_aud_solo)
        lay.addLayout(hdr_row)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        # Volume (dB) + Reset
        grid.addWidget(QLabel("Volume"), 0, 0)
        vol_row = QHBoxLayout()
        vol_row.setSpacing(6)
        self._sl_aud_vol = QSlider(Qt.Orientation.Horizontal)
        self._sl_aud_vol.setRange(-300, 120)
        self._sl_aud_vol.valueChanged.connect(self._on_audio_vol_slider)
        vol_row.addWidget(self._sl_aud_vol, 1)
        self._spin_aud_vol = QDoubleSpinBox()
        self._spin_aud_vol.setRange(-30.0, 12.0)
        self._spin_aud_vol.setSingleStep(0.5)
        self._spin_aud_vol.setSuffix(" dB")
        self._spin_aud_vol.valueChanged.connect(self._on_audio_ctrl_edited)
        vol_row.addWidget(self._spin_aud_vol)
        btn_vol_reset = QPushButton("0 dB")
        btn_vol_reset.clicked.connect(self._reset_audio_volume)
        vol_row.addWidget(btn_vol_reset)
        grid.addLayout(vol_row, 0, 1)

        # Fade In / Fade Out
        grid.addWidget(QLabel("Fade In / Out"), 1, 0)
        fade_row = QHBoxLayout()
        fade_row.setSpacing(6)
        self._spin_aud_fade_in = QSpinBox()
        self._spin_aud_fade_in.setRange(0, 15000)
        self._spin_aud_fade_in.setSingleStep(100)
        self._spin_aud_fade_in.setPrefix("In ")
        self._spin_aud_fade_in.setSuffix(" ms")
        self._spin_aud_fade_in.valueChanged.connect(self._on_audio_ctrl_edited)
        fade_row.addWidget(self._spin_aud_fade_in, 1)
        self._spin_aud_fade_out = QSpinBox()
        self._spin_aud_fade_out.setRange(0, 15000)
        self._spin_aud_fade_out.setSingleStep(100)
        self._spin_aud_fade_out.setPrefix("Out ")
        self._spin_aud_fade_out.setSuffix(" ms")
        self._spin_aud_fade_out.valueChanged.connect(self._on_audio_ctrl_edited)
        fade_row.addWidget(self._spin_aud_fade_out, 1)
        grid.addLayout(fade_row, 1, 1)

        # Clip Timing (Start / Trim In / Duration)
        grid.addWidget(QLabel("Timing (ms)"), 2, 0)
        tm_row = QHBoxLayout()
        tm_row.setSpacing(4)
        self._spin_aud_start = QSpinBox()
        self._spin_aud_start.setRange(0, 36000000)
        self._spin_aud_start.setSingleStep(100)
        self._spin_aud_start.setPrefix("St ")
        self._spin_aud_start.valueChanged.connect(self._on_audio_ctrl_edited)
        tm_row.addWidget(self._spin_aud_start, 1)
        self._spin_aud_in = QSpinBox()
        self._spin_aud_in.setRange(0, 36000000)
        self._spin_aud_in.setSingleStep(100)
        self._spin_aud_in.setPrefix("In ")
        self._spin_aud_in.valueChanged.connect(self._on_audio_ctrl_edited)
        tm_row.addWidget(self._spin_aud_in, 1)
        self._spin_aud_dur = QSpinBox()
        self._spin_aud_dur.setRange(300, 36000000)
        self._spin_aud_dur.setSingleStep(100)
        self._spin_aud_dur.setPrefix("Dur ")
        self._spin_aud_dur.valueChanged.connect(self._on_audio_ctrl_edited)
        tm_row.addWidget(self._spin_aud_dur, 1)
        grid.addLayout(tm_row, 2, 1)

        # Speed & Pan
        grid.addWidget(QLabel("Speed / Pan"), 3, 0)
        sp_row = QHBoxLayout()
        sp_row.setSpacing(6)
        self._spin_aud_speed = QDoubleSpinBox()
        self._spin_aud_speed.setRange(0.5, 2.0)
        self._spin_aud_speed.setSingleStep(0.05)
        self._spin_aud_speed.setSuffix("×")
        self._spin_aud_speed.valueChanged.connect(self._on_audio_ctrl_edited)
        sp_row.addWidget(self._spin_aud_speed, 1)
        self._spin_aud_pan = QSpinBox()
        self._spin_aud_pan.setRange(-100, 100)
        self._spin_aud_pan.setSingleStep(5)
        self._spin_aud_pan.setPrefix("Pan ")
        self._spin_aud_pan.setSuffix("%")
        self._spin_aud_pan.valueChanged.connect(self._on_audio_ctrl_edited)
        sp_row.addWidget(self._spin_aud_pan, 1)
        grid.addLayout(sp_row, 3, 1)

        # Normalize & Ducking
        grid.addWidget(QLabel("Auto Mix"), 4, 0)
        mix_row = QHBoxLayout()
        mix_row.setSpacing(8)
        self._chk_aud_norm = QCheckBox("Normalize")
        self._chk_aud_norm.toggled.connect(self._on_audio_ctrl_edited)
        mix_row.addWidget(self._chk_aud_norm)
        self._chk_aud_duck = QCheckBox("Duck under A1")
        self._chk_aud_duck.toggled.connect(self._on_audio_ctrl_edited)
        mix_row.addWidget(self._chk_aud_duck)
        self._spin_aud_duck_db = QDoubleSpinBox()
        self._spin_aud_duck_db.setRange(-24.0, -1.0)
        self._spin_aud_duck_db.setSingleStep(1.0)
        self._spin_aud_duck_db.setSuffix(" dB")
        self._spin_aud_duck_db.valueChanged.connect(self._on_audio_ctrl_edited)
        mix_row.addWidget(self._spin_aud_duck_db)
        grid.addLayout(mix_row, 4, 1)

        lay.addLayout(grid)
        lay.addStretch(1)
        return w

    def _setup_shortcuts(self) -> None:
        sc_undo = QShortcut(QKeySequence("Ctrl+Z"), self)
        sc_undo.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        sc_undo.activated.connect(self.undo)

        sc_redo = QShortcut(QKeySequence("Ctrl+Y"), self)
        sc_redo.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        sc_redo.activated.connect(self.redo)

        sc_redo2 = QShortcut(QKeySequence("Ctrl+Shift+Z"), self)
        sc_redo2.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        sc_redo2.activated.connect(self.redo)

    def set_max_undo(self, steps: int) -> None:
        self._max_undo = max(5, min(200, int(steps)))
        if len(self._undo_stack) > self._max_undo:
            self._undo_stack = self._undo_stack[-self._max_undo :]
        if len(self._redo_stack) > self._max_undo:
            self._redo_stack = self._redo_stack[-self._max_undo :]

    def _capture_snapshot(self) -> dict[str, Any]:
        return {
            "project": self._project.export_state_dict(),
            "sub_texts": {s.index: s.translated_text for s in self._project.subtitles},
            "selected_mask_id": self._selected_mask_id,
            "selected_audio_clip_id": self._selected_audio_clip_id,
            "active_layer_kind": self._active_layer_kind,
        }

    def _commit_ctrl_debounce(self) -> None:
        cur = self._capture_snapshot()
        if self._baseline_snap and cur != self._baseline_snap:
            if not self._undo_stack or self._undo_stack[-1] != self._baseline_snap:
                self._undo_stack.append(self._baseline_snap)
                if len(self._undo_stack) > self._max_undo:
                    self._undo_stack = self._undo_stack[-self._max_undo :]
            self._redo_stack.clear()
        self._baseline_snap = cur

    def _push_undo_snapshot(self) -> None:
        self._ctrl_undo_timer.stop()
        cur = self._capture_snapshot()
        if self._baseline_snap and cur != self._baseline_snap:
            if not self._undo_stack or self._undo_stack[-1] != self._baseline_snap:
                self._undo_stack.append(self._baseline_snap)
                if len(self._undo_stack) > self._max_undo:
                    self._undo_stack = self._undo_stack[-self._max_undo :]
        if not self._undo_stack or self._undo_stack[-1] != cur:
            self._undo_stack.append(cur)
            if len(self._undo_stack) > self._max_undo:
                self._undo_stack = self._undo_stack[-self._max_undo :]
        self._redo_stack.clear()
        self._baseline_snap = cur

    def _restore_snapshot(self, snap: dict[str, Any]) -> None:
        proj_state = snap.get("project")
        if isinstance(proj_state, dict):
            self._project.apply_state_dict(proj_state)
        sub_texts = snap.get("sub_texts")
        if isinstance(sub_texts, dict):
            for s in self._project.subtitles:
                if s.index in sub_texts:
                    s.translated_text = str(sub_texts[s.index])
        self._selected_mask_id = snap.get("selected_mask_id")
        self._selected_audio_clip_id = snap.get("selected_audio_clip_id")
        self._active_layer_kind = snap.get("active_layer_kind")
        self._monitor.set_selected_mask(self._selected_mask_id)
        self._timeline.set_selected_mask(self._selected_mask_id)
        self._sync_mask_controls()
        self._sync_text_style_widgets()
        self._sync_audio_controls()
        self._apply_layer_tab_rules(auto_switch=False)
        self._btn_mute_a1.blockSignals(True)
        self._btn_mute_a2.blockSignals(True)
        self._btn_mute_a1.setChecked(self._project.track_muted.get("A1", False))
        self._btn_mute_a2.setChecked(self._project.track_muted.get("A2", False))
        self._btn_mute_a1.blockSignals(False)
        self._btn_mute_a2.blockSignals(False)
        self._refresh_asset_list()
        self._monitor.invalidate_mask_cache()
        self._timeline.update()
        self._seek_ms(self._playhead_ms)
        self._rebuild_audio_preview()

    def undo(self) -> bool:
        """Undo last Video Editor action (Ctrl+Z)."""
        self._ctrl_undo_timer.stop()
        self._commit_ctrl_debounce()
        if not self._undo_stack:
            return False
        cur = self._capture_snapshot()
        self._redo_stack.append(cur)
        if len(self._redo_stack) > self._max_undo:
            self._redo_stack = self._redo_stack[-self._max_undo :]
        snap = self._undo_stack.pop()
        self._restore_snapshot(snap)
        self._baseline_snap = self._capture_snapshot()
        return True

    def redo(self) -> bool:
        """Redo last undone Video Editor action (Ctrl+Y / Ctrl+Shift+Z)."""
        self._ctrl_undo_timer.stop()
        if not self._redo_stack:
            return False
        cur = self._capture_snapshot()
        self._undo_stack.append(cur)
        if len(self._undo_stack) > self._max_undo:
            self._undo_stack = self._undo_stack[-self._max_undo :]
        snap = self._redo_stack.pop()
        self._restore_snapshot(snap)
        self._baseline_snap = self._capture_snapshot()
        return True

    def _sync_text_style_widgets(self) -> None:
        st = self._project.subtitle_style
        widgets = (
            self._font_combo,
            self._spin_font_size,
            self._spin_text_x,
            self._spin_text_y,
            self._spin_out_w,
        )
        for w in widgets:
            w.blockSignals(True)
        idx = self._font_combo.findData(st.font_family)
        if idx >= 0:
            self._font_combo.setCurrentIndex(idx)
        self._spin_font_size.setValue(int(st.font_size))
        self._spin_text_x.setValue(int(round(st.pos_x * 100)))
        self._spin_text_y.setValue(int(round(st.pos_y * 100)))
        self._spin_out_w.setValue(float(st.outline_width))
        self._btn_fill_col.setText(f"Inside {st.fill_color.upper()}")
        self._btn_out_col.setText(f"Outline {st.outline_color.upper()}")
        for w in widgets:
            w.blockSignals(False)

    def _apply_layer_tab_rules(self, *, auto_switch: bool = False) -> None:
        """Enforce layer-specific settings: Mask -> Effect Controls; Text -> Text Edit; Audio -> Audio Edit."""
        has_mask = any(m.mask_id == self._selected_mask_id for m in self._project.masks)
        has_text = self._project.active_subtitle_clip() is not None
        has_audio = any(
            c.clip_id == self._selected_audio_clip_id and c.track in ("A1", "A2")
            for c in self._project.clips
        )
        if self._active_layer_kind == "mask" and not has_mask:
            self._active_layer_kind = None
        elif self._active_layer_kind == "text" and not has_text:
            self._active_layer_kind = None
        elif self._active_layer_kind == "audio" and not has_audio:
            self._active_layer_kind = None

        allow_mask_panel = self._active_layer_kind == "mask"
        allow_text_panel = self._active_layer_kind == "text"
        allow_audio_panel = self._active_layer_kind == "audio"
        self._panel_btns[2].setEnabled(allow_mask_panel)
        self._panel_btns[3].setEnabled(allow_text_panel)
        self._panel_btns[4].setEnabled(allow_audio_panel)
        self._panel_btns[2].setToolTip(
            "" if allow_mask_panel else "Select a Mask layer (M1, M2...) to edit Effect Controls"
        )
        self._panel_btns[3].setToolTip(
            "" if allow_text_panel else "Select Text layer (T1) — other layers cannot change Text Edit"
        )
        self._panel_btns[4].setToolTip(
            "" if allow_audio_panel else "Select an Audio layer (A1/A2) to edit Audio settings"
        )

        if auto_switch:
            if allow_mask_panel:
                self._switch_panel(2)
                return
            if allow_text_panel:
                self._switch_panel(3)
                return
            if allow_audio_panel:
                self._switch_panel(4)
                return

        cur = self._left_stack.currentIndex()
        if cur in (2, 3, 4) and not self._panel_btns[cur].isEnabled():
            if allow_mask_panel:
                self._switch_panel(2)
            elif allow_text_panel:
                self._switch_panel(3)
            elif allow_audio_panel:
                self._switch_panel(4)
            else:
                self._switch_panel(0)

    def _on_mask_layer_selected(self, mask_id: str) -> None:
        self._selected_mask_id = mask_id
        self._active_layer_kind = "mask"
        self._monitor.set_selected_mask(mask_id)
        self._timeline.set_selected_mask(mask_id)
        self._sync_mask_controls()
        self._apply_layer_tab_rules(auto_switch=True)

    def _on_text_layer_selected(self) -> None:
        self._active_layer_kind = "text"
        self._apply_layer_tab_rules(auto_switch=True)

    def _on_audio_layer_selected(self, clip_id: str) -> None:
        self._selected_audio_clip_id = clip_id
        self._active_layer_kind = "audio"
        self._sync_audio_controls()
        self._apply_layer_tab_rules(auto_switch=True)

    def _on_other_layer_selected(self) -> None:
        self._active_layer_kind = None
        self._apply_layer_tab_rules(auto_switch=False)

    def _switch_panel(self, idx: int) -> None:
        if idx in (2, 3, 4) and not self._panel_btns[idx].isEnabled():
            return
        self._left_stack.setCurrentIndex(idx)
        for i, b in enumerate(self._panel_btns):
            b.setObjectName("SegBtnActive" if i == idx else "SegBtn")
            b.style().unpolish(b)
            b.style().polish(b)

    # ------------------------------------------------------------------ Session Sync
    def sync_from_session(
        self,
        *,
        video_path: str,
        width: int,
        height: int,
        fps: float,
        duration_ms: int,
        segments: list[SubtitleSegment],
    ) -> None:
        """Load session video/subtitles when available without wiping standalone editor media."""
        approved = [s for s in segments if s.status == ReviewStatus.APPROVED]
        if approved:
            self._project.subtitles = approved
        elif not self._project.subtitles and not self._project.video_path:
            self._project.subtitles = []

        video_changed = bool(video_path) and (video_path != self._last_session_video_path)
        if video_changed:
            self._last_session_video_path = video_path
            self._project.video_path = video_path
            if width > 0:
                self._project.video_width = width
            if height > 0:
                self._project.video_height = height
            if fps > 0:
                self._project.video_fps = fps
            if duration_ms > 0:
                self._project.video_duration_ms = duration_ms
            self._register_unique_asset(self._project.video_assets, video_path)
            self._project.proxy_path = ""
            self._project.clips = [
                TimelineClip(
                    track="V1",
                    label=Path(video_path).name,
                    source_path=video_path,
                    start_ms=0,
                    duration_ms=max(1000, duration_ms),
                    source_duration_ms=max(1000, duration_ms),
                ),
                TimelineClip(
                    track="A1",
                    label=f"{Path(video_path).name} (Orig)",
                    source_path=video_path,
                    start_ms=0,
                    duration_ms=max(1000, duration_ms),
                    source_duration_ms=max(1000, duration_ms),
                ),
            ]
            if self._project.subtitles:
                self._project.clips.append(
                    TimelineClip(
                        track="T1",
                        label=f"Translated SRT ({len(self._project.subtitles)})",
                        start_ms=0,
                        duration_ms=max(1000, duration_ms),
                        source_duration_ms=max(1000, duration_ms),
                    )
                )
            self._undo_stack.clear()
            self._redo_stack.clear()
            self._open_video_capture()
            self._start_proxy_build()
            self._rebuild_audio_preview()

        self._refresh_asset_list()
        self._sync_mask_controls()
        self._apply_layer_tab_rules(auto_switch=False)
        self._baseline_snap = self._capture_snapshot()
        self._lbl_dur.setText(_fmt_timecode(self._project.total_duration_ms(), self._project.video_fps))
        self._seek_ms(self._playhead_ms)
        self._timeline.update()

    @staticmethod
    def _register_unique_asset(bucket: list[str], path: str) -> None:
        if not path:
            return
        norm = str(Path(path).resolve()).lower()
        if not any(str(Path(existing).resolve()).lower() == norm for existing in bucket):
            bucket.append(path)

    def _refresh_asset_list(self) -> None:
        self._asset_list.clear()
        if self._project.video_path:
            self._register_unique_asset(self._project.video_assets, self._project.video_path)
        for vp_str in self._project.video_assets:
            vp = Path(vp_str)
            dims = (
                f" ({self._project.video_width}×{self._project.video_height})"
                if vp_str == self._project.video_path
                else ""
            )
            it = QListWidgetItem(f"[VID] {vp.name}{dims}")
            it.setData(
                Qt.ItemDataRole.UserRole,
                {"kind": "video", "path": vp_str, "label": vp.name},
            )
            self._asset_list.addItem(it)

        if self._project.subtitles:
            it_s = QListWidgetItem(f"[SRT] Translated Subtitles ({len(self._project.subtitles)} lines)")
            it_s.setData(
                Qt.ItemDataRole.UserRole,
                {"kind": "subtitles", "path": "", "label": "Translated SRT"},
            )
            self._asset_list.addItem(it_s)

        for ap in self._project.audio_assets:
            p = Path(ap)
            it_a = QListWidgetItem(f"[AUD] {p.name}")
            it_a.setData(
                Qt.ItemDataRole.UserRole,
                {"kind": "audio", "path": ap, "label": p.name},
            )
            self._asset_list.addItem(it_a)

    def _import_media(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            self._t("ed_import_media_title"),
            "",
            (
                "Media Files (*.mp4 *.mkv *.mov *.avi *.webm *.flv *.m4v *.ts *.wmv "
                "*.mp3 *.wav *.aac *.m4a *.ogg *.flac *.wma *.opus *.srt);;"
                "Video Files (*.mp4 *.mkv *.mov *.avi *.webm *.flv *.m4v *.ts *.wmv);;"
                "Audio Files (*.mp3 *.wav *.aac *.m4a *.ogg *.flac *.wma *.opus);;"
                "Subtitles (*.srt)"
            ),
        )
        if paths:
            self.import_media_files(paths, auto_place=True, replace_existing=True)

    def _import_audio(self) -> None:
        self._import_media()

    def _load_video_source(self, path: str, *, start_ms: int = 0) -> None:
        info = inspect_video(path)
        ff_dur, has_audio = probe_media_info(path)
        dur = max(1000, info.duration_ms or ff_dur or 5000)

        self._register_unique_asset(self._project.video_assets, path)
        if path != self._project.video_path:
            self._project.proxy_path = ""
        self._project.video_path = path
        if info.width > 0:
            self._project.video_width = info.width
        if info.height > 0:
            self._project.video_height = info.height
        if info.fps > 0:
            self._project.video_fps = info.fps
        self._project.video_duration_ms = dur

        v_name = Path(path).name
        self._project.clips = [c for c in self._project.clips if c.track not in ("V1", "A1")]
        self._project.clips.append(
            TimelineClip(
                track="V1",
                label=v_name,
                source_path=path,
                start_ms=start_ms,
                duration_ms=dur,
                source_duration_ms=dur,
            )
        )
        # Keep A1 paired when video carries an audio stream (or ffmpeg wasn't found during probe).
        if has_audio or ff_dur == 0:
            self._project.clips.append(
                TimelineClip(
                    track="A1",
                    label=f"{v_name} (Orig)",
                    source_path=path,
                    start_ms=start_ms,
                    duration_ms=dur,
                    source_duration_ms=dur,
                )
            )
        self._open_video_capture()
        self._start_proxy_build()

    def _add_audio_source(
        self, path: str, *, track: str = "A2", start_ms: int = 0, place_clip: bool = True
    ) -> None:
        self._register_unique_asset(self._project.audio_assets, path)
        if not place_clip:
            return
        dur_ms, _ = probe_media_info(path)
        dur = max(1000, dur_ms or self._project.video_duration_ms or 5000)
        new_clip = TimelineClip(
            track="A2" if track not in ("A1", "A2") else track,
            label=Path(path).name,
            source_path=path,
            start_ms=start_ms,
            duration_ms=dur,
            source_duration_ms=dur,
        )
        self._project.clips.append(new_clip)
        self._selected_audio_clip_id = new_clip.clip_id
        self._active_layer_kind = "audio"
        self._sync_audio_controls()
        self._apply_layer_tab_rules(auto_switch=True)

    def _add_srt_source(
        self, path: str, *, start_ms: int = 0, place_clip: bool = True
    ) -> None:
        segs = parse_srt_segments(path)
        if not segs:
            raise ValueError(f"No valid subtitles in {path}")
        self._project.subtitles = segs
        if not place_clip:
            return
        dur = max(1000, segs[-1].end_ms, self._project.video_duration_ms or 5000)
        self._project.clips = [c for c in self._project.clips if c.track != "T1"]
        self._project.clips.append(
            TimelineClip(
                track="T1",
                label=Path(path).name,
                source_path=path,
                start_ms=start_ms,
                duration_ms=dur,
                source_duration_ms=dur,
            )
        )
        self._active_layer_kind = "text"
        self._apply_layer_tab_rules(auto_switch=True)

    def import_media_files(
        self,
        paths: list[str],
        *,
        auto_place: bool = True,
        replace_existing: bool = True,
        target_track: str = "",
        drop_ms: int = 0,
    ) -> None:
        """Import external video, audio, or SRT files into Stage 4 standalone editor."""
        if not paths:
            return
        self._push_undo_snapshot()
        added_names: list[str] = []
        first_video_placed = False

        for raw in paths:
            kind = classify_media_file(raw)
            if kind is None:
                continue
            try:
                if kind == "video":
                    self._register_unique_asset(self._project.video_assets, raw)
                    has_v1 = self._project.active_video_clip() is not None
                    if auto_place and not first_video_placed and (not has_v1 or replace_existing):
                        self._load_video_source(raw, start_ms=max(0, drop_ms))
                        first_video_placed = True
                elif kind == "audio":
                    has_a2 = any(c.track == "A2" for c in self._project.clips)
                    tr = target_track if target_track in ("A1", "A2") else "A2"
                    should_place = auto_place and (replace_existing or not has_a2)
                    self._add_audio_source(raw, track=tr, start_ms=max(0, drop_ms), place_clip=should_place)
                elif kind == "subtitles":
                    has_t1 = self._project.active_subtitle_clip() is not None
                    self._add_srt_source(
                        raw,
                        start_ms=max(0, drop_ms),
                        place_clip=auto_place and (replace_existing or not has_t1),
                    )
                added_names.append(Path(raw).name)
            except Exception:
                if self._on_toast is not None:
                    self._on_toast(
                        False,
                        self._t("ed_import_err_toast").format(name=Path(raw).name),
                    )

        self._refresh_asset_list()
        self._on_timeline_modified()
        self._baseline_snap = self._capture_snapshot()
        if added_names and self._on_toast is not None:
            self._on_toast(
                True,
                self._t("ed_imported_toast").format(name=", ".join(added_names)),
            )

    def _on_external_timeline_drop(self, paths: list[str], track: str, drop_ms: int) -> None:
        self.import_media_files(
            paths,
            auto_place=True,
            replace_existing=True,
            target_track=track,
            drop_ms=drop_ms,
        )

    def _on_asset_double_clicked(self, item: QListWidgetItem) -> None:
        payload = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(payload, dict):
            kind = payload.get("kind", "")
            tr = "T1" if kind == "subtitles" else ("A2" if kind == "audio" else "V1")
            self._on_asset_dropped(payload, tr, 0 if kind == "video" else self._playhead_ms)

    def _on_asset_dropped(self, payload: dict[str, Any], track: str, start_ms: int) -> None:
        self._push_undo_snapshot()
        kind = payload.get("kind", "")
        path = str(payload.get("path", ""))
        label = str(payload.get("label", "Clip"))
        dur = max(1000, self._project.video_duration_ms or 5000)

        if kind == "subtitles":
            self._project.clips = [c for c in self._project.clips if c.track != "T1"]
            self._project.clips.append(
                TimelineClip(
                    track="T1",
                    label=label,
                    start_ms=start_ms,
                    duration_ms=dur,
                    source_duration_ms=dur,
                )
            )
            self._active_layer_kind = "text"
            self._apply_layer_tab_rules(auto_switch=True)
        elif kind == "audio":
            self._add_audio_source(path, track=track, start_ms=start_ms, place_clip=True)
            self._refresh_asset_list()
        elif kind == "video":
            if path and Path(path).exists():
                self._load_video_source(path, start_ms=start_ms)
            else:
                self._project.clips = [c for c in self._project.clips if c.track != "V1"]
                self._project.clips.append(
                    TimelineClip(
                        track="V1",
                        label=label,
                        source_path=path,
                        start_ms=start_ms,
                        duration_ms=dur,
                        source_duration_ms=dur,
                    )
                )
            self._refresh_asset_list()
        self._on_timeline_modified()
        self._baseline_snap = self._capture_snapshot()

    def _on_timeline_modified(self) -> None:
        self._lbl_dur.setText(_fmt_timecode(self._project.total_duration_ms(), self._project.video_fps))
        self._sync_audio_controls()
        self._monitor.invalidate_mask_cache()
        self._timeline.update()
        self._seek_ms(self._playhead_ms)
        self._rebuild_audio_preview()

    # ------------------------------------------------------------------ Masks & Effects
    def _on_draw_mode_toggled(self, checked: bool) -> None:
        self._monitor.set_draw_mode(checked)

    def _add_mask_rect(self, x: float, y: float, w: float, h: float) -> None:
        self._push_undo_snapshot()
        self._btn_draw_mask.setChecked(False)
        idx = len(self._project.masks) + 1
        total_dur = self._project.total_duration_ms()
        m = BlurMask(
            name=f"Mask {idx}",
            x=x,
            y=y,
            w=w,
            h=h,
            has_blur=False,
            start_ms=0,
            end_ms=total_dur,
        ).clamped()
        self._project.masks.append(m)
        self._selected_mask_id = m.mask_id
        self._active_layer_kind = "mask"
        self._monitor.set_selected_mask(m.mask_id)
        self._timeline.set_selected_mask(m.mask_id)
        self._sync_mask_controls()
        self._apply_layer_tab_rules(auto_switch=True)
        self._monitor.invalidate_mask_cache()
        self._timeline.update()
        self._baseline_snap = self._capture_snapshot()

    def _select_mask(self, mask_id: str) -> None:
        self._on_mask_layer_selected(mask_id)

    def _delete_mask_by_id(self, mask_id: str) -> None:
        if not any(m.mask_id == mask_id for m in self._project.masks):
            return
        self._push_undo_snapshot()
        self._project.masks = [m for m in self._project.masks if m.mask_id != mask_id]
        if self._selected_mask_id == mask_id:
            self._selected_mask_id = self._project.masks[0].mask_id if self._project.masks else None
        if not self._project.masks and self._active_layer_kind == "mask":
            self._active_layer_kind = None
        self._monitor.set_selected_mask(self._selected_mask_id)
        self._timeline.set_selected_mask(self._selected_mask_id)
        self._sync_mask_controls()
        self._apply_layer_tab_rules(auto_switch=False)
        self._monitor.invalidate_mask_cache()
        self._timeline.update()
        self._baseline_snap = self._capture_snapshot()

    def _delete_clip_by_id(self, clip_id: str) -> None:
        target = next((c for c in self._project.clips if c.clip_id == clip_id), None)
        if target is None:
            return
        self._push_undo_snapshot()
        self._project.clips = [c for c in self._project.clips if c.clip_id != clip_id]
        if target.track == "T1" and self._project.active_subtitle_clip() is None:
            if self._active_layer_kind == "text":
                self._active_layer_kind = None
            self._apply_layer_tab_rules(auto_switch=False)
        elif target.clip_id == self._selected_audio_clip_id:
            self._selected_audio_clip_id = None
            if self._active_layer_kind == "audio":
                self._active_layer_kind = None
            self._sync_audio_controls()
            self._apply_layer_tab_rules(auto_switch=False)
        self._on_timeline_modified()
        self._baseline_snap = self._capture_snapshot()

    def _delete_selected_mask(self) -> None:
        if self._selected_mask_id:
            self._delete_mask_by_id(self._selected_mask_id)

    def _apply_blur_selected_mask(self) -> None:
        if not self._project.masks:
            self._add_mask_rect(0.14, 0.78, 0.72, 0.16)
        target_id = self._selected_mask_id or self._project.masks[0].mask_id
        self._apply_effect_to_mask(target_id, "gaussian_blur")

    def _on_timeline_effect_dropped(self, mask_id: str, effect_id: str) -> None:
        if not mask_id:
            if not self._project.masks:
                self._add_mask_rect(0.14, 0.78, 0.72, 0.16)
            mask_id = self._selected_mask_id or self._project.masks[0].mask_id
        self._apply_effect_to_mask(mask_id, effect_id)

    def _on_timeline_mask_timing_changed(self, mask_id: str) -> None:
        if mask_id == self._selected_mask_id:
            self._sync_mask_controls()
        self._monitor.invalidate_mask_cache()

    def _apply_effect_to_mask(self, mask_id: str, effect_id: str) -> None:
        if effect_id != "gaussian_blur":
            return
        self._push_undo_snapshot()
        for m in self._project.masks:
            if m.mask_id == mask_id:
                m.has_blur = True
                m.enabled = True
                self._selected_mask_id = mask_id
                self._active_layer_kind = "mask"
                self._monitor.set_selected_mask(mask_id)
                self._timeline.set_selected_mask(mask_id)
                break
        self._sync_mask_controls()
        self._apply_layer_tab_rules(auto_switch=True)  # Jump to Effect Controls & lock Text Edit
        self._monitor.invalidate_mask_cache()
        self._timeline.update()
        self._baseline_snap = self._capture_snapshot()

    def _on_mask_combo_changed(self, _idx: int) -> None:
        mid = self._mask_combo.currentData()
        if isinstance(mid, str) and mid:
            self._on_mask_layer_selected(mid)

    def _sync_mask_controls(self) -> None:
        self._mask_combo.blockSignals(True)
        self._mask_combo.clear()
        for m in self._project.masks:
            self._mask_combo.addItem(m.name, m.mask_id)
        idx = self._mask_combo.findData(self._selected_mask_id)
        if idx >= 0:
            self._mask_combo.setCurrentIndex(idx)
        elif self._project.masks:
            self._selected_mask_id = self._project.masks[0].mask_id
            self._mask_combo.setCurrentIndex(0)
        self._mask_combo.blockSignals(False)

        m = next((x for x in self._project.masks if x.mask_id == self._selected_mask_id), None)
        has_m = m is not None
        for w in (
            self._chk_mask_enabled,
            self._sl_blur,
            self._sl_feather,
            self._sl_opacity,
            self._chk_mask_timerange,
        ):
            w.setEnabled(has_m and (m.has_blur if m else False))
        self._chk_mask_enabled.setEnabled(has_m)

        if m is None:
            self._lbl_mask_fx.setText("No masks yet — click + Draw Mask or + Mask")
            return

        self._lbl_mask_fx.setText(
            "fx  Gaussian Blur (Active)"
            if m.has_blur
            else "Drop 'Gaussian Blur' from Effects onto this mask"
        )
        for w in (
            self._chk_mask_enabled,
            self._sl_blur,
            self._sl_feather,
            self._sl_opacity,
            self._chk_mask_timerange,
            self._spin_m_start,
            self._spin_m_end,
        ):
            w.blockSignals(True)
        self._chk_mask_enabled.setChecked(m.enabled)
        self._sl_blur.setValue(int(round(m.blur_sigma)))
        self._sl_feather.setValue(int(m.feather))
        self._sl_opacity.setValue(int(round(m.opacity * 100)))
        tr_on = m.start_ms is not None or m.end_ms is not None
        self._chk_mask_timerange.setChecked(tr_on)
        self._spin_m_start.setEnabled(tr_on and m.has_blur)
        self._spin_m_end.setEnabled(tr_on and m.has_blur)
        self._spin_m_start.setValue(m.start_ms or 0)
        self._spin_m_end.setValue(m.end_ms if m.end_ms is not None else self._project.total_duration_ms())
        for w in (
            self._chk_mask_enabled,
            self._sl_blur,
            self._sl_feather,
            self._sl_opacity,
            self._chk_mask_timerange,
            self._spin_m_start,
            self._spin_m_end,
        ):
            w.blockSignals(False)

    def _on_mask_ctrl_edited(self) -> None:
        m = next((x for x in self._project.masks if x.mask_id == self._selected_mask_id), None)
        if m is None:
            return
        m.enabled = self._chk_mask_enabled.isChecked()
        m.blur_sigma = float(self._sl_blur.value())
        m.feather = int(self._sl_feather.value())
        m.opacity = self._sl_opacity.value() / 100.0
        if self._chk_mask_timerange.isChecked():
            m.start_ms = int(self._spin_m_start.value())
            m.end_ms = max(m.start_ms + 300, int(self._spin_m_end.value()))
            self._spin_m_start.setEnabled(m.has_blur)
            self._spin_m_end.setEnabled(m.has_blur)
        else:
            m.start_ms = None
            m.end_ms = None
            self._spin_m_start.setEnabled(False)
            self._spin_m_end.setEnabled(False)
        self._monitor.invalidate_mask_cache()
        self._timeline.update()
        self._ctrl_undo_timer.start()

    # ------------------------------------------------------------------ Text Edit
    def _on_text_style_edited(self) -> None:
        st = self._project.subtitle_style
        st.font_family = str(self._font_combo.currentData() or "Arial")
        st.font_size = int(self._spin_font_size.value())
        st.pos_x = self._spin_text_x.value() / 100.0
        st.pos_y = self._spin_text_y.value() / 100.0
        st.outline_width = float(self._spin_out_w.value())
        self._monitor.update()
        self._ctrl_undo_timer.start()

    def _on_canvas_text_moved(self, px: float, py: float) -> None:
        self._spin_text_x.blockSignals(True)
        self._spin_text_y.blockSignals(True)
        self._spin_text_x.setValue(int(round(px * 100)))
        self._spin_text_y.setValue(int(round(py * 100)))
        self._spin_text_x.blockSignals(False)
        self._spin_text_y.blockSignals(False)

    def _pick_color(self, target: str) -> None:
        st = self._project.subtitle_style
        cur = QColor(st.fill_color if target == "fill" else st.outline_color)
        chosen = QColorDialog.getColor(cur, self)
        if not chosen.isValid():
            return
        self._push_undo_snapshot()
        hexc = chosen.name().lower()
        if target == "fill":
            st.fill_color = hexc
            self._btn_fill_col.setText(f"Inside {hexc.upper()}")
        else:
            st.outline_color = hexc
            self._btn_out_col.setText(f"Outline {hexc.upper()}")
        self._monitor.update()
        self._baseline_snap = self._capture_snapshot()

    def _active_subtitle_at(self, time_ms: int) -> SubtitleSegment | None:
        sub_clip = self._project.active_subtitle_clip()
        if sub_clip is None or time_ms < sub_clip.start_ms or time_ms > sub_clip.end_ms:
            return None
        local_ms = time_ms - sub_clip.start_ms + sub_clip.source_in_ms
        for seg in self._project.subtitles:
            if seg.start_ms <= local_ms <= seg.end_ms:
                return seg
        return None

    def _save_active_line_text(self) -> None:
        seg = self._active_subtitle_at(self._playhead_ms)
        if seg is None:
            return
        self._push_undo_snapshot()
        seg.translated_text = self._edit_line_text.toPlainText().strip()
        self._seek_ms(self._playhead_ms)
        self._baseline_snap = self._capture_snapshot()

    # ------------------------------------------------------------------ Audio Edit
    def _selected_audio_clip(self) -> TimelineClip | None:
        if not self._selected_audio_clip_id:
            return None
        return next(
            (
                c
                for c in self._project.clips
                if c.clip_id == self._selected_audio_clip_id and c.track in ("A1", "A2")
            ),
            None,
        )

    def _sync_audio_controls(self) -> None:
        c = self._selected_audio_clip()
        has_c = c is not None
        ctrls = (
            self._chk_aud_mute,
            self._chk_aud_solo,
            self._sl_aud_vol,
            self._spin_aud_vol,
            self._spin_aud_fade_in,
            self._spin_aud_fade_out,
            self._spin_aud_start,
            self._spin_aud_in,
            self._spin_aud_dur,
            self._spin_aud_speed,
            self._spin_aud_pan,
            self._chk_aud_norm,
            self._chk_aud_duck,
            self._spin_aud_duck_db,
        )
        for w in ctrls:
            w.blockSignals(True)
            w.setEnabled(has_c)

        if c is None:
            self._lbl_audio_clip.setText("No audio layer selected")
            for w in ctrls:
                w.blockSignals(False)
            return

        self._lbl_audio_clip.setText(f"{c.track} · {c.label or 'Audio'}")
        self._chk_aud_mute.setChecked(c.muted)
        self._chk_aud_solo.setChecked(c.solo)
        self._sl_aud_vol.setValue(int(round(c.volume_db * 10.0)))
        self._spin_aud_vol.setValue(float(c.volume_db))
        self._spin_aud_fade_in.setValue(int(c.fade_in_ms))
        self._spin_aud_fade_out.setValue(int(c.fade_out_ms))
        self._spin_aud_start.setValue(int(c.start_ms))
        self._spin_aud_in.setValue(int(c.source_in_ms))
        self._spin_aud_dur.setValue(max(300, int(c.duration_ms)))
        self._spin_aud_speed.setValue(float(c.speed))
        self._spin_aud_pan.setValue(int(round(c.pan * 100.0)))
        self._chk_aud_norm.setChecked(c.normalize)
        is_a2 = c.track == "A2"
        self._chk_aud_duck.setEnabled(is_a2)
        self._chk_aud_duck.setChecked(c.duck_under_a1 if is_a2 else False)
        self._spin_aud_duck_db.setEnabled(is_a2 and c.duck_under_a1)
        self._spin_aud_duck_db.setValue(float(c.duck_db))
        for w in ctrls:
            w.blockSignals(False)

    def _on_audio_vol_slider(self, val_tenths: int) -> None:
        self._spin_aud_vol.blockSignals(True)
        self._spin_aud_vol.setValue(val_tenths / 10.0)
        self._spin_aud_vol.blockSignals(False)
        self._on_audio_ctrl_edited()

    def _reset_audio_volume(self) -> None:
        if self._selected_audio_clip() is None:
            return
        self._push_undo_snapshot()
        self._spin_aud_vol.blockSignals(True)
        self._sl_aud_vol.blockSignals(True)
        self._spin_aud_vol.setValue(0.0)
        self._sl_aud_vol.setValue(0)
        self._spin_aud_vol.blockSignals(False)
        self._sl_aud_vol.blockSignals(False)
        self._on_audio_ctrl_edited()
        self._baseline_snap = self._capture_snapshot()

    def _on_audio_ctrl_edited(self) -> None:
        c = self._selected_audio_clip()
        if c is None:
            return
        c.muted = self._chk_aud_mute.isChecked()
        c.solo = self._chk_aud_solo.isChecked()
        c.volume_db = float(self._spin_aud_vol.value())
        self._sl_aud_vol.blockSignals(True)
        self._sl_aud_vol.setValue(int(round(c.volume_db * 10.0)))
        self._sl_aud_vol.blockSignals(False)
        c.fade_in_ms = int(self._spin_aud_fade_in.value())
        c.fade_out_ms = int(self._spin_aud_fade_out.value())
        c.start_ms = int(self._spin_aud_start.value())
        c.source_in_ms = int(self._spin_aud_in.value())
        c.duration_ms = max(300, int(self._spin_aud_dur.value()))
        c.speed = float(self._spin_aud_speed.value())
        c.pan = self._spin_aud_pan.value() / 100.0
        c.normalize = self._chk_aud_norm.isChecked()
        if c.track == "A2":
            c.duck_under_a1 = self._chk_aud_duck.isChecked()
            c.duck_db = float(self._spin_aud_duck_db.value())
            self._spin_aud_duck_db.setEnabled(c.duck_under_a1)
        self._timeline.update()
        self._lbl_dur.setText(_fmt_timecode(self._project.total_duration_ms(), self._project.video_fps))
        self._ctrl_undo_timer.start()
        self._rebuild_audio_preview()

    # ------------------------------------------------------------------ Playback, Proxy & Audio
    def _open_video_capture(self) -> None:
        target = (
            self._project.proxy_path
            if (self._project.use_proxy and self._project.proxy_path and Path(self._project.proxy_path).exists())
            else self._project.video_path
        )
        if not target or target == self._cap_path:
            return
        if self._cap is not None:
            self._cap.release()
        self._cap = cv2.VideoCapture(target)
        self._cap_path = target
        self._cap_cursor_ms = None

    def _start_proxy_build(self) -> None:
        if not self._project.video_path:
            return
        self._proxy_badge.setText("Building Proxy…")
        if self._proxy_worker is not None and self._proxy_worker.isRunning():
            self._proxy_worker.stop()
            self._proxy_worker.wait(1000)
        self._proxy_worker = _ProxyBuildWorker(self._project.video_path, self)
        self._proxy_worker.done.connect(self._on_proxy_ready)
        self._proxy_worker.start()

    def _on_proxy_ready(self, proxy_path: str) -> None:
        self._project.proxy_path = proxy_path
        self._proxy_badge.setText(
            "Proxy Ready" if proxy_path != self._project.video_path else "Source"
        )
        self._open_video_capture()
        self._seek_ms(self._playhead_ms)

    def _on_proxy_toggled(self, checked: bool) -> None:
        self._project.use_proxy = checked
        self._open_video_capture()
        self._seek_ms(self._playhead_ms)

    def _toggle_track_mute(self, track: str, muted: bool) -> None:
        self._push_undo_snapshot()
        self._project.track_muted[track] = muted
        self._timeline.update()
        self._rebuild_audio_preview()
        self._baseline_snap = self._capture_snapshot()

    def _rebuild_audio_preview(self) -> None:
        if self._audio_worker is not None and self._audio_worker.isRunning():
            return
        self._audio_worker = _AudioMixWorker(self._project, self)
        self._audio_worker.done.connect(self._on_audio_wav_ready)
        self._audio_worker.start()

    def _on_audio_wav_ready(self, wav_path: Any) -> None:
        self._audio_player.load(wav_path)
        if self._playing:
            self._audio_player.play_from(self._playhead_ms)

    def _on_timeline_playhead_moved(self, ms: int) -> None:
        total = self._project.total_duration_ms()
        clamped = max(0, min(total, int(ms)))
        self._playhead_ms = clamped
        self._lbl_tc.setText(_fmt_timecode(clamped, self._project.video_fps))
        self._timeline.set_playhead(clamped)
        self._scrub_pending_ms = clamped
        if not self._scrub_timer.isActive():
            self._scrub_timer.start()

    def _flush_scrub_seek(self) -> None:
        if self._scrub_pending_ms is not None:
            ms = self._scrub_pending_ms
            self._scrub_pending_ms = None
            self._seek_ms(ms, sequential=False)

    def _read_preview_frame_at(self, src_ms: int, *, sequential: bool) -> np.ndarray | None:
        if self._cap is None or not self._cap.isOpened():
            return None
        fps = max(1.0, self._project.video_fps or 30.0)
        step_ms = 1000.0 / fps
        if (
            sequential
            and self._cap_cursor_ms is not None
            and 0 <= (src_ms - self._cap_cursor_ms) <= step_ms * 4.0
        ):
            # Advance sequentially without slow keyframe seeks (~2ms vs 40-150ms)!
            skips = int((src_ms - self._cap_cursor_ms) / step_ms)
            for _ in range(max(0, skips)):
                if not self._cap.grab():
                    break
            ok, img = self._cap.read()
            if ok:
                self._cap_cursor_ms = src_ms + int(round(step_ms))
                return img
        self._cap.set(cv2.CAP_PROP_POS_MSEC, float(src_ms))
        ok, img = self._cap.read()
        self._cap_cursor_ms = (src_ms + int(round(step_ms))) if ok else None
        return img if ok else None

    def _seek_ms(self, ms: int, *, sequential: bool = False) -> None:
        total = self._project.total_duration_ms()
        self._playhead_ms = max(0, min(total, int(ms)))
        self._lbl_tc.setText(_fmt_timecode(self._playhead_ms, self._project.video_fps))
        self._timeline.set_playhead(self._playhead_ms)

        frame: np.ndarray | None = None
        v_clip = self._project.active_video_clip()
        if self._cap is not None and self._cap.isOpened() and v_clip is not None:
            if v_clip.start_ms <= self._playhead_ms <= v_clip.end_ms:
                src_ms = self._playhead_ms - v_clip.start_ms + v_clip.source_in_ms
                frame = self._read_preview_frame_at(src_ms, sequential=sequential)

        seg = self._active_subtitle_at(self._playhead_ms)
        sub_txt = seg.translated_text if seg is not None else ""
        if not self._edit_line_text.hasFocus():
            self._edit_line_text.setPlainText(sub_txt)
        self._monitor.set_frame(frame, self._playhead_ms, sub_txt)

    def _step_frame(self, delta: int) -> None:
        step = int(round(1000.0 / max(1.0, self._project.video_fps)))
        self._seek_ms(self._playhead_ms + delta * step, sequential=(delta == 1))

    def _toggle_play(self) -> None:
        self._playing = not self._playing
        self._btn_play.setText("⏸ Pause" if self._playing else "▶ Play")
        if self._playing:
            self._play_wall_origin = time.monotonic()
            self._play_ms_origin = self._playhead_ms
            self._cap_cursor_ms = None
            step = max(16, int(round(1000.0 / max(1.0, self._project.video_fps))))
            self._play_timer.start(step)
            self._audio_player.play_from(self._playhead_ms)
        else:
            self._play_timer.stop()
            self._audio_player.pause()

    def _on_play_tick(self) -> None:
        elapsed_ms = int(round((time.monotonic() - self._play_wall_origin) * 1000.0))
        nxt = self._play_ms_origin + elapsed_ms
        if nxt >= self._project.total_duration_ms():
            self._playing = False
            self._play_timer.stop()
            self._audio_player.stop()
            self._btn_play.setText("▶ Play")
            self._seek_ms(0, sequential=False)
            return
        self._seek_ms(nxt, sequential=True)

    def _open_tts_dialog(self) -> None:
        if self._playing:
            self._toggle_play()
        t1 = self._project.active_subtitle_clip()
        timeline_offset_ms = t1.start_ms if t1 is not None else 0
        source_in_ms = t1.source_in_ms if t1 is not None else 0
        clip_duration_ms = t1.duration_ms if t1 is not None else None

        base_dir = (
            Path(self._project.video_path).parent
            if self._project.video_path
            else (Path.cwd() / ".hardsub_cache")
        )
        stem = Path(self._project.video_path).stem if self._project.video_path else "subtitle"
        default_out = str(base_dir / f"{stem}_tts_vi.mp3")

        dlg = TTSOptionsDialog(
            segments=self._project.subtitles,
            default_output_path=default_out,
            timeline_offset_ms=timeline_offset_ms,
            source_in_ms=source_in_ms,
            clip_duration_ms=clip_duration_ms,
            t_fn=self._t,
            parent=self,
        )
        if dlg.exec() == TTSOptionsDialog.DialogCode.Accepted and dlg.result_audio is not None:
            self._apply_tts_result(dlg.result_audio)

    def _apply_tts_result(self, res: TTSResult) -> None:
        self._push_undo_snapshot()
        if res.audio_path and res.audio_path not in self._project.audio_assets:
            self._project.audio_assets.append(res.audio_path)
            self._refresh_asset_list()
        self._project.clips = [c for c in self._project.clips if c.track != "A2"]
        clip_dur = max(1000, int(res.duration_ms or self._project.total_duration_ms()))
        new_clip = TimelineClip(
            track="A2",
            label=Path(res.audio_path).name,
            source_path=res.audio_path,
            start_ms=0,
            duration_ms=clip_dur,
            source_duration_ms=clip_dur,
        )
        self._project.clips.append(new_clip)
        self._on_audio_layer_selected(new_clip.clip_id)
        self._on_timeline_modified()
        self._baseline_snap = self._capture_snapshot()
        if self._on_toast is not None:
            self._on_toast(
                True,
                self._t("ed_tts_done_toast").format(
                    voice=res.voice,
                    cues=res.total_cues,
                    sped=res.sped_up_cues,
                ),
            )

    def _open_export_dialog(self) -> None:
        if self._playing:
            self._toggle_play()
        dlg = ExportVideoDialog(
            project=self._project,
            t_fn=self._t,
            theme_tokens=self._p,
            on_toast=self._on_toast,
            parent=self,
        )
        dlg.exec()

    def cleanup(self) -> None:
        self._play_timer.stop()
        self._audio_player.close()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._proxy_worker is not None and self._proxy_worker.isRunning():
            self._proxy_worker.stop()
            self._proxy_worker.wait(1000)
